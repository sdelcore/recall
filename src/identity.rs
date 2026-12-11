use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::PathBuf;

const FORMAT_VERSION: u32 = 1;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct SourceDocument {
    pub id: String,
    pub revision: String,
    pub path: String,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct CollectionDocuments {
    pub collection_id: String,
    pub documents: Vec<SourceDocument>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
struct IdentityManifest {
    version: u32,
    collections: Vec<CollectionDocuments>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceInput {
    pub path: String,
    pub content: Vec<u8>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Reconciliation {
    Matched {
        input_path: String,
        document_id: String,
        revision: String,
    },
    Added {
        input_path: String,
        document_id: String,
        revision: String,
    },
    Missing {
        document_id: String,
        previous_path: String,
    },
    Ambiguous {
        input_paths: Vec<String>,
        previous_paths: Vec<String>,
    },
    Duplicate {
        input_paths: Vec<String>,
    },
}

#[derive(Clone, Debug)]
pub struct IdentityStore {
    path: PathBuf,
}

impl IdentityStore {
    /// Returns persisted identities without reconciling them.
    pub fn documents(&self, collection_id: &str) -> io::Result<Vec<SourceDocument>> {
        let _lock = crate::manifest::Manifest::lock(&self.path)?;
        let manifest = read_manifest(&self.path)?;
        validate_manifest(&manifest)?;
        Ok(manifest
            .collections
            .iter()
            .find(|entry| entry.collection_id == collection_id)
            .map(|entry| entry.documents.clone())
            .unwrap_or_default())
    }

    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn reconcile(
        &self,
        collection_id: &str,
        inputs: &[SourceInput],
    ) -> io::Result<Vec<Reconciliation>> {
        self.reconcile_scope(collection_id, inputs, None, None)
    }

    /// Reconciles a complete snapshot for one path subtree without modifying
    /// documents outside it. `expected_revision` must come from `revision()`
    /// for a scan captured before reconciliation; it prevents stale scans from
    /// overwriting a newer manifest state.
    pub fn reconcile_subtree(
        &self,
        collection_id: &str,
        subtree: &str,
        inputs: &[SourceInput],
        expected_revision: &str,
    ) -> io::Result<Vec<Reconciliation>> {
        self.reconcile_scope(
            collection_id,
            inputs,
            Some(subtree),
            Some(expected_revision),
        )
    }

    /// Returns the current manifest revision for optimistic scan protection.
    pub fn manifest_revision(&self) -> io::Result<String> {
        let _lock = crate::manifest::Manifest::lock(&self.path)?;
        let manifest = read_manifest(&self.path)?;
        validate_manifest(&manifest)?;
        Ok(revision(&serde_json::to_vec(&manifest).map_err(
            |error| io::Error::new(io::ErrorKind::InvalidData, error),
        )?))
    }

    fn reconcile_scope(
        &self,
        collection_id: &str,
        inputs: &[SourceInput],
        subtree: Option<&str>,
        expected_revision: Option<&str>,
    ) -> io::Result<Vec<Reconciliation>> {
        if collection_id.trim().is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "collection ID must not be empty",
            ));
        }
        let _lock = crate::manifest::Manifest::lock(&self.path)?;
        let mut manifest = read_manifest(&self.path)?;
        validate_manifest(&manifest)?;
        if let Some(expected) = expected_revision {
            let actual = revision(
                &serde_json::to_vec(&manifest)
                    .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?,
            );
            if actual != expected {
                return Err(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    "identity manifest changed during scan",
                ));
            }
        }
        if let Some(scope) = subtree.filter(|scope| !scope.is_empty()) {
            if scope.starts_with('/')
                || scope.split('/').any(|part| part == ".." || part.is_empty())
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "subtree must be a relative path",
                ));
            }
            if inputs
                .iter()
                .any(|input| !within_subtree(&input.path, scope))
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "input path is outside subtree",
                ));
            }
        }
        if !manifest
            .collections
            .iter()
            .any(|entry| entry.collection_id == collection_id)
        {
            manifest.collections.push(CollectionDocuments {
                collection_id: collection_id.to_owned(),
                documents: Vec::new(),
            });
        }
        let collection_index = manifest
            .collections
            .iter()
            .position(|entry| entry.collection_id == collection_id)
            .unwrap();
        let all_old = manifest.collections[collection_index].documents.clone();
        let (old, outside) = if let Some(scope) = subtree.filter(|scope| !scope.is_empty()) {
            let (inside, outside): (Vec<_>, Vec<_>) = all_old
                .into_iter()
                .partition(|doc| within_subtree(&doc.path, scope));
            (inside, outside)
        } else {
            (all_old, Vec::new())
        };
        let mut input_paths = HashSet::new();
        for input in inputs {
            if !input_paths.insert(input.path.as_str()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "input paths must be unique",
                ));
            }
        }
        let reserved_ids = manifest
            .collections
            .iter()
            .flat_map(|entry| entry.documents.iter().map(|doc| doc.id.as_str()))
            .collect::<HashSet<_>>();
        let mut current = inputs
            .iter()
            .map(|input| (input.path.clone(), input))
            .collect::<HashMap<_, _>>();
        let mut output = Vec::new();
        let mut result = Vec::new();
        let declared: HashMap<_, _> = inputs
            .iter()
            .filter_map(|input| {
                let text = std::str::from_utf8(&input.content).ok()?;
                crate::frontmatter::parse(text)
                    .id
                    .map(|id| (input.path.as_str(), id))
            })
            .collect();
        let existing: HashMap<_, _> = old.iter().map(|doc| (doc.id.as_str(), doc)).collect();
        let old_paths: HashMap<_, _> = old
            .iter()
            .map(|doc| (doc.path.as_str(), doc.id.as_str()))
            .collect();
        let mut claimed = HashSet::new();
        for (&path, id) in &declared {
            let conflict =
                |message| io::Error::new(io::ErrorKind::InvalidData, format!("{message}: {path}"));
            if id.len() > 256 || id.chars().any(char::is_control) || !claimed.insert(id.as_str()) {
                return Err(conflict("invalid or duplicate declared note ID"));
            }
            if old_paths.get(path).is_some_and(|old_id| *old_id != id) {
                return Err(conflict(
                    "declared note ID conflicts with an existing path identity",
                ));
            }
            if let Some(doc) = existing.get(id.as_str()) {
                if doc.path != path
                    && (input_paths.contains(doc.path.as_str())
                        || subtree.is_some_and(|scope| !scope.is_empty()))
                {
                    return Err(conflict("declared note ID is already in use"));
                }
            } else if reserved_ids.contains(id.as_str()) {
                return Err(conflict("declared note ID is already reserved"));
            }
            let input = current.remove(path).expect("validated input path");
            let rev = revision(&input.content);
            output.push(SourceDocument {
                id: id.clone(),
                revision: rev.clone(),
                path: path.to_owned(),
            });
            result.push(if existing.contains_key(id.as_str()) {
                Reconciliation::Matched {
                    input_path: path.to_owned(),
                    document_id: id.clone(),
                    revision: rev,
                }
            } else {
                Reconciliation::Added {
                    input_path: path.to_owned(),
                    document_id: id.clone(),
                    revision: rev,
                }
            });
        }
        let mut old_by_revision: HashMap<String, Vec<SourceDocument>> = HashMap::new();
        let mut new_by_revision: HashMap<String, Vec<String>> = HashMap::new();
        for document in &old {
            old_by_revision
                .entry(document.revision.clone())
                .or_default()
                .push(document.clone());
        }
        for input in inputs {
            new_by_revision
                .entry(revision(&input.content))
                .or_default()
                .push(input.path.clone());
        }
        for document in &old {
            if let Some(input) = current.remove(&document.path) {
                let rev = revision(&input.content);
                output.push(SourceDocument {
                    id: document.id.clone(),
                    revision: rev.clone(),
                    path: input.path.clone(),
                });
                result.push(Reconciliation::Matched {
                    input_path: input.path.clone(),
                    document_id: document.id.clone(),
                    revision: rev,
                });
            }
        }
        for (rev, new_paths) in &new_by_revision {
            if subtree.is_none_or(str::is_empty) {
                let candidates = old_by_revision
                    .get(rev)
                    .into_iter()
                    .flatten()
                    .filter(|doc| {
                        !input_paths.contains(doc.path.as_str())
                            && !claimed.contains(doc.id.as_str())
                    })
                    .collect::<Vec<_>>();
                let paths = new_paths
                    .iter()
                    .filter(|path| current.contains_key(*path))
                    .cloned()
                    .collect::<Vec<_>>();
                if candidates.len() == 1 && paths.len() == 1 {
                    let doc = candidates[0];
                    let path = &paths[0];
                    current.remove(path);
                    output.push(SourceDocument {
                        id: doc.id.clone(),
                        revision: rev.clone(),
                        path: path.clone(),
                    });
                    result.push(Reconciliation::Matched {
                        input_path: path.clone(),
                        document_id: doc.id.clone(),
                        revision: rev.clone(),
                    });
                } else if !candidates.is_empty() && !paths.is_empty() {
                    result.push(Reconciliation::Ambiguous {
                        input_paths: paths,
                        previous_paths: candidates.iter().map(|doc| doc.path.clone()).collect(),
                    });
                }
            }
        }
        for paths in new_by_revision.values() {
            let paths = paths
                .iter()
                .filter(|path| current.contains_key(*path))
                .cloned()
                .collect::<Vec<_>>();
            if paths.len() > 1 {
                result.push(Reconciliation::Duplicate { input_paths: paths });
            }
        }
        let represented = output
            .iter()
            .map(|doc| doc.id.clone())
            .collect::<HashSet<_>>();
        for doc in &old {
            if !represented.contains(doc.id.as_str()) {
                if !input_paths.contains(doc.path.as_str()) {
                    result.push(Reconciliation::Missing {
                        document_id: doc.id.clone(),
                        previous_path: doc.path.clone(),
                    });
                }
                output.push(doc.clone());
            }
        }
        output.extend(outside);
        for input in current.into_values() {
            let rev = revision(&input.content);
            let id = new_id()?;
            if reserved_ids.contains(id.as_str()) || claimed.contains(id.as_str()) {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "generated document ID collision",
                ));
            }
            output.push(SourceDocument {
                id: id.clone(),
                revision: rev.clone(),
                path: input.path.clone(),
            });
            result.push(Reconciliation::Added {
                input_path: input.path.clone(),
                document_id: id,
                revision: rev,
            });
        }
        output.sort_by(|a, b| a.path.cmp(&b.path));
        manifest.collections[collection_index].documents = output;
        crate::manifest::Manifest::save_atomic_bytes(
            &self.path,
            &serde_json::to_vec_pretty(&manifest)
                .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?,
        )?;
        Ok(result)
    }
}

fn within_subtree(path: &str, subtree: &str) -> bool {
    path == subtree
        || path
            .strip_prefix(subtree)
            .is_some_and(|rest| rest.starts_with('/'))
}

fn revision(content: &[u8]) -> String {
    Sha256::digest(content)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn new_id() -> io::Result<String> {
    let mut bytes = [0u8; 16];
    getrandom::getrandom(&mut bytes).map_err(|error| io::Error::other(error.to_string()))?;
    Ok(format!(
        "doc-{}",
        bytes
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    ))
}

fn read_manifest(path: &PathBuf) -> io::Result<IdentityManifest> {
    match fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(IdentityManifest {
            version: FORMAT_VERSION,
            collections: Vec::new(),
        }),
        Err(error) => Err(error),
    }
}

fn validate_manifest(manifest: &IdentityManifest) -> io::Result<()> {
    let invalid = |message| io::Error::new(io::ErrorKind::InvalidData, message);
    if manifest.version != FORMAT_VERSION {
        return Err(invalid("unsupported identity manifest version"));
    }
    let mut collections = HashSet::new();
    let mut ids = HashSet::new();
    for collection in &manifest.collections {
        if collection.collection_id.trim().is_empty() {
            return Err(invalid("empty collection ID"));
        }
        if !collections.insert(&collection.collection_id) {
            return Err(invalid("duplicate collection ID"));
        }
        let mut paths = HashSet::new();
        for doc in &collection.documents {
            if doc.path.is_empty() || !paths.insert(&doc.path) {
                return Err(invalid("empty or duplicate document path"));
            }
            if doc.id.is_empty() || !ids.insert(&doc.id) {
                return Err(invalid("empty or duplicate document ID"));
            }
            if doc.revision.len() != 64
                || !doc.revision.bytes().all(|byte| byte.is_ascii_hexdigit())
            {
                return Err(invalid("invalid identity revision"));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn input(path: &str, content: &str) -> SourceInput {
        SourceInput {
            path: path.into(),
            content: content.as_bytes().to_vec(),
        }
    }

    #[test]
    fn declared_identity_survives_move_and_edit_but_rejects_duplicates() {
        let dir = tempdir().unwrap();
        let store = IdentityStore::new(dir.path().join("identities.json"));
        let first = input("old.md", "---\nid: stable-note\n---\nfirst body");
        store.reconcile("notes", &[first]).unwrap();
        let edited = input("new.md", "---\nid: stable-note\n---\nchanged body");
        store
            .reconcile("notes", std::slice::from_ref(&edited))
            .unwrap();
        let docs = store.documents("notes").unwrap();
        assert_eq!(
            docs,
            [SourceDocument {
                id: "stable-note".into(),
                revision: revision(&edited.content),
                path: "new.md".into()
            }]
        );
        let duplicate = input("copy.md", "---\nid: stable-note\n---\nconflict copy");
        assert!(store.reconcile("notes", &[edited, duplicate]).is_err());
        assert_eq!(store.documents("notes").unwrap(), docs);
    }

    #[test]
    fn edits_preserve_id_and_update_revision() {
        let dir = tempdir().unwrap();
        let store = IdentityStore::new(dir.path().join("ids.json"));
        let first = store.reconcile("c", &[input("a.md", "one")]).unwrap();
        let id = match &first[0] {
            Reconciliation::Added { document_id, .. } => document_id.clone(),
            _ => panic!(),
        };
        let next = store.reconcile("c", &[input("a.md", "two")]).unwrap();
        assert!(
            matches!(&next[0], Reconciliation::Matched { document_id, revision, .. } if document_id == &id && revision == &revision_for(b"two"))
        );
    }

    #[test]
    fn rename_requires_unique_content_and_reports_missing() {
        let dir = tempdir().unwrap();
        let store = IdentityStore::new(dir.path().join("ids.json"));
        let first = store.reconcile("c", &[input("a.md", "one")]).unwrap();
        let id = match &first[0] {
            Reconciliation::Added { document_id, .. } => document_id.clone(),
            _ => panic!(),
        };
        let next = store.reconcile("c", &[input("b.md", "one")]).unwrap();
        assert!(next.iter().any(|item| matches!(item, Reconciliation::Matched { input_path, document_id, .. } if input_path == "b.md" && document_id == &id)));
        let missing = store.reconcile("c", &[]).unwrap();
        assert!(missing.iter().any(
            |item| matches!(item, Reconciliation::Missing { document_id, .. } if document_id == &id)
        ));
    }

    #[test]
    fn duplicate_identical_content_is_reported_and_reopen_preserves_ids() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("ids.json");
        let store = IdentityStore::new(path.clone());
        let first = store
            .reconcile("c", &[input("a.md", "one"), input("b.md", "one")])
            .unwrap();
        assert!(first.iter().any(|item| matches!(item, Reconciliation::Duplicate { input_paths } if input_paths.len() == 2)));
        let ids = first
            .iter()
            .filter_map(|item| match item {
                Reconciliation::Added { document_id, .. } => Some(document_id.clone()),
                _ => None,
            })
            .collect::<HashSet<_>>();
        assert_eq!(ids.len(), 2);
        let reopened = IdentityStore::new(path)
            .reconcile("c", &[input("a.md", "one"), input("b.md", "one")])
            .unwrap();
        let reopened_ids = reopened
            .iter()
            .filter_map(|item| match item {
                Reconciliation::Matched { document_id, .. } => Some(document_id.clone()),
                _ => None,
            })
            .collect::<HashSet<_>>();
        assert_eq!(ids, reopened_ids);
    }

    #[test]
    fn missing_identity_survives_repeated_scans_and_reappearance() {
        let dir = tempdir().unwrap();
        let store = IdentityStore::new(dir.path().join("ids.json"));
        let created = store.reconcile("c", &[input("a.md", "old")]).unwrap();
        let id = match &created[0] {
            Reconciliation::Added { document_id, .. } => document_id.clone(),
            _ => panic!(),
        };
        for _ in 0..2 {
            store.reconcile("c", &[]).unwrap();
        }
        let returned = store.reconcile("c", &[input("a.md", "old")]).unwrap();
        assert!(returned.iter().any(
            |item| matches!(item, Reconciliation::Matched { document_id, .. } if document_id == &id)
        ));
    }

    #[test]
    fn ambiguous_moves_do_not_claim_existing_identity() {
        let dir = tempdir().unwrap();
        let store = IdentityStore::new(dir.path().join("ids.json"));
        store.reconcile("c", &[input("old.md", "same")]).unwrap();
        let result = store
            .reconcile("c", &[input("new-a.md", "same"), input("new-b.md", "same")])
            .unwrap();
        assert!(result
            .iter()
            .any(|item| matches!(item, Reconciliation::Ambiguous { .. })));
        assert!(result
            .iter()
            .filter_map(|item| match item {
                Reconciliation::Added { document_id, .. } => Some(document_id),
                _ => None,
            })
            .all(|id| !id.is_empty()));
        assert_eq!(store.documents("c").unwrap().len(), 3);
    }

    #[test]
    fn subtree_reconcile_preserves_neighbors_and_rejects_stale_scan() {
        let dir = tempdir().unwrap();
        let store = IdentityStore::new(dir.path().join("ids.json"));
        store
            .reconcile(
                "c",
                &[input("tree/old.md", "same"), input("other.md", "same")],
            )
            .unwrap();
        let before = store.documents("c").unwrap();
        let expected = store.manifest_revision().unwrap();
        store
            .reconcile(
                "c",
                &[input("tree/new.md", "same"), input("other.md", "same")],
            )
            .unwrap();
        let stale = store
            .reconcile_subtree("c", "tree", &[input("tree/new.md", "stale")], &expected)
            .unwrap_err();
        assert_eq!(stale.kind(), io::ErrorKind::WouldBlock);

        let expected = store.manifest_revision().unwrap();
        store
            .reconcile_subtree("c", "tree", &[input("tree/new.md", "same")], &expected)
            .unwrap();
        let after = store.documents("c").unwrap();
        assert_eq!(
            after.iter().find(|doc| doc.path == "other.md"),
            before.iter().find(|doc| doc.path == "other.md")
        );
        assert!(after.iter().any(|doc| doc.path == "tree/new.md"));
    }

    #[test]
    fn subtree_snapshot_does_not_claim_identity_outside_scope() {
        let dir = tempdir().unwrap();
        let store = IdentityStore::new(dir.path().join("ids.json"));
        store
            .reconcile("c", &[input("outside/old.md", "same")])
            .unwrap();
        let expected = store.manifest_revision().unwrap();
        let result = store
            .reconcile_subtree("c", "inside", &[input("inside/new.md", "same")], &expected)
            .unwrap();
        assert!(result.iter().any(|item| matches!(item, Reconciliation::Added { input_path, .. } if input_path == "inside/new.md")));
        assert_eq!(store.documents("c").unwrap().len(), 2);
    }
    #[test]
    fn corrupted_manifest_is_rejected() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("ids.json");
        fs::write(&path, r#"{"version":1,"collections":[{"collection_id":"c","documents":[{"id":"x","revision":"bad","path":"a"}]}]}"#).unwrap();
        let error = IdentityStore::new(path).reconcile("c", &[]).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    fn revision_for(bytes: &[u8]) -> String {
        revision(bytes)
    }
}
