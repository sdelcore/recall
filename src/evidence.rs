use crate::archive::{ArchiveError, EventArchive};
use crate::auth::{Capability, Principal};
use crate::contracts::EventV1;
use crate::store::Store;
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Component, Path};

pub const MAX_EVIDENCE_BYTES: usize = 256 * 1024;
const MAX_NOTE_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct NoteEvidence {
    pub document_id: String,
    pub revision: String,
    pub content_hash: String,
    pub cursor: u64,
    pub next_cursor: Option<u64>,
    pub content: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NoteReadError {
    Forbidden,
    Unavailable,
    SourceChanged,
    InvalidCursor,
}

/// Read a page of a granted collection document. Revisions are SHA-256 hex digests.
pub fn read_note(
    store: &Store,
    principal: &Principal,
    collection: &str,
    document_id: &str,
    expected_revision: &str,
    cursor: u64,
) -> Result<NoteEvidence, NoteReadError> {
    if !principal.allows(Capability::Search) || !principal.can_access_collection(collection) {
        return Err(NoteReadError::Forbidden);
    }
    let collection_info = store
        .get_collection(collection)
        .map_err(|_| NoteReadError::Unavailable)?
        .ok_or(NoteReadError::Unavailable)?;
    let manifest = crate::manifest::Manifest::load(crate::manifest::Manifest::path_for_database(
        store.identity_database_path(),
    ))
    .map_err(|_| NoteReadError::Unavailable)?;
    let entry = manifest
        .collections
        .iter()
        .find(|entry| {
            entry.name == collection && entry.root == Path::new(&collection_info.root_path)
        })
        .ok_or(NoteReadError::Unavailable)?;
    read_note_revision(store, entry, document_id, expected_revision, cursor)
}

pub(crate) fn check_note_revision(
    store: &Store,
    principal: &Principal,
    collection: &str,
    collection_id: &str,
    document_id: &str,
    revision: &str,
) -> Result<(), NoteReadError> {
    if !principal.allows(Capability::Search) || !principal.can_access_collection(collection) {
        return Err(NoteReadError::Forbidden);
    }
    let manifest = crate::manifest::Manifest::load(crate::manifest::Manifest::path_for_database(
        store.identity_database_path(),
    ))
    .map_err(|_| NoteReadError::Unavailable)?;
    let entry = manifest
        .collections
        .iter()
        .find(|entry| entry.name == collection && entry.id == collection_id)
        .ok_or(NoteReadError::Unavailable)?;
    read_note_revision(store, entry, document_id, revision, 0).map(|_| ())
}

fn read_note_revision(
    store: &Store,
    entry: &crate::manifest::Collection,
    document_id: &str,
    expected_revision: &str,
    cursor: u64,
) -> Result<NoteEvidence, NoteReadError> {
    let identities = crate::identity::IdentityStore::new(
        store
            .identity_database_path()
            .with_extension("identities.json"),
    );
    let documents = identities
        .documents(&entry.id)
        .map_err(|_| NoteReadError::Unavailable)?;
    let doc = documents
        .into_iter()
        .find(|doc| doc.id == document_id)
        .ok_or(NoteReadError::Unavailable)?;
    if doc.revision != expected_revision {
        return Err(NoteReadError::SourceChanged);
    }
    let bytes = read_note_bytes(&entry.root, Path::new(&doc.path))?;
    let revision = format!("{:x}", Sha256::digest(&bytes));
    if revision != expected_revision {
        return Err(NoteReadError::SourceChanged);
    }
    let start = usize::try_from(cursor).map_err(|_| NoteReadError::InvalidCursor)?;
    let content = std::str::from_utf8(&bytes).map_err(|_| NoteReadError::Unavailable)?;
    if !content.is_char_boundary(start) {
        return Err(NoteReadError::InvalidCursor);
    }
    let mut page = NoteEvidence {
        document_id: doc.id,
        revision: revision.clone(),
        content_hash: revision,
        cursor,
        next_cursor: Some(u64::MAX),
        content: String::new(),
    };
    let overhead = serde_json::to_vec(&page)
        .map_err(|_| NoteReadError::Unavailable)?
        .len();
    let mut remaining = MAX_EVIDENCE_BYTES
        .checked_sub(overhead)
        .filter(|budget| *budget >= 6)
        .ok_or(NoteReadError::Unavailable)?;
    let mut end = start;
    for ch in content[start..].chars() {
        let cost = match ch {
            '"' | '\\' | '\u{08}' | '\u{0c}' | '\n' | '\r' | '\t' => 2,
            '\0'..='\u{1f}' => 6,
            _ => ch.len_utf8(),
        };
        let Some(left) = remaining.checked_sub(cost) else {
            break;
        };
        remaining = left;
        end += ch.len_utf8();
    }
    page.next_cursor = (end < bytes.len()).then_some(end as u64);
    page.content = content[start..end].to_owned();
    Ok(page)
}

pub(crate) fn read_note_bytes(root: &Path, relative: &Path) -> Result<Vec<u8>, NoteReadError> {
    if relative.as_os_str().is_empty()
        || relative
            .components()
            .any(|part| !matches!(part, Component::Normal(_)))
    {
        return Err(NoteReadError::Unavailable);
    }
    let root = root
        .canonicalize()
        .map_err(|_| NoteReadError::Unavailable)?;
    let file = open_note_without_symlinks(&root, relative)?;
    let metadata = file.metadata().map_err(|_| NoteReadError::Unavailable)?;
    if !metadata.is_file() {
        return Err(NoteReadError::Unavailable);
    }
    let size = metadata.len();
    if size > MAX_NOTE_BYTES {
        return Err(NoteReadError::Unavailable);
    }
    let mut bytes = Vec::with_capacity(size as usize);
    file.take(MAX_NOTE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| NoteReadError::Unavailable)?;
    if bytes.len() as u64 != size {
        return Err(NoteReadError::SourceChanged);
    }
    Ok(bytes)
}

#[cfg(unix)]
fn open_note_without_symlinks(
    root: &Path,
    relative: &Path,
) -> Result<std::fs::File, NoteReadError> {
    use rustix::fs::{openat, Mode, OFlags};
    let mut directory = rustix::fs::open(
        root,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC | OFlags::NOFOLLOW,
        Mode::empty(),
    )
    .map_err(|_| NoteReadError::Unavailable)?;
    let components: Vec<_> = relative.components().collect();
    for component in &components[..components.len() - 1] {
        let Component::Normal(name) = component else {
            return Err(NoteReadError::Unavailable);
        };
        directory = openat(
            &directory,
            *name,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC | OFlags::NOFOLLOW,
            Mode::empty(),
        )
        .map_err(|_| NoteReadError::Unavailable)?;
    }
    let Component::Normal(name) = components[components.len() - 1] else {
        return Err(NoteReadError::Unavailable);
    };
    let fd = openat(
        &directory,
        name,
        OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::NONBLOCK,
        Mode::empty(),
    )
    .map_err(|_| NoteReadError::Unavailable)?;
    Ok(std::fs::File::from(fd))
}

#[cfg(not(unix))]
fn open_note_without_symlinks(
    _root: &Path,
    _relative: &Path,
) -> Result<std::fs::File, NoteReadError> {
    Err(NoteReadError::Unavailable)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EventRevisionRef {
    pub namespace: String,
    pub source_id: String,
    pub event_id: String,
    pub revision: u64,
    pub collection: String,
    pub collection_id: Option<String>,
}

#[derive(Debug)]
pub enum EvidenceError {
    Forbidden,
    Missing,
    OverLimit,
    InvalidCursor,
    Archive(ArchiveError),
}
impl From<ArchiveError> for EvidenceError {
    fn from(error: ArchiveError) -> Self {
        Self::Archive(error)
    }
}

pub fn read_event_revision(
    archive: &EventArchive,
    principal: &Principal,
    reference: &EventRevisionRef,
) -> Result<EventV1, EvidenceError> {
    let event = load_event_revision(archive, principal, reference)?;
    if serde_json::to_vec(&event)
        .map_err(event_encoding_error)?
        .len()
        > MAX_EVIDENCE_BYTES
    {
        return Err(EvidenceError::OverLimit);
    }
    Ok(event)
}

fn event_encoding_error(error: serde_json::Error) -> EvidenceError {
    ArchiveError::Invalid(error.to_string()).into()
}

/// Preserve the original event response unless the caller opts into JSON pages.
pub fn event_revision_output(
    archive: &EventArchive,
    principal: &Principal,
    reference: &EventRevisionRef,
    cursor: Option<u64>,
) -> Result<serde_json::Value, EvidenceError> {
    let Some(cursor) = cursor else {
        return serde_json::to_value(read_event_revision(archive, principal, reference)?)
            .map_err(event_encoding_error);
    };
    let event = load_event_revision(archive, principal, reference)?;
    let content = serde_json::to_string(&event).map_err(event_encoding_error)?;
    let start = usize::try_from(cursor).map_err(|_| EvidenceError::InvalidCursor)?;
    if start >= content.len() || !content.is_char_boundary(start) {
        return Err(EvidenceError::InvalidCursor);
    }
    // Escaping can double the compact JSON bytes; reserve room for the envelope.
    let mut end = start
        .saturating_add((MAX_EVIDENCE_BYTES - 128) / 2)
        .min(content.len());
    while !content.is_char_boundary(end) {
        end -= 1;
    }
    let truncated = end < content.len();
    Ok(serde_json::json!({
        "content": &content[start..end], "cursor": cursor,
        "next_cursor": truncated.then_some(end), "truncated": truncated,
    }))
}

fn load_event_revision(
    archive: &EventArchive,
    principal: &Principal,
    reference: &EventRevisionRef,
) -> Result<EventV1, EvidenceError> {
    if !principal.allows(Capability::Search)
        || !principal.can_access_collection(&reference.collection)
    {
        return Err(EvidenceError::Forbidden);
    }
    let collection_id = reference
        .collection_id
        .as_deref()
        .unwrap_or(&reference.collection);
    archive
        .get_scoped(
            collection_id,
            &reference.namespace,
            &reference.source_id,
            &reference.event_id,
            reference.revision,
        )?
        .ok_or(EvidenceError::Missing)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contracts::*;
    use std::collections::BTreeMap;

    fn event(payload: String) -> EventV1 {
        EventV1 {
            schema_version: 1,
            namespace: "n".into(),
            source_id: "s".into(),
            session_id: None,
            event_id: "e".into(),
            revision: 1,
            content_hash: "c".into(),
            retained_payload_hash: "r".into(),
            name: None,
            kind: EventKind::Observation,
            role: EventRole::User,
            lineage: EventLineage {
                root_event_id: "e".into(),
                parent_event_id: None,
                causation_id: None,
                correlation_id: None,
                native: None,
                extensions: BTreeMap::new(),
            },
            times: EventTimes {
                occurred_at: None,
                ingested_at: "2026-01-01T00:00:00Z".into(),
                source_time: None,
                source_time_status: None,
                extensions: BTreeMap::new(),
            },
            scope: Scope {
                kind: ScopeKind::Collection,
                audience: None,
                extensions: BTreeMap::from([("id".into(), serde_json::json!("vault"))]),
            },
            content: TypedContent {
                content_type: ContentType::Text,
                value: serde_json::Value::String(payload),
                media_type: None,
                extensions: BTreeMap::new(),
            },
            provenance: Provenance {
                source: "test".into(),
                source_id: None,
                ingestor: "test".into(),
                actor: None,
                transformations: None,
                extensions: BTreeMap::new(),
            },
            fidelity: Fidelity {
                level: FidelityLevel::Verbatim,
                losses: None,
                confidence: None,
                unavailable_artifacts: None,
                redactions: None,
                truncations: None,
                unavailable_fields: None,
                extensions: BTreeMap::new(),
            },
            metadata: BTreeMap::new(),
            extensions: BTreeMap::new(),
        }
    }
    fn principal(allowed: bool) -> Principal {
        Principal::new(
            "test",
            [Capability::Search],
            if allowed {
                vec!["vault".into()]
            } else {
                vec![]
            },
        )
    }
    fn note_setup() -> (tempfile::TempDir, Store, std::path::PathBuf, String, String) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("vault");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("note.md"), "hello 🌎").unwrap();
        let store = Store::open_at(dir.path().join("index.sqlite")).unwrap();
        let collection = store
            .create_collection("vault", root.to_str().unwrap())
            .unwrap();
        store.index(collection.id, root.to_str().unwrap()).unwrap();
        let doc = store
            .document_identity("vault", root.join("note.md").to_str().unwrap())
            .unwrap()
            .unwrap();
        (dir, store, root, doc.id, doc.revision)
    }

    #[test]
    fn note_read_matches_revision_and_hash() {
        let (_dir, store, _root, id, revision) = note_setup();
        let principal = Principal::new("reader", [Capability::Search], ["vault".to_owned()]);
        let result = read_note(&store, &principal, "vault", &id, &revision, 0).unwrap();
        assert_eq!(result.content, "hello 🌎");
        assert_eq!(
            result.content_hash,
            format!("{:x}", Sha256::digest(result.content.as_bytes()))
        );
    }

    #[test]
    fn citation_does_not_resolve_under_a_different_collection_identity() {
        let (_dir, store, _root, id, revision) = note_setup();
        let reader = principal(true);
        let manifest = crate::manifest::Manifest::load(
            crate::manifest::Manifest::path_for_database(store.identity_database_path()),
        )
        .unwrap();
        check_note_revision(
            &store,
            &reader,
            "vault",
            &manifest.collections[0].id,
            &id,
            &revision,
        )
        .unwrap();
        assert_eq!(
            check_note_revision(
                &store,
                &reader,
                "vault",
                "previous-collection",
                &id,
                &revision
            )
            .unwrap_err(),
            NoteReadError::Unavailable
        );
    }

    #[test]
    fn note_read_reports_changed_and_missing() {
        let (_dir, store, root, id, revision) = note_setup();
        std::fs::write(root.join("note.md"), "new contents").unwrap();
        let principal = Principal::new("reader", [Capability::Search], ["vault".to_owned()]);
        assert_eq!(
            read_note(&store, &principal, "vault", &id, &revision, 0).unwrap_err(),
            NoteReadError::SourceChanged
        );
        assert_eq!(
            read_note(&store, &principal, "vault", "absent", &revision, 0).unwrap_err(),
            NoteReadError::Unavailable
        );
    }

    #[test]
    fn note_read_denies_forged_collection() {
        let (_dir, store, _root, id, revision) = note_setup();
        let principal = Principal::new("reader", [Capability::Search], ["other".to_owned()]);
        assert_eq!(
            read_note(&store, &principal, "vault", &id, &revision, 0).unwrap_err(),
            NoteReadError::Forbidden
        );
    }

    #[test]
    fn note_read_paginates_at_utf8_boundaries() {
        let (_dir, store, root, document_id, _) = note_setup();
        let mut text = "🌍".repeat(MAX_EVIDENCE_BYTES / 8);
        text.push_str(&"\\\"\n".repeat(MAX_EVIDENCE_BYTES / 8));
        std::fs::write(root.join("note.md"), &text).unwrap();
        let id = store.get_collection("vault").unwrap().unwrap().id;
        store.index(id, root.to_str().unwrap()).unwrap();
        let revision = format!("{:x}", Sha256::digest(text.as_bytes()));
        let principal = Principal::new("reader", [Capability::Search], ["vault".to_owned()]);
        let first = read_note(&store, &principal, "vault", &document_id, &revision, 0).unwrap();
        let next = first.next_cursor.unwrap();
        assert!(next > (MAX_EVIDENCE_BYTES / 2) as u64);
        assert_eq!(
            read_note(&store, &principal, "vault", &document_id, &revision, 1).unwrap_err(),
            NoteReadError::InvalidCursor
        );
        let second = read_note(&store, &principal, "vault", &document_id, &revision, next).unwrap();
        for page in [&first, &second] {
            assert!(serde_json::to_vec(page).unwrap().len() <= MAX_EVIDENCE_BYTES);
        }
        assert_eq!(format!("{}{}", first.content, second.content), text);
        assert_eq!(first.content_hash, revision);
    }

    #[cfg(unix)]
    #[test]
    fn note_read_rejects_intermediate_symlink() {
        let (_dir, store, root, id, _revision) = note_setup();
        std::fs::create_dir(root.join("real")).unwrap();
        std::fs::rename(root.join("note.md"), root.join("real/note.md")).unwrap();
        let collection = store.get_collection("vault").unwrap().unwrap();
        store.index(collection.id, root.to_str().unwrap()).unwrap();
        let doc = store
            .document_identity("vault", root.join("real/note.md").to_str().unwrap())
            .unwrap()
            .unwrap();
        let principal = Principal::new("reader", [Capability::Search], ["vault".to_owned()]);
        std::fs::rename(root.join("real"), root.join("moved")).unwrap();
        std::os::unix::fs::symlink("moved", root.join("real")).unwrap();
        assert_eq!(
            read_note(&store, &principal, "vault", &doc.id, &doc.revision, 0).unwrap_err(),
            NoteReadError::Unavailable
        );
        assert_eq!(id, doc.id);
    }

    #[cfg(unix)]
    #[test]
    fn note_read_rejects_final_symlink() {
        use std::os::unix::fs::symlink;
        let (_dir, store, root, id, revision) = note_setup();
        std::fs::rename(root.join("note.md"), root.join("real.md")).unwrap();
        symlink("real.md", root.join("note.md")).unwrap();
        let principal = Principal::new("reader", [Capability::Search], ["vault".to_owned()]);
        assert_eq!(
            read_note(&store, &principal, "vault", &id, &revision, 0).unwrap_err(),
            NoteReadError::Unavailable
        );
    }

    fn reference() -> EventRevisionRef {
        EventRevisionRef {
            namespace: "n".into(),
            source_id: "s".into(),
            event_id: "e".into(),
            revision: 1,
            collection: "vault".into(),
            collection_id: None,
        }
    }

    #[test]
    fn allowed_and_denied() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events")).unwrap();
        archive.append(event("payload".into())).unwrap();
        assert!(matches!(
            read_event_revision(&archive, &principal(false), &reference()),
            Err(EvidenceError::Forbidden)
        ));
        assert_eq!(
            read_event_revision(&archive, &principal(true), &reference())
                .unwrap()
                .revision,
            1
        );
        let mut forged = reference();
        forged.collection = "other".into();
        let other = Principal::new("other", [Capability::Search], ["other".to_string()]);
        assert!(matches!(
            read_event_revision(&archive, &other, &forged),
            Err(EvidenceError::Missing)
        ));
    }
    #[test]
    fn missing_and_suppressed() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events")).unwrap();
        assert!(matches!(
            read_event_revision(&archive, &principal(true), &reference()),
            Err(EvidenceError::Missing)
        ));
        archive.append(event("payload".into())).unwrap();
        archive.suppress("n", "s", "e").unwrap();
        assert!(matches!(
            read_event_revision(&archive, &principal(true), &reference()),
            Err(EvidenceError::Missing)
        ));
    }
    #[test]
    fn rejects_payloads_over_fixed_bound() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events")).unwrap();
        archive
            .append(event("x".repeat(MAX_EVIDENCE_BYTES)))
            .unwrap();
        assert!(matches!(
            read_event_revision(&archive, &principal(true), &reference()),
            Err(EvidenceError::OverLimit)
        ));
    }

    #[test]
    fn pages_oversized_event_without_losing_bytes_or_bypassing_suppression() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events")).unwrap();
        let expected = event("\\\"\n\u{1f600}".repeat(MAX_EVIDENCE_BYTES / 8));
        archive.append(expected.clone()).unwrap();
        let mut cursor = 0;
        let mut reconstructed = String::new();
        loop {
            let page =
                event_revision_output(&archive, &principal(true), &reference(), Some(cursor))
                    .unwrap();
            assert!(serde_json::to_vec(&page).unwrap().len() <= MAX_EVIDENCE_BYTES);
            reconstructed.push_str(page["content"].as_str().unwrap());
            let Some(next) = page["next_cursor"].as_u64() else {
                assert_eq!(page["truncated"], false);
                break;
            };
            assert_eq!(page["truncated"], true);
            assert!(next > cursor);
            cursor = next;
        }
        assert!(cursor > 0);
        assert_eq!(reconstructed, serde_json::to_string(&expected).unwrap());
        archive.suppress("n", "s", "e").unwrap();
        assert!(matches!(
            event_revision_output(&archive, &principal(true), &reference(), Some(cursor)),
            Err(EvidenceError::Missing)
        ));
    }
}
