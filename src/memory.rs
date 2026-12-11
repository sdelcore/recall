use crate::archive::EventArchive;
use rmcp::schemars;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EventReference {
    pub namespace: String,
    pub source_id: String,
    pub event_id: String,
    pub revision: u64,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DocumentReference {
    pub document_id: String,
    pub revision: String,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MemoryReference {
    pub id: String,
    pub revision: String,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SourceReference {
    pub source: String,
    pub locator: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event: Option<EventReference>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub document: Option<DocumentReference>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct RecallNamespace {
    pub namespace: String,
    pub attributes: HashMap<String, String>,
}

impl RecallNamespace {
    pub fn with_scope(
        namespace: String,
        claim_key: Option<String>,
        project: Option<String>,
        environment: Option<String>,
        branch: Option<String>,
    ) -> Result<Self, MemoryError> {
        let mut attributes = HashMap::new();
        for (name, value) in [
            ("project", project),
            ("environment", environment),
            ("branch", branch),
        ] {
            if let Some(value) = value {
                if value.trim().is_empty()
                    || value.len() > 256
                    || value.chars().any(char::is_control)
                {
                    return Err(MemoryError::Invalid(format!("invalid {name} scope label")));
                }
                attributes.insert(name.into(), value);
            }
        }
        if let Some(key) = claim_key {
            if key.is_empty()
                || key.len() > 128
                || !key
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
            {
                return Err(MemoryError::Invalid("claim_key must be 1 to 128 ASCII letters, digits, dots, underscores, or hyphens".into()));
            }
            attributes.insert("claim_key".into(), key);
        }
        Ok(Self {
            namespace,
            attributes,
        })
    }

    /// Records the server-selected author of a create or update revision.
    pub fn with_revision_author(mut self, author: &str) -> Self {
        self.attributes
            .insert("revision_author".into(), author.into());
        self
    }

    fn same_scope(&self, other: &Self) -> bool {
        self.namespace == other.namespace
            && ["project", "environment", "branch"]
                .iter()
                .all(|key| self.attributes.get(*key) == other.attributes.get(*key))
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Memory {
    pub id: String,
    pub revision: String,
    pub content: String,
    pub sources: Vec<SourceReference>,
    pub recall: RecallNamespace,
    #[serde(default)]
    parent_revision: String,
    #[serde(default = "active_lifecycle")]
    pub lifecycle: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub withdrawal_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replaced_by: Option<MemoryReference>,
    #[serde(default)]
    validity: Validity,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
struct EventDependency {
    memory_id: String,
    namespace: String,
    source_id: String,
    event_id: String,
    revision: u64,
}
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
struct State {
    memories: HashMap<String, Record>,
    requests: HashMap<String, Request>,
    #[serde(default)]
    event_dependencies: Vec<EventDependency>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pending_erasure: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
struct Record {
    revision: String,
    #[serde(default)]
    parent_revision: Option<String>,
    forgotten: bool,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
struct Request {
    digest: String,
    id: String,
    revision: String,
}

// Journal entries contain identifiers/revisions only; never memory content.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
struct Journal {
    op: String,
    id: String,
    old_revision: Option<String>,
    new_revision: Option<String>,
    request_key: Option<String>,
    request_digest: Option<String>,
    #[serde(default)]
    provisional_dependencies: Vec<EventDependency>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MemoryError {
    Io(String),
    Invalid(String),
    NotFound,
    Forgotten,
    Conflict { expected: String, actual: String },
    IdempotencyConflict,
    DiscoveryBoundsExceeded,
    Archive(String),
}

impl std::fmt::Display for MemoryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Archive(e) => write!(f, "event archive error: {e}"),
            Self::Io(e) => write!(f, "memory storage I/O error: {e}"),
            Self::Invalid(e) => write!(f, "invalid memory: {e}"),
            Self::NotFound => write!(f, "memory not found"),
            Self::Forgotten => write!(f, "memory has been forgotten"),
            Self::Conflict { expected, actual } => write!(
                f,
                "stale memory revision: expected {expected}, current {actual}"
            ),
            Self::IdempotencyConflict => write!(
                f,
                "idempotency key was already used for a different request"
            ),
            Self::DiscoveryBoundsExceeded => {
                write!(f, "memory discovery scan exceeded its work bounds")
            }
        }
    }
}
impl std::error::Error for MemoryError {}
impl From<io::Error> for MemoryError {
    fn from(e: io::Error) -> Self {
        Self::Io(e.to_string())
    }
}

type EventLookup<'a> = dyn Fn(&str, &str, &str, u64) -> Option<&'a crate::contracts::EventV1> + 'a;
type EventRevisionCheck<'a> = dyn Fn(&str, &str, &str, u64) -> bool + 'a;
type DocumentCheck<'a> =
    dyn Fn(&DocumentReference) -> Result<(), crate::evidence::NoteReadError> + 'a;

#[derive(Clone)]
pub struct MemoryStore<'a> {
    root: PathBuf,
    event_lookup: Option<&'a EventLookup<'a>>,
    event_revision_check: Option<&'a EventRevisionCheck<'a>>,
    document_check: Option<&'a DocumentCheck<'a>>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryFreshness {
    NeedsReview,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct MemoryExcerpt {
    pub id: String,
    pub revision: String,
    pub updated_at: String,
    pub content: String,
    pub sources: Vec<SourceReference>,
    pub recall: RecallNamespace,
    pub parent_revision: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub superseded_by_revision: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replaced_by: Option<MemoryReference>,
    pub freshness: MemoryFreshness,
    pub source_revision_changed: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub source_unavailable: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub possible_claim_conflict: bool,
    pub historical: bool,
    pub lifecycle: String,
}
const MAX_ACTIVE_BYTES: usize = 256 * 1024;
// A 4096-byte reason can expand sixfold when JSON-escaped.
const MAX_HISTORY_BYTES: usize = MAX_ACTIVE_BYTES + 6 * 4096 + 256;
const MAX_DISCOVERY_RESULTS: usize = 100;
const MAX_DISCOVERY_BYTES: usize = 256 * 1024;
const MAX_DISCOVERY_SCAN_BYTES: usize = 1024 * 1024;
const MAX_DISCOVERY_QUERY_BYTES: usize = 4096;
const MAX_DISCOVERY_SCAN_COUNT: usize = 1024;

#[derive(Clone, Copy, Debug, Default, clap::ValueEnum, Deserialize, rmcp::schemars::JsonSchema)]
#[schemars(crate = "rmcp::schemars")]
#[serde(rename_all = "snake_case")]
pub enum MemoryView {
    #[default]
    Current,
    History,
    All,
}

#[cfg(test)]
thread_local! { static CRASH_AT: std::cell::Cell<u64> = const { std::cell::Cell::new(u64::MAX) }; }
#[cfg(test)]
fn crash_point(n: u64) {
    CRASH_AT.with(|at| {
        if at.get() == n {
            panic!("injected crash")
        }
    });
}
#[cfg(not(test))]
fn crash_point(_: u64) {}

/// Erases an archived event and every managed memory revision derived from it.
pub fn erase_event_and_derivatives(
    archive: &EventArchive,
    collection: &str,
    namespace: &str,
    source_id: &str,
    event_id: &str,
) -> Result<bool, MemoryError> {
    erase_reviewed_event_and_derivatives(
        archive,
        collection,
        (namespace, source_id, event_id),
        None,
        &[],
    )
}

/// Check the reviewed revisions under the same lock that suppresses the event.
pub fn erase_reviewed_event_and_derivatives(
    archive: &EventArchive,
    collection: &str,
    (namespace, source_id, event_id): (&str, &str, &str),
    expected_revision: Option<u64>,
    expected_revisions: &[u64],
) -> Result<bool, MemoryError> {
    validate_collection_component(collection)?;
    let root = archive
        .path()
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("managed")
        .join(collection);
    archive
        .erase_event_reviewed_with(
            collection,
            (namespace, source_id, event_id),
            expected_revision,
            expected_revisions,
            || {
                let store = MemoryStore::new(root);
                let _lock = store
                    .lock()
                    .map_err(|e| crate::archive::ArchiveError::Invalid(e.to_string()))?;
                store
                    .reap_temps()
                    .map_err(|e| crate::archive::ArchiveError::Invalid(e.to_string()))?;
                let mut state = store
                    .read_state()
                    .map_err(|e| crate::archive::ArchiveError::Invalid(e.to_string()))?;
                if !state.pending_erasure.is_empty() {
                    store
                        .finish_pending_erasure(state.clone())
                        .map_err(|e| crate::archive::ArchiveError::Invalid(e.to_string()))?;
                    state = store
                        .read_state()
                        .map_err(|e| crate::archive::ArchiveError::Invalid(e.to_string()))?;
                }
                let journal = store
                    .journal_path()
                    .map_err(|e| crate::archive::ArchiveError::Invalid(e.to_string()))?;
                let mut published_journal = None;
                if journal.exists() {
                    let staged = store
                        .journal()
                        .map_err(|e| crate::archive::ArchiveError::Invalid(e.to_string()))?;
                    if matches!(staged.op.as_str(), "create" | "update") {
                        let published = staged.new_revision.as_ref().is_some_and(|revision| {
                            store
                                .current_path(&staged.id)
                                .ok()
                                .and_then(|path| read_history_bytes(&path).ok())
                                .and_then(|bytes| parse(&bytes, &staged.id).ok())
                                .is_some_and(|memory| &memory.revision == revision)
                        });
                        if published {
                            published_journal = Some(staged);
                        }
                    }
                }
                let targets: std::collections::BTreeSet<String> = state
                    .event_dependencies
                    .iter()
                    .chain(
                        published_journal
                            .iter()
                            .flat_map(|j| &j.provisional_dependencies),
                    )
                    .filter(|d| {
                        d.namespace == namespace
                            && d.source_id == source_id
                            && d.event_id == event_id
                    })
                    .map(|d| d.memory_id.clone())
                    .collect();
                let ids: Vec<String> = targets.iter().cloned().collect();
                for id in &ids {
                    validate_id(id)
                        .map_err(|e| crate::archive::ArchiveError::Invalid(e.to_string()))?;
                }
                if !ids.is_empty() {
                    for id in &ids {
                        if !state.memories.contains_key(id) {
                            state.memories.insert(
                                id.clone(),
                                Record {
                                    revision: String::new(),
                                    parent_revision: None,
                                    forgotten: true,
                                },
                            );
                        } else if let Some(record) = state.memories.get_mut(id) {
                            record.forgotten = true;
                        }
                    }
                    state
                        .requests
                        .retain(|_, receipt| !targets.contains(&receipt.id));
                    state
                        .event_dependencies
                        .retain(|d| !targets.contains(&d.memory_id));
                    state.pending_erasure.extend(ids.iter().cloned());
                    state.pending_erasure.sort();
                    state.pending_erasure.dedup();
                    store
                        .write_state(&state)
                        .map_err(|e| crate::archive::ArchiveError::Invalid(e.to_string()))?;
                }
                if published_journal
                    .as_ref()
                    .is_some_and(|j| targets.contains(&j.id))
                {
                    store
                        .clear_journal()
                        .map_err(|e| crate::archive::ArchiveError::Invalid(e.to_string()))?;
                }
                store
                    .finish_pending_erasure(state)
                    .map_err(|e| crate::archive::ArchiveError::Invalid(e.to_string()))?;
                Ok(())
            },
        )
        .map_err(|e| MemoryError::Archive(e.to_string()))
}

impl<'a> MemoryStore<'a> {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            event_lookup: None,
            event_revision_check: None,
            document_check: None,
        }
    }

    /// List registered, non-forgotten memory revisions without reading their content.
    pub fn collection_erasure_candidates(
        archive_path: &Path,
        collection: &str,
    ) -> Result<Vec<MemoryReference>, MemoryError> {
        validate_collection_component(collection)?;
        let root = archive_path.with_file_name("managed").join(collection);
        reject_symlink_ancestors(&root)?;
        if !root.try_exists()? {
            return Ok(Vec::new());
        }
        let store = Self::new(root);
        let _lock = store.lock()?;
        if store.journal_path()?.try_exists()? {
            return Err(MemoryError::Invalid(
                "managed operation pending recovery; retry it before previewing erasure".into(),
            ));
        }
        let state = store.read_state()?;
        if !state.pending_erasure.is_empty() {
            return Err(MemoryError::Invalid(
                "managed erasure pending recovery; retry it before previewing erasure".into(),
            ));
        }
        let mut candidates = Vec::new();
        for (id, record) in state.memories {
            if !record.forgotten {
                validate_id(&id)?;
                if !valid_revision(&record.revision) {
                    return Err(MemoryError::Invalid("managed revision is invalid".into()));
                }
                candidates.push(MemoryReference {
                    id,
                    revision: record.revision,
                });
            }
        }
        candidates.sort_unstable_by(|a, b| a.id.cmp(&b.id));
        Ok(candidates)
    }

    /// Inspect erasure bookkeeping without running recovery or creating a store.
    pub(crate) fn erasure_pending(
        archive_path: &Path,
        collection: &str,
    ) -> Result<bool, MemoryError> {
        validate_collection_component(collection)?;
        let root = archive_path.with_file_name("managed").join(collection);
        reject_symlink_ancestors(&root)?;
        match fs::metadata(&root) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
            result => {
                result?;
            }
        }
        let store = Self::new(root);
        let _lock = store.lock()?;
        let journal = store.journal_path()?;
        let forget_staged = if journal.try_exists()? {
            store.journal()?.op == "forget"
        } else {
            false
        };
        Ok(forget_staged || !store.read_state()?.pending_erasure.is_empty())
    }

    /// Runs memory operations with event references scoped to `collection`.
    ///
    /// The callback must not re-enter this archive: it runs while the archive's
    /// scoped-event lock is held.
    pub fn with_event_archive<T>(
        archive: &'a EventArchive,
        collection: &str,
        callback: impl FnOnce(&MemoryStore<'_>) -> Result<T, MemoryError>,
    ) -> Result<T, MemoryError> {
        validate_collection_component(collection)?;
        archive
            .with_scoped_events(collection, |lookup, has_other_revision| {
                let store = MemoryStore::for_scoped_events(
                    archive.path(),
                    collection,
                    lookup,
                    has_other_revision,
                );
                Ok(callback(&store))
            })
            .map_err(|e| MemoryError::Archive(e.to_string()))?
    }

    /// Runs memory operations in a collection with scoped event and document evidence.
    pub fn with_collection_evidence<T>(
        archive: &EventArchive,
        collection_id: &str,
        store: &crate::store::Store,
        principal: &crate::auth::Principal,
        collection: &str,
        callback: impl FnOnce(&MemoryStore<'_>) -> Result<T, MemoryError>,
    ) -> Result<T, MemoryError> {
        use crate::{auth::Capability, manifest::Manifest};
        if !principal.allows(Capability::Search) || !principal.permits_collection(collection) {
            return Err(MemoryError::NotFound);
        }
        let manifest = Manifest::load(Manifest::path_for_database(store.identity_database_path()))?;
        if !manifest
            .collections
            .iter()
            .any(|entry| entry.name == collection && entry.id == collection_id)
        {
            return Err(MemoryError::NotFound);
        }
        let check = |reference: &DocumentReference| {
            crate::evidence::check_note_revision(
                store,
                principal,
                collection,
                collection_id,
                &reference.document_id,
                &reference.revision,
            )
        };
        validate_collection_component(collection_id)?;
        archive
            .with_scoped_events(collection_id, |lookup, has_other_revision| {
                let lookup = |namespace: &str, source: &str, event: &str, revision| {
                    lookup(namespace, source, event, revision)
                };
                let mut memory = MemoryStore::for_scoped_events(
                    archive.path(),
                    collection_id,
                    &lookup,
                    has_other_revision,
                );
                memory.document_check = Some(&check);
                Ok(callback(&memory))
            })
            .map_err(|e| MemoryError::Archive(e.to_string()))?
    }

    pub(crate) fn for_scoped_events(
        archive_path: &Path,
        collection: &str,
        lookup: &'a EventLookup<'a>,
        check: &'a EventRevisionCheck<'a>,
    ) -> Self {
        Self {
            root: archive_path.with_file_name("managed").join(collection),
            event_lookup: Some(lookup),
            event_revision_check: Some(check),
            document_check: None,
        }
    }

    fn validate_document_refs(&self, sources: &[SourceReference]) -> Result<(), MemoryError> {
        for reference in sources.iter().filter_map(|source| source.document.as_ref()) {
            if self
                .document_check
                .is_none_or(|check| check(reference).is_err())
            {
                return Err(MemoryError::Invalid(
                    "document revision is unavailable in this collection".into(),
                ));
            }
        }
        Ok(())
    }

    fn validate_event_refs(&self, sources: &[SourceReference]) -> Result<(), MemoryError> {
        validate_sources_shape(sources)?;
        for source in sources {
            if let Some(event) = &source.event {
                let lookup = self.event_lookup.ok_or_else(|| MemoryError::Invalid("typed event references are unavailable without archive-scoped memory access".into()))?;
                if lookup(
                    &event.namespace,
                    &event.source_id,
                    &event.event_id,
                    event.revision,
                )
                .is_none()
                {
                    return Err(MemoryError::Invalid(
                        "event reference is unavailable in this collection".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    fn event_dependencies(id: &str, sources: &[SourceReference]) -> Vec<EventDependency> {
        sources
            .iter()
            .filter_map(|source| {
                source.event.as_ref().map(|event| EventDependency {
                    memory_id: id.into(),
                    namespace: event.namespace.clone(),
                    source_id: event.source_id.clone(),
                    event_id: event.event_id.clone(),
                    revision: event.revision,
                })
            })
            .collect()
    }

    fn merge_event_dependencies(state: &mut State, dependencies: &[EventDependency]) {
        for dependency in dependencies {
            if !state.event_dependencies.contains(dependency) {
                state.event_dependencies.push(dependency.clone());
            }
        }
    }

    fn validate_memory_access(&self, state: &State, memory: &Memory) -> Result<(), MemoryError> {
        if self.document_check.is_none()
            && memory
                .sources
                .iter()
                .any(|source| source.document.is_some())
        {
            return Err(MemoryError::Invalid(
                "document references require collection-scoped evidence access".into(),
            ));
        }
        self.validate_retained_events(state, memory)
    }

    fn validate_retained_events(&self, state: &State, memory: &Memory) -> Result<(), MemoryError> {
        validate_sources_shape(&memory.sources)?;
        let dependencies: Vec<_> = state
            .event_dependencies
            .iter()
            .filter(|d| d.memory_id == memory.id)
            .collect();
        if self.event_lookup.is_none()
            && (!dependencies.is_empty() || memory.sources.iter().any(|s| s.event.is_some()))
        {
            return Err(MemoryError::Invalid(
                "typed event references are unavailable without archive-scoped memory access"
                    .into(),
            ));
        }
        if let Some(lookup) = self.event_lookup {
            if memory
                .sources
                .iter()
                .filter_map(|x| x.event.as_ref())
                .any(|event| {
                    !dependencies.iter().any(|d| {
                        d.namespace == event.namespace
                            && d.source_id == event.source_id
                            && d.event_id == event.event_id
                            && d.revision == event.revision
                    })
                })
            {
                return Err(MemoryError::Invalid(
                    "persisted event dependencies do not match memory sources".into(),
                ));
            }
            for d in &dependencies {
                if lookup(&d.namespace, &d.source_id, &d.event_id, d.revision).is_none() {
                    return Err(MemoryError::Invalid(
                        "event reference is unavailable in this collection".into(),
                    ));
                }
            }
        }
        self.validate_event_refs(&memory.sources)
    }

    pub fn create(
        &self,
        id: &str,
        content: &str,
        sources: Vec<SourceReference>,
        recall: RecallNamespace,
        key: &str,
    ) -> Result<Memory, MemoryError> {
        self.create_with_validity(id, content, sources, recall, Validity::default(), key)
    }

    pub fn create_with_validity(
        &self,
        id: &str,
        content: &str,
        sources: Vec<SourceReference>,
        recall: RecallNamespace,
        validity: Validity,
        key: &str,
    ) -> Result<Memory, MemoryError> {
        let validity = validity.validate()?;
        validate_id(id)?;
        validate_key(key)?;
        self.validate_event_refs(&sources)?;
        let d = if validity == Validity::default() {
            request_digest(&("create", id, content, &sources, &recall))?
        } else {
            request_digest(&("create", id, content, &sources, &recall, validity))?
        };
        let _l = self.lock()?;
        self.recover()?;
        let mut s = self.read_state()?;
        if s.memories.get(id).is_some_and(|r| r.forgotten) {
            return Err(MemoryError::Forgotten);
        }
        if let Some(m) = self.retry(&s, key, &d)? {
            return Ok(m);
        }
        self.validate_document_refs(&sources)?;
        if let Some(record) = s.memories.get(id) {
            return Err(MemoryError::Conflict {
                expected: "absent".into(),
                actual: record.revision.clone(),
            });
        }
        let current = self.current_path(id)?;
        if current.exists() {
            return Err(MemoryError::Conflict {
                expected: "absent".into(),
                actual: "destination exists".into(),
            });
        }
        self.history_path(id, &"0".repeat(64))?;
        let parent_revision = String::new();
        let revision = memory_revision(id, content, &sources, &recall, &parent_revision, validity)?;
        let m = Memory {
            id: id.into(),
            revision,
            content: content.into(),
            sources,
            recall,
            parent_revision,
            lifecycle: active_lifecycle(),
            withdrawal_reason: None,
            replaced_by: None,
            validity,
        };
        let markdown = render(&m);
        if markdown.len() > MAX_ACTIVE_BYTES {
            return Err(MemoryError::Invalid(
                "managed record exceeds size limit".into(),
            ));
        }
        self.stage(Journal {
            op: "create".into(),
            id: id.into(),
            old_revision: None,
            new_revision: Some(m.revision.clone()),
            request_key: Some(key.into()),
            request_digest: Some(d.clone()),
            provisional_dependencies: Self::event_dependencies(id, &m.sources),
        })?;
        atomic_write(&current, markdown.as_bytes())?;
        crash_point(2);
        s.memories.insert(
            id.into(),
            Record {
                revision: m.revision.clone(),
                parent_revision: None,
                forgotten: false,
            },
        );
        s.requests.insert(
            key.into(),
            Request {
                digest: d,
                id: id.into(),
                revision: m.revision.clone(),
            },
        );
        Self::merge_event_dependencies(&mut s, &Self::event_dependencies(id, &m.sources));
        self.write_state(&s)?;
        crash_point(3);
        self.clear_journal()?;
        Ok(m)
    }

    pub fn read(&self, id: &str) -> Result<Memory, MemoryError> {
        validate_id(id)?;
        let _l = self.lock()?;
        self.recover()?;
        let s = self.read_state()?;
        let r = s.memories.get(id).ok_or(MemoryError::NotFound)?;
        if r.forgotten {
            return Err(MemoryError::Forgotten);
        }
        let m = parse(&read_history_bytes(&self.current_path(id)?)?, id)?;
        if m.revision != r.revision {
            return Err(MemoryError::Conflict {
                expected: r.revision.clone(),
                actual: m.revision,
            });
        }
        validate_sources(&m.sources)?;
        self.validate_memory_access(&s, &m)?;
        Ok(m)
    }

    /// Lists current managed memories without exposing storage identifiers.
    pub fn list_current(
        &self,
        limit: usize,
        max_bytes: usize,
    ) -> Result<Vec<MemoryExcerpt>, MemoryError> {
        self.list_current_with_omissions(limit, max_bytes, None)
            .map(|(hits, _)| hits)
    }

    pub fn list_current_with_omissions(
        &self,
        limit: usize,
        max_bytes: usize,
        project: Option<&str>,
    ) -> Result<(Vec<MemoryExcerpt>, bool), MemoryError> {
        self.discover(None, limit, max_bytes, MemoryView::Current, project, |_| {
            true
        })
    }

    /// Searches current managed memories by deterministic case-insensitive lexical matching.
    pub fn search_current(
        &self,
        query: &str,
        limit: usize,
        max_bytes: usize,
    ) -> Result<Vec<MemoryExcerpt>, MemoryError> {
        self.search(query, limit, max_bytes, MemoryView::Current)
    }

    pub fn search(
        &self,
        query: &str,
        limit: usize,
        max_bytes: usize,
        view: MemoryView,
    ) -> Result<Vec<MemoryExcerpt>, MemoryError> {
        self.search_with_omissions(query, limit, max_bytes, view, None, |_| true)
            .map(|(hits, _)| hits)
    }

    pub(crate) fn search_with_omissions(
        &self,
        query: &str,
        limit: usize,
        max_bytes: usize,
        view: MemoryView,
        project: Option<&str>,
        matches_date: impl Fn(Option<&str>) -> bool,
    ) -> Result<(Vec<MemoryExcerpt>, bool), MemoryError> {
        if query.len() > MAX_DISCOVERY_QUERY_BYTES {
            return Err(MemoryError::Invalid(
                "memory query exceeds size limit".into(),
            ));
        }
        let query = query.trim();
        if query.is_empty() {
            return Ok((Vec::new(), false));
        }
        self.discover(Some(query), limit, max_bytes, view, project, matches_date)
    }

    fn discover(
        &self,
        query: Option<&str>,
        limit: usize,
        max_bytes: usize,
        view: MemoryView,
        project: Option<&str>,
        matches_date: impl Fn(Option<&str>) -> bool,
    ) -> Result<(Vec<MemoryExcerpt>, bool), MemoryError> {
        let limit = limit.min(MAX_DISCOVERY_RESULTS);
        let max_bytes = max_bytes.min(MAX_DISCOVERY_BYTES);
        if limit == 0 || max_bytes == 0 {
            return Ok((Vec::new(), true));
        }
        let _l = self.lock()?;
        self.recover()?;
        let state = self.read_state()?;
        let live_count = state
            .memories
            .values()
            .filter(|record| !record.forgotten)
            .count();
        if live_count > MAX_DISCOVERY_SCAN_COUNT {
            return Err(MemoryError::DiscoveryBoundsExceeded);
        }

        let query_lower = query.map(str::to_lowercase);
        let mut ranked = Vec::new();
        let mut claims: HashMap<String, Vec<(RecallNamespace, [u8; 32])>> = HashMap::new();
        let mut scanned_bytes = 0usize;
        let mut scanned_count = 0usize;
        let now = chrono::Utc::now();
        for (id, record) in &state.memories {
            if record.forgotten {
                continue;
            }
            let mut revision = record.revision.clone();
            let mut path = self.current_path(id)?;
            let mut successor = None;
            loop {
                scanned_count += 1;
                let remaining = MAX_DISCOVERY_SCAN_BYTES - scanned_bytes;
                if scanned_count > MAX_DISCOVERY_SCAN_COUNT || remaining == 0 {
                    return Err(MemoryError::DiscoveryBoundsExceeded);
                }
                let mut bytes = Vec::new();
                File::open(&path)?
                    .take((remaining.min(MAX_HISTORY_BYTES) + 1) as u64)
                    .read_to_end(&mut bytes)?;
                if bytes.len() > remaining.min(MAX_HISTORY_BYTES) {
                    return Err(MemoryError::DiscoveryBoundsExceeded);
                }
                scanned_bytes += bytes.len();
                let (memory, updated_at) = parse_with_update_time(&bytes, id)?;
                if memory.revision != revision {
                    return Err(MemoryError::Conflict {
                        expected: revision,
                        actual: memory.revision,
                    });
                }
                self.validate_memory_access(&state, &memory)?;
                let historical = successor.is_some()
                    || memory.lifecycle != "active"
                    || !memory.validity.contains(now);
                if !historical {
                    if let Some(key) = memory
                        .recall
                        .attributes
                        .get("claim_key")
                        .filter(|key| !key.trim().is_empty())
                    {
                        claims.entry(key.clone()).or_default().push((
                            memory.recall.clone(),
                            Sha256::digest(memory.content.trim().as_bytes()).into(),
                        ));
                    }
                }
                let parent = memory.parent_revision.clone();
                if (matches!(view, MemoryView::All)
                    || historical == matches!(view, MemoryView::History))
                    && project.is_none_or(|project| {
                        memory.recall.attributes.get("project").map(String::as_str) == Some(project)
                    })
                    && matches_date(Some(&updated_at))
                {
                    let score = query_lower
                        .as_ref()
                        .map_or(1, |q| memory.content.to_lowercase().matches(q).count());
                    if score > 0 {
                        ranked.push((memory, score, historical, successor.clone(), updated_at));
                    }
                }
                if matches!(view, MemoryView::Current) || parent.is_empty() {
                    break;
                }
                path = self.history_path(id, &parent)?;
                successor = Some(std::mem::replace(&mut revision, parent));
            }
        }
        ranked.sort_by(
            |(a, score_a, historical_a, _, _), (b, score_b, historical_b, _, _)| {
                score_b
                    .cmp(score_a)
                    .then_with(|| historical_a.cmp(historical_b))
                    .then_with(|| a.content.cmp(&b.content))
                    .then_with(|| a.id.cmp(&b.id))
                    .then_with(|| a.revision.cmp(&b.revision))
            },
        );
        let mut used = 2; // JSON array brackets; an empty array is the no-results sentinel.
        let mut results = Vec::new();
        let mut truncated = false;
        for (memory, _, historical, superseded_by_revision, updated_at) in ranked {
            if results.len() == limit {
                truncated = true;
                break;
            }
            let mut source_revision_changed = self.event_revision_check.is_some_and(|check| {
                memory
                    .sources
                    .iter()
                    .filter_map(|source| source.event.as_ref())
                    .any(|event| {
                        check(
                            &event.namespace,
                            &event.source_id,
                            &event.event_id,
                            event.revision,
                        )
                    })
            });
            let mut source_unavailable = false;
            if let Some(check) = self.document_check {
                for reference in memory
                    .sources
                    .iter()
                    .filter_map(|source| source.document.as_ref())
                {
                    match check(reference) {
                        Ok(()) => (),
                        Err(crate::evidence::NoteReadError::SourceChanged) => {
                            source_revision_changed = true
                        }
                        Err(_) => source_unavailable = true,
                    }
                }
            }
            if query.is_none()
                && (source_revision_changed || source_unavailable)
                && memory.recall.attributes.contains_key("derived_by")
            {
                continue;
            }
            let possible_claim_conflict = !historical
                && memory
                    .recall
                    .attributes
                    .get("claim_key")
                    .and_then(|key| claims.get(key))
                    .is_some_and(|peers| {
                        let digest: [u8; 32] =
                            Sha256::digest(memory.content.trim().as_bytes()).into();
                        peers.iter().any(|(scope, other)| {
                            scope.same_scope(&memory.recall) && *other != digest
                        })
                    });
            let excerpt = MemoryExcerpt {
                id: memory.id,
                revision: memory.revision,
                updated_at,
                content: memory.content,
                sources: memory.sources,
                recall: memory.recall,
                parent_revision: memory.parent_revision,
                superseded_by_revision,
                replaced_by: memory.replaced_by,
                freshness: MemoryFreshness::NeedsReview,
                source_revision_changed,
                source_unavailable,
                possible_claim_conflict,
                historical,
                lifecycle: memory.lifecycle,
            };
            let bytes = serde_json::to_vec(&excerpt).map_err(io_error)?.len()
                + usize::from(!results.is_empty());
            if bytes > max_bytes.saturating_sub(used) {
                truncated = true;
                continue;
            }
            used += bytes;
            results.push(excerpt);
        }
        Ok((results, truncated))
    }

    pub fn read_history(&self, id: &str, revision: &str) -> Result<Memory, MemoryError> {
        validate_id(id)?;
        if !valid_revision(revision) {
            return Err(MemoryError::Invalid("invalid revision".into()));
        }
        let _l = self.lock()?;
        self.recover()?;
        let s = self.read_state()?;
        let r = s.memories.get(id).ok_or(MemoryError::NotFound)?;
        if r.forgotten {
            return Err(MemoryError::Forgotten);
        }
        let m = if revision == r.revision {
            parse(&read_history_bytes(&self.current_path(id)?)?, id)?
        } else {
            self.read_history_file(id, revision)?
        };
        if m.revision != revision {
            return Err(MemoryError::Conflict {
                expected: revision.into(),
                actual: m.revision,
            });
        }
        self.validate_memory_access(&s, &m)?;
        Ok(m)
    }

    pub fn list_history(&self, id: &str) -> Result<Vec<String>, MemoryError> {
        validate_id(id)?;
        let _l = self.lock()?;
        self.recover()?;
        let s = self.read_state()?;
        let r = s.memories.get(id).ok_or(MemoryError::NotFound)?;
        if r.forgotten {
            return Err(MemoryError::Forgotten);
        }
        let dir = safe_path(&self.root, PathBuf::from("history").join(id))?;
        let mut revisions = Vec::new();
        match fs::read_dir(dir) {
            Ok(entries) => {
                for entry in entries {
                    let entry = entry?;
                    if entry.file_type()?.is_symlink() || !entry.file_type()?.is_file() {
                        return Err(MemoryError::Invalid(
                            "unsafe entry in memory history".into(),
                        ));
                    }
                    let name = entry.file_name();
                    let name = name.to_string_lossy();
                    if let Some(revision) = name.strip_suffix(".md") {
                        if valid_revision(revision) {
                            let path = self.history_path(id, revision)?;
                            let file = File::open(path)?;
                            let len = usize::try_from(file.metadata()?.len()).unwrap_or(usize::MAX);
                            if len > MAX_HISTORY_BYTES {
                                return Err(MemoryError::Invalid(
                                    "history record exceeds size limit".into(),
                                ));
                            }
                            let mut bytes = Vec::with_capacity(len);
                            file.take((MAX_HISTORY_BYTES + 1) as u64)
                                .read_to_end(&mut bytes)?;
                            if bytes.len() != len {
                                return Err(MemoryError::Invalid(
                                    "history record changed while reading".into(),
                                ));
                            }
                            let memory = parse(&bytes, id)?;
                            if memory.revision != revision {
                                return Err(MemoryError::Conflict {
                                    expected: revision.into(),
                                    actual: memory.revision,
                                });
                            }
                            self.validate_memory_access(&s, &memory)?;
                            if revision_for_memory(&memory)? != revision {
                                return Err(MemoryError::Invalid(
                                    "history revision does not match filename".into(),
                                ));
                            }
                            if revision == r.revision {
                                continue;
                            }
                            revisions.push(revision.to_owned());
                        }
                    }
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(revisions),
            Err(e) => return Err(e.into()),
        }
        revisions.sort();
        Ok(revisions)
    }

    fn read_history_file(&self, id: &str, rev: &str) -> Result<Memory, MemoryError> {
        let bytes = read_history_bytes(&self.history_path(id, rev)?)?;
        let memory = parse(&bytes, id)?;
        Ok(memory)
    }

    pub fn update(
        &self,
        id: &str,
        expected_revision: &str,
        content: &str,
        sources: Vec<SourceReference>,
        recall: RecallNamespace,
        key: &str,
    ) -> Result<Memory, MemoryError> {
        self.update_with_validity(
            id,
            expected_revision,
            content,
            Some(sources),
            recall,
            None,
            key,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update_with_validity(
        &self,
        id: &str,
        expected_revision: &str,
        content: &str,
        sources: Option<Vec<SourceReference>>,
        mut recall: RecallNamespace,
        validity: Option<Validity>,
        key: &str,
    ) -> Result<Memory, MemoryError> {
        validate_id(id)?;
        let validity = validity.map(Validity::validate).transpose()?;

        validate_key(key)?;
        if let Some(sources) = &sources {
            self.validate_event_refs(sources)?;
        }
        let d = match (&sources, validity) {
            (Some(sources), None) => {
                request_digest(&("update", id, expected_revision, content, sources, &recall))?
            }
            (None, None) => request_digest(&(
                "update-preserve-sources",
                id,
                expected_revision,
                content,
                &recall,
            ))?,
            (Some(sources), Some(validity)) => request_digest(&(
                "update",
                id,
                expected_revision,
                content,
                sources,
                &recall,
                validity,
            ))?,
            (None, Some(validity)) => request_digest(&(
                "update-preserve-sources",
                id,
                expected_revision,
                content,
                &recall,
                validity,
            ))?,
        };
        let _l = self.lock()?;
        self.recover()?;
        let mut s = self.read_state()?;
        if let Some(m) = self.retry(&s, key, &d)? {
            return Ok(m);
        }
        if let Some(sources) = &sources {
            self.validate_document_refs(sources)?;
        }
        let r = s.memories.get(id).ok_or(MemoryError::NotFound)?;
        if r.forgotten {
            return Err(MemoryError::Forgotten);
        }
        let old_bytes = read_history_bytes(&self.current_path(id)?)?;
        let old = parse(&old_bytes, id)?;
        self.validate_memory_access(&s, &old)?;
        if old.revision != r.revision {
            return Err(MemoryError::Conflict {
                expected: r.revision.clone(),
                actual: old.revision,
            });
        }
        if expected_revision != r.revision {
            return Err(MemoryError::Conflict {
                expected: expected_revision.into(),
                actual: r.revision.clone(),
            });
        }
        if old.lifecycle != "active" {
            return Err(MemoryError::Invalid(
                "cannot update withdrawn memory".into(),
            ));
        }
        if !old.recall.same_scope(&recall) {
            return Err(MemoryError::Invalid(
                "correction scope must match the existing memory".into(),
            ));
        }
        if let Some(key) = old.recall.attributes.get("claim_key") {
            recall
                .attributes
                .entry("claim_key".into())
                .or_insert_with(|| key.clone());
        }
        if old.recall.attributes.contains_key("derived_by") {
            recall.attributes.extend(
                old.recall
                    .attributes
                    .iter()
                    .filter(|(key, _)| key.as_str() == "derived_by" || key.starts_with("dream_"))
                    .map(|(key, value)| (key.clone(), value.clone())),
            );
        }
        let sources = sources.unwrap_or_else(|| old.sources.clone());
        let sources_changed = sources != old.sources;
        let validity = validity.unwrap_or(old.validity);
        let revision = memory_revision(id, content, &sources, &recall, &r.revision, validity)?;
        let m = Memory {
            id: id.into(),
            revision,
            content: content.into(),
            sources,
            recall,
            parent_revision: r.revision.clone(),
            lifecycle: active_lifecycle(),
            withdrawal_reason: None,
            replaced_by: None,
            validity,
        };
        let updated_markdown = render_update(&m, &old_bytes, sources_changed)?;
        if updated_markdown.len() > MAX_ACTIVE_BYTES {
            return Err(MemoryError::Invalid(
                "managed record exceeds size limit".into(),
            ));
        }
        let hp = self.history_path(id, &old.revision)?;
        if hp.exists() {
            if self.read_history_file(id, &old.revision)? != old {
                return Err(MemoryError::Invalid(
                    "existing history does not match current revision".into(),
                ));
            }
        } else {
            atomic_write(&hp, &old_bytes)?;
            crash_point(1);
        }
        self.stage(Journal {
            op: "update".into(),
            id: id.into(),
            old_revision: Some(old.revision.clone()),
            new_revision: Some(m.revision.clone()),
            request_key: Some(key.into()),
            request_digest: Some(d),
            provisional_dependencies: Self::event_dependencies(id, &m.sources),
        })?;
        atomic_write(&self.current_path(id)?, updated_markdown.as_bytes())?;
        crash_point(2);
        let record = s.memories.get_mut(id).unwrap();
        record.parent_revision = Some(old.revision.clone());
        record.revision = m.revision.clone();
        let j = self.journal()?;
        s.requests.insert(
            key.into(),
            Request {
                digest: j.request_digest.unwrap(),
                id: id.into(),
                revision: m.revision.clone(),
            },
        );
        Self::merge_event_dependencies(&mut s, &Self::event_dependencies(id, &m.sources));
        self.write_state(&s)?;
        crash_point(3);
        self.clear_journal()?;
        Ok(m)
    }

    pub fn update_with_sources(
        &self,
        id: &str,
        expected_revision: &str,
        content: &str,
        sources: Option<Vec<SourceReference>>,
        recall: RecallNamespace,
        key: &str,
    ) -> Result<Memory, MemoryError> {
        self.update_with_validity(id, expected_revision, content, sources, recall, None, key)
    }

    pub fn withdraw(
        &self,
        id: &str,
        expected_revision: &str,
        reason: &str,
        key: &str,
    ) -> Result<Memory, MemoryError> {
        self.withdraw_with_replacement(id, expected_revision, reason, key, None)
    }

    pub fn withdraw_with_replacement(
        &self,
        id: &str,
        expected_revision: &str,
        reason: &str,
        key: &str,
        replacement: Option<&MemoryReference>,
    ) -> Result<Memory, MemoryError> {
        validate_id(id)?;
        validate_key(key)?;
        if reason.trim().is_empty() || reason.len() > 4096 {
            return Err(MemoryError::Invalid(
                "withdrawal reason must be non-empty and at most 4096 bytes".into(),
            ));
        }
        let d = match replacement {
            Some(target) => request_digest(&("supersede", id, expected_revision, reason, target))?,
            None => request_digest(&("withdraw", id, expected_revision, reason))?,
        };
        let _l = self.lock()?;
        self.recover()?;
        let mut s = self.read_state()?;
        if let Some(m) = self.retry(&s, key, &d)? {
            return Ok(m);
        }
        let r = s.memories.get(id).ok_or(MemoryError::NotFound)?;
        if r.forgotten {
            return Err(MemoryError::Forgotten);
        }
        let old_bytes = read_history_bytes(&self.current_path(id)?)?;
        let old = parse(&old_bytes, id)?;
        self.validate_memory_access(&s, &old)?;
        if old.revision != r.revision {
            return Err(MemoryError::Conflict {
                expected: r.revision.clone(),
                actual: old.revision,
            });
        }
        if expected_revision != r.revision {
            return Err(MemoryError::Conflict {
                expected: expected_revision.into(),
                actual: r.revision.clone(),
            });
        }
        if old.lifecycle != "active" {
            return Err(MemoryError::Invalid("memory is already withdrawn".into()));
        }
        if let Some(target) = replacement {
            validate_replacement(id, target)?;
            let record = s
                .memories
                .get(&target.id)
                .filter(|r| !r.forgotten)
                .ok_or(MemoryError::NotFound)?;
            let current = parse(
                &read_history_bytes(&self.current_path(&target.id)?)?,
                &target.id,
            )?;
            self.validate_memory_access(&s, &current)?;
            if current.revision != target.revision || current.revision != record.revision {
                return Err(MemoryError::Conflict {
                    expected: target.revision.clone(),
                    actual: current.revision,
                });
            }
            if current.lifecycle != "active"
                || !current.validity.contains(chrono::Utc::now())
                || !current.recall.same_scope(&old.recall)
            {
                return Err(MemoryError::Invalid(
                    "replacement must be active, within its validity window, and in the same scope"
                        .into(),
                ));
            }
        }
        let mut m = old.clone();
        m.parent_revision = old.revision.clone();
        m.lifecycle = if replacement.is_some() {
            "superseded"
        } else {
            "withdrawn"
        }
        .into();
        m.replaced_by = replacement.cloned();
        m.withdrawal_reason = Some(reason.into());
        m.revision = revision_for_memory(&m)?;
        let updated_markdown = render_update(&m, &old_bytes, false)?;
        if updated_markdown.len() > MAX_HISTORY_BYTES {
            return Err(MemoryError::Invalid(
                "managed record exceeds size limit".into(),
            ));
        }
        let hp = self.history_path(id, &old.revision)?;
        if hp.exists() {
            if self.read_history_file(id, &old.revision)? != old {
                return Err(MemoryError::Invalid(
                    "existing history does not match current revision".into(),
                ));
            }
        } else {
            atomic_write(&hp, &old_bytes)?;
            crash_point(1);
        }
        self.stage(Journal {
            op: "update".into(),
            id: id.into(),
            old_revision: Some(old.revision.clone()),
            new_revision: Some(m.revision.clone()),
            request_key: Some(key.into()),
            request_digest: Some(d.clone()),
            provisional_dependencies: Vec::new(),
        })?;
        atomic_write(&self.current_path(id)?, updated_markdown.as_bytes())?;
        crash_point(1);
        crash_point(2);
        let record = s.memories.get_mut(id).unwrap();
        record.parent_revision = Some(old.revision);
        record.revision = m.revision.clone();
        s.requests.insert(
            key.into(),
            Request {
                digest: d,
                id: id.into(),
                revision: m.revision.clone(),
            },
        );
        self.write_state(&s)?;
        crash_point(3);
        self.clear_journal()?;
        Ok(m)
    }

    pub fn forget(&self, id: &str) -> Result<(), MemoryError> {
        self.forget_batch(&[id])
    }

    pub fn forget_if_revision(&self, id: &str, expected: &str) -> Result<(), MemoryError> {
        validate_id(id)?;
        if !valid_revision(expected) {
            return Err(MemoryError::Invalid("invalid expected revision".into()));
        }
        let _lock = self.lock()?;
        self.recover()?;
        let state = self.read_state()?;
        let record = state.memories.get(id).ok_or(MemoryError::NotFound)?;
        if record.revision != expected {
            return Err(MemoryError::Conflict {
                expected: expected.into(),
                actual: record.revision.clone(),
            });
        }
        if !record.forgotten {
            let current = parse(&read_history_bytes(&self.current_path(id)?)?, id)?;
            if current.revision != expected {
                return Err(MemoryError::Conflict {
                    expected: expected.into(),
                    actual: current.revision,
                });
            }
        }
        self.erase_batch_locked(state, &[id])
    }

    fn forget_batch(&self, ids: &[&str]) -> Result<(), MemoryError> {
        for id in ids {
            validate_id(id)?;
        }
        let _l = self.lock()?;
        self.recover()?;
        let state = self.read_state()?;
        self.erase_batch_locked(state, ids)
    }

    fn erase_batch_locked(&self, mut state: State, ids: &[&str]) -> Result<(), MemoryError> {
        let ids: std::collections::BTreeSet<&str> = ids.iter().copied().collect();
        for id in &ids {
            if !state.memories.contains_key(*id) {
                return Err(MemoryError::NotFound);
            }
        }
        for id in &ids {
            state.memories.get_mut(*id).unwrap().forgotten = true;
        }
        state
            .requests
            .retain(|_, receipt| !ids.contains(receipt.id.as_str()));
        state
            .event_dependencies
            .retain(|dependency| !ids.contains(dependency.memory_id.as_str()));
        state.pending_erasure = ids.iter().map(|id| (*id).to_owned()).collect();
        self.write_state(&state)?;
        crash_point(3);
        self.finish_pending_erasure(state)
    }

    fn finish_pending_erasure(&self, mut state: State) -> Result<(), MemoryError> {
        if state.pending_erasure.is_empty() {
            return Ok(());
        }
        for id in &state.pending_erasure {
            if !state
                .memories
                .get(id)
                .is_some_and(|record| record.forgotten)
            {
                return Err(MemoryError::Invalid(
                    "pending erasure has no tombstone".into(),
                ));
            }
            self.erase(id)?;
        }
        state.pending_erasure.clear();
        self.write_state(&state)
    }

    fn lock(&self) -> Result<File, MemoryError> {
        ensure_root(&self.root)?;
        let p = self.root.join(".lock");
        reject_symlink(&p)?;
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(p)?;
        lock_file(&f)?;
        Ok(f)
    }
    fn read_state(&self) -> Result<State, MemoryError> {
        let p = self.root.join("state.json");
        reject_symlink(&p)?;
        match fs::read(p) {
            Ok(b) => serde_json::from_slice(&b).map_err(io_error),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(State::default()),
            Err(e) => Err(e.into()),
        }
    }
    fn write_state(&self, s: &State) -> Result<(), MemoryError> {
        atomic_write(
            &self.root.join("state.json"),
            &serde_json::to_vec(s).map_err(io_error)?,
        )
    }
    fn current_path(&self, id: &str) -> Result<PathBuf, MemoryError> {
        validate_id(id)?;
        safe_path(&self.root, Path::new(id).with_extension("md"))
    }
    fn history_path(&self, id: &str, rev: &str) -> Result<PathBuf, MemoryError> {
        validate_id(id)?;
        if !valid_revision(rev) {
            return Err(MemoryError::Invalid("invalid revision".into()));
        }
        safe_path(
            &self.root,
            Path::new("history").join(id).join(format!("{rev}.md")),
        )
    }
    fn journal_path(&self) -> Result<PathBuf, MemoryError> {
        safe_path(&self.root, PathBuf::from(".pending.json"))
    }
    fn journal(&self) -> Result<Journal, MemoryError> {
        serde_json::from_slice(&fs::read(self.journal_path()?)?).map_err(io_error)
    }
    fn stage(&self, j: Journal) -> Result<(), MemoryError> {
        atomic_write(
            &self.journal_path()?,
            &serde_json::to_vec(&j).map_err(io_error)?,
        )?;
        crash_point(0);
        Ok(())
    }
    fn clear_journal(&self) -> Result<(), MemoryError> {
        remove_file_if_exists(&self.journal_path()?)
    }
    fn erase(&self, id: &str) -> Result<(), MemoryError> {
        let current = self.current_path(id)?;
        match fs::metadata(&current) {
            Ok(_) => {
                let bytes = read_history_bytes(&current)?;
                if parse(&bytes, id).is_err() {
                    return Err(MemoryError::Invalid(
                        "recovery refused to erase human-edited memory".into(),
                    ));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        let h = safe_path(&self.root, PathBuf::from("history").join(id))?;
        check_directory(&h)?;
        if h.exists() {
            for entry in fs::read_dir(&h)? {
                let entry = entry?;
                if entry.file_type()?.is_symlink() {
                    return Err(MemoryError::Invalid(
                        "unsafe entry in memory history".into(),
                    ));
                }
                if entry.file_type()?.is_file() {
                    let name = entry.file_name();
                    if recognized_temp_name(&name.to_string_lossy()) {
                        continue;
                    }
                    parse(&read_history_bytes(&entry.path())?, id)?;
                } else {
                    return Err(MemoryError::Invalid(
                        "unsafe entry in memory history".into(),
                    ));
                }
            }
        }
        remove_file_if_exists(&current)?;
        if h.exists() {
            fs::remove_dir_all(&h)?;
            sync_dir(h.parent().unwrap())?
        }
        self.reap_temps()?;
        Ok(())
    }
    fn recover(&self) -> Result<(), MemoryError> {
        self.reap_temps()?;
        let p = self.journal_path()?;
        if !p.exists() {
            return self.finish_pending_erasure(self.read_state()?);
        }
        let j = self.journal()?;
        validate_id(&j.id)?;
        let mut s = self.read_state()?;
        if matches!(j.op.as_str(), "create" | "update")
            && (s.pending_erasure.contains(&j.id)
                || s.memories.get(&j.id).is_some_and(|record| record.forgotten))
        {
            self.clear_journal()?;
            return self.finish_pending_erasure(s);
        }
        match j.op.as_str() {
            "forget" => {
                if !s.memories.contains_key(&j.id) {
                    return Err(MemoryError::Invalid(
                        "forget journal has no memory record".into(),
                    ));
                }
                if let Some(r) = s.memories.get_mut(&j.id) {
                    r.forgotten = true;
                }
                s.requests.retain(|_, q| q.id != j.id);
                self.write_state(&s)?;
                self.erase(&j.id)?;
            }
            "create" | "update" => {
                let new = j
                    .new_revision
                    .as_ref()
                    .ok_or_else(|| MemoryError::Invalid("invalid recovery journal".into()))?;
                let cp = self.current_path(&j.id)?;
                let bytes = match fs::metadata(&cp) {
                    Ok(_) => Some(read_history_bytes(&cp)?),
                    Err(e) if e.kind() == io::ErrorKind::NotFound => None,
                    Err(e) => return Err(e.into()),
                };
                let current = match bytes.as_deref() {
                    Some(bytes) => match parse(bytes, &j.id) {
                        Ok(memory) => Some(memory),
                        Err(MemoryError::Invalid(message))
                            if message.contains("typed event references are unavailable") =>
                        {
                            return Err(MemoryError::Invalid(message));
                        }
                        Err(_) => None,
                    },
                    None => None,
                };
                if current.as_ref().is_some_and(|m| &m.revision == new) {
                    let mut validation_state = s.clone();
                    Self::merge_event_dependencies(
                        &mut validation_state,
                        &j.provisional_dependencies,
                    );
                    if let Some(memory) = current.as_ref() {
                        self.validate_retained_events(&validation_state, memory)?;
                    }
                    Self::merge_event_dependencies(&mut s, &j.provisional_dependencies);
                    if let Some(old) = j.old_revision.as_deref() {
                        let prior = self.read_history_file(&j.id, old)?;
                        self.validate_retained_events(&s, &prior)?;
                        if prior.revision != old {
                            return Err(MemoryError::Invalid(
                                "recovery history revision mismatch".into(),
                            ));
                        }
                    }
                    s.memories.insert(
                        j.id.clone(),
                        Record {
                            revision: new.clone(),
                            parent_revision: j.old_revision.clone(),
                            forgotten: false,
                        },
                    );
                    if let (Some(k), Some(d)) = (&j.request_key, &j.request_digest) {
                        s.requests.insert(
                            k.clone(),
                            Request {
                                digest: d.clone(),
                                id: j.id.clone(),
                                revision: new.clone(),
                            },
                        );
                    }
                } else if j.op == "create" && !s.memories.contains_key(&j.id) {
                    if bytes.is_some() {
                        return Err(MemoryError::Invalid(
                            "recovery refused to overwrite human-edited memory".into(),
                        ));
                    }
                    s.memories.remove(&j.id);
                    s.requests.retain(|_, q| q.id != j.id);
                } else if let Some(old) = j.old_revision.as_ref() {
                    if current.as_ref().is_some_and(|m| &m.revision != old) {
                        return Err(MemoryError::Invalid(
                            "recovery refused to overwrite a different revision".into(),
                        ));
                    }
                    let prior_path = self.history_path(&j.id, old)?;
                    let prior_bytes = match read_history_bytes(&prior_path) {
                        Ok(bytes) => bytes,
                        Err(MemoryError::Io(_))
                            if !prior_path.try_exists()?
                                && current.as_ref().is_some_and(|m| &m.revision == old) =>
                        {
                            bytes.clone().unwrap()
                        }
                        Err(error) => return Err(error),
                    };
                    let prior = parse(&prior_bytes, &j.id)?;
                    self.validate_retained_events(&s, &prior)?;
                    if prior.revision != *old {
                        return Err(MemoryError::Invalid(
                            "recovery history revision mismatch".into(),
                        ));
                    }
                    if current.is_none() {
                        atomic_write(&cp, &prior_bytes)?;
                    }
                    s.memories.insert(
                        j.id.clone(),
                        Record {
                            revision: old.clone(),
                            parent_revision: (!prior.parent_revision.is_empty())
                                .then(|| prior.parent_revision.clone()),
                            forgotten: false,
                        },
                    );
                }
                self.write_state(&s)?;
            }
            _ => return Err(MemoryError::Invalid("unknown recovery operation".into())),
        }
        self.clear_journal()
    }
    fn reap_temps(&self) -> Result<(), MemoryError> {
        let mut dirs = vec![self.root.clone()];
        let history = self.root.join("history");
        match fs::symlink_metadata(&history) {
            Ok(meta) if meta.file_type().is_dir() => {
                for entry in fs::read_dir(&history)? {
                    let entry = entry?;
                    let ty = entry.file_type()?;
                    if ty.is_dir() {
                        dirs.push(entry.path());
                    }
                }
            }
            Ok(_) => return Err(MemoryError::Invalid("unsafe history directory".into())),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        for dir in dirs {
            for entry in fs::read_dir(&dir)? {
                let entry = entry?;
                let name = entry.file_name();
                if entry.file_type()?.is_file() && recognized_temp_name(&name.to_string_lossy()) {
                    fs::remove_file(entry.path())?;
                    sync_dir(&dir)?;
                }
            }
        }
        Ok(())
    }

    fn retry(&self, s: &State, key: &str, d: &str) -> Result<Option<Memory>, MemoryError> {
        match s.requests.get(key) {
            Some(q) if q.digest == d => {
                let record = s.memories.get(&q.id).ok_or(MemoryError::NotFound)?;
                if record.forgotten {
                    return Err(MemoryError::Forgotten);
                }
                let m = if record.revision == q.revision {
                    parse(&read_history_bytes(&self.current_path(&q.id)?)?, &q.id)?
                } else {
                    self.read_history_file(&q.id, &q.revision)?
                };
                if m.revision != q.revision {
                    return Err(MemoryError::Conflict {
                        expected: q.revision.clone(),
                        actual: m.revision,
                    });
                }
                self.validate_memory_access(s, &m)?;
                Ok(Some(m))
            }
            Some(_) => Err(MemoryError::IdempotencyConflict),
            None => Ok(None),
        }
    }
}

fn validate_id(id: &str) -> Result<(), MemoryError> {
    if id.is_empty()
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(MemoryError::Invalid(
            "memory ID must contain only ASCII letters, digits, hyphens, or underscores".into(),
        ));
    }
    Ok(())
}

fn validate_replacement(id: &str, target: &MemoryReference) -> Result<(), MemoryError> {
    validate_id(&target.id)?;
    if target.id == id || !valid_revision(&target.revision) {
        return Err(MemoryError::Invalid(
            "replacement needs a different memory ID and exact revision".into(),
        ));
    }
    Ok(())
}

fn validate_sources_shape(sources: &[SourceReference]) -> Result<(), MemoryError> {
    const MAX_SOURCE_BYTES: usize = 4096;
    const MAX_LOCATOR_BYTES: usize = 8192;
    for source in sources {
        if source.source.trim().is_empty() || source.source.len() > MAX_SOURCE_BYTES {
            return Err(MemoryError::Invalid(
                "source reference source must be non-empty and at most 4096 bytes".into(),
            ));
        }
        if source
            .locator
            .as_ref()
            .is_some_and(|locator| locator.len() > MAX_LOCATOR_BYTES)
        {
            return Err(MemoryError::Invalid(
                "source locator exceeds size limit".into(),
            ));
        }
        if let Some(event) = &source.event {
            if event.namespace.trim().is_empty()
                || event.source_id.trim().is_empty()
                || event.event_id.trim().is_empty()
                || event.revision == 0
            {
                return Err(MemoryError::Invalid("invalid event reference".into()));
            }
        }
        if let Some(document) = &source.document {
            if source.event.is_some()
                || document.document_id.trim().is_empty()
                || document.document_id.len() > 256
                || !valid_revision(&document.revision)
            {
                return Err(MemoryError::Invalid("invalid document reference".into()));
            }
        }
    }
    Ok(())
}

fn validate_sources(sources: &[SourceReference]) -> Result<(), MemoryError> {
    validate_sources_shape(sources)
}

fn validate_collection_component(collection: &str) -> Result<(), MemoryError> {
    if collection.is_empty()
        || !collection
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(MemoryError::Invalid(
            "collection must contain only ASCII letters, digits, '_' or '-'".into(),
        ));
    }
    Ok(())
}

fn read_history_bytes(path: &Path) -> Result<Vec<u8>, MemoryError> {
    let file = File::open(path)?;
    let len = usize::try_from(file.metadata()?.len()).unwrap_or(usize::MAX);
    if len > MAX_HISTORY_BYTES {
        return Err(MemoryError::Invalid(
            "history record exceeds size limit".into(),
        ));
    }
    let mut bytes = Vec::with_capacity(len);
    file.take((MAX_HISTORY_BYTES + 1) as u64)
        .read_to_end(&mut bytes)?;
    if bytes.len() != len {
        return Err(MemoryError::Invalid(
            "history record changed while reading".into(),
        ));
    }
    Ok(bytes)
}

fn valid_revision(r: &str) -> bool {
    r.len() == 64 && r.bytes().all(|b| b.is_ascii_hexdigit())
}
fn render_evidence(source: &SourceReference, recall: &RecallNamespace) -> serde_json::Value {
    let mut evidence =
        serde_json::json!({"kind":"asserted","source":source.source,"uri":source.locator});
    if let Some(event) = &source.event {
        evidence["event"] = serde_json::json!(event);
        if let Some(derivation) = recall.attributes.get("derived_by") {
            evidence["kind"] = serde_json::json!("derived");
            evidence["derivation"] = serde_json::json!(derivation);
        }
    }
    if let Some(document) = &source.document {
        evidence["document_id"] = serde_json::json!(document.document_id);
        evidence["document_revision"] = serde_json::json!(document.revision);
    }
    evidence
}

fn render(m: &Memory) -> String {
    let now = chrono::Utc::now().to_rfc3339();
    let metadata = serde_json::json!({
        "schema_version":1,"id":m.id,"kind":"memory",
        "scope":{"kind":"private","id":m.recall.namespace},
        "lifecycle":m.lifecycle,"withdrawal_reason":m.withdrawal_reason,
        "evidence":m.sources.iter().map(|s| render_evidence(s, &m.recall)).collect::<Vec<_>>(),
        "timestamps":{"created_at":now,"updated_at":now,"valid_from":m.validity.from,"valid_until":m.validity.until},
        "recall":{"revision":m.revision,"parent_revision":m.parent_revision,"attributes":m.recall.attributes},
        "content_revision":digest(m.content.as_bytes())
    });
    format!(
        "---\nrecall: {}\n---\n{}",
        serde_json::to_string(&metadata).expect("metadata serialization"),
        m.content
    )
}
fn render_update(
    m: &Memory,
    previous: &[u8],
    sources_changed: bool,
) -> Result<String, MemoryError> {
    let text = std::str::from_utf8(previous).map_err(io_error)?;
    let (header, _) = text
        .strip_prefix("---\nrecall: ")
        .and_then(|value| value.split_once("\n---\n"))
        .ok_or_else(|| MemoryError::Invalid("malformed managed Markdown".into()))?;
    let mut metadata: serde_json::Value = serde_json::from_str(header).map_err(io_error)?;
    // Verification belongs to the old revision, which is retained verbatim.
    if let Some(fields) = metadata.as_object_mut() {
        fields.remove("verified_at");
    }
    metadata["lifecycle"] = serde_json::json!(m.lifecycle);
    metadata["withdrawal_reason"] = serde_json::json!(m.withdrawal_reason);
    if let Some(target) = &m.replaced_by {
        metadata["replaced_by"] = serde_json::json!(target);
    }
    metadata["recall"]["revision"] = serde_json::json!(m.revision);
    metadata["recall"]["parent_revision"] = serde_json::json!(m.parent_revision);
    metadata["recall"]["attributes"] = serde_json::json!(m.recall.attributes);
    metadata["content_revision"] = serde_json::json!(digest(m.content.as_bytes()));
    metadata["timestamps"]["updated_at"] = serde_json::json!(chrono::Utc::now().to_rfc3339());
    metadata["timestamps"]["valid_from"] = serde_json::json!(m.validity.from);
    metadata["timestamps"]["valid_until"] = serde_json::json!(m.validity.until);
    if sources_changed {
        let old_sources = parse(previous, &m.id)?.sources;
        let old_evidence = metadata["evidence"]
            .as_array()
            .ok_or_else(|| MemoryError::Invalid("managed evidence missing".into()))?;
        for (index, source) in old_sources.iter().enumerate() {
            if old_sources[..index].contains(source) && m.sources.contains(source) {
                return Err(MemoryError::Invalid(
                    "cannot safely match duplicate evidence references during source replacement"
                        .into(),
                ));
            }
        }
        let mut used = vec![false; old_sources.len()];
        metadata["evidence"] = serde_json::Value::Array(
            m.sources
                .iter()
                .map(|source| {
                    if let Some(index) = old_sources
                        .iter()
                        .enumerate()
                        .position(|(index, old)| !used[index] && old == source)
                    {
                        used[index] = true;
                        old_evidence[index].clone()
                    } else {
                        render_evidence(source, &m.recall)
                    }
                })
                .collect(),
        );
    }
    Ok(format!(
        "---\nrecall: {}\n---\n{}",
        serde_json::to_string(&metadata).map_err(io_error)?,
        m.content
    ))
}
fn parse(b: &[u8], id: &str) -> Result<Memory, MemoryError> {
    parse_with_update_time(b, id).map(|(memory, _)| memory)
}

#[derive(
    Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize, schemars::JsonSchema,
)]
#[serde(deny_unknown_fields)]
pub struct Validity {
    #[schemars(with = "Option<String>")]
    pub from: Option<chrono::DateTime<chrono::FixedOffset>>,
    #[schemars(with = "Option<String>")]
    pub until: Option<chrono::DateTime<chrono::FixedOffset>>,
}

impl Validity {
    fn contains(&self, now: chrono::DateTime<chrono::Utc>) -> bool {
        self.from.is_none_or(|from| from <= now) && self.until.is_none_or(|until| now < until)
    }

    fn validate(self) -> Result<Self, MemoryError> {
        if matches!((self.from, self.until), (Some(from), Some(until)) if from >= until) {
            return Err(MemoryError::Invalid(
                "empty or reversed validity window".into(),
            ));
        }
        Ok(self)
    }
}

fn parse_with_update_time(b: &[u8], id: &str) -> Result<(Memory, String), MemoryError> {
    let t = std::str::from_utf8(b).map_err(io_error)?;
    let x = t
        .strip_prefix("---\nrecall: ")
        .ok_or_else(|| MemoryError::Invalid("managed Markdown metadata missing".into()))?;
    let (h, c) = x
        .split_once("\n---\n")
        .ok_or_else(|| MemoryError::Invalid("malformed managed Markdown".into()))?;
    let v: serde_json::Value = serde_json::from_str(h).map_err(io_error)?;
    if v["schema_version"] != 1
        || v["id"] != id
        || !matches!(v["kind"].as_str(), Some("memory"))
        || !matches!(
            v["scope"]["kind"].as_str(),
            Some("private" | "user" | "collection" | "workspace" | "public")
        )
        || !v["scope"]["id"].is_string()
        || !matches!(
            v["lifecycle"].as_str(),
            Some("active" | "superseded" | "withdrawn" | "expired")
        )
        || !v["timestamps"]["created_at"].is_string()
        || !v["timestamps"]["updated_at"].is_string()
        || (!v["timestamps"]["valid_from"].is_string() && !v["timestamps"]["valid_from"].is_null())
        || (!v["timestamps"]["valid_until"].is_string()
            && !v["timestamps"]["valid_until"].is_null())
    {
        return Err(MemoryError::Invalid(
            "managed Markdown metadata is invalid".into(),
        ));
    }
    let bound = |field: &str| {
        v["timestamps"][field]
            .as_str()
            .map(chrono::DateTime::parse_from_rfc3339)
            .transpose()
            .map_err(|_| MemoryError::Invalid(format!("invalid {field} timestamp")))
    };
    let validity = Validity {
        from: bound("valid_from")?,
        until: bound("valid_until")?,
    }
    .validate()?;
    let lifecycle = v["lifecycle"].as_str().unwrap();
    if !matches!(lifecycle, "active" | "withdrawn" | "superseded") {
        return Err(MemoryError::Invalid(
            "unsupported managed memory lifecycle".into(),
        ));
    }
    if !v["withdrawal_reason"].is_null() && !v["withdrawal_reason"].is_string() {
        return Err(MemoryError::Invalid("invalid withdrawal reason".into()));
    }
    let withdrawal_reason = v["withdrawal_reason"].as_str().map(str::to_owned);
    let replaced_by: Option<MemoryReference> =
        serde_json::from_value(v["replaced_by"].clone()).map_err(io_error)?;
    if (lifecycle == "superseded") != replaced_by.is_some() {
        return Err(MemoryError::Invalid("invalid replacement metadata".into()));
    }
    if let Some(target) = &replaced_by {
        validate_replacement(id, target)?;
    }
    if (lifecycle != "active"
        && withdrawal_reason
            .as_ref()
            .is_none_or(|r| r.trim().is_empty() || r.len() > 4096))
        || (lifecycle == "active" && withdrawal_reason.is_some())
    {
        return Err(MemoryError::Invalid("invalid withdrawal reason".into()));
    }
    let revision = v["recall"]["revision"]
        .as_str()
        .ok_or_else(|| MemoryError::Invalid("managed revision missing".into()))?
        .to_string();
    let source_values = v["evidence"]
        .as_array()
        .ok_or_else(|| MemoryError::Invalid("managed evidence missing".into()))?;
    let sources = source_values
        .iter()
        .map(|x| {
            if !x["uri"].is_null() && !x["uri"].is_string() {
                return Err(MemoryError::Invalid(
                    "managed evidence URI is invalid".into(),
                ));
            }
            let document = match (x["document_id"].as_str(), x["document_revision"].as_str()) {
                (Some(id), Some(revision)) => Some(DocumentReference {
                    document_id: id.into(),
                    revision: revision.into(),
                }),
                (None, None) if x["document_id"].is_null() && x["document_revision"].is_null() => {
                    None
                }
                _ => {
                    return Err(MemoryError::Invalid(
                        "invalid document citation metadata".into(),
                    ))
                }
            };
            Ok(SourceReference {
                source: x["source"]
                    .as_str()
                    .ok_or_else(|| MemoryError::Invalid("managed evidence source missing".into()))?
                    .into(),
                locator: x["uri"].as_str().map(str::to_owned),
                event: serde_json::from_value(x["event"].clone()).map_err(io_error)?,
                document,
            })
        })
        .collect::<Result<Vec<_>, MemoryError>>()?;
    let recall = RecallNamespace {
        namespace: v["scope"]["id"]
            .as_str()
            .ok_or_else(|| MemoryError::Invalid("managed scope missing".into()))?
            .into(),
        attributes: serde_json::from_value(v["recall"]["attributes"].clone()).map_err(io_error)?,
    };
    if v["content_revision"].as_str() != Some(&digest(c.as_bytes())) {
        return Err(MemoryError::Conflict {
            expected: v["content_revision"].as_str().unwrap_or_default().into(),
            actual: digest(c.as_bytes()),
        });
    }
    let parent_revision = v["recall"]["parent_revision"]
        .as_str()
        .unwrap_or("")
        .to_string();
    if !valid_revision(&revision)
        || (!parent_revision.is_empty() && !valid_revision(&parent_revision))
    {
        return Err(MemoryError::Invalid("managed revision is invalid".into()));
    }
    let memory = Memory {
        id: id.into(),
        revision,
        content: c.into(),
        sources,
        recall,
        parent_revision,
        lifecycle: lifecycle.into(),
        withdrawal_reason,
        replaced_by,
        validity,
    };
    if revision_for_memory(&memory)? != memory.revision {
        return Err(MemoryError::Invalid(
            "revision does not match metadata".into(),
        ));
    }
    Ok((
        memory,
        v["timestamps"]["updated_at"].as_str().unwrap().to_owned(),
    ))
}
fn safe_path(root: &Path, rel: PathBuf) -> Result<PathBuf, MemoryError> {
    ensure_root(root)?;
    let mut p = fs::canonicalize(root)?;
    for c in rel.components() {
        match c {
            Component::Normal(v) => p.push(v),
            _ => return Err(MemoryError::Invalid("path escapes managed root".into())),
        }
        reject_symlink(&p)?
    }
    Ok(p)
}
fn ensure_root(root: &Path) -> Result<(), MemoryError> {
    reject_symlink_ancestors(root)?;
    if !root.exists() {
        create_private_dir_all(root)?;
    }
    let m = fs::symlink_metadata(root)?;
    if m.file_type().is_symlink() || !m.is_dir() {
        return Err(MemoryError::Invalid(
            "managed root must be a real directory".into(),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if m.permissions().mode() & 0o002 != 0 {
            return Err(MemoryError::Invalid(
                "managed root must not be world-writable".into(),
            ));
        }
    }
    Ok(())
}
fn reject_symlink_ancestors(path: &Path) -> Result<(), MemoryError> {
    let mut current = PathBuf::new();
    for component in path.components() {
        current.push(component.as_os_str());
        if matches!(component, Component::RootDir | Component::Prefix(_)) {
            continue;
        }
        reject_symlink(&current)?;
    }
    Ok(())
}
fn create_private_dir_all(path: &Path) -> io::Result<()> {
    let mut missing = Vec::new();
    let mut p = path;
    while !p.exists() {
        missing.push(p.to_path_buf());
        p = p.parent().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "directory has no existing ancestor",
            )
        })?;
    }
    for dir in missing.into_iter().rev() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            let mut b = fs::DirBuilder::new();
            b.recursive(false).mode(0o700).create(&dir)?;
        }
        #[cfg(not(unix))]
        fs::create_dir(&dir)?;
        sync_dir(dir.parent().unwrap_or(Path::new(".")))?;
    }
    Ok(())
}
fn reject_symlink(p: &Path) -> Result<(), MemoryError> {
    match fs::symlink_metadata(p) {
        Ok(m) if m.file_type().is_symlink() => Err(MemoryError::Invalid(
            "symlink in managed storage path".into(),
        )),
        Ok(_) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}
fn check_directory(p: &Path) -> Result<(), MemoryError> {
    reject_symlink(p)?;
    if p.exists() && !p.is_dir() {
        return Err(MemoryError::Invalid(
            "storage path is not a directory".into(),
        ));
    }
    Ok(())
}
fn recognized_temp_name(name: &str) -> bool {
    let Some((target, suffix)) = name.rsplit_once(".tmp-") else {
        return false;
    };
    let Some((pid, counter)) = suffix.split_once('-') else {
        return false;
    };
    !target.is_empty()
        && !pid.is_empty()
        && pid.bytes().all(|b| b.is_ascii_digit())
        && !counter.is_empty()
        && counter.bytes().all(|b| b.is_ascii_digit())
}
fn atomic_write(p: &Path, b: &[u8]) -> Result<(), MemoryError> {
    if let Some(parent) = p.parent() {
        create_private_dir_all(parent)?;
        check_directory(parent)?
    }
    reject_symlink(p)?;
    let n = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
    let tmp = p.with_extension(format!("tmp-{}-{n}", std::process::id()));
    let res = (|| {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp)?;
        f.write_all(b)?;
        f.sync_all()?;
        fs::rename(&tmp, p)?;
        sync_dir(p.parent().unwrap_or(Path::new(".")))
    })();
    if res.is_err() {
        let _ = fs::remove_file(tmp);
    }
    res.map_err(Into::into)
}
fn digest(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn remove_file_if_exists(p: &Path) -> Result<(), MemoryError> {
    reject_symlink(p)?;
    match fs::remove_file(p) {
        Ok(()) => sync_dir(p.parent().unwrap_or(Path::new("."))).map_err(Into::into),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}
fn sync_dir(p: &Path) -> io::Result<()> {
    File::open(p)?.sync_all()
}
fn validate_key(k: &str) -> Result<(), MemoryError> {
    if k.trim().is_empty() {
        Err(MemoryError::Invalid(
            "idempotency key must not be empty".into(),
        ))
    } else {
        Ok(())
    }
}
fn request_digest<T: Serialize>(v: &T) -> Result<String, MemoryError> {
    fn canonical(v: serde_json::Value) -> serde_json::Value {
        match v {
            serde_json::Value::Object(m) => {
                serde_json::Value::Object(m.into_iter().map(|(k, v)| (k, canonical(v))).collect())
            }
            serde_json::Value::Array(a) => {
                serde_json::Value::Array(a.into_iter().map(canonical).collect())
            }
            x => x,
        }
    }
    let value = serde_json::to_value(v).map_err(io_error)?;
    Ok(digest(
        &serde_json::to_vec(&canonical(value)).map_err(io_error)?,
    ))
}
fn memory_revision(
    id: &str,
    content: &str,
    sources: &[SourceReference],
    recall: &RecallNamespace,
    parent: &str,
    validity: Validity,
) -> Result<String, MemoryError> {
    if validity == Validity::default() {
        request_digest(&(id, parent, content, sources, recall))
    } else {
        request_digest(&(
            "memory-validity-v1",
            id,
            parent,
            content,
            sources,
            recall,
            validity,
        ))
    }
}
fn active_lifecycle() -> String {
    "active".into()
}
fn revision_for_memory(m: &Memory) -> Result<String, MemoryError> {
    if m.lifecycle == "active" {
        memory_revision(
            &m.id,
            &m.content,
            &m.sources,
            &m.recall,
            &m.parent_revision,
            m.validity,
        )
    } else if let Some(target) = &m.replaced_by {
        request_digest(&(
            "superseded",
            &m.id,
            &m.parent_revision,
            &m.content,
            &m.sources,
            &m.recall,
            &m.withdrawal_reason,
            m.validity,
            target,
        ))
    } else {
        request_digest(&(
            "withdrawn",
            &m.id,
            &m.parent_revision,
            &m.content,
            &m.sources,
            &m.recall,
            &m.withdrawal_reason,
            m.validity,
        ))
    }
}
fn io_error(e: impl std::fmt::Display) -> MemoryError {
    MemoryError::Io(e.to_string())
}
#[cfg(unix)]
fn lock_file(f: &File) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn flock(fd: i32, op: i32) -> i32;
    }
    if unsafe { flock(f.as_raw_fd(), 2) } == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}
#[cfg(windows)]
fn lock_file(_: &File) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "locking unsupported",
    ))
}
#[cfg(not(any(unix, windows)))]
fn lock_file(_: &File) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "locking unsupported",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ns() -> RecallNamespace {
        RecallNamespace {
            namespace: "work".into(),
            attributes: HashMap::new(),
        }
    }
    fn refs() -> Vec<SourceReference> {
        vec![SourceReference {
            source: "notes.md".into(),
            locator: Some("#origin".into()),
            event: None,
            document: None,
        }]
    }
    fn event_ref() -> EventReference {
        EventReference {
            namespace: "ns".into(),
            source_id: "source-1".into(),
            event_id: "event-1".into(),
            revision: 1,
        }
    }

    #[test]
    fn scoped_evidence_requires_grant_and_matching_durable_collection_identity() {
        use crate::auth::{Capability, Principal};
        use crate::manifest::Manifest;
        let dir = tempfile::tempdir().unwrap();
        let store = crate::store::Store::open_at(dir.path().join("index.sqlite")).unwrap();
        store
            .create_collection("allowed", dir.path().to_str().unwrap())
            .unwrap();
        let manifest =
            Manifest::load(Manifest::path_for_database(store.identity_database_path())).unwrap();
        let id = &manifest.collections[0].id;
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        let reader = Principal::new("reader", [Capability::Search], ["allowed".to_owned()]);
        let writer = Principal::new("writer", [Capability::Remember], ["allowed".to_owned()]);
        let check = |principal: &Principal, collection, identity| {
            MemoryStore::with_collection_evidence(
                &archive,
                identity,
                &store,
                principal,
                collection,
                |memory| memory.list_current(1, 4096),
            )
        };
        assert!(check(&reader, "allowed", id).unwrap().is_empty());
        assert!(matches!(
            check(&reader, "allowed", "other-id"),
            Err(MemoryError::NotFound)
        ));
        assert!(matches!(
            check(&reader, "other", id),
            Err(MemoryError::NotFound)
        ));
        assert!(matches!(
            check(&writer, "allowed", id),
            Err(MemoryError::NotFound)
        ));
    }

    #[test]
    fn source_references_reject_blank_or_oversized_fields() {
        assert!(validate_sources(&[SourceReference {
            source: " \t".into(),
            locator: None,
            document: None,
            event: None
        }])
        .is_err());
        assert!(validate_sources(&[SourceReference {
            source: "s".repeat(4097),
            locator: None,
            document: None,
            event: None
        }])
        .is_err());
        assert!(validate_sources(&[SourceReference {
            source: "source".into(),
            locator: Some("l".repeat(8193)),
            document: None,
            event: None
        }])
        .is_err());
        assert!(validate_sources(&refs()).is_ok());
        assert!(validate_sources(&[SourceReference {
            source: "s".repeat(4096),
            locator: Some("l".repeat(8192)),
            document: None,
            event: None
        }])
        .is_ok());
    }
    #[test]
    fn event_references_are_rejected() {
        let mut source = refs().remove(0);
        source.event = Some(event_ref());
        let encoded = serde_json::to_string(&source).unwrap();
        assert_eq!(
            serde_json::from_str::<SourceReference>(&encoded).unwrap(),
            source
        );
        let d = tempfile::tempdir().unwrap();
        let raw = MemoryStore::new(d.path());
        assert!(matches!(
            raw.validate_event_refs(&[source.clone()]),
            Err(MemoryError::Invalid(_))
        ));
        for field in 0..4 {
            let mut invalid = source.clone();
            let event = invalid.event.as_mut().unwrap();
            match field {
                0 => event.namespace = " ".into(),
                1 => event.source_id.clear(),
                2 => event.event_id.clear(),
                _ => event.revision = 0,
            }
            assert!(matches!(
                validate_sources(&[invalid]),
                Err(MemoryError::Invalid(_))
            ));
        }
    }
    #[test]
    fn create_and_update_reject_unbound_event_references_without_changing_data() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let mut event_source = refs().remove(0);
        event_source.event = Some(event_ref());
        assert!(matches!(
            s.create(
                "a",
                "typed",
                vec![event_source.clone()],
                ns(),
                "typed-create"
            ),
            Err(MemoryError::Invalid(_))
        ));
        let a = s.create("a", "ordinary", refs(), ns(), "create").unwrap();
        assert!(matches!(
            s.update(
                "a",
                &a.revision,
                "typed",
                vec![event_source.clone()],
                ns(),
                "typed-update"
            ),
            Err(MemoryError::Invalid(_))
        ));
        assert!(matches!(
            s.update(
                "a",
                &a.revision,
                "typed",
                vec![event_source],
                ns(),
                "create"
            ),
            Err(MemoryError::Invalid(_))
        ));
        assert_eq!(s.read("a").unwrap(), a);
        assert_eq!(
            s.create("a", "ordinary", refs(), ns(), "create").unwrap(),
            a
        );
    }

    #[test]
    fn stored_typed_event_references_are_not_read_or_discovered() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let mut source = refs().remove(0);
        source.event = Some(event_ref());
        let memory = Memory {
            id: "legacy".into(),
            revision: memory_revision(
                "legacy",
                "hidden",
                &[source.clone()],
                &ns(),
                "",
                Validity::default(),
            )
            .unwrap(),
            content: "hidden".into(),
            sources: vec![source],
            recall: ns(),
            parent_revision: String::new(),
            lifecycle: active_lifecycle(),
            withdrawal_reason: None,
            replaced_by: None,
            validity: Validity::default(),
        };
        fs::write(d.path().join("legacy.md"), render(&memory)).unwrap();
        let mut state = State::default();
        state.memories.insert(
            "legacy".into(),
            Record {
                revision: memory.revision.clone(),
                parent_revision: None,
                forgotten: false,
            },
        );
        fs::write(
            d.path().join("state.json"),
            serde_json::to_vec(&state).unwrap(),
        )
        .unwrap();
        assert!(matches!(s.read("legacy"), Err(MemoryError::Invalid(_))));
        assert!(matches!(
            s.list_current(10, 1024),
            Err(MemoryError::Invalid(_))
        ));
        assert!(matches!(
            s.search_current("hidden", 10, 1024),
            Err(MemoryError::Invalid(_))
        ));
    }
    #[test]
    fn update_rejects_existing_unsupported_event_reference() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let mut source = refs().remove(0);
        source.event = Some(event_ref());
        let memory = Memory {
            id: "legacy".into(),
            revision: memory_revision(
                "legacy",
                "hidden",
                &[source.clone()],
                &ns(),
                "",
                Validity::default(),
            )
            .unwrap(),
            content: "hidden".into(),
            sources: vec![source],
            recall: ns(),
            parent_revision: String::new(),
            lifecycle: active_lifecycle(),
            withdrawal_reason: None,
            replaced_by: None,
            validity: Validity::default(),
        };
        let path = d.path().join("legacy.md");
        fs::write(&path, render(&memory)).unwrap();
        let mut state = State::default();
        state.memories.insert(
            "legacy".into(),
            Record {
                revision: memory.revision.clone(),
                parent_revision: None,
                forgotten: false,
            },
        );
        fs::write(
            d.path().join("state.json"),
            serde_json::to_vec(&state).unwrap(),
        )
        .unwrap();
        let before = fs::read(&path).unwrap();
        assert!(matches!(
            s.update_with_sources("legacy", &memory.revision, "changed", None, ns(), "update"),
            Err(MemoryError::Invalid(_))
        ));
        assert!(matches!(
            s.update_with_sources(
                "legacy",
                &memory.revision,
                "changed",
                Some(refs()),
                ns(),
                "replace"
            ),
            Err(MemoryError::Invalid(_))
        ));
        assert_eq!(fs::read(path).unwrap(), before);
    }

    #[test]
    fn non_active_memory_is_not_silently_served_as_current() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        s.create("a", "obsolete advice", refs(), ns(), "create")
            .unwrap();
        let path = d.path().join("a.md");
        let data = fs::read_to_string(&path)
            .unwrap()
            .replace("\"lifecycle\":\"active\"", "\"lifecycle\":\"withdrawn\"");
        fs::write(path, data).unwrap();
        assert!(matches!(s.read("a"), Err(MemoryError::Invalid(_))));
        assert!(matches!(
            s.list_current(10, 4096),
            Err(MemoryError::Invalid(_))
        ));
        assert!(matches!(
            s.search_current("obsolete", 10, 4096),
            Err(MemoryError::Invalid(_))
        ));
    }
    #[test]
    fn create_cannot_replace_registered_memory_when_current_file_is_missing() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let original = s.create("a", "original", refs(), ns(), "create").unwrap();
        fs::remove_file(d.path().join("a.md")).unwrap();
        assert!(matches!(
            s.create("a", "replacement", refs(), ns(), "new-key"),
            Err(MemoryError::Conflict { .. })
        ));
        assert!(!d.path().join("a.md").exists());
        assert!(s.read("a").is_err());
        assert_eq!(
            s.read_state().unwrap().memories["a"].revision,
            original.revision
        );
    }
    #[test]
    fn direct_history_reads_reject_oversized_records() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let a = s.create("a", "original", refs(), ns(), "create").unwrap();
        s.update("a", &a.revision, "updated", refs(), ns(), "update")
            .unwrap();
        fs::write(
            d.path().join(format!("history/a/{}.md", a.revision)),
            vec![b'x'; MAX_HISTORY_BYTES + 1],
        )
        .unwrap();
        assert!(
            matches!(s.read_history("a", &a.revision), Err(MemoryError::Invalid(message)) if message.contains("size limit"))
        );
    }

    #[test]
    fn legacy_source_json_and_revision_digest_are_stable() {
        let legacy = r##"{"source":"notes.md","locator":"#origin"}"##;
        let decoded: SourceReference = serde_json::from_str(legacy).unwrap();
        assert_eq!(decoded.event, None);
        assert_eq!(serde_json::to_string(&decoded).unwrap(), legacy);
        let legacy_value = serde_json::json!({"source":"notes.md", "locator":"#origin"});
        assert_eq!(
            memory_revision("a", "body", &[decoded], &ns(), "", Validity::default()).unwrap(),
            request_digest(&("a", "", "body", [legacy_value], ns())).unwrap()
        );
    }
    #[test]
    fn event_reference_changes_memory_revision() {
        let source = SourceReference {
            event: Some(event_ref()),
            ..refs()[0].clone()
        };
        assert_ne!(
            memory_revision("a", "body", &refs(), &ns(), "", Validity::default()).unwrap(),
            memory_revision("a", "body", &[source], &ns(), "", Validity::default()).unwrap()
        );
    }
    #[test]
    fn changed_validity_bounds_conflict_on_current_and_history_reads() {
        let d = tempfile::tempdir().unwrap();
        let store = MemoryStore::new(d.path());
        let start = chrono::DateTime::parse_from_rfc3339("2025-01-01T00:00:00Z").unwrap();
        let end = chrono::DateTime::parse_from_rfc3339("2027-01-01T00:00:00Z").unwrap();
        let original = store
            .create_with_validity(
                "a",
                "bounded",
                refs(),
                ns(),
                Validity {
                    from: Some(start),
                    until: Some(end),
                },
                "create",
            )
            .unwrap();
        let path = d.path().join("a.md");
        let tampered = fs::read_to_string(&path)
            .unwrap()
            .replace("2025-01-01T00:00:00Z", "2024-01-01T00:00:00Z");
        fs::write(&path, tampered).unwrap();
        assert!(matches!(store.read("a"), Err(MemoryError::Invalid(_))));
        assert!(matches!(
            store.list_current(10, 4096),
            Err(MemoryError::Invalid(_))
        ));
        assert!(matches!(
            store.read_history("a", &original.revision),
            Err(MemoryError::Invalid(_))
        ));
    }

    #[test]
    fn changed_validity_window_is_rejected_without_changing_revision() {
        let d = tempfile::tempdir().unwrap();
        let store = MemoryStore::new(d.path());
        let memory = store
            .create("a", "bounded", refs(), ns(), "create")
            .unwrap();
        let path = d.path().join("a.md");
        let before = fs::read_to_string(&path).unwrap();
        let changed = before.replace(
            "\"valid_until\":null",
            "\"valid_until\":\"2027-01-01T00:00:00Z\"",
        );
        assert_ne!(before, changed);
        fs::write(&path, changed).unwrap();
        assert!(matches!(store.read("a"), Err(MemoryError::Invalid(_))));
        assert!(matches!(
            store.search_current("bounded", 10, 4096),
            Err(MemoryError::Invalid(_))
        ));
        assert_eq!(
            store.read_state().unwrap().memories["a"].revision,
            memory.revision
        );
    }
    #[test]
    fn validity_changes_are_revisioned_and_legacy_null_bounds_survive_updates() {
        let d = tempfile::tempdir().unwrap();
        let store = MemoryStore::new(d.path());
        let original = store
            .create("legacy", "first", refs(), ns(), "create")
            .unwrap();
        let start = chrono::DateTime::parse_from_rfc3339("2025-01-01T00:00:00Z").unwrap();
        let next = store
            .update_with_validity(
                "legacy",
                &original.revision,
                "second",
                None,
                ns(),
                Some(Validity {
                    from: Some(start),
                    until: None,
                }),
                "bounded",
            )
            .unwrap();
        assert_ne!(original.revision, next.revision);
        assert_eq!(store.read("legacy").unwrap(), next);
        assert_eq!(
            store.read_history("legacy", &original.revision).unwrap(),
            original
        );
        let updated = store
            .update("legacy", &next.revision, "third", refs(), ns(), "ordinary")
            .unwrap();
        assert_eq!(updated.validity.from, Some(start));
    }
    #[test]
    fn list_history_validates_archives_and_rejects_forged_or_oversized_files() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let a = s.create("a", "first", refs(), ns(), "c").unwrap();
        s.update("a", &a.revision, "second", refs(), ns(), "u")
            .unwrap();
        assert_eq!(s.list_history("a").unwrap(), vec![a.revision.clone()]);

        let forged_revision = "f".repeat(64);
        let forged = Memory {
            revision: forged_revision.clone(),
            ..a.clone()
        };
        let forged_path = d.path().join(format!("history/a/{forged_revision}.md"));
        fs::write(&forged_path, render(&forged)).unwrap();
        assert!(matches!(s.list_history("a"), Err(MemoryError::Invalid(_))));
        fs::remove_file(forged_path).unwrap();

        let valid_path = d.path().join(format!("history/a/{}.md", a.revision));
        fs::write(
            &valid_path,
            render(&Memory {
                content: "changed".into(),
                ..a.clone()
            }),
        )
        .unwrap();
        assert!(matches!(
            s.list_history("a"),
            Err(MemoryError::Invalid(_)) | Err(MemoryError::Conflict { .. })
        ));
        let oversized = "x".repeat(MAX_HISTORY_BYTES + 1);
        fs::write(&valid_path, oversized).unwrap();
        assert!(matches!(s.list_history("a"), Err(MemoryError::Invalid(_))));
        fs::write(&valid_path, render(&a)).unwrap();
        assert_eq!(s.list_history("a").unwrap(), vec![a.revision]);
    }
    #[test]
    fn retry_revision_and_restart() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let a = s.create("a", "first", refs(), ns(), "c").unwrap();
        assert_eq!(s.create("a", "first", refs(), ns(), "c").unwrap(), a);
        let b = s
            .update("a", &a.revision, "second", refs(), ns(), "u")
            .unwrap();
        assert_eq!(
            s.update("a", &a.revision, "second", refs(), ns(), "u")
                .unwrap(),
            b
        );
        assert!(matches!(
            s.update("a", &a.revision, "stale", refs(), ns(), "z"),
            Err(MemoryError::Conflict { .. })
        ));
        assert_eq!(MemoryStore::new(d.path()).read("a").unwrap(), b);
        assert_eq!(s.read_history("a", &a.revision).unwrap(), a);
        assert_eq!(s.list_history("a").unwrap(), vec![a.revision.clone()]);
        assert!(matches!(
            s.read_history("a", &"f".repeat(64)),
            Err(MemoryError::Io(_))
        ));
    }

    #[test]
    fn history_reads_reject_tampering_and_forgotten_memories() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let a = s.create("a", "first", refs(), ns(), "c").unwrap();
        let b = s
            .update("a", &a.revision, "second", refs(), ns(), "u")
            .unwrap();
        let p = d.path().join(format!("history/a/{}.md", a.revision));
        fs::write(
            &p,
            render(&Memory {
                content: "tampered".into(),
                ..a.clone()
            }),
        )
        .unwrap();
        assert!(matches!(
            s.read_history("a", &a.revision),
            Err(MemoryError::Invalid(_)) | Err(MemoryError::Conflict { .. })
        ));
        fs::write(&p, render(&a)).unwrap();
        s.forget("a").unwrap();
        assert!(matches!(
            s.read_history("a", &a.revision),
            Err(MemoryError::Forgotten)
        ));
        assert!(matches!(s.list_history("a"), Err(MemoryError::Forgotten)));
        assert!(matches!(
            s.read_history("missing", &b.revision),
            Err(MemoryError::NotFound)
        ));
    }
    #[test]
    fn oversized_managed_revisions_are_rejected_before_mutation() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let large = "x".repeat(MAX_HISTORY_BYTES);
        assert!(
            matches!(s.create("large", &large, refs(), ns(), "large"), Err(MemoryError::Invalid(message)) if message.contains("size limit"))
        );
        assert!(matches!(s.read("large"), Err(MemoryError::NotFound)));
        let original = s.create("a", "first", refs(), ns(), "create").unwrap();
        assert!(
            matches!(s.update("a", &original.revision, &large, refs(), ns(), "update"), Err(MemoryError::Invalid(message)) if message.contains("size limit"))
        );
        assert_eq!(s.read("a").unwrap(), original);
        assert!(s.list_history("a").unwrap().is_empty());
    }
    #[test]
    fn near_limit_active_revisions_can_be_withdrawn_with_maximum_escaped_reason() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let base = s.create("a", "", refs(), ns(), "create").unwrap();
        let first_size = fs::metadata(d.path().join("a.md")).unwrap().len() as usize;
        let near_limit = "x".repeat(MAX_ACTIVE_BYTES - first_size);
        let first = s
            .create("b", &near_limit, refs(), ns(), "create-b")
            .unwrap();
        let reason = "\u{0001}".repeat(4096);
        let withdrawn_first = s
            .withdraw("b", &first.revision, &reason, "withdraw-b")
            .unwrap();
        assert_eq!(s.read("b").unwrap(), withdrawn_first);
        assert_eq!(s.read_history("b", &first.revision).unwrap(), first);
        let content = "x".repeat(
            MAX_ACTIVE_BYTES - fs::metadata(d.path().join("a.md")).unwrap().len() as usize - 64,
        );
        let updated = s
            .update("a", &base.revision, &content, refs(), ns(), "update")
            .unwrap();
        let reason = "\u{0001}".repeat(4096);
        let withdrawn = s
            .withdraw("a", &updated.revision, &reason, "withdraw")
            .unwrap();
        assert!(s.list_current(10, 4096).unwrap().is_empty());
        assert_eq!(s.read("a").unwrap(), withdrawn);
        assert_eq!(s.read_history("a", &updated.revision).unwrap(), updated);
    }

    #[test]
    fn oversized_existing_memory_rejects_reads_and_updates_without_changes() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let original = s.create("a", "first", refs(), ns(), "create").unwrap();
        let path = d.path().join("a.md");
        let oversized = vec![b'x'; MAX_HISTORY_BYTES + 1];
        fs::write(&path, &oversized).unwrap();
        assert!(
            matches!(s.read("a"), Err(MemoryError::Invalid(message)) if message.contains("size limit"))
        );
        assert!(
            matches!(s.read_history("a", &original.revision), Err(MemoryError::Invalid(message)) if message.contains("size limit"))
        );
        assert!(
            matches!(s.update("a", &original.revision, "second", refs(), ns(), "update"), Err(MemoryError::Invalid(message)) if message.contains("size limit"))
        );
        assert!(
            matches!(s.withdraw("a", &original.revision, "reason", "withdraw"), Err(MemoryError::Invalid(message)) if message.contains("size limit"))
        );
        assert!(
            matches!(s.create("a", "first", refs(), ns(), "create"), Err(MemoryError::Invalid(message)) if message.contains("size limit"))
        );
        assert_eq!(fs::read(path).unwrap(), oversized);
    }

    #[test]
    fn source_replacement_rejects_ambiguous_duplicate_references() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let source = refs().remove(0);
        let created = s
            .create(
                "a",
                "first",
                vec![source.clone(), source.clone()],
                ns(),
                "create",
            )
            .unwrap();
        let path = d.path().join("a.md");
        let before = fs::read(&path).unwrap();
        assert!(
            matches!(s.update("a", &created.revision, "second", vec![source], ns(), "update"), Err(MemoryError::Invalid(message)) if message.contains("duplicate evidence"))
        );
        assert_eq!(fs::read(path).unwrap(), before);
        assert_eq!(s.read("a").unwrap(), created);
    }

    #[test]
    fn current_discovery_excludes_out_of_window_memories_but_keeps_exact_reads() {
        let d = tempfile::tempdir().unwrap();
        let store = MemoryStore::new(d.path());
        for (id, from, until) in [
            ("past", "1900-01-01T00:00:00Z", "1901-01-01T00:00:00Z"),
            ("future", "9998-01-01T00:00:00Z", "9999-01-01T00:00:00Z"),
            ("present", "1900-01-01T00:00:00Z", "9999-01-01T00:00:00Z"),
        ] {
            let original = store
                .create_with_validity(
                    id,
                    "shared decision",
                    refs(),
                    ns(),
                    Validity {
                        from: Some(chrono::DateTime::parse_from_rfc3339(from).unwrap()),
                        until: Some(chrono::DateTime::parse_from_rfc3339(until).unwrap()),
                    },
                    id,
                )
                .unwrap();
            assert_eq!(store.read(id).unwrap(), original);
        }
        let listed = store.list_current(10, 4096).unwrap();
        let searched = store.search_current("shared decision", 10, 4096).unwrap();
        assert_eq!(
            listed.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            ["present"]
        );
        assert_eq!(searched, listed);
    }

    #[test]
    fn updates_preserve_unknown_metadata_and_validity() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let start = chrono::DateTime::parse_from_rfc3339("2026-01-01T00:00:00Z").unwrap();
        let created = s
            .create_with_validity(
                "a",
                "first",
                refs(),
                ns(),
                Validity {
                    from: Some(start),
                    until: None,
                },
                "create",
            )
            .unwrap();
        let path = d.path().join("a.md");
        let text = fs::read_to_string(&path).unwrap();
        let (header, body) = text
            .strip_prefix("---\nrecall: ")
            .unwrap()
            .split_once("\n---\n")
            .unwrap();
        let mut metadata: serde_json::Value = serde_json::from_str(header).unwrap();
        metadata["custom"] = serde_json::json!({"nested": "preserved"});
        metadata["evidence"][0]["custom"] = serde_json::json!("citation");
        let verification =
            serde_json::json!({"at":"2026-01-01T00:00:00Z","source":"manual review"});
        metadata["verified_at"] = verification.clone();
        let created_at = metadata["timestamps"]["created_at"].clone();
        fs::write(&path, format!("---\nrecall: {metadata}\n---\n{body}")).unwrap();
        let updated = s
            .update_with_sources("a", &created.revision, "second", None, ns(), "update")
            .unwrap();
        let current = fs::read_to_string(&path).unwrap();
        let metadata: serde_json::Value = serde_json::from_str(
            current
                .lines()
                .nth(1)
                .unwrap()
                .strip_prefix("recall: ")
                .unwrap(),
        )
        .unwrap();
        assert_eq!(metadata["custom"]["nested"], "preserved");
        assert_eq!(metadata["timestamps"]["created_at"], created_at);
        assert_eq!(metadata["timestamps"]["valid_from"], "2026-01-01T00:00:00Z");
        assert_eq!(metadata["evidence"][0]["custom"], "citation");
        assert!(metadata["verified_at"].is_null());
        let historical =
            fs::read_to_string(s.history_path("a", &created.revision).unwrap()).unwrap();
        let historical: serde_json::Value = serde_json::from_str(
            historical
                .lines()
                .nth(1)
                .unwrap()
                .strip_prefix("recall: ")
                .unwrap(),
        )
        .unwrap();
        assert_eq!(historical["verified_at"], verification);
        assert_eq!(s.read("a").unwrap(), updated);
        let again = s
            .update(
                "a",
                &updated.revision,
                "third",
                refs(),
                ns(),
                "same-sources",
            )
            .unwrap();
        let current = fs::read_to_string(&path).unwrap();
        let metadata: serde_json::Value = serde_json::from_str(
            current
                .lines()
                .nth(1)
                .unwrap()
                .strip_prefix("recall: ")
                .unwrap(),
        )
        .unwrap();
        assert_eq!(metadata["evidence"][0]["custom"], "citation");
        assert_eq!(s.read("a").unwrap(), again);
        let mut extended = refs();
        extended.push(SourceReference {
            source: "other.md".into(),
            locator: None,
            event: None,
            document: None,
        });
        let latest = s
            .update("a", &again.revision, "fourth", extended, ns(), "add-source")
            .unwrap();
        let current = fs::read_to_string(&path).unwrap();
        let metadata: serde_json::Value = serde_json::from_str(
            current
                .lines()
                .nth(1)
                .unwrap()
                .strip_prefix("recall: ")
                .unwrap(),
        )
        .unwrap();
        assert_eq!(metadata["evidence"][0]["custom"], "citation");
        assert_eq!(metadata["evidence"][1]["source"], "other.md");
        assert_eq!(s.read("a").unwrap(), latest);
    }

    #[test]
    fn updates_and_withdrawals_preserve_exact_historical_markdown() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let created = s.create("a", "first", refs(), ns(), "create").unwrap();
        let path = d.path().join("a.md");
        let first = fs::read(&path).unwrap();
        let updated = s
            .update("a", &created.revision, "second", refs(), ns(), "update")
            .unwrap();
        assert_eq!(
            fs::read(s.history_path("a", &created.revision).unwrap()).unwrap(),
            first
        );
        let second = fs::read(&path).unwrap();
        s.withdraw("a", &updated.revision, "retracted", "withdraw")
            .unwrap();
        assert_eq!(
            fs::read(s.history_path("a", &updated.revision).unwrap()).unwrap(),
            second
        );
    }

    #[test]
    fn human_edit_detected() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let a = s.create("a", "first", refs(), ns(), "c").unwrap();
        let mut edited = a.clone();
        edited.content = "human".into();
        fs::write(d.path().join("a.md"), render(&edited)).unwrap();
        assert!(s.read("a").is_err());
    }
    #[test]
    fn forget_erases_files_and_receipts() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let a = s.create("a", "SECRET", refs(), ns(), "c").unwrap();
        s.update("a", &a.revision, "OTHER", refs(), ns(), "u")
            .unwrap();
        s.forget("a").unwrap();
        assert!(matches!(
            s.create("a", "SECRET", refs(), ns(), "c"),
            Err(MemoryError::Forgotten)
        ));
        assert!(!d.path().join("history/a").exists());
        let state = fs::read_to_string(d.path().join("state.json")).unwrap();
        assert!(
            !state.contains("SECRET") && !state.contains("OTHER") && !state.contains("notes.md")
        );
    }
    #[test]
    fn forget_refuses_oversized_history_until_repaired() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let first = s.create("a", "first", refs(), ns(), "create").unwrap();
        s.update("a", &first.revision, "second", refs(), ns(), "update")
            .unwrap();
        let history = s.history_path("a", &first.revision).unwrap();
        let original = fs::read(&history).unwrap();
        fs::write(&history, vec![b'x'; MAX_HISTORY_BYTES + 1]).unwrap();
        assert!(
            matches!(s.forget("a"), Err(MemoryError::Invalid(message)) if message.contains("size limit"))
        );
        assert!(d.path().join("a.md").exists());
        fs::write(&history, original).unwrap();
        s.forget("a").unwrap();
        assert!(matches!(s.read("a"), Err(MemoryError::Forgotten)));
        assert!(!d.path().join("a.md").exists());
    }

    #[test]
    fn rejects_escape_and_symlink() {
        assert!(validate_id("../x").is_err());
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let d = tempfile::tempdir().unwrap();
            let o = tempfile::tempdir().unwrap();
            symlink(o.path(), d.path().join("history")).unwrap();
            assert!(matches!(
                MemoryStore::new(d.path()).create("a", "x", refs(), ns(), "c"),
                Err(MemoryError::Invalid(_))
            ));
        }
    }
    #[cfg(unix)]
    #[test]
    fn rejects_symlinked_managed_root_ancestor() {
        use std::os::unix::fs::symlink;
        let d = tempfile::tempdir().unwrap();
        let real = d.path().join("real");
        fs::create_dir(&real).unwrap();
        let link = d.path().join("link");
        symlink(&real, &link).unwrap();
        let root = link.join("managed");
        assert!(matches!(
            MemoryStore::new(&root).create("a", "x", refs(), ns(), "c"),
            Err(MemoryError::Invalid(_))
        ));
        assert!(!real.join("managed").exists());
    }
    #[test]
    fn crash_before_markdown_write_leaves_create_retryable() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        CRASH_AT.with(|x| x.set(0));
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            s.create("a", "data", refs(), ns(), "c")
        }));
        CRASH_AT.with(|x| x.set(u64::MAX));
        let m = s.create("a", "data", refs(), ns(), "c").unwrap();
        assert_eq!(m.content, "data");
    }
    #[test]
    fn staged_update_recovers_without_losing_human_edits() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let a = s.create("a", "first", refs(), ns(), "c").unwrap();
        CRASH_AT.with(|x| x.set(2));
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            s.update("a", &a.revision, "next", refs(), ns(), "u")
        }));
        CRASH_AT.with(|x| x.set(u64::MAX));
        assert_eq!(s.read("a").unwrap().content, "next");
    }
    #[test]
    fn tombstone_retries_erase_and_never_replays_receipt() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let a = s.create("a", "secret", refs(), ns(), "c").unwrap();
        let _ = s
            .update("a", &a.revision, "other", refs(), ns(), "u")
            .unwrap();
        fs::create_dir_all(d.path().join("history/a/blocker")).unwrap();
        fs::write(d.path().join("history/a/blocker/file"), "x").unwrap();
        assert!(s.forget("a").is_err());
        fs::remove_dir_all(d.path().join("history/a")).unwrap();
        s.forget("a").unwrap();
        assert!(matches!(
            s.create("a", "secret", refs(), ns(), "c"),
            Err(MemoryError::Forgotten)
        ));
    }
    #[test]
    fn tombstone_survives_crash_before_erasure() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        s.create("a", "secret", refs(), ns(), "c").unwrap();
        CRASH_AT.with(|x| x.set(3));
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.forget("a")));
        CRASH_AT.with(|x| x.set(u64::MAX));
        assert!(matches!(
            s.create("a", "secret", refs(), ns(), "c"),
            Err(MemoryError::Forgotten)
        ));
        assert!(!d.path().join("a.md").exists());
    }
    #[test]
    fn batch_erasure_recovers_all_targets_and_history() {
        let d = tempfile::tempdir().unwrap();
        let store = MemoryStore::new(d.path());
        let old = store.create("a", "old", refs(), ns(), "a").unwrap();
        store
            .update("a", &old.revision, "new", refs(), ns(), "update")
            .unwrap();
        store.create("b", "second", refs(), ns(), "b").unwrap();
        store
            .create("keep", "unrelated", refs(), ns(), "keep")
            .unwrap();
        assert_eq!(
            store.forget_batch(&["a", "missing"]),
            Err(MemoryError::NotFound)
        );
        assert_eq!(store.read("a").unwrap().content, "new");
        CRASH_AT.with(|at| at.set(3));
        let interrupted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            store.forget_batch(&["a", "b"])
        }));
        CRASH_AT.with(|at| at.set(u64::MAX));
        assert!(interrupted.is_err());
        assert!(d.path().join("history/a").exists());
        let reopened = MemoryStore::new(d.path());
        assert_eq!(
            reopened.read_history("a", &old.revision),
            Err(MemoryError::Forgotten)
        );
        assert_eq!(reopened.read("a"), Err(MemoryError::Forgotten));
        assert_eq!(reopened.read("b"), Err(MemoryError::Forgotten));
        assert_eq!(
            reopened.create("a", "old", refs(), ns(), "a"),
            Err(MemoryError::Forgotten)
        );
        assert_eq!(
            reopened.create("b", "second", refs(), ns(), "b"),
            Err(MemoryError::Forgotten)
        );
        assert_eq!(reopened.read("keep").unwrap().content, "unrelated");
        assert!(!d.path().join("a.md").exists());
        assert!(!d.path().join("b.md").exists());
        assert!(!d.path().join("history/a").exists());
        assert!(!d.path().join("history/b").exists());
    }

    #[test]
    fn withdrawal_rejects_corrupt_preexisting_history() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let original = s.create("a", "evidence", refs(), ns(), "create").unwrap();
        let path = s.history_path("a", &original.revision).unwrap();
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, "corrupt").unwrap();
        assert!(s
            .withdraw("a", &original.revision, "obsolete", "withdraw")
            .is_err());
        assert_eq!(s.read("a").unwrap(), original);
        assert_eq!(fs::read_to_string(path).unwrap(), "corrupt");
    }

    #[test]
    fn recovery_does_not_publish_update_with_corrupt_history() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let original = s.create("a", "evidence", refs(), ns(), "create").unwrap();
        CRASH_AT.with(|at| at.set(2));
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.withdraw(
                "a",
                &original.revision,
                "obsolete",
                "withdraw"
            )))
            .is_err()
        );
        CRASH_AT.with(|at| at.set(u64::MAX));
        let path = s.history_path("a", &original.revision).unwrap();
        fs::write(path, "corrupt").unwrap();
        assert!(s.read("a").is_err());
        assert!(s.journal_path().unwrap().exists());
    }

    #[test]
    fn recovery_preserves_intervening_valid_revision() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let original = s.create("a", "first", refs(), ns(), "create").unwrap();
        CRASH_AT.with(|at| at.set(0));
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.withdraw(
                "a",
                &original.revision,
                "obsolete",
                "withdraw"
            )))
            .is_err()
        );
        CRASH_AT.with(|at| at.set(u64::MAX));
        let mut other = original.clone();
        other.content = "human change".into();
        other.revision = memory_revision(
            "a",
            &other.content,
            &other.sources,
            &other.recall,
            &other.parent_revision,
            other.validity,
        )
        .unwrap();
        let path = s.current_path("a").unwrap();
        let text = render(&other);
        fs::write(&path, &text).unwrap();
        assert!(matches!(s.read("a"), Err(MemoryError::Invalid(_))));
        assert_eq!(fs::read_to_string(path).unwrap(), text);
        assert!(s.journal_path().unwrap().exists());
    }

    #[test]
    fn recovery_does_not_commit_unsupported_event_provenance() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let original = s.create("a", "first", refs(), ns(), "create").unwrap();
        CRASH_AT.with(|at| at.set(2));
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            s.update("a", &original.revision, "next", refs(), ns(), "update")
        }))
        .is_err());
        CRASH_AT.with(|at| at.set(u64::MAX));

        let mut unsupported_source = refs().remove(0);
        unsupported_source.event = Some(event_ref());
        let mut staged = Memory {
            id: "a".into(),
            revision: String::new(),
            content: "next".into(),
            sources: vec![unsupported_source],
            recall: ns(),
            parent_revision: original.revision.clone(),
            lifecycle: active_lifecycle(),
            withdrawal_reason: None,
            replaced_by: None,
            validity: Validity::default(),
        };
        staged.revision = revision_for_memory(&staged).unwrap();
        fs::write(s.current_path("a").unwrap(), render(&staged)).unwrap();

        assert!(matches!(s.read("a"), Err(MemoryError::Invalid(_))));
        assert!(s.journal_path().unwrap().exists());
        assert_eq!(
            parse(&fs::read(s.current_path("a").unwrap()).unwrap(), "a").unwrap(),
            staged
        );
    }

    #[test]
    fn forget_recovers_interrupted_document_citation_without_search_access() {
        let dir = tempfile::tempdir().unwrap();
        let mut store = MemoryStore::new(dir.path());
        let check = |_: &DocumentReference| Ok(());
        store.document_check = Some(&check);
        let mut sources = refs();
        sources[0].document = Some(DocumentReference {
            document_id: "note".into(),
            revision: "a".repeat(64),
        });
        CRASH_AT.with(|at| at.set(2));
        let interrupted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            store.create("a", "cited claim", sources, ns(), "create")
        }));
        CRASH_AT.with(|at| at.set(u64::MAX));
        assert!(interrupted.is_err());

        let unscoped = MemoryStore::new(dir.path());
        assert!(unscoped.read("a").is_err());
        unscoped.forget("a").unwrap();
        assert!(!store.current_path("a").unwrap().exists());
        assert!(matches!(store.read("a"), Err(MemoryError::Forgotten)));
    }

    #[test]
    fn interrupted_history_snapshot_is_not_a_historical_revision() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let original = s.create("a", "evidence", refs(), ns(), "create").unwrap();
        CRASH_AT.with(|at| at.set(1));
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.withdraw(
                "a",
                &original.revision,
                "obsolete",
                "withdraw"
            )))
            .is_err()
        );
        CRASH_AT.with(|at| at.set(u64::MAX));
        assert!(s.list_history("a").unwrap().is_empty());
        assert_eq!(s.read("a").unwrap(), original);
        let path = s.history_path("a", &original.revision).unwrap();
        fs::write(path, "corrupt").unwrap();
        assert!(s.list_history("a").is_err());
        assert_eq!(s.read_history("a", &original.revision).unwrap(), original);
    }

    #[test]
    fn withdrawal_retries_after_each_journal_boundary() {
        for point in [0, 1, 2, 3] {
            let d = tempfile::tempdir().unwrap();
            let s = MemoryStore::new(d.path());
            let original = s.create("a", "evidence", refs(), ns(), "create").unwrap();
            CRASH_AT.with(|at| at.set(point));
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.withdraw(
                    "a",
                    &original.revision,
                    "corrected",
                    "withdraw"
                )))
                .is_err()
            );
            CRASH_AT.with(|at| at.set(u64::MAX));
            let s = MemoryStore::new(d.path());
            let result = s
                .withdraw("a", &original.revision, "corrected", "withdraw")
                .unwrap();
            assert_eq!(result.lifecycle, "withdrawn");
            assert_eq!(s.read_history("a", &original.revision).unwrap(), original);
            assert!(s.list_current(10, 4096).unwrap().is_empty());
        }
    }

    #[test]
    fn withdrawal_is_revisioned_and_recovers_after_interruption() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let original = s.create("a", "original", refs(), ns(), "create").unwrap();
        assert!(matches!(
            s.withdraw("a", "stale", "obsolete", "stale"),
            Err(MemoryError::Conflict { .. })
        ));
        CRASH_AT.with(|at| at.set(2));
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.withdraw(
                "a",
                &original.revision,
                "obsolete",
                "withdraw"
            )))
            .is_err()
        );
        CRASH_AT.with(|at| at.set(u64::MAX));
        let s = MemoryStore::new(d.path());
        let withdrawn = s
            .withdraw("a", &original.revision, "obsolete", "withdraw")
            .unwrap();
        assert_ne!(withdrawn.revision, original.revision);
        assert_eq!(withdrawn.lifecycle, "withdrawn");
        assert_eq!(withdrawn.withdrawal_reason.as_deref(), Some("obsolete"));
        assert!(s.list_current(10, 4096).unwrap().is_empty());
        assert_eq!(s.read_history("a", &original.revision).unwrap(), original);
        assert_eq!(s.read("a").unwrap(), withdrawn);
        assert!(matches!(
            s.withdraw("a", &original.revision, "different", "other-key"),
            Err(MemoryError::Conflict { .. })
        ));
        let path = d.path().join("a.md");
        let tampered = fs::read_to_string(&path)
            .unwrap()
            .replace("obsolete", "changed");
        fs::write(path, tampered).unwrap();
        assert!(matches!(s.read("a"), Err(MemoryError::Invalid(_))));
        assert!(matches!(
            s.withdraw("a", &original.revision, "different", "withdraw"),
            Err(MemoryError::IdempotencyConflict)
        ));
    }

    #[test]
    fn rendered_frontmatter_uses_managed_namespace() {
        let m = Memory {
            id: "x".into(),
            revision: memory_revision("x", "body", &refs(), &ns(), "", Validity::default())
                .unwrap(),
            content: "body".into(),
            sources: refs(),
            recall: ns(),
            parent_revision: String::new(),
            lifecycle: active_lifecycle(),
            withdrawal_reason: None,
            replaced_by: None,
            validity: Validity::default(),
        };
        let text = render(&m);
        let v: serde_json::Value = serde_json::from_str(
            text.lines()
                .nth(1)
                .unwrap()
                .strip_prefix("recall: ")
                .unwrap(),
        )
        .unwrap();
        assert_eq!(v["schema_version"], 1);
        assert_eq!(v["recall"]["revision"], m.revision);
        assert_eq!(parse(text.as_bytes(), "x").unwrap(), m);
    }
    #[test]
    fn malformed_evidence_uri_blocks_mutation_without_rewriting_note() {
        let d = tempfile::tempdir().unwrap();
        let store = MemoryStore::new(d.path());
        let original = store.create("a", "body", refs(), ns(), "create").unwrap();
        let path = d.path().join("a.md");
        let text = fs::read_to_string(&path).unwrap();
        let (header, body) = text
            .strip_prefix("---\nrecall: ")
            .unwrap()
            .split_once("\n---\n")
            .unwrap();
        let mut metadata: serde_json::Value = serde_json::from_str(header).unwrap();
        metadata["evidence"][0]["uri"] = serde_json::json!({"unexpected": "value"});
        let malformed = format!("---\nrecall: {metadata}\n---\n{body}");
        fs::write(&path, &malformed).unwrap();
        assert!(matches!(store.read("a"), Err(MemoryError::Invalid(_))));
        assert!(store
            .update("a", &original.revision, "changed", refs(), ns(), "update")
            .is_err());
        assert_eq!(fs::read_to_string(path).unwrap(), malformed);
    }

    #[test]
    fn malformed_withdrawal_reason_blocks_mutation_without_rewriting_note() {
        let d = tempfile::tempdir().unwrap();
        let store = MemoryStore::new(d.path());
        let original = store.create("a", "body", refs(), ns(), "create").unwrap();
        let path = d.path().join("a.md");
        let text = fs::read_to_string(&path).unwrap();
        let (header, body) = text
            .strip_prefix("---\nrecall: ")
            .unwrap()
            .split_once("\n---\n")
            .unwrap();
        let mut metadata: serde_json::Value = serde_json::from_str(header).unwrap();
        metadata["withdrawal_reason"] = serde_json::json!({"unexpected": "value"});
        let malformed = format!("---\nrecall: {metadata}\n---\n{body}");
        fs::write(&path, &malformed).unwrap();
        assert!(matches!(store.read("a"), Err(MemoryError::Invalid(_))));
        assert!(store
            .update("a", &original.revision, "changed", refs(), ns(), "update")
            .is_err());
        assert_eq!(fs::read_to_string(path).unwrap(), malformed);
    }

    #[test]
    fn rejects_unmanaged_destination_and_private_modes() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("x.md");
        fs::write(&p, "human").unwrap();
        let s = MemoryStore::new(d.path());
        assert!(s.create("x", "managed", refs(), ns(), "k").is_err());
        assert_eq!(fs::read_to_string(p).unwrap(), "human");
    }
    #[test]
    fn revisions_record_their_parent_and_reject_stale_expected_revision() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let a = s.create("a", "first", refs(), ns(), "c").unwrap();
        assert!(a.parent_revision.is_empty());
        let b = s
            .update("a", &a.revision, "second", refs(), ns(), "u1")
            .unwrap();
        assert_eq!(b.parent_revision, a.revision);
        let stale = s.update("a", "not-the-current-revision", "third", refs(), ns(), "u2");
        assert!(
            matches!(stale,Err(MemoryError::Conflict{expected,actual}) if expected == "not-the-current-revision" && actual == b.revision)
        );
        let c = s
            .update("a", &b.revision, "third", refs(), ns(), "u3")
            .unwrap();
        assert_eq!(c.parent_revision, b.revision);
    }
    #[test]
    fn recovery_rejects_oversized_current_without_overwriting_it() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let created = s.create("a", "first", refs(), ns(), "create").unwrap();
        CRASH_AT.with(|at| at.set(0));
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            s.update("a", &created.revision, "second", refs(), ns(), "update")
        }));
        CRASH_AT.with(|at| at.set(u64::MAX));
        let path = d.path().join("a.md");
        let oversized = vec![b'x'; MAX_HISTORY_BYTES + 1];
        fs::write(&path, &oversized).unwrap();
        assert!(
            matches!(s.read("a"), Err(MemoryError::Invalid(message)) if message.contains("size limit"))
        );
        assert_eq!(fs::read(path).unwrap(), oversized);
    }

    #[test]
    fn rollback_restores_exact_historical_bytes() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let created = s.create("a", "first", refs(), ns(), "create").unwrap();
        let path = d.path().join("a.md");
        let original = fs::read(&path).unwrap();
        CRASH_AT.with(|at| at.set(0));
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            s.update("a", &created.revision, "second", refs(), ns(), "update")
        }));
        CRASH_AT.with(|at| at.set(u64::MAX));
        fs::remove_file(&path).unwrap();
        assert_eq!(s.read("a").unwrap().content, "first");
        assert_eq!(fs::read(path).unwrap(), original);
    }

    #[test]
    fn rollback_rejects_oversized_history_without_overwriting_current() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let created = s.create("a", "first", refs(), ns(), "create").unwrap();
        let path = d.path().join("a.md");
        let original = fs::read(&path).unwrap();
        CRASH_AT.with(|at| at.set(0));
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            s.update("a", &created.revision, "second", refs(), ns(), "update")
        }));
        CRASH_AT.with(|at| at.set(u64::MAX));
        fs::write(
            s.history_path("a", &created.revision).unwrap(),
            vec![b'x'; MAX_HISTORY_BYTES + 1],
        )
        .unwrap();
        assert!(
            matches!(s.read("a"), Err(MemoryError::Invalid(message)) if message.contains("size limit"))
        );
        assert_eq!(fs::read(path).unwrap(), original);
    }

    #[test]
    fn rollback_after_multiple_updates_preserves_history_and_retry() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let a = s.create("a", "first", refs(), ns(), "c").unwrap();
        let b = s
            .update("a", &a.revision, "second", refs(), ns(), "u1")
            .unwrap();
        let c = s
            .update("a", &b.revision, "third", refs(), ns(), "u2")
            .unwrap();
        CRASH_AT.with(|x| x.set(1));
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            s.update("a", &c.revision, "fourth", refs(), ns(), "u3")
        }));
        CRASH_AT.with(|x| x.set(u64::MAX));
        assert_eq!(s.read("a").unwrap(), c);
        assert_eq!(s.read_history("a", &a.revision).unwrap(), a);
        assert_eq!(s.read_history("a", &b.revision).unwrap(), b);
        assert_eq!(
            s.update("a", &c.revision, "fourth", refs(), ns(), "u3")
                .unwrap()
                .content,
            "fourth"
        );
        assert_eq!(s.list_history("a").unwrap().len(), 3);
    }
    #[test]
    fn scoped_correction_preserves_proposal_and_rejects_cross_scope_change() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let proposal = s
            .create(
                "storage",
                "September: PostgreSQL proposed",
                refs(),
                ns(),
                "proposal",
            )
            .unwrap();
        let mut foreign = ns();
        foreign.namespace = "other-project".into();
        assert!(matches!(
            s.update(
                "storage",
                &proposal.revision,
                "foreign decision",
                refs(),
                foreign,
                "foreign"
            ),
            Err(MemoryError::Invalid(_))
        ));
        let decision = s
            .update(
                "storage",
                &proposal.revision,
                "October: SQLite confirmed",
                refs(),
                ns(),
                "decision",
            )
            .unwrap();
        assert_eq!(decision.parent_revision, proposal.revision);
        assert_eq!(
            s.read_history("storage", &proposal.revision).unwrap(),
            proposal
        );
        assert_eq!(
            s.list_current(10, 4096).unwrap()[0].content,
            "October: SQLite confirmed"
        );
        assert_eq!(
            s.list_current(10, 4096).unwrap()[0].parent_revision,
            proposal.revision
        );
        assert!(matches!(
            s.update(
                "storage",
                &proposal.revision,
                "November: PostgreSQL speculation",
                refs(),
                ns(),
                "stale"
            ),
            Err(MemoryError::Conflict { .. })
        ));
        assert_eq!(s.read("storage").unwrap(), decision);
    }

    #[test]
    fn metadata_changes_revision_and_stale_update_conflicts() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let a = s.create("a", "body", refs(), ns(), "c").unwrap();
        let mut altered = ns();
        altered.attributes.insert("tag".into(), "new".into());
        let b = s
            .update("a", &a.revision, "body", refs(), altered, "u")
            .unwrap();
        assert_ne!(a.revision, b.revision);
        assert!(matches!(
            s.update("a", &a.revision, "overwrite", refs(), ns(), "v"),
            Err(MemoryError::Conflict { .. })
        ));
    }
    #[test]
    fn reversion_revision_is_unique_and_stale_writer_conflicts() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let a = s.create("a", "first", refs(), ns(), "c").unwrap();
        let b = s
            .update("a", &a.revision, "second", refs(), ns(), "u1")
            .unwrap();
        let reverted = s
            .update("a", &b.revision, "first", refs(), ns(), "u2")
            .unwrap();
        assert_ne!(a.revision, reverted.revision);
        assert!(matches!(
            s.update("a", &a.revision, "stale", refs(), ns(), "u3"),
            Err(MemoryError::Conflict { .. })
        ));
        assert_eq!(s.read("a").unwrap(), reverted);
    }
    #[test]
    fn removes_interrupted_content_temps_on_recovery_and_forget() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let temp = d.path().join("a.md.tmp-123-0");
        fs::write(&temp, "SECRET body").unwrap();
        s.create("a", "safe", refs(), ns(), "c").unwrap();
        assert!(!temp.exists());
        let temp = d.path().join("private.tmp-123-1");
        fs::write(&temp, "OTHER SECRET").unwrap();
        s.forget("a").unwrap();
        assert!(!temp.exists());
    }
    #[test]
    fn history_temps_are_reaped_without_following_symlinks() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let first = s.create("a", "first", refs(), ns(), "c").unwrap();
        s.update("a", &first.revision, "next", refs(), ns(), "u")
            .unwrap();
        let dir = d.path().join("history/a");
        let temp = dir.join(format!("{}.md.tmp-123-4", first.revision));
        fs::write(&temp, "partial").unwrap();
        let unrelated = dir.join("notes.tmp-other");
        fs::write(&unrelated, "keep").unwrap();
        s.list_history("a").unwrap();
        assert!(!temp.exists());
        assert!(unrelated.exists());
    }
    #[cfg(unix)]
    #[test]
    fn history_temp_symlink_is_not_reaped_or_followed() {
        use std::os::unix::fs::symlink;
        let d = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let first = s.create("a", "first", refs(), ns(), "c").unwrap();
        s.update("a", &first.revision, "next", refs(), ns(), "u")
            .unwrap();
        let target = outside.path().join("keep");
        fs::write(&target, "outside").unwrap();
        let link = d
            .path()
            .join(format!("history/a/{}.md.tmp-123-4", first.revision));
        symlink(&target, &link).unwrap();
        assert!(matches!(s.list_history("a"), Err(MemoryError::Invalid(_))));
        assert!(link.exists());
        assert_eq!(fs::read_to_string(target).unwrap(), "outside");
    }

    #[test]
    fn abandoned_update_keeps_prior_revision_and_drops_provisional_lineage() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let first = s.create("a", "first", refs(), ns(), "c").unwrap();
        let mut source = refs().remove(0);
        source.event = Some(event_ref());
        s.stage(Journal {
            op: "update".into(),
            id: "a".into(),
            old_revision: Some(first.revision.clone()),
            new_revision: Some("f".repeat(64)),
            request_key: Some("u".into()),
            request_digest: Some("digest".into()),
            provisional_dependencies: MemoryStore::event_dependencies("a", &[source]),
        })
        .unwrap();
        assert_eq!(s.read("a").unwrap(), first);
        let state = s.read_state().unwrap();
        assert!(state.event_dependencies.is_empty());
        assert_eq!(state.memories["a"].revision, first.revision);
        assert!(!s.history_path("a", &first.revision).unwrap().exists());
    }
    #[test]
    fn published_staged_update_recovers_provisional_lineage() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("events.jsonl");
        let archive = EventArchive::open(&path).unwrap();
        let mut event: serde_json::Value =
            serde_json::from_str(include_str!("../schemas/event-v1.example.json")).unwrap();
        let reference = event_ref();
        event["namespace"] = serde_json::json!(reference.namespace);
        event["source_id"] = serde_json::json!(reference.source_id);
        event["event_id"] = serde_json::json!(reference.event_id);
        event["revision"] = serde_json::json!(reference.revision);
        event["scope"]["id"] = "work".into();
        archive
            .append(serde_json::from_value(event).unwrap())
            .unwrap();
        let first = MemoryStore::with_event_archive(&archive, "work", |s| {
            s.create("a", "first", refs(), ns(), "c")
        })
        .unwrap();
        let mut source = refs().remove(0);
        source.event = Some(reference);
        CRASH_AT.with(|at| at.set(2));
        let interrupted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            MemoryStore::with_event_archive(&archive, "work", |s| {
                s.update(
                    "a",
                    &first.revision,
                    "next",
                    vec![source.clone()],
                    ns(),
                    "u",
                )
            })
        }));
        CRASH_AT.with(|at| at.set(u64::MAX));
        assert!(interrupted.is_err());
        let reopened = EventArchive::open(path).unwrap();
        MemoryStore::with_event_archive(&reopened, "work", |s| {
            let recovered = s.read("a")?;
            assert_eq!(recovered.content, "next");
            assert_eq!(recovered.sources, vec![source]);
            assert_eq!(s.read_history("a", &first.revision)?, first);
            Ok(())
        })
        .unwrap();
    }
    #[test]
    fn current_discovery_filters_orders_bounds_and_returns_stable_metadata() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let z = s
            .create("z-secret-id", "alpha beta", refs(), ns(), "k1")
            .unwrap();
        let a = s
            .create("a-private-id", "alpha alpha", refs(), ns(), "k2")
            .unwrap();
        s.create("other", "unrelated", refs(), ns(), "k3").unwrap();
        let found = s.search_current("ALPHA", 2, 4096).unwrap();
        assert_eq!(
            found.iter().map(|m| m.content.as_str()).collect::<Vec<_>>(),
            vec!["alpha alpha", "alpha beta"]
        );
        assert_eq!(found[0].id, a.id);
        assert_eq!(found[0].revision, a.revision);
        assert_eq!(found[0].sources, a.sources);
        assert_eq!(found[0].freshness, MemoryFreshness::NeedsReview);
        assert_eq!(found[0].sources, refs());
        assert_eq!(found[0].recall, a.recall);
        assert_eq!(found[1].id, z.id);
        let serialized = serde_json::to_string(&found).unwrap();
        assert!(!serialized.contains(&d.path().to_string_lossy().to_string()));
        assert!(s.list_current(1, 5).unwrap().is_empty());
        assert!(s.search_current("alpha", 10, 3).unwrap().is_empty());
    }

    #[test]
    fn current_discovery_ignores_forgotten_and_rejects_tampering() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        let a = s
            .create(
                "forgotten-private-id",
                "hidden searchable text",
                refs(),
                ns(),
                "k1",
            )
            .unwrap();
        s.create(
            "live-private-id",
            "visible searchable text",
            refs(),
            ns(),
            "k2",
        )
        .unwrap();
        s.forget(&a.id).unwrap();
        let found = s.search_current("searchable", 10, 1024).unwrap();
        assert_eq!(
            found.iter().map(|m| m.content.as_str()).collect::<Vec<_>>(),
            vec!["visible searchable text"]
        );
        assert_eq!(found[0].id, "live-private-id");
        let live = s.read("live-private-id").unwrap();
        let mut changed = live.clone();
        changed.content = "forged searchable text".into();
        fs::write(d.path().join("live-private-id.md"), render(&changed)).unwrap();
        assert!(matches!(
            s.list_current(10, 1024),
            Err(MemoryError::Invalid(_)) | Err(MemoryError::Conflict { .. })
        ));
    }

    #[test]
    fn current_discovery_caps_result_count_and_bytes() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        for i in 0..3 {
            s.create(&format!("m{i}"), "same", refs(), ns(), &format!("k{i}"))
                .unwrap();
        }
        let full_size = serde_json::to_vec(&s.list_current(1000, 1024).unwrap()[0])
            .unwrap()
            .len();
        assert!(s.list_current(1000, full_size + 1).unwrap().is_empty());
        assert_eq!(s.list_current(1000, full_size + 2).unwrap().len(), 1);
        assert_eq!(s.list_current(1000, full_size * 2 + 2).unwrap().len(), 1);
        let budget = full_size * 2 + 3;
        let (results, truncated) = s.list_current_with_omissions(1000, budget, None).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(serde_json::to_vec(&results).unwrap().len(), budget);
        assert!(truncated);
        assert!(matches!(
            s.search_current(&"x".repeat(MAX_DISCOVERY_QUERY_BYTES + 1), 1, 1),
            Err(MemoryError::Invalid(_))
        ));
    }
    #[test]
    fn current_discovery_rejects_scans_over_work_bound() {
        let d = tempfile::tempdir().unwrap();
        let s = MemoryStore::new(d.path());
        for i in 0..=MAX_DISCOVERY_SCAN_COUNT {
            s.create(&format!("m{i}"), "same", refs(), ns(), &format!("k{i}"))
                .unwrap();
        }
        assert!(matches!(
            s.list_current(1, 1024),
            Err(MemoryError::DiscoveryBoundsExceeded)
        ));
    }
    #[test]
    fn idempotency_hash_ignores_map_insertion_order() {
        let mut a = HashMap::new();
        a.insert("a".to_owned(), serde_json::json!(1));
        a.insert("b".to_owned(), serde_json::json!(2));
        let mut b = HashMap::new();
        b.insert("b".to_owned(), serde_json::json!(2));
        b.insert("a".to_owned(), serde_json::json!(1));
        assert_eq!(request_digest(&a).unwrap(), request_digest(&b).unwrap());
    }
    #[test]
    fn scoped_memory_preserves_typed_lineage_across_revisions() {
        use crate::archive::EventArchive;
        let d = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(d.path().join("events.jsonl")).unwrap();
        let mut value: serde_json::Value =
            serde_json::from_str(include_str!("../schemas/event-v1.example.json")).unwrap();
        value["namespace"] = "ns".into();
        value["source_id"] = "source-1".into();
        value["event_id"] = "event-1".into();
        value["revision"] = 1.into();
        value["scope"]["id"] = "work".into();
        archive
            .append(serde_json::from_value(value).unwrap())
            .unwrap();
        MemoryStore::with_event_archive(&archive, "work", |store| {
            let mut cited = refs().remove(0);
            cited.event = Some(event_ref());
            let first = store
                .create("lineage", "one", vec![cited], ns(), "one")
                .unwrap();
            let second = store
                .update("lineage", &first.revision, "two", refs(), ns(), "two")
                .unwrap();
            assert_eq!(
                store.read_history("lineage", &first.revision).unwrap(),
                first
            );
            assert_eq!(store.read("lineage").unwrap(), second);
            Ok(())
        })
        .unwrap();
        let raw = MemoryStore::new(d.path().join("managed/work"));
        assert!(
            matches!(raw.read("lineage"), Err(MemoryError::Invalid(message)) if message.contains("typed event references are unavailable"))
        );
    }
    #[test]
    fn scoped_event_erasure_removes_lineage_and_preserves_other_memories() {
        let d = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(d.path().join("events.jsonl")).unwrap();
        let mut value: serde_json::Value =
            serde_json::from_str(include_str!("../schemas/event-v1.example.json")).unwrap();
        value["namespace"] = "ns".into();
        value["source_id"] = "source-1".into();
        value["event_id"] = "event-1".into();
        value["revision"] = 1.into();
        value["scope"]["id"] = "work".into();
        archive
            .append(serde_json::from_value(value).unwrap())
            .unwrap();
        MemoryStore::with_event_archive(&archive, "work", |store| {
            let mut citation = refs().remove(0);
            citation.event = Some(event_ref());
            store.create("derived", "secret", vec![citation], ns(), "create")?;
            store.create("unrelated", "keep", refs(), ns(), "other")?;
            Ok(())
        })
        .unwrap();
        assert!(
            !erase_event_and_derivatives(&archive, "other", "ns", "source-1", "event-1").unwrap()
        );
        assert!(
            erase_event_and_derivatives(&archive, "work", "ns", "source-1", "event-1").unwrap()
        );
        assert!(!d.path().join("managed/work/derived.md").exists());
        let reopened = MemoryStore::new(d.path().join("managed/work"));
        assert!(matches!(
            reopened.read("derived"),
            Err(MemoryError::Forgotten)
        ));
        assert_eq!(reopened.read("unrelated").unwrap().content, "keep");
        assert!(
            erase_event_and_derivatives(&archive, "work", "ns", "source-1", "event-1").unwrap()
        );
    }

    #[test]
    fn erasing_one_event_leaves_an_unrelated_published_update_for_recovery() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.jsonl");
        let archive = EventArchive::open(&path).unwrap();
        let erased = event_ref();
        let retained = EventReference {
            event_id: "retained".into(),
            ..erased.clone()
        };
        for reference in [&erased, &retained] {
            let mut value: serde_json::Value =
                serde_json::from_str(include_str!("../schemas/event-v1.example.json")).unwrap();
            value["namespace"] = serde_json::json!(reference.namespace);
            value["source_id"] = serde_json::json!(reference.source_id);
            value["event_id"] = serde_json::json!(reference.event_id);
            value["revision"] = reference.revision.into();
            value["scope"]["id"] = "work".into();
            archive
                .append(serde_json::from_value(value).unwrap())
                .unwrap();
        }
        let citation = |event| {
            let mut source = refs().remove(0);
            source.event = Some(event);
            vec![source]
        };
        let original = MemoryStore::with_event_archive(&archive, "work", |store| {
            store.create(
                "derived",
                "erase me",
                citation(erased.clone()),
                ns(),
                "derive",
            )?;
            store.create("unrelated", "previous", refs(), ns(), "create")
        })
        .unwrap();
        let update = |store: &MemoryStore<'_>| {
            store.update(
                "unrelated",
                &original.revision,
                "keep me",
                citation(retained.clone()),
                ns(),
                "update",
            )
        };
        CRASH_AT.with(|at| at.set(2));
        let interrupted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            MemoryStore::with_event_archive(&archive, "work", update)
        }));
        CRASH_AT.with(|at| at.set(u64::MAX));
        assert!(interrupted.is_err());
        let archive = EventArchive::open(path).unwrap();
        assert!(erase_event_and_derivatives(
            &archive,
            "work",
            &erased.namespace,
            &erased.source_id,
            &erased.event_id
        )
        .unwrap());
        let store = MemoryStore::new(dir.path().join("managed/work"));
        assert!(store.journal_path().unwrap().exists());
        assert!(store.read_state().unwrap().event_dependencies.is_empty());
        MemoryStore::with_event_archive(&archive, "work", |store| {
            assert_eq!(store.read("derived"), Err(MemoryError::Forgotten));
            let recovered = store.read("unrelated")?;
            assert_eq!(recovered.content, "keep me");
            assert_eq!(
                store.read_history("unrelated", &original.revision)?,
                original
            );
            assert_eq!(update(store)?, recovered);
            Ok(())
        })
        .unwrap();
    }
    #[test]
    fn erases_typed_create_published_before_record_and_retries_pending_cleanup() {
        use crate::archive::EventArchive;
        let d = tempfile::tempdir().unwrap();
        let archive_path = d.path().join("events.jsonl");
        let archive = EventArchive::open(&archive_path).unwrap();
        let mut value: serde_json::Value =
            serde_json::from_str(include_str!("../schemas/event-v1.example.json")).unwrap();
        value["namespace"] = "ns".into();
        value["source_id"] = "source-1".into();
        value["event_id"] = "event-1".into();
        value["revision"] = 1.into();
        value["scope"]["id"] = "work".into();
        archive
            .append(serde_json::from_value(value).unwrap())
            .unwrap();
        CRASH_AT.with(|at| at.set(2));
        let crashed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = MemoryStore::with_event_archive(&archive, "work", |store| {
                let mut citation = refs().remove(0);
                citation.event = Some(event_ref());
                store.create(
                    "interrupted",
                    "secret payload",
                    vec![citation],
                    ns(),
                    "create",
                )?;
                Ok(())
            });
        }));
        CRASH_AT.with(|at| at.set(u64::MAX));
        assert!(crashed.is_err());
        drop(archive);
        let archive = EventArchive::open(&archive_path).unwrap();
        let managed = d.path().join("managed/work");
        let interrupted = managed.join("interrupted.md");
        assert!(fs::read_to_string(&interrupted)
            .unwrap()
            .contains("secret payload"));
        assert!(
            erase_event_and_derivatives(&archive, "work", "ns", "source-1", "event-1").unwrap()
        );
        let reopened = MemoryStore::new(&managed);
        assert!(matches!(
            reopened.read("interrupted"),
            Err(MemoryError::Forgotten)
        ));
        assert!(!interrupted.exists());
        assert!(!managed.join("history/interrupted").exists());
        let mut citation = refs().remove(0);
        citation.event = Some(event_ref());
        assert!(matches!(
            MemoryStore::with_event_archive(&archive, "work", |store| store.create(
                "interrupted",
                "secret payload",
                vec![citation],
                ns(),
                "replay"
            )),
            Err(MemoryError::Invalid(message)) if message.contains("event reference is unavailable")
        ));
        assert_eq!(
            reopened.create("interrupted", "replay", refs(), ns(), "plain-replay"),
            Err(MemoryError::Forgotten)
        );
    }

    #[test]
    fn retries_failed_event_cleanup_after_dependencies_are_removed() {
        use crate::archive::EventArchive;
        let d = tempfile::tempdir().unwrap();
        let archive_path = d.path().join("events.jsonl");
        let archive = EventArchive::open(&archive_path).unwrap();
        let mut value: serde_json::Value =
            serde_json::from_str(include_str!("../schemas/event-v1.example.json")).unwrap();
        value["namespace"] = "ns".into();
        value["source_id"] = "source-1".into();
        value["event_id"] = "event-1".into();
        value["revision"] = 1.into();
        value["scope"]["id"] = "work".into();
        archive
            .append(serde_json::from_value(value).unwrap())
            .unwrap();
        MemoryStore::with_event_archive(&archive, "work", |store| {
            let mut citation = refs().remove(0);
            citation.event = Some(event_ref());
            store.create("derived", "secret", vec![citation], ns(), "create")?;
            store.create("unrelated", "keep", refs(), ns(), "other")?;
            Ok(())
        })
        .unwrap();
        let managed = d.path().join("managed/work");
        let path = managed.join("derived.md");
        let original = fs::read(&path).unwrap();
        fs::write(&path, b"human edit").unwrap();
        assert!(
            erase_event_and_derivatives(&archive, "work", "ns", "source-1", "event-1").is_err()
        );
        fs::write(&path, original).unwrap();
        assert!(
            erase_event_and_derivatives(&archive, "work", "ns", "source-1", "event-1").unwrap()
        );
        let reopened = MemoryStore::new(&managed);
        assert_eq!(reopened.read("unrelated").unwrap().content, "keep");
        assert!(matches!(
            reopened.read("derived"),
            Err(MemoryError::Forgotten)
        ));
    }
}
