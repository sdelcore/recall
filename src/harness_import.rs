use crate::adapters::{claude, claude_events, hermes, hermes_events, omp};
use crate::archive::{EventArchive, Outcome as ArchiveOutcome, Receipt};
use crate::contracts::EventV1;
use crate::ingest::ImportPolicy;
use serde::Serialize;
use std::fs::File;
use std::io::Read;
use std::path::Path;

const BATCH_EVENTS: usize = 128;
const BATCH_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceFormat {
    Omp,
    Claude,
    Hermes,
}
impl std::str::FromStr for SourceFormat {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "omp" => Ok(Self::Omp),
            "claude" => Ok(Self::Claude),
            "hermes" => Ok(Self::Hermes),
            _ => Err(format!(
                "unsupported source format {value:?}; expected omp, claude, or hermes"
            )),
        }
    }
}

#[derive(Debug)]
pub enum ImportError {
    Io(std::io::Error),
    Parse(String),
    Normalize(String),
    Archive(crate::archive::ArchiveError),
    ArchivePartial {
        error: crate::archive::ArchiveError,
        outcomes: Vec<SourceOutcome>,
    },
    Unsupported(String),
}
impl std::fmt::Display for ImportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "source I/O: {e}"),
            Self::Parse(e) => write!(f, "source parse: {e}"),
            Self::Normalize(e) => write!(f, "source normalization: {e}"),
            Self::Archive(e) => write!(f, "archive: {e}"),
            Self::ArchivePartial { error, .. } => write!(
                f,
                "archive append failed; earlier records in this import may have committed: {error}"
            ),
            Self::Unsupported(e) => write!(f, "unsupported source data: {e}"),
        }
    }
}
impl std::error::Error for ImportError {}
impl From<std::io::Error> for ImportError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SourceOutcome {
    pub record: usize,
    pub outcome: String,
    pub error: Option<String>,
    pub receipt: Option<Receipt>,
}

/// Read-only import of one explicitly selected transcript/database into the authorized archive scope.
pub fn import_path(
    path: impl AsRef<Path>,
    format: SourceFormat,
    archive: &EventArchive,
    policy: &ImportPolicy,
    ingested_at: &str,
) -> Result<Vec<SourceOutcome>, ImportError> {
    import_path_inner(path, format, archive, policy, ingested_at, None)
}

pub fn import_path_with_capture(
    path: impl AsRef<Path>,
    format: SourceFormat,
    archive: &EventArchive,
    policy: &ImportPolicy,
    ingested_at: &str,
    capture: &crate::capture::CapturePolicy,
    tool: &str,
) -> Result<Vec<SourceOutcome>, ImportError> {
    import_path_inner(
        path,
        format,
        archive,
        policy,
        ingested_at,
        Some((capture, tool)),
    )
}

fn open_transcript(path: &Path) -> Result<File, ImportError> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(rustix::fs::OFlags::NONBLOCK.bits() as i32);
    }
    let file = options.open(path)?;
    if !file.metadata()?.is_file() {
        return Err(ImportError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "harness transcript must be a regular file",
        )));
    }
    Ok(file)
}
fn read_transcript(path: &Path) -> Result<Vec<u8>, ImportError> {
    let mut bytes = Vec::new();
    open_transcript(path)?
        .take((crate::ingest::MAX_BATCH_BYTES + 1) as u64)
        .read_to_end(&mut bytes)?;
    if bytes.len() > crate::ingest::MAX_BATCH_BYTES {
        return Err(ImportError::Parse(
            "harness transcript exceeds maximum batch size".into(),
        ));
    }
    Ok(bytes)
}

/// Parse a selected harness source and normalize it into events without writing to the archive.
/// The same validation and adapters back both durable spool staging and direct imports.
pub fn normalize_path(
    path: impl AsRef<Path>,
    format: SourceFormat,
    policy: &ImportPolicy,
    ingested_at: &str,
) -> Result<Vec<EventV1>, ImportError> {
    let path = path.as_ref();
    match format {
        SourceFormat::Omp => {
            let session = omp::parse(read_transcript(path)?.as_slice())
                .map_err(|e| ImportError::Parse(e.to_string()))?;
            omp::to_events(
                &session,
                &policy.namespace,
                &policy.source_id,
                &policy.collection_id,
                ingested_at,
            )
            .map_err(|e| ImportError::Normalize(e.to_string()))
        }
        SourceFormat::Claude => {
            let session = claude::parse(read_transcript(path)?.as_slice())
                .map_err(|e| ImportError::Parse(e.to_string()))?;
            claude_events::to_events(
                &session,
                &policy.namespace,
                &policy.source_id,
                &policy.collection_id,
                ingested_at,
            )
            .map_err(|e| ImportError::Normalize(e.to_string()))
        }
        SourceFormat::Hermes => {
            let sessions =
                hermes::read_sessions(path).map_err(|e| ImportError::Parse(e.to_string()))?;
            Ok(sessions
                .iter()
                .flat_map(|session| {
                    hermes_events::to_events(
                        session,
                        &policy.namespace,
                        &policy.source_id,
                        &policy.collection_id,
                        ingested_at,
                    )
                })
                .collect())
        }
    }
}

fn import_path_inner(
    path: impl AsRef<Path>,
    format: SourceFormat,
    archive: &EventArchive,
    policy: &ImportPolicy,
    ingested_at: &str,
    capture: Option<(&crate::capture::CapturePolicy, &str)>,
) -> Result<Vec<SourceOutcome>, ImportError> {
    append_batches(
        normalize_path(path, format, policy, ingested_at)?,
        archive,
        policy,
        capture,
    )
}

fn append_batches(
    events: Vec<EventV1>,
    archive: &EventArchive,
    policy: &ImportPolicy,
    capture: Option<(&crate::capture::CapturePolicy, &str)>,
) -> Result<Vec<SourceOutcome>, ImportError> {
    let mut results = Vec::with_capacity(events.len());
    let mut batch = Vec::with_capacity(BATCH_EVENTS);
    let mut bytes = 0usize;
    for (index, event) in events.into_iter().enumerate() {
        if event.namespace != policy.namespace
            || event.source_id != policy.source_id
            || event.scope.kind != crate::contracts::ScopeKind::Collection
            || event
                .scope
                .extensions
                .get("id")
                .and_then(serde_json::Value::as_str)
                != Some(policy.collection_id.as_str())
        {
            results.push(SourceOutcome {
                record: index + 1,
                outcome: "rejected".into(),
                error: Some("normalizer produced event outside authorized scope".into()),
                receipt: None,
            });
            continue;
        }
        let event = if let Some((capture, tool)) = capture {
            match capture.apply(&event, tool) {
                crate::capture::CaptureDecision::Captured(event) => event,
                crate::capture::CaptureDecision::Disabled { source } => {
                    results.push(SourceOutcome {
                        record: index + 1,
                        outcome: "rejected".into(),
                        error: Some(format!("capture source {source:?} is not allowed")),
                        receipt: None,
                    });
                    continue;
                }
                crate::capture::CaptureDecision::ToolNotAllowed { tool } => {
                    results.push(SourceOutcome {
                        record: index + 1,
                        outcome: "rejected".into(),
                        error: Some(format!("capture tool {tool:?} is not allowed")),
                        receipt: None,
                    });
                    continue;
                }
            }
        } else {
            event
        };
        let size = serde_json::to_vec(&event)
            .map_err(|e| ImportError::Normalize(e.to_string()))?
            .len();
        if size > crate::archive::ARCHIVE_PAGE_BYTES {
            results.push(SourceOutcome {
                record: index + 1,
                outcome: "rejected".into(),
                error: Some("record exceeds archive discovery page limit".into()),
                receipt: None,
            });
            continue;
        }
        if batch.len() == BATCH_EVENTS || bytes + size > BATCH_BYTES {
            append_batch(&mut batch, archive, &mut results)?;
            bytes = 0;
        }
        bytes += size;
        batch.push((index + 1, event));
    }
    append_batch(&mut batch, archive, &mut results)?;
    results.sort_by_key(|r| r.record);
    Ok(results)
}
fn append_batch(
    batch: &mut Vec<(usize, EventV1)>,
    archive: &EventArchive,
    results: &mut Vec<SourceOutcome>,
) -> Result<(), ImportError> {
    for (record, event) in batch.drain(..) {
        match archive.append_with_receipt(event) {
            Ok((ArchiveOutcome::Appended, receipt)) => results.push(SourceOutcome {
                record,
                outcome: "accepted".into(),
                error: None,
                receipt,
            }),
            Ok((ArchiveOutcome::Duplicate, receipt)) => results.push(SourceOutcome {
                record,
                outcome: "duplicate".into(),
                error: None,
                receipt,
            }),
            Ok((ArchiveOutcome::Suppressed, _)) => results.push(SourceOutcome {
                record,
                outcome: "suppressed".into(),
                error: None,
                receipt: None,
            }),
            Err(crate::archive::ArchiveError::Conflict) => results.push(SourceOutcome {
                record,
                outcome: "conflict".into(),
                error: Some("event revision conflicts with retained payload".into()),
                receipt: None,
            }),
            Err(error) => {
                results.retain(|outcome| outcome.record < record);
                results.sort_by_key(|outcome| outcome.record);
                return Err(ImportError::ArchivePartial {
                    error,
                    outcomes: std::mem::take(results),
                });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    fn fixture(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name)
    }
    fn sandbox() -> (PathBuf, EventArchive, ImportPolicy) {
        let path = std::env::temp_dir().join(format!(
            "recall-harness-import-{}-{}.jsonl",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let archive = EventArchive::open(&path).unwrap();
        let policy = ImportPolicy {
            namespace: "test".into(),
            source_id: "source".into(),
            collection_id: "collection".into(),
            collection_name: Some("collection".into()),
        };
        (path, archive, policy)
    }
    #[test]
    fn claude_expansion_failure_leaves_archive_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("source.jsonl");
        let parts: Vec<_> = (0..200).map(|n| serde_json::json!({"type":"tool_use","id":format!("tool-{n}"),"input":{"text":"x".repeat(500)}})).collect();
        let expanded = serde_json::json!({"type":"assistant","uuid":"message","sessionId":"session","message":{"content":parts}});
        std::fs::write(
            &path,
            format!(
                "{}\n{expanded}\n",
                std::fs::read_to_string(fixture("claude-subagent.jsonl"))
                    .unwrap()
                    .trim_end()
            ),
        )
        .unwrap();
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        let policy = ImportPolicy {
            namespace: "test".into(),
            source_id: "source".into(),
            collection_id: "collection".into(),
            collection_name: None,
        };
        assert!(
            matches!(import_path(&path, SourceFormat::Claude, &archive, &policy, "2026-12-02T00:00:00Z"), Err(ImportError::Parse(message)) if message.contains("expands beyond"))
        );
        assert!(archive
            .discover("collection", None, None, None, None)
            .unwrap()
            .events
            .is_empty());
    }

    #[test]
    fn oversized_transcripts_never_publish_a_valid_prefix() {
        use std::io::Write;
        for (format, fixture_name) in [
            (SourceFormat::Omp, "omp-branch.jsonl"),
            (SourceFormat::Claude, "claude-subagent.jsonl"),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("source.jsonl");
            let mut file = File::create(&path).unwrap();
            file.write_all(&std::fs::read(fixture(fixture_name)).unwrap())
                .unwrap();
            file.set_len(crate::ingest::MAX_BATCH_BYTES as u64 + 1)
                .unwrap();
            drop(file);
            let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
            let policy = ImportPolicy {
                namespace: "test".into(),
                source_id: "source".into(),
                collection_id: "collection".into(),
                collection_name: None,
            };
            assert!(
                matches!(import_path(&path, format, &archive, &policy, "2026-12-02T00:00:00Z"), Err(ImportError::Parse(message)) if message.contains("maximum batch size"))
            );
            assert!(archive
                .discover("collection", None, None, None, None)
                .unwrap()
                .events
                .is_empty());
        }
    }

    #[test]
    fn normalization_matches_events_accepted_by_import_for_each_format() {
        let policy = ImportPolicy {
            namespace: "test".into(),
            source_id: "source".into(),
            collection_id: "collection".into(),
            collection_name: None,
        };
        let ingested_at = "2026-12-02T00:00:00Z";
        for (path, format) in [
            (fixture("omp-branch.jsonl"), SourceFormat::Omp),
            (fixture("claude-subagent.jsonl"), SourceFormat::Claude),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let archive = EventArchive::open(dir.path().join("archive")).unwrap();
            let normalized = normalize_path(&path, format, &policy, ingested_at).unwrap();
            let outcomes = import_path(&path, format, &archive, &policy, ingested_at).unwrap();
            let imported = outcomes
                .iter()
                .map(|outcome| {
                    let receipt = outcome.receipt.as_ref().unwrap();
                    archive
                        .get(
                            &receipt.identity.0,
                            &receipt.identity.1,
                            &receipt.identity.2,
                            receipt.identity.3,
                        )
                        .unwrap()
                        .unwrap()
                })
                .collect::<Vec<_>>();
            assert_eq!(normalized, imported);
        }
    }

    #[test]
    fn normalization_preserves_hermes_parse_errors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("not-a-hermes-database");
        std::fs::write(&path, "invalid").unwrap();
        let policy = ImportPolicy {
            namespace: "test".into(),
            source_id: "source".into(),
            collection_id: "collection".into(),
            collection_name: None,
        };
        assert!(matches!(
            normalize_path(path, SourceFormat::Hermes, &policy, "2026-12-02T00:00:00Z"),
            Err(ImportError::Parse(_))
        ));
    }
    #[test]
    fn hermes_import_accepts_profile_directory_and_rejects_missing_state_db() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("state.db");
        let conn = rusqlite::Connection::open(&db).unwrap();
        conn.execute_batch("CREATE TABLE sessions (id TEXT, source TEXT, title TEXT, parent_session_id TEXT, started_at REAL); CREATE TABLE messages (id INTEGER, session_id TEXT, role TEXT, content TEXT, timestamp REAL); INSERT INTO sessions VALUES ('profile-session','cli','profile',NULL,1); INSERT INTO messages VALUES (1,'profile-session','user','profile directory import',2);").unwrap();
        drop(conn);

        let archive = EventArchive::open(dir.path().join("archive")).unwrap();
        let policy = ImportPolicy {
            namespace: "test".into(),
            source_id: "source".into(),
            collection_id: "collection".into(),
            collection_name: None,
        };
        let events = normalize_path(
            dir.path(),
            SourceFormat::Hermes,
            &policy,
            "2026-12-02T00:00:00Z",
        )
        .unwrap();
        assert_eq!(events.len(), 1);
        assert!(events[0]
            .content
            .value
            .to_string()
            .contains("profile directory import"));
        drop(archive);

        let empty = tempfile::tempdir().unwrap();
        assert!(matches!(
            normalize_path(
                empty.path(),
                SourceFormat::Hermes,
                &policy,
                "2026-12-02T00:00:00Z"
            ),
            Err(ImportError::Parse(_))
        ));
    }

    #[test]
    fn imports_omp_and_preserves_source() {
        let source = fixture("omp-branch.jsonl");
        let before = std::fs::read(&source).unwrap();
        let (ap, archive, policy) = sandbox();
        let outcomes = import_path(
            &source,
            SourceFormat::Omp,
            &archive,
            &policy,
            "2026-12-02T00:00:00Z",
        )
        .unwrap();
        assert!(!outcomes.is_empty());
        assert!(outcomes.iter().all(|o| o.outcome == "accepted"));
        assert_eq!(std::fs::read(&source).unwrap(), before);
        drop(archive);
        let _ = std::fs::remove_file(ap);
    }
    #[test]
    fn hermes_generation_fixture_preserves_active_and_compacted_messages() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("hermes.db");
        let conn = rusqlite::Connection::open(&db).unwrap();
        conn.execute_batch("CREATE TABLE sessions (id TEXT, source TEXT, title TEXT, parent_session_id TEXT, started_at TEXT); CREATE TABLE messages (id INTEGER, session_id TEXT, role TEXT, content TEXT, timestamp REAL, active INTEGER, compacted INTEGER);").unwrap();
        conn.execute("INSERT INTO sessions VALUES ('generation-session','hermes','fixture',NULL,'2026-12-02T10:02:00Z')", []).unwrap();
        let fixture = std::fs::read_to_string(fixture("hermes-generations.jsonl")).unwrap();
        for (index, line) in fixture.lines().skip(1).enumerate() {
            let row: serde_json::Value = serde_json::from_str(line).unwrap();
            let timestamp = chrono::DateTime::parse_from_rfc3339(row["timestamp"].as_str().unwrap())
                .unwrap()
                .timestamp() as f64;
            conn.execute(
                "INSERT INTO messages VALUES (?1,'generation-session',?2,?3,?4,?5,?6)",
                rusqlite::params![
                    index as i64 + 1,
                    row["role"].as_str().unwrap(),
                    row["content"].as_str(),
                    timestamp,
                    row["active"].as_i64(),
                    row["compacted"].as_i64()
                ],
            )
            .unwrap();
        }
        drop(conn);
        let archive = EventArchive::open(dir.path().join("archive")).unwrap();
        let policy = ImportPolicy {
            namespace: "test".into(),
            source_id: "source".into(),
            collection_id: "collection".into(),
            collection_name: None,
        };
        let first = import_path(
            &db,
            SourceFormat::Hermes,
            &archive,
            &policy,
            "2026-12-02T00:00:00Z",
        )
        .unwrap();
        assert_eq!(first.len(), 4);
        assert!(first.iter().all(|outcome| outcome.outcome == "accepted"));
        let events = archive
            .discover("collection", None, None, None, None)
            .unwrap()
            .events;
        assert_eq!(events.len(), 4);
        assert_eq!(
            events
                .iter()
                .filter(|event| event.metadata["compacted"] == true)
                .count(),
            2
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| event.metadata["active"] == true)
                .count(),
            2
        );
        let retry = import_path(
            &db,
            SourceFormat::Hermes,
            &archive,
            &policy,
            "2026-12-03T00:00:00Z",
        )
        .unwrap();
        assert!(retry.iter().all(|outcome| outcome.outcome == "duplicate"));
        let conn = rusqlite::Connection::open(&db).unwrap();
        conn.execute("UPDATE messages SET active=0, compacted=1 WHERE id=3", [])
            .unwrap();
        conn.execute(
            "INSERT INTO messages VALUES (5,'generation-session','assistant','New answer',?1,1,0)",
            [chrono::DateTime::parse_from_rfc3339("2026-12-02T10:02:05Z")
                .unwrap()
                .timestamp()],
        )
        .unwrap();
        drop(conn);
        let updated = import_path(
            &db,
            SourceFormat::Hermes,
            &archive,
            &policy,
            "2026-12-04T00:00:00Z",
        )
        .unwrap();
        assert_eq!(
            updated
                .iter()
                .filter(|outcome| outcome.outcome == "accepted")
                .count(),
            2
        );
        assert_eq!(
            updated
                .iter()
                .filter(|outcome| outcome.outcome == "duplicate")
                .count(),
            3
        );
        let old = &first[2].receipt.as_ref().unwrap().identity;
        let new = &updated[2].receipt.as_ref().unwrap().identity;
        assert_eq!(old.2, new.2);
        assert_ne!(old.3, new.3);
        let before = archive.get(&old.0, &old.1, &old.2, old.3).unwrap().unwrap();
        let after = archive.get(&new.0, &new.1, &new.2, new.3).unwrap().unwrap();
        assert_eq!(before.metadata["active"], true);
        assert_eq!(after.metadata["compacted"], true);
    }

    #[test]
    fn oversized_record_is_rejected_without_losing_other_outcomes() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("archive")).unwrap();
        let policy = ImportPolicy {
            namespace: "test".into(),
            source_id: "source".into(),
            collection_id: "collection".into(),
            collection_name: None,
        };
        let make_event = |id: &str, body: String| {
            let mut value: serde_json::Value =
                serde_json::from_str(include_str!("../schemas/event-v1.example.json")).unwrap();
            value["namespace"] = "test".into();
            value["source_id"] = "source".into();
            value["event_id"] = id.into();
            value["scope"]["id"] = "collection".into();
            value["content"]["value"] = body.into();
            serde_json::from_value::<EventV1>(value).unwrap()
        };
        let outcomes = append_batches(
            vec![
                make_event("large", "x".repeat(crate::archive::ARCHIVE_PAGE_BYTES)),
                make_event("small", "ok".into()),
            ],
            &archive,
            &policy,
            None,
        )
        .unwrap();
        assert_eq!(outcomes[0].outcome, "rejected");
        assert!(outcomes[0].receipt.is_none());
        assert_eq!(outcomes[1].outcome, "accepted");
        assert!(archive.get("test", "source", "small", 1).unwrap().is_some());
    }

    #[test]
    fn claude_rewrite_preserves_prior_revision_and_retries_idempotently() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("session.jsonl");
        let original = std::fs::read_to_string(fixture("claude-subagent.jsonl")).unwrap();
        std::fs::write(&source, &original).unwrap();
        let archive = EventArchive::open(dir.path().join("archive")).unwrap();
        let policy = ImportPolicy {
            namespace: "test".into(),
            source_id: "source".into(),
            collection_id: "collection".into(),
            collection_name: None,
        };
        let first = import_path(
            &source,
            SourceFormat::Claude,
            &archive,
            &policy,
            "2026-12-02T00:00:00Z",
        )
        .unwrap();
        let retry = import_path(
            &source,
            SourceFormat::Claude,
            &archive,
            &policy,
            "2026-12-03T00:00:00Z",
        )
        .unwrap();
        assert!(retry.iter().all(|outcome| outcome.outcome == "duplicate"));
        std::fs::write(
            &source,
            original.replace("Review the sample module.", "Review the revised module."),
        )
        .unwrap();
        let revised = import_path(
            &source,
            SourceFormat::Claude,
            &archive,
            &policy,
            "2026-12-03T00:00:00Z",
        )
        .unwrap();
        assert_eq!(revised[0].outcome, "accepted");
        let old = &first[0].receipt.as_ref().unwrap().identity;
        let new = &revised[0].receipt.as_ref().unwrap().identity;
        assert_eq!((&old.0, &old.1, &old.2), (&new.0, &new.1, &new.2));
        assert_ne!(old.3, new.3);
        assert!(archive
            .get(&old.0, &old.1, &old.2, old.3)
            .unwrap()
            .is_some());
        assert!(archive
            .get(&new.0, &new.1, &new.2, new.3)
            .unwrap()
            .is_some());
    }

    #[test]
    fn imports_claude_and_hermes_fixtures() {
        let (ap, archive, policy) = sandbox();
        let outcomes = import_path(
            fixture("claude-subagent.jsonl"),
            SourceFormat::Claude,
            &archive,
            &policy,
            "2026-12-02T00:00:00Z",
        )
        .unwrap();
        assert!(!outcomes.is_empty());
        assert!(
            outcomes.iter().all(|o| o.outcome == "accepted"),
            "{outcomes:?}"
        );
        drop(archive);
        let _ = std::fs::remove_file(ap);
        let (ap, archive, policy) = sandbox();
        let db = std::env::temp_dir().join(format!(
            "recall-hermes-fixture-{}-{}.db",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let conn = rusqlite::Connection::open(&db).unwrap();
        conn.execute_batch("CREATE TABLE sessions (id TEXT, source TEXT, title TEXT, parent_session_id TEXT, started_at TEXT); CREATE TABLE messages (id INTEGER, session_id TEXT, role TEXT, content TEXT, timestamp REAL);").unwrap();
        conn.execute(
            "INSERT INTO sessions VALUES ('s1','hermes','fixture',NULL,'2026-01-01T00:00:00Z')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO messages VALUES (1,'s1','user','hello',1764633600.0)",
            [],
        )
        .unwrap();
        drop(conn);
        let outcomes = import_path(
            &db,
            SourceFormat::Hermes,
            &archive,
            &policy,
            "2026-12-02T00:00:00Z",
        )
        .unwrap();
        assert!(!outcomes.is_empty());
        assert!(
            outcomes.iter().all(|o| o.outcome == "accepted"),
            "{outcomes:?}"
        );
        drop(archive);
        let _ = std::fs::remove_file(ap);
        let _ = std::fs::remove_file(db);
    }
    #[test]
    fn capture_policy_rejects_disallowed_source_before_persisting() {
        let source = fixture("omp-branch.jsonl");
        let (ap, archive, policy) = sandbox();
        let capture = crate::capture::CapturePolicy {
            allowed_sources: ["not-source".into()].into(),
            allowed_tools: ["importer".into()].into(),
            redacted_fields: Default::default(),
        };
        let outcomes = import_path_with_capture(
            &source,
            SourceFormat::Omp,
            &archive,
            &policy,
            "2026-12-02T00:00:00Z",
            &capture,
            "importer",
        )
        .unwrap();
        assert!(!outcomes.is_empty());
        assert!(outcomes.iter().all(|outcome| outcome.outcome == "rejected"));
        assert!(archive
            .get("test", "source", "does-not-exist", 1)
            .unwrap()
            .is_none());
        drop(archive);
        let _ = std::fs::remove_file(ap);
    }
    #[test]
    fn retry_returns_same_receipt_and_denied_source_has_none() {
        let source = fixture("omp-branch.jsonl");
        let (ap, archive, policy) = sandbox();
        let first = import_path(
            &source,
            SourceFormat::Omp,
            &archive,
            &policy,
            "2026-12-02T00:00:00Z",
        )
        .unwrap();
        let retry = import_path(
            &source,
            SourceFormat::Omp,
            &archive,
            &policy,
            "2026-12-03T00:00:00Z",
        )
        .unwrap();
        assert_eq!(first.len(), retry.len());
        for (first, retry) in first.iter().zip(&retry) {
            assert_eq!(first.outcome, "accepted");
            assert_eq!(retry.outcome, "duplicate");
            assert_eq!(first.receipt, retry.receipt);
            assert!(first.receipt.is_some());
        }
        let capture = crate::capture::CapturePolicy {
            allowed_sources: ["not-source".into()].into(),
            allowed_tools: ["importer".into()].into(),
            redacted_fields: Default::default(),
        };
        let denied = import_path_with_capture(
            &source,
            SourceFormat::Omp,
            &archive,
            &policy,
            "2026-12-03T00:00:00Z",
            &capture,
            "importer",
        )
        .unwrap();
        assert!(denied.iter().all(|outcome| outcome.receipt.is_none()));
        drop(archive);
        let _ = std::fs::remove_file(ap);
    }
    #[test]
    fn archive_io_failure_propagates_after_prior_record_commit() {
        let (ap, archive, policy) = sandbox();
        let event = |id: &str| {
            let mut value: serde_json::Value =
                serde_json::from_str(include_str!("../schemas/event-v1.example.json")).unwrap();
            value["namespace"] = policy.namespace.clone().into();
            value["source_id"] = policy.source_id.clone().into();
            value["event_id"] = id.into();
            value["scope"]["id"] = policy.collection_id.clone().into();
            serde_json::from_value::<EventV1>(value).unwrap()
        };
        let mut results = Vec::new();
        let mut first = vec![(1, event("first"))];
        append_batch(&mut first, &archive, &mut results).unwrap();
        results.push(SourceOutcome {
            record: 3,
            outcome: "rejected".into(),
            error: Some("later rejection".into()),
            receipt: None,
        });
        std::fs::remove_file(&ap).unwrap();
        let mut failed = vec![(2, event("second"))];
        let error = append_batch(&mut failed, &archive, &mut results).unwrap_err();
        let ImportError::ArchivePartial { outcomes, .. } = error else {
            panic!("expected partial archive failure")
        };
        assert_eq!(
            outcomes
                .iter()
                .map(|r| r.outcome.as_str())
                .collect::<Vec<_>>(),
            ["accepted"]
        );
        assert!(outcomes[0].receipt.is_some());
        drop(archive);
        let _ = std::fs::remove_file(ap.with_extension("jsonl.lock"));
        let _ = std::fs::remove_file(ap.with_extension("jsonl.ledger"));
    }
    #[test]
    fn unsupported_format_is_explicit() {
        assert!("jsonl"
            .parse::<SourceFormat>()
            .unwrap_err()
            .contains("unsupported"));
    }
}
