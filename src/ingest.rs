use crate::archive::{ArchiveError, EventArchive, Outcome as ArchiveOutcome, Receipt};
use crate::contracts::EventV1;
use serde::Deserialize;
use std::io::{BufRead, BufReader, Read};

pub const MAX_LINE_BYTES: usize = 1024 * 1024;
pub const MAX_BATCH_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportPolicy {
    pub namespace: String,
    pub source_id: String,
    pub collection_id: String,
    pub collection_name: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecordOutcome {
    Accepted,
    Duplicate,
    Conflict,
    Rejected(String),
    Suppressed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LineOutcome {
    pub line: usize,
    pub outcome: RecordOutcome,
    pub receipt: Option<Receipt>,
}

#[derive(Debug)]
pub struct ImportResult {
    pub outcomes: Vec<LineOutcome>,
    pub error: Option<ImportError>,
}

impl ImportResult {
    pub fn is_complete(&self) -> bool {
        self.error.is_none()
    }
}

#[derive(Debug)]
pub enum ImportError {
    Io(std::io::Error),
    Archive(ArchiveError),
    BatchTooLarge,
    IncompleteTrailingLine,
    LineTooLarge,
}

impl std::fmt::Display for ImportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "{e}"),
            Self::Archive(e) => write!(
                f,
                "archive import failed; prior records may have been committed: {e}"
            ),
            Self::BatchTooLarge => write!(f, "JSONL batch exceeds {MAX_BATCH_BYTES} bytes"),
            Self::IncompleteTrailingLine => write!(
                f,
                "incomplete trailing JSONL record; no partial record was acknowledged"
            ),
            Self::LineTooLarge => write!(f, "JSONL line exceeds {MAX_LINE_BYTES} bytes"),
        }
    }
}
impl std::error::Error for ImportError {}
impl From<std::io::Error> for ImportError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

#[derive(Deserialize)]
struct Header {
    schema_version: Option<u8>,
}

pub fn import_jsonl<R: Read>(
    reader: R,
    archive: &EventArchive,
    policy: &ImportPolicy,
) -> Result<Vec<LineOutcome>, ImportError> {
    let result = import_jsonl_with_outcome(reader, archive, policy);
    match result.error {
        Some(error) => Err(error),
        None => Ok(result.outcomes),
    }
}

pub fn import_jsonl_with_outcome<R: Read>(
    reader: R,
    archive: &EventArchive,
    policy: &ImportPolicy,
) -> ImportResult {
    import_jsonl_inner(reader, archive, policy, None)
}

pub fn import_jsonl_with_capture<R: Read>(
    reader: R,
    archive: &EventArchive,
    policy: &ImportPolicy,
    capture: &crate::capture::CapturePolicy,
    tool: &str,
) -> Result<Vec<LineOutcome>, ImportError> {
    let result = import_jsonl_with_capture_outcome(reader, archive, policy, capture, tool);
    match result.error {
        Some(error) => Err(error),
        None => Ok(result.outcomes),
    }
}

pub fn import_jsonl_with_capture_outcome<R: Read>(
    reader: R,
    archive: &EventArchive,
    policy: &ImportPolicy,
    capture: &crate::capture::CapturePolicy,
    tool: &str,
) -> ImportResult {
    import_jsonl_inner(reader, archive, policy, Some((capture, tool)))
}

fn import_jsonl_inner<R: Read>(
    reader: R,
    archive: &EventArchive,
    policy: &ImportPolicy,
    capture: Option<(&crate::capture::CapturePolicy, &str)>,
) -> ImportResult {
    let mut outcomes = Vec::new();
    let error = import_jsonl_read(reader, archive, policy, capture, &mut outcomes).err();
    ImportResult { outcomes, error }
}

fn import_jsonl_read<R: Read>(
    reader: R,
    archive: &EventArchive,
    policy: &ImportPolicy,
    capture: Option<(&crate::capture::CapturePolicy, &str)>,
    outcomes: &mut Vec<LineOutcome>,
) -> Result<(), ImportError> {
    let mut reader = BufReader::new(reader);
    let mut batch_bytes = 0usize;
    let mut line = Vec::new();
    let mut line_number = 0usize;
    loop {
        line.clear();
        let remaining_batch = MAX_BATCH_BYTES - batch_bytes;
        let limit = MAX_LINE_BYTES.min(remaining_batch).saturating_add(1);
        let read = reader
            .by_ref()
            .take(limit as u64)
            .read_until(b'\n', &mut line)?;
        if read == 0 {
            break;
        }
        let complete = line.last() == Some(&b'\n');
        if read > MAX_LINE_BYTES {
            return Err(ImportError::LineTooLarge);
        }
        if read > remaining_batch {
            return Err(ImportError::BatchTooLarge);
        }
        if !complete {
            return Err(ImportError::IncompleteTrailingLine);
        }
        batch_bytes += read;
        line_number += 1;
        let bytes = line.strip_suffix(b"\n").unwrap_or(&line);
        let bytes = bytes.strip_suffix(b"\r").unwrap_or(bytes);
        let (outcome, receipt) = if bytes.is_empty() {
            (RecordOutcome::Rejected("empty JSONL record".into()), None)
        } else {
            process(bytes, archive, policy, capture)?
        };
        outcomes.push(LineOutcome {
            line: line_number,
            outcome,
            receipt,
        });
    }
    Ok(())
}

fn process(
    bytes: &[u8],
    archive: &EventArchive,
    policy: &ImportPolicy,
    capture: Option<(&crate::capture::CapturePolicy, &str)>,
) -> Result<(RecordOutcome, Option<Receipt>), ImportError> {
    let value: serde_json::Value = match serde_json::from_slice(bytes) {
        Ok(value) => value,
        Err(e) => return Ok((RecordOutcome::Rejected(e.to_string()), None)),
    };
    let schema_version = match serde_json::from_value::<Header>(value.clone()) {
        Ok(header) => header.schema_version,
        Err(e) => return Ok((RecordOutcome::Rejected(e.to_string()), None)),
    };
    if schema_version != Some(1) {
        return Ok((
            RecordOutcome::Rejected("schema_version must be 1".into()),
            None,
        ));
    }
    let event: EventV1 = match serde_json::from_value(value) {
        Ok(event) => event,
        Err(e) => return Ok((RecordOutcome::Rejected(e.to_string()), None)),
    };
    let scope_id = event
        .scope
        .extensions
        .get("id")
        .and_then(|v| v.as_str())
        .map(str::to_owned);
    if event.namespace != policy.namespace
        || event.source_id != policy.source_id
        || event.scope.kind != crate::contracts::ScopeKind::Collection
        || !scope_id.as_deref().is_some_and(|id| {
            id == policy.collection_id || policy.collection_name.as_deref() == Some(id)
        })
    {
        return Ok((
            RecordOutcome::Rejected(
                "event namespace, source, or collection scope is not authorized".into(),
            ),
            None,
        ));
    }
    let mut event = event;
    if scope_id.as_deref() == policy.collection_name.as_deref() {
        event
            .scope
            .extensions
            .insert("id".into(), serde_json::json!(policy.collection_id));
    }

    let mut event = if let Some((capture, tool)) = capture {
        match capture.apply(&event, tool) {
            crate::capture::CaptureDecision::Captured(event) => event,
            crate::capture::CaptureDecision::Disabled { source } => {
                return Ok((
                    RecordOutcome::Rejected(format!("capture source {source:?} is not allowed")),
                    None,
                ))
            }
            crate::capture::CaptureDecision::ToolNotAllowed { tool } => {
                return Ok((
                    RecordOutcome::Rejected(format!("capture tool {tool:?} is not allowed")),
                    None,
                ))
            }
        }
    } else {
        event
    };
    event.times.ingested_at = chrono::Utc::now().to_rfc3339();
    if serde_json::to_vec(&event)
        .map_err(|e| ImportError::Io(std::io::Error::other(e)))?
        .len()
        > crate::archive::ARCHIVE_PAGE_BYTES
    {
        return Ok((
            RecordOutcome::Rejected("event exceeds discovery page limit after capture".into()),
            None,
        ));
    }
    match archive.append_with_receipt(event) {
        Ok((ArchiveOutcome::Appended, receipt)) => Ok((RecordOutcome::Accepted, receipt)),
        Ok((ArchiveOutcome::Duplicate, receipt)) => Ok((RecordOutcome::Duplicate, receipt)),
        Ok((ArchiveOutcome::Suppressed, receipt)) => Ok((RecordOutcome::Suppressed, receipt)),
        Err(ArchiveError::Conflict) => Ok((RecordOutcome::Conflict, None)),
        Err(e) => Err(ImportError::Archive(e)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contracts::*;
    use std::collections::BTreeMap;

    fn event(id: &str, source: &str, collection: &str) -> EventV1 {
        EventV1 {
            schema_version: 1,
            namespace: "org.example".into(),
            source_id: source.into(),
            session_id: None,
            event_id: id.into(),
            revision: 1,
            content_hash: "hash".into(),
            retained_payload_hash: "hash".into(),
            name: None,
            kind: EventKind::Message,
            role: EventRole::User,
            lineage: EventLineage {
                root_event_id: id.into(),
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
                source_time_status: Some(SourceTimeStatus::Unknown),
                extensions: BTreeMap::new(),
            },
            scope: Scope {
                kind: ScopeKind::Collection,
                audience: None,
                extensions: BTreeMap::from([("id".into(), serde_json::json!(collection))]),
            },
            content: TypedContent {
                content_type: ContentType::Text,
                value: serde_json::json!("hello"),
                media_type: Some("text/plain".into()),
                extensions: BTreeMap::new(),
            },
            provenance: Provenance {
                source: "test".into(),
                source_id: Some(Some(source.into())),
                ingestor: "test".into(),
                actor: Some(Some("user".into())),
                transformations: Some(vec![]),
                extensions: BTreeMap::new(),
            },
            fidelity: Fidelity {
                level: FidelityLevel::Normalized,
                losses: Some(vec![]),
                confidence: Some(1.0),
                redactions: Some(vec![]),
                truncations: Some(vec![]),
                unavailable_fields: Some(vec![]),
                unavailable_artifacts: Some(vec![]),
                extensions: BTreeMap::new(),
            },
            metadata: BTreeMap::from([("collection_id".into(), serde_json::json!(collection))]),
            extensions: BTreeMap::new(),
        }
    }
    fn policy() -> ImportPolicy {
        ImportPolicy {
            namespace: "org.example".into(),
            source_id: "allowed".into(),
            collection_id: "notes".into(),
            collection_name: Some("notes".into()),
        }
    }

    #[test]
    fn missing_collection_identity_is_rejected_without_collection_name() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        let mut policy = policy();
        policy.collection_name = None;
        let mut item = event("missing-scope", "allowed", "notes");
        item.scope.extensions.remove("id");
        let input = format!("{}\n", serde_json::to_string(&item).unwrap());
        let outcomes = import_jsonl(input.as_bytes(), &archive, &policy).unwrap();
        assert!(matches!(outcomes[0].outcome, RecordOutcome::Rejected(_)));
        assert!(archive
            .get("org.example", "allowed", "missing-scope", 1)
            .unwrap()
            .is_none());
    }

    #[test]
    fn capture_expansion_rejects_undiscoverable_event_without_writing() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        let mut item = event("large", "allowed", "notes");
        item.content.value = serde_json::json!((0..30000)
            .map(|_| serde_json::json!({"password":"x"}))
            .collect::<Vec<_>>());
        let input = format!("{}\n", serde_json::to_string(&item).unwrap());
        assert!(input.len() < MAX_LINE_BYTES);
        let capture = crate::capture::CapturePolicy {
            allowed_sources: ["test".into()].into(),
            allowed_tools: ["importer".into()].into(),
            redacted_fields: ["password".into()].into(),
        };
        let outcomes =
            import_jsonl_with_capture(input.as_bytes(), &archive, &policy(), &capture, "importer")
                .unwrap();
        assert!(
            matches!(&outcomes[0].outcome, RecordOutcome::Rejected(reason) if reason.contains("discovery page limit"))
        );
        assert!(outcomes[0].receipt.is_none());
        assert!(archive
            .get("org.example", "allowed", "large", 1)
            .unwrap()
            .is_none());
    }
    #[test]
    fn mixed_outcomes_duplicates_and_scope_rejection() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        let policy = policy();
        let valid = serde_json::to_string(&event("a", "allowed", "notes")).unwrap();
        let mut differing = event("a", "allowed", "notes");
        differing.content.value = serde_json::json!("different");
        let conflict = serde_json::to_string(&differing).unwrap();
        let unauthorized = serde_json::to_string(&event("b", "other", "notes")).unwrap();
        let wrong_scope = serde_json::to_string(&event("c", "allowed", "private")).unwrap();
        let input =
            format!("{valid}\n{valid}\n{conflict}\n{{bad}}\n{unauthorized}\n{wrong_scope}\n");
        let got = import_jsonl(input.as_bytes(), &archive, &policy).unwrap();
        assert_eq!(got[0].outcome, RecordOutcome::Accepted);
        assert_eq!(got[1].outcome, RecordOutcome::Duplicate);
        assert_eq!(
            got[0].receipt.as_ref().unwrap().identity,
            ("org.example".into(), "allowed".into(), "a".into(), 1)
        );
        assert_eq!(got[1].receipt, got[0].receipt);
        assert_eq!(got[2].outcome, RecordOutcome::Conflict);
        assert!(matches!(got[3].outcome, RecordOutcome::Rejected(_)));
        assert!(got[3].receipt.is_none());
        assert!(matches!(got[4].outcome, RecordOutcome::Rejected(_)));
        assert!(got[4].receipt.is_none());
        assert!(matches!(got[5].outcome, RecordOutcome::Rejected(_)));
        assert!(got[5].receipt.is_none());
        assert_eq!(
            archive
                .get("org.example", "allowed", "a", 1)
                .unwrap()
                .unwrap()
                .event_id,
            "a"
        );
    }
    #[test]
    fn authorized_name_scope_is_archived_with_canonical_collection_id() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        let policy = policy();
        let input = format!(
            "{}\n",
            serde_json::to_string(&event("name-scope", "allowed", "notes")).unwrap()
        );
        let got = import_jsonl(input.as_bytes(), &archive, &policy).unwrap();
        assert_eq!(got[0].outcome, RecordOutcome::Accepted);
        let stored = archive
            .get("org.example", "allowed", "name-scope", 1)
            .unwrap()
            .unwrap();
        assert_eq!(stored.scope.extensions["id"], "notes");
        assert_eq!(stored.metadata["collection_id"], "notes");
    }
    #[test]
    fn wrong_collection_name_is_rejected_without_archive_append() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        let mut policy = policy();
        policy.collection_id = "collection-uuid".into();
        policy.collection_name = Some("notes".into());
        let input = format!(
            "{}\n",
            serde_json::to_string(&event("wrong-name", "allowed", "private")).unwrap()
        );
        let got = import_jsonl(input.as_bytes(), &archive, &policy).unwrap();
        assert!(matches!(got[0].outcome, RecordOutcome::Rejected(_)));
        assert!(archive
            .get("org.example", "allowed", "wrong-name", 1)
            .unwrap()
            .is_none());
    }
    #[test]
    fn outcome_api_preserves_accepted_prefix_when_trailing_record_is_incomplete() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        let valid = serde_json::to_string(&event("prefix", "allowed", "notes")).unwrap();
        let input = format!("{valid}\n{{partial");
        let result = import_jsonl_with_outcome(input.as_bytes(), &archive, &policy());
        assert!(!result.is_complete());
        assert!(matches!(
            result.error,
            Some(ImportError::IncompleteTrailingLine)
        ));
        assert_eq!(result.outcomes.len(), 1);
        assert_eq!(result.outcomes[0].line, 1);
        assert_eq!(result.outcomes[0].outcome, RecordOutcome::Accepted);
        assert!(archive
            .get("org.example", "allowed", "prefix", 1)
            .unwrap()
            .is_some());
    }
    #[test]
    fn incomplete_tail_does_not_acknowledge_partial_record_and_keeps_prior_acceptance() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        let valid = serde_json::to_string(&event("a", "allowed", "notes")).unwrap();
        let input = format!("{valid}\n{{partial");
        assert!(matches!(
            import_jsonl(input.as_bytes(), &archive, &policy()),
            Err(ImportError::IncompleteTrailingLine)
        ));
        assert!(archive
            .get("org.example", "allowed", "a", 1)
            .unwrap()
            .is_some());
    }
    #[test]
    fn oversized_line_is_bounded_and_errors_after_prior_acceptance() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        let valid = serde_json::to_string(&event("a", "allowed", "notes")).unwrap();
        let mut input = format!("{valid}\n").into_bytes();
        input.extend(std::iter::repeat_n(b'x', MAX_LINE_BYTES + 1));
        assert!(matches!(
            import_jsonl(input.as_slice(), &archive, &policy()),
            Err(ImportError::LineTooLarge)
        ));
        assert!(archive
            .get("org.example", "allowed", "a", 1)
            .unwrap()
            .is_some());
    }
    #[cfg(unix)]
    #[test]
    fn archive_failure_propagates_and_warns_of_prior_commits() {
        use std::os::unix::fs::symlink;
        let dir = tempfile::tempdir().unwrap();
        let archive_path = dir.path().join("events.jsonl");
        let archive = EventArchive::open(&archive_path).unwrap();
        let valid = serde_json::to_string(&event("a", "allowed", "notes")).unwrap();
        std::fs::remove_file(&archive_path).unwrap();
        symlink(dir.path().join("missing"), &archive_path).unwrap();
        let error = import_jsonl(
            format!("{valid}\n{valid}\n").as_bytes(),
            &archive,
            &policy(),
        )
        .unwrap_err();
        assert!(matches!(error, ImportError::Archive(_)));
        assert!(error
            .to_string()
            .contains("prior records may have been committed"));
    }
    #[test]
    fn capture_redacts_and_rejects_disallowed_records_before_archive_append() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        let policy = policy();
        let mut safe = event("safe", "allowed", "notes");
        safe.content.value = serde_json::json!({"password": "secret", "message": "hello"});
        let capture = crate::capture::CapturePolicy {
            allowed_sources: ["test".into()].into(),
            allowed_tools: ["importer".into()].into(),
            redacted_fields: ["password".into()].into(),
        };
        let safe_input = format!("{}\n", serde_json::to_string(&safe).unwrap());
        let redacted = import_jsonl_with_capture(
            safe_input.as_bytes(),
            &archive,
            &policy,
            &capture,
            "importer",
        )
        .unwrap();
        assert_eq!(redacted[0].outcome, RecordOutcome::Accepted);
        let stored = archive
            .get("org.example", "allowed", "safe", 1)
            .unwrap()
            .unwrap();
        assert_eq!(stored.content.value["password"], "[REDACTED]");
        let mut denied_tool = event("tool", "allowed", "notes");
        denied_tool.provenance.source = "test".into();
        let mut denied_source = event("source", "allowed", "notes");
        denied_source.provenance.source = "other".into();
        let denied_input = [denied_tool, denied_source]
            .into_iter()
            .map(|e| serde_json::to_string(&e).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        let denied = import_jsonl_with_capture(
            denied_input.as_bytes(),
            &archive,
            &policy,
            &capture,
            "not-importer",
        )
        .unwrap();
        assert!(denied
            .iter()
            .all(|outcome| matches!(outcome.outcome, RecordOutcome::Rejected(_))));
        for id in ["tool", "source"] {
            assert!(archive
                .get("org.example", "allowed", id, 1)
                .unwrap()
                .is_none());
        }
    }
}
