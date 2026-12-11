use crate::contracts::{
    ContentType, EventKind, EventLineage, EventRole, EventTimes, EventV1, Fidelity, FidelityLevel,
    Provenance, Scope, ScopeKind, SourceTimeStatus, TypedContent,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, Read};

pub const MAX_LINE_BYTES: usize = 1024 * 1024;

#[derive(Clone, Debug, PartialEq)]
pub struct OmpSession {
    pub header: Value,
    pub records: Vec<OmpRecord>,
    pub title: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OmpRecord {
    pub id: String,
    pub parent_id: Option<String>,
    pub timestamp: Option<String>,
    pub kind: String,
    pub data: Value,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseError {
    Io(String),
    InvalidJson { line: usize, error: String },
    InvalidHeader(String),
    UnsupportedVersion(u64),
    IncompleteTrailingLine,
    LineTooLarge(usize),
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "{e}"),
            Self::InvalidJson { line, error } => write!(f, "invalid JSON on line {line}: {error}"),
            Self::InvalidHeader(e) => write!(f, "invalid OMP session header: {e}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported OMP session version {v}"),
            Self::IncompleteTrailingLine => write!(f, "incomplete trailing OMP JSONL line"),
            Self::LineTooLarge(line) => {
                write!(f, "OMP JSONL line {line} exceeds {MAX_LINE_BYTES} bytes")
            }
        }
    }
}
impl std::error::Error for ParseError {}

impl From<std::io::Error> for ParseError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value.to_string())
    }
}

pub fn parse<R: Read>(reader: R) -> Result<OmpSession, ParseError> {
    let mut reader = BufReader::new(reader);
    let mut records = Vec::new();
    let mut header = None;
    let mut title = None;
    let mut has_title_slot = false;
    let mut line = Vec::new();
    let mut line_number = 0;
    loop {
        line.clear();
        let mut complete = false;
        while !complete {
            let available = reader.fill_buf()?;
            if available.is_empty() {
                if line.is_empty() {
                    break;
                }
                return Err(ParseError::IncompleteTrailingLine);
            }
            let end = available
                .iter()
                .position(|byte| *byte == b'\n')
                .map_or(available.len(), |i| i + 1);
            if line.len() + end > MAX_LINE_BYTES {
                return Err(ParseError::LineTooLarge(line_number + 1));
            }
            line.extend_from_slice(&available[..end]);
            complete = available[end - 1] == b'\n';
            reader.consume(end);
        }
        if line.is_empty() {
            break;
        }
        line_number += 1;
        let bytes = line.strip_suffix(b"\n").unwrap();
        let bytes = bytes.strip_suffix(b"\r").unwrap_or(bytes);
        if bytes.is_empty() {
            continue;
        }
        let value: Value = serde_json::from_slice(bytes).map_err(|e| ParseError::InvalidJson {
            line: line_number,
            error: e.to_string(),
        })?;
        if header.is_none() {
            if value.get("type").and_then(Value::as_str) == Some("title") {
                if title.is_some()
                    || value.get("v").and_then(Value::as_u64) != Some(1)
                    || !value.get("updatedAt").is_some_and(Value::is_string)
                    || !value.get("pad").is_some_and(Value::is_string)
                    || value
                        .get("source")
                        .is_some_and(|source| !matches!(source.as_str(), Some("auto" | "user")))
                {
                    return Err(ParseError::InvalidHeader("invalid title slot".into()));
                }
                title = Some(
                    value
                        .get("title")
                        .and_then(Value::as_str)
                        .ok_or_else(|| ParseError::InvalidHeader("invalid title slot".into()))?
                        .to_owned(),
                );
                has_title_slot = true;
                continue;
            }
            let version = value
                .get("version")
                .and_then(Value::as_u64)
                .ok_or_else(|| ParseError::InvalidHeader("missing numeric version".into()))?;
            if value.get("type").and_then(Value::as_str) != Some("session") {
                return Err(ParseError::InvalidHeader(
                    "first record is not a session".into(),
                ));
            }
            if version != 3 {
                return Err(ParseError::UnsupportedVersion(version));
            }
            if title.is_none() {
                title = value
                    .get("title")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
            }
            header = Some(value);
            continue;
        }
        let kind = value
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| ParseError::InvalidJson {
                line: line_number,
                error: "record has no type".into(),
            })?
            .to_owned();
        if kind == "title_change" && !has_title_slot {
            title = value
                .get("title")
                .and_then(Value::as_str)
                .map(str::to_owned);
        }
        records.push(record(value, kind));
    }
    Ok(OmpSession {
        header: header.ok_or_else(|| ParseError::InvalidHeader("empty input".into()))?,
        records,
        title,
    })
}

fn record(value: Value, kind: String) -> OmpRecord {
    let id = value
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let parent_id = value
        .get("parentId")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let timestamp = value
        .get("timestamp")
        .and_then(Value::as_str)
        .map(str::to_owned);
    OmpRecord {
        id,
        parent_id,
        timestamp,
        kind,
        data: value,
    }
}

fn unavailable_blobs(value: &Value, artifacts: &mut Vec<crate::contracts::UnavailableArtifact>) {
    match value {
        Value::String(reference) if reference.starts_with("blob:sha256:") => {
            if !artifacts
                .iter()
                .any(|artifact| artifact.reference == *reference)
            {
                artifacts.push(crate::contracts::UnavailableArtifact {
                    reference: reference.clone(),
                    reason: "blob content was not imported; references remain in source content"
                        .into(),
                    extensions: Default::default(),
                });
            }
        }
        Value::Array(values) => {
            for value in values {
                unavailable_blobs(value, artifacts);
            }
        }
        Value::Object(values) => {
            for value in values.values() {
                unavailable_blobs(value, artifacts);
            }
        }
        _ => {}
    }
}

pub fn to_events(
    session: &OmpSession,
    namespace: &str,
    source_id: &str,
    collection_id: &str,
    ingested_at: &str,
) -> Result<Vec<EventV1>, ConversionError> {
    let session_id = session
        .header
        .get("id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .ok_or(ConversionError::MissingSessionId)?;
    if namespace.is_empty() || source_id.is_empty() || collection_id.is_empty() {
        return Err(ConversionError::MissingConfiguration);
    }
    let record_indexes = session
        .records
        .iter()
        .enumerate()
        .map(|(index, record)| (record.id.as_str(), index))
        .collect::<std::collections::HashMap<_, _>>();
    let mut roots = vec![None; session.records.len()];
    let mut visiting = vec![false; session.records.len()];
    for start in 0..session.records.len() {
        if roots[start].is_some() {
            continue;
        }
        let mut path = Vec::new();
        let mut current = start;
        let root = loop {
            if let Some(root) = roots[current] {
                break root;
            }
            if visiting[current] {
                return Err(ConversionError::CyclicLineage(
                    session.records[current].id.clone(),
                ));
            }
            visiting[current] = true;
            path.push(current);
            let Some(parent) = session.records[current]
                .parent_id
                .as_deref()
                .and_then(|id| record_indexes.get(id))
                .copied()
            else {
                break current;
            };
            current = parent;
        };
        for index in path {
            roots[index] = Some(root);
        }
    }
    let mut identities = std::collections::HashSet::new();
    session
        .records
        .iter()
        .enumerate()
        .map(|(record_index, record)| {
            if record.id.is_empty() {
                return Err(ConversionError::MissingRecordId);
            }
            if !identities.insert(&record.id) {
                return Err(ConversionError::DuplicateRecordId(record.id.clone()));
            }
            let mut artifacts = Vec::new();
            unavailable_blobs(&record.data, &mut artifacts);
            let role = record.data.pointer("/message/role").and_then(Value::as_str);
            let (kind, event_role) = match role {
                Some("user") => (EventKind::User, EventRole::User),
                Some("developer") => (EventKind::Message, EventRole::Developer),
                Some("assistant") => (EventKind::Assistant, EventRole::Assistant),
                Some("bashExecution" | "pythonExecution") => {
                    (EventKind::ToolResult, EventRole::Tool)
                }
                Some("toolResult") => (EventKind::ToolResult, EventRole::Tool),
                Some("hookMessage" | "fileMention" | "custom") => {
                    (EventKind::Message, EventRole::Other)
                }
                Some("system") => (EventKind::System, EventRole::System),
                Some(other) => return Err(ConversionError::UnsupportedRole(other.to_owned())),
                None if record.kind == "compaction" => (EventKind::Other, EventRole::Other),
                None => (EventKind::Message, EventRole::Other),
            };
            let content = record
                .data
                .get("message")
                .cloned()
                .unwrap_or_else(|| record.data.clone());
            let event_id = format!("omp:{}:{}", session_id, record.id);
            let retained_payload =
                json!({"source_record": record.data, "session_title": session.title});
            let root_id = session.records[roots[record_index].unwrap_or(record_index)]
                .id
                .as_str();
            let legacy_root = record
                .parent_id
                .as_deref()
                .and_then(|id| record_indexes.get(id))
                .and_then(|&parent| session.records[parent].parent_id.as_deref())
                .unwrap_or(&record.id);
            let payload_bytes = serde_json::to_vec(&retained_payload)
                .map_err(|e| ConversionError::Serialization(e.to_string()))?;
            let mut digest = Sha256::new();
            digest.update(&payload_bytes);
            // Only rekey events whose projected lineage differs from the old adapter.
            if root_id != legacy_root {
                digest.update(b"\0omp-root-v2\0");
                digest.update(root_id.as_bytes());
            }
            let digest = digest.finalize();
            let revision = u64::from_be_bytes(
                digest[..8]
                    .try_into()
                    .expect("SHA-256 prefix is eight bytes"),
            )
            .max(1);
            let root_event_id = format!("omp:{session_id}:{root_id}");
            let mut event = EventV1 {
                schema_version: 1,
                namespace: namespace.to_owned(),
                source_id: source_id.to_owned(),
                session_id: Some(Some(session_id.to_owned())),
                event_id: event_id.clone(),
                revision,
                content_hash: String::new(),
                retained_payload_hash: String::new(),
                name: Some(format!("omp.{}", record.kind.to_lowercase())),
                kind,
                role: event_role,
                lineage: EventLineage {
                    root_event_id,
                    parent_event_id: record
                        .parent_id
                        .as_ref()
                        .map(|id| Some(format!("omp:{session_id}:{id}"))),
                    causation_id: record
                        .parent_id
                        .as_ref()
                        .map(|id| Some(format!("omp:{session_id}:{id}"))),
                    correlation_id: Some(Some(session_id.to_owned())),
                    native: Some(Some(
                        [
                            ("adapter".to_owned(), json!("omp")),
                            ("record_id".to_owned(), json!(record.id)),
                            ("parent_id".to_owned(), json!(record.parent_id)),
                            ("record_type".to_owned(), json!(record.kind)),
                            ("branch_parent_id".to_owned(), json!(record.parent_id)),
                            ("payload".to_owned(), retained_payload.clone()),
                        ]
                        .into_iter()
                        .collect(),
                    )),
                    extensions: Default::default(),
                },
                times: EventTimes {
                    occurred_at: record.timestamp.clone(),
                    ingested_at: ingested_at.to_owned(),
                    source_time: Some(record.timestamp.clone()),
                    source_time_status: Some(if record.timestamp.is_some() {
                        SourceTimeStatus::Known
                    } else {
                        SourceTimeStatus::Unknown
                    }),
                    extensions: Default::default(),
                },
                scope: Scope {
                    kind: ScopeKind::Collection,
                    audience: None,
                    extensions: [("id".to_owned(), json!(collection_id))]
                        .into_iter()
                        .collect(),
                },
                content: TypedContent {
                    content_type: ContentType::Json,
                    value: content,
                    media_type: None,
                    extensions: Default::default(),
                },
                provenance: Provenance {
                    source: "omp".into(),
                    source_id: Some(Some(source_id.to_owned())),
                    ingestor: "recall.omp".into(),
                    actor: None,
                    transformations: None,
                    extensions: Default::default(),
                },
                fidelity: Fidelity {
                    level: if matches!(record.kind.as_str(), "compaction" | "branch_summary") {
                        FidelityLevel::Summarized
                    } else {
                        FidelityLevel::Verbatim
                    },
                    losses: None,
                    confidence: None,
                    unavailable_artifacts: (!artifacts.is_empty()).then_some(artifacts),
                    redactions: None,
                    truncations: None,
                    unavailable_fields: None,
                    extensions: Default::default(),
                },
                metadata: Default::default(),
                extensions: Default::default(),
            };
            let mut retained_event = event.clone();
            retained_event.times.ingested_at.clear();
            let retained = serde_json::to_vec(&retained_event)
                .map_err(|e| ConversionError::Serialization(e.to_string()))?;
            let hash = format!(
                "sha256:{}",
                Sha256::digest(retained)
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
            );
            event.content_hash = hash.clone();
            event.retained_payload_hash = hash;
            Ok(event)
        })
        .collect()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConversionError {
    MissingSessionId,
    MissingRecordId,
    MissingConfiguration,
    DuplicateRecordId(String),
    CyclicLineage(String),
    UnsupportedRole(String),
    Serialization(String),
}

impl std::fmt::Display for ConversionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for ConversionError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        archive::EventArchive,
        ingest::{import_jsonl, ImportPolicy, RecordOutcome},
    };

    #[test]
    fn rewritten_ancestry_changes_descendant_revision_without_changing_its_id() {
        let mut session =
            parse(include_bytes!("../../tests/fixtures/omp-branch.jsonl").as_slice()).unwrap();
        let convert = |session: &OmpSession| {
            to_events(session, "test", "source", "notes", "2026-12-02T10:10:00Z")
        };
        let before = convert(&session).unwrap();
        session.records[1].parent_id = None;
        session.records[1].data["parentId"] = Value::Null;
        let after = convert(&session).unwrap();
        assert_eq!(before[4].event_id, after[4].event_id);
        assert_ne!(before[4].revision, after[4].revision);
        assert_eq!(
            after[4].lineage.root_event_id,
            "omp:fixture-omp-branch:00000002"
        );
        assert_eq!(before[0].revision, after[0].revision);
        session.records[1].parent_id = Some(session.records[4].id.clone());
        assert!(matches!(
            convert(&session),
            Err(ConversionError::CyclicLineage(_))
        ));
        session.records[1].parent_id = Some("missing-parent".into());
        let partial = convert(&session).unwrap();
        assert_eq!(partial[4].lineage.root_event_id, partial[1].event_id);
        assert_eq!(
            partial[1].lineage.parent_event_id,
            Some(Some("omp:fixture-omp-branch:missing-parent".into()))
        );
    }

    #[test]
    fn converts_stably_and_imports_authorized_events() {
        let session =
            parse(include_bytes!("../../tests/fixtures/omp-branch.jsonl").as_slice()).unwrap();
        let a = to_events(&session, "test", "source", "notes", "2026-12-02T10:10:00Z").unwrap();
        let b = to_events(&session, "test", "source", "notes", "2026-12-03T10:10:00Z").unwrap();
        assert_eq!(a[0].content_hash, b[0].content_hash);
        assert_eq!(a[1].lineage.root_event_id, a[0].event_id);
        assert_eq!(
            a[5].lineage.parent_event_id,
            Some(Some("omp:fixture-omp-branch:00000005".into()))
        );
        assert_eq!(
            a[5].lineage.root_event_id,
            "omp:fixture-omp-branch:00000001"
        );
        assert_eq!(
            a[4].lineage.parent_event_id,
            Some(Some("omp:fixture-omp-branch:00000003".into()))
        );
        assert_eq!(
            a[4].lineage.root_event_id,
            "omp:fixture-omp-branch:00000001"
        );
        assert_eq!(
            a[5].lineage.native.as_ref().unwrap().as_ref().unwrap()["payload"]["source_record"]
                ["method"],
            "fixture"
        );
        assert_eq!(a[0].fidelity.level, FidelityLevel::Verbatim);
        assert_eq!(a[5].fidelity.level, FidelityLevel::Summarized);
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events.sqlite")).unwrap();
        let policy = ImportPolicy {
            namespace: "test".into(),
            source_id: "source".into(),
            collection_id: "notes".into(),
            collection_name: None,
        };
        let lines = a
            .iter()
            .map(|e| serde_json::to_string(e).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        let outcomes = import_jsonl(lines.as_bytes(), &archive, &policy).unwrap();
        assert!(outcomes
            .iter()
            .all(|o| o.outcome == RecordOutcome::Accepted));
    }

    #[test]
    fn branch_summary_is_labeled_as_derived_evidence() {
        let input = concat!(
            "{\"type\":\"session\",\"version\":3,\"id\":\"s\"}\n",
            "{\"type\":\"branch_summary\",\"id\":\"a\",\"summary\":\"prior discussion\"}\n"
        );
        let events =
            to_events(&parse(input.as_bytes()).unwrap(), "n", "source", "c", "now").unwrap();
        assert_eq!(events[0].fidelity.level, FidelityLevel::Summarized);
        assert_eq!(events[0].content.value["summary"], "prior discussion");
    }

    #[test]
    fn title_changes_create_stable_revisions_and_preserve_title() {
        let mut session =
            parse(include_bytes!("../../tests/fixtures/omp-branch.jsonl").as_slice()).unwrap();
        session.title = Some("Original".into());
        let first = to_events(&session, "test", "source", "notes", "2026-12-02T10:10:00Z").unwrap();
        let duplicate =
            to_events(&session, "test", "source", "notes", "2026-12-03T10:10:00Z").unwrap();
        assert_eq!(first[0].event_id, duplicate[0].event_id);
        assert_eq!(first[0].revision, duplicate[0].revision);
        assert_ne!(first[0].revision, 0);
        session.title = Some("Renamed".into());
        let renamed =
            to_events(&session, "test", "source", "notes", "2026-12-03T10:10:00Z").unwrap();
        assert_eq!(first[0].event_id, renamed[0].event_id);
        assert_ne!(first[0].revision, renamed[0].revision);
        let renamed_native = renamed[0]
            .lineage
            .native
            .as_ref()
            .unwrap()
            .as_ref()
            .unwrap();
        let first_native = first[0].lineage.native.as_ref().unwrap().as_ref().unwrap();
        assert_eq!(renamed_native["payload"]["session_title"], "Renamed");
        assert_eq!(
            renamed_native["payload"]["source_record"],
            first_native["payload"]["source_record"]
        );
    }

    #[test]
    fn external_blob_is_preserved_and_reported_unavailable() {
        let input = concat!(
            "{\"type\":\"session\",\"version\":3,\"id\":\"s\"}\n",
            "{\"type\":\"message\",\"id\":\"a\",\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"image\",\"data\":\"blob:sha256:abcd\"},{\"type\":\"image\",\"data\":\"blob:sha256:abcd\"}]}}\n"
        );
        let session = parse(input.as_bytes()).unwrap();
        let events = to_events(&session, "n", "source", "c", "now").unwrap();
        let artifacts = events[0].fidelity.unavailable_artifacts.as_ref().unwrap();
        assert_eq!(artifacts.len(), 1);
        assert_eq!(artifacts[0].reference, "blob:sha256:abcd");
        assert!(events[0]
            .content
            .value
            .to_string()
            .contains("blob:sha256:abcd"));
        let policy: crate::capture::CapturePolicy = serde_json::from_str(r#"{"allowed_sources":["omp"],"allowed_tools":["terminal"],"redacted_fields":["data"]}"#).unwrap();
        let crate::capture::CaptureDecision::Captured(redacted) =
            policy.apply(&events[0], "terminal")
        else {
            panic!("capture denied")
        };
        assert!(!serde_json::to_string(&redacted)
            .unwrap()
            .contains("blob:sha256:abcd"));
        assert!(redacted.fidelity.unavailable_artifacts.is_some());
    }

    #[test]
    fn reports_each_distinct_external_blob_reference() {
        let input = concat!(
            "{\"type\":\"session\",\"version\":3,\"id\":\"s\"}\n",
            "{\"type\":\"message\",\"id\":\"a\",\"message\":{\"role\":\"user\",\"content\":[",
            "{\"type\":\"image\",\"data\":\"blob:sha256:first\"},",
            "{\"type\":\"image\",\"data\":\"blob:sha256:second\"},",
            "{\"type\":\"image\",\"data\":\"blob:sha256:first\"}]}}\n"
        );
        let events =
            to_events(&parse(input.as_bytes()).unwrap(), "n", "source", "c", "now").unwrap();
        let artifacts = events[0].fidelity.unavailable_artifacts.as_ref().unwrap();
        assert_eq!(
            artifacts
                .iter()
                .map(|artifact| artifact.reference.as_str())
                .collect::<Vec<_>>(),
            ["blob:sha256:first", "blob:sha256:second"]
        );
    }
    #[test]
    fn title_change_updates_title_and_remains_evidence() {
        let input = concat!(
            "{\"type\":\"session\",\"version\":3,\"id\":\"s\",\"title\":\"before\"}\n",
            "{\"type\":\"title_change\",\"id\":\"a\",\"parentId\":null,\"title\":\"after\",\"source\":\"user\"}\n"
        );
        let session = parse(input.as_bytes()).unwrap();
        assert_eq!(session.title.as_deref(), Some("after"));
        let events = to_events(&session, "n", "source", "c", "now").unwrap();
        assert_eq!(events[0].content.value["title"], "after");
        assert_eq!(
            events[0].lineage.native.as_ref().unwrap().as_ref().unwrap()["payload"]
                ["session_title"],
            "after"
        );
    }
    #[test]
    fn imports_developer_role_as_distinct_evidence() {
        let input = concat!("{\"type\":\"session\",\"version\":3,\"id\":\"s\"}\n", "{\"type\":\"message\",\"id\":\"a\",\"message\":{\"role\":\"developer\",\"content\":\"constraints\"}}\n");
        let session = parse(input.as_bytes()).unwrap();
        let events = to_events(&session, "n", "source", "c", "now").unwrap();
        assert_eq!(events[0].role, EventRole::Developer);
        assert_eq!(events[0].content.value["content"], "constraints");
    }
    #[test]
    fn preserves_shell_and_python_execution_outcomes() {
        let input = concat!("{\"type\":\"session\",\"version\":3,\"id\":\"s\"}\n", "{\"type\":\"message\",\"id\":\"a\",\"message\":{\"role\":\"bashExecution\",\"command\":\"false\",\"output\":\"failed\",\"exitCode\":1}}\n", "{\"type\":\"message\",\"id\":\"b\",\"parentId\":\"a\",\"message\":{\"role\":\"pythonExecution\",\"code\":\"print(1)\",\"output\":\"1\",\"exitCode\":0}}\n");
        let events =
            to_events(&parse(input.as_bytes()).unwrap(), "n", "source", "c", "now").unwrap();
        assert_eq!(events[0].kind, EventKind::ToolResult);
        assert_eq!(events[0].role, EventRole::Tool);
        assert_eq!(events[0].content.value["exitCode"], 1);
        assert_eq!(events[1].content.value["output"], "1");
        assert_eq!(
            events[1].lineage.parent_event_id,
            Some(Some("omp:s:a".into()))
        );
    }

    #[test]
    fn retains_auxiliary_messages_without_inventing_authority() {
        let input = concat!("{\"type\":\"session\",\"version\":3,\"id\":\"s\"}\n", "{\"type\":\"message\",\"id\":\"a\",\"message\":{\"role\":\"hookMessage\",\"content\":\"hook notice\"}}\n", "{\"type\":\"message\",\"id\":\"b\",\"message\":{\"role\":\"fileMention\",\"files\":[{\"path\":\"x\",\"content\":\"file evidence\"}]}}\n");
        let events =
            to_events(&parse(input.as_bytes()).unwrap(), "n", "source", "c", "now").unwrap();
        assert_eq!(events[0].role, EventRole::Other);
        assert_eq!(events[0].content.value["content"], "hook notice");
        assert_eq!(
            events[1].content.value["files"][0]["content"],
            "file evidence"
        );
    }

    #[test]
    fn accepts_physical_title_slot_before_header_and_preserves_legacy_title() {
        let header =
            "{\"type\":\"session\",\"version\":3,\"id\":\"session\",\"title\":\"header title\"}\n";
        // OMP v19.4.0 pads inside the JSON string, counting UTF-8 bytes.
        let slot_prefix = format!(
            r#"{{"type":"title","v":1,"title":"{title}","source":"user","updatedAt":"2026-12-02T00:00:00Z","pad":""#,
            title = "caf\u{e9} slot"
        );
        let padding = " ".repeat(256 - slot_prefix.len() - 3);
        let slot = format!("{slot_prefix}{padding}\"}}\n");
        assert_eq!(slot.len(), 256);
        let session = parse(format!("{slot}{header}").as_bytes()).unwrap();
        assert_eq!(session.title.as_deref(), Some("caf\u{e9} slot"));
        assert!(session.records.is_empty());
        let historical = "{\"type\":\"title_change\",\"id\":\"a\",\"title\":\"older title\"}\n";
        let interrupted = parse(format!("{slot}{header}{historical}").as_bytes()).unwrap();
        assert_eq!(interrupted.title.as_deref(), Some("caf\u{e9} slot"));
        assert_eq!(interrupted.records[0].data["title"], "older title");
        assert_eq!(
            parse(header.as_bytes()).unwrap().title.as_deref(),
            Some("header title")
        );
    }

    #[test]
    fn rejects_unknown_title_slot_version() {
        let input = b"{\"type\":\"title\",\"v\":2,\"title\":\"x\",\"updatedAt\":\"now\",\"pad\":\"\"}\n{\"type\":\"session\",\"version\":3,\"id\":\"s\"}\n";
        assert!(matches!(
            parse(input.as_slice()),
            Err(ParseError::InvalidHeader(_))
        ));
    }

    #[test]
    fn duplicate_record_ids_are_rejected_before_any_conversion() {
        let input = concat!("{\"type\":\"session\",\"version\":3,\"id\":\"s\"}\n", "{\"type\":\"message\",\"id\":\"a\",\"message\":{\"role\":\"user\",\"content\":\"one\"}}\n", "{\"type\":\"message\",\"id\":\"a\",\"message\":{\"role\":\"user\",\"content\":\"two\"}}\n");
        let session = parse(input.as_bytes()).unwrap();
        assert_eq!(
            to_events(&session, "n", "source", "c", "now").unwrap_err(),
            ConversionError::DuplicateRecordId("a".into())
        );
    }

    #[test]
    fn rejects_missing_identity() {
        let session = OmpSession {
            header: json!({"id":""}),
            records: vec![],
            title: None,
        };
        assert_eq!(
            to_events(&session, "test", "source", "notes", "now").unwrap_err(),
            ConversionError::MissingSessionId
        );
    }

    #[test]
    fn accepts_version_three_and_rejects_unsupported_numeric_version() {
        let session = parse(
            br#"{"type":"session","version":3,"id":"test"}
"#
            .as_slice(),
        )
        .unwrap();
        assert_eq!(session.header["version"], 3);

        let error = parse(
            br#"{"type":"session","version":4}
"#
            .as_slice(),
        )
        .unwrap_err();
        assert_eq!(error, ParseError::UnsupportedVersion(4));
    }

    #[test]
    fn rejects_missing_or_malformed_versions() {
        for header in [
            r#"{"type":"session"}"#,
            r#"{"type":"session","version":"3"}"#,
            r#"{"type":"session","version":-1}"#,
            r#"{"type":"session","version":3.0}"#,
            r#"{"type":"session","version":null}"#,
        ] {
            let input = format!("{header}\n");
            assert_eq!(
                parse(input.as_bytes()).unwrap_err(),
                ParseError::InvalidHeader("missing numeric version".into()),
                "header: {header}"
            );
        }
    }
    #[test]
    fn rejects_oversized_line_without_reading_unbounded_input() {
        let input = format!("{}\n", "x".repeat(MAX_LINE_BYTES));
        assert_eq!(
            parse(input.as_bytes()).unwrap_err(),
            ParseError::LineTooLarge(1)
        );
    }
}
