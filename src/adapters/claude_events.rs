use crate::adapters::claude::{ClaudeRecord, ClaudeSession};
use crate::contracts::{
    ContentType, EventKind, EventLineage, EventRole, EventTimes, EventV1, Fidelity, FidelityLevel,
    Provenance, Scope, ScopeKind, SourceTimeStatus, TypedContent,
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConversionError {
    MissingSessionId,
    MissingRecordId,
    MissingConfiguration,
    UnsupportedRecord(String),
    UnsupportedEntry(String),
    IncompleteTail,
    DuplicateRecordId(String),
    Serialization(String),
}

impl std::fmt::Display for ConversionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for ConversionError {}

fn role_and_kind(record: &ClaudeRecord) -> Result<(EventRole, EventKind), ConversionError> {
    match record.kind.as_str() {
        "user" => Ok((EventRole::User, EventKind::User)),
        "assistant" => Ok((EventRole::Assistant, EventKind::Assistant)),
        "tool_use" => Ok((EventRole::Assistant, EventKind::ToolCall)),
        "tool_result" => Ok((EventRole::Tool, EventKind::ToolResult)),
        other => Err(ConversionError::UnsupportedRecord(other.to_owned())),
    }
}

/// Convert a parsed Claude transcript without discarding records or parser warnings.
pub fn to_events(
    session: &ClaudeSession,
    namespace: &str,
    source_id: &str,
    collection_id: &str,
    ingested_at: &str,
) -> Result<Vec<EventV1>, ConversionError> {
    let session_id = session
        .session_id
        .as_deref()
        .filter(|id| !id.is_empty())
        .ok_or(ConversionError::MissingSessionId)?;
    if namespace.is_empty() || source_id.is_empty() || collection_id.is_empty() {
        return Err(ConversionError::MissingConfiguration);
    }
    if session.incomplete_tail {
        return Err(ConversionError::IncompleteTail);
    }
    if let Some(entry) = session.unsupported.first() {
        return Err(ConversionError::UnsupportedEntry(
            entry
                .entry_type
                .clone()
                .unwrap_or_else(|| format!("line {}", entry.line)),
        ));
    }
    let mut identities = std::collections::HashSet::new();
    session
        .records
        .iter()
        .map(|record| {
            let record_id = record
                .id
                .as_deref()
                .filter(|id| !id.is_empty())
                .ok_or(ConversionError::MissingRecordId)?;
            let (role, kind) = role_and_kind(record)?;
            let agent_prefix = session
                .agent_id
                .as_deref()
                .map(|agent| format!("claude:{session_id}:agent:{agent}:"))
                .unwrap_or_else(|| format!("claude:{session_id}:"));
            let event_id = if matches!(record.kind.as_str(), "tool_use" | "tool_result") {
                format!("{agent_prefix}{}:{record_id}", record.kind)
            } else if session.agent_id.is_some() {
                format!("{agent_prefix}{record_id}")
            } else {
                format!("claude:{session_id}:{record_id}")
            };
            if !identities.insert(event_id.clone()) {
                return Err(ConversionError::DuplicateRecordId(event_id));
            }
            let occurred_at = record.timestamp.clone();
            let mut event = EventV1 {
                schema_version: 1,
                namespace: namespace.to_owned(),
                source_id: source_id.to_owned(),
                session_id: Some(Some(session_id.to_owned())),
                event_id: event_id.clone(),
                revision: 1,
                content_hash: String::new(),
                retained_payload_hash: String::new(),
                name: Some(format!("claude.{}", record.kind)),
                kind,
                role,
                lineage: EventLineage {
                    root_event_id: event_id.clone(),
                    parent_event_id: record
                        .parent_id
                        .as_ref()
                        .map(|parent| Some(format!("{agent_prefix}{parent}"))),
                    causation_id: record
                        .parent_id
                        .as_ref()
                        .map(|parent| Some(format!("{agent_prefix}{parent}"))),
                    correlation_id: Some(Some(session_id.to_owned())),
                    native: Some(Some(
                        [
                            ("adapter".to_owned(), json!("claude")),
                            ("record_id".to_owned(), json!(record_id)),
                            ("parent_id".to_owned(), json!(record.parent_id)),
                            ("record_type".to_owned(), json!(record.kind)),
                            ("source_record".to_owned(), record.data.clone()),
                        ]
                        .into_iter()
                        .collect(),
                    )),
                    extensions: BTreeMap::new(),
                },
                times: EventTimes {
                    occurred_at: occurred_at.clone(),
                    ingested_at: ingested_at.to_owned(),
                    source_time: Some(occurred_at.clone()),
                    source_time_status: Some(if occurred_at.is_some() {
                        SourceTimeStatus::Known
                    } else {
                        SourceTimeStatus::Unknown
                    }),
                    extensions: BTreeMap::new(),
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
                    value: record.data.clone(),
                    media_type: Some("application/json".to_owned()),
                    extensions: BTreeMap::new(),
                },
                provenance: Provenance {
                    source: "claude".to_owned(),
                    source_id: Some(Some(source_id.to_owned())),
                    ingestor: "recall.claude".to_owned(),
                    actor: Some(Some(
                        match record.kind.as_str() {
                            "tool_result" => "tool",
                            other => other,
                        }
                        .to_owned(),
                    )),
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
            };
            let mut retained = event.clone();
            retained.content_hash.clear();
            retained.retained_payload_hash.clear();
            retained.times.ingested_at.clear();
            let bytes = serde_json::to_vec(&retained)
                .map_err(|error| ConversionError::Serialization(error.to_string()))?;
            let hash = format!(
                "sha256:{}",
                Sha256::digest(bytes)
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>()
            );
            event.revision = u64::from_str_radix(&hash[7..23], 16).unwrap_or(1).max(1);
            event.content_hash = hash.clone();
            event.retained_payload_hash = hash;
            Ok(event)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        archive::EventArchive,
        ingest::{import_jsonl, ImportPolicy, RecordOutcome},
    };
    use serde_json::Value;

    #[test]
    fn normalizes_stably_and_imports_authorized_events() {
        let session = crate::adapters::claude::parse(
            include_bytes!("../../tests/fixtures/claude-subagent.jsonl").as_slice(),
        )
        .unwrap();
        let first = to_events(&session, "test", "source", "notes", "2026-12-02T10:10:00Z").unwrap();
        let later = to_events(&session, "test", "source", "notes", "2026-12-03T10:10:00Z").unwrap();
        assert_eq!(
            first
                .iter()
                .map(|event| &event.content_hash)
                .collect::<Vec<_>>(),
            later
                .iter()
                .map(|event| &event.content_hash)
                .collect::<Vec<_>>()
        );
        assert_eq!(first[1].kind, EventKind::ToolCall);
        assert_eq!(
            first[1].lineage.parent_event_id,
            Some(Some(
                "claude:fixture-claude-session:fixture-assistant-1".into()
            ))
        );
        assert_eq!(
            first[1].lineage.native.as_ref().unwrap().as_ref().unwrap()["source_record"]["part"]
                ["input"]["description"],
            "Inspect the sample module"
        );
        assert_eq!(first[3].kind, EventKind::ToolResult);
        assert_eq!(
            first[3].lineage.parent_event_id,
            Some(Some(
                "claude:fixture-claude-session:fixture-tool-result-1".into()
            ))
        );
        assert_eq!(first[5].kind, EventKind::Assistant);
        assert_eq!(
            first[5].lineage.parent_event_id,
            Some(Some(
                "claude:fixture-claude-session:fixture-tool-result-1".into()
            ))
        );
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events.sqlite")).unwrap();
        let policy = ImportPolicy {
            namespace: "test".into(),
            source_id: "source".into(),
            collection_id: "notes".into(),
            collection_name: None,
        };
        let lines = first
            .iter()
            .map(|event| serde_json::to_string(event).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        let outcomes = import_jsonl(lines.as_bytes(), &archive, &policy).unwrap();
        assert!(outcomes.iter().all(|outcome| matches!(
            outcome.outcome,
            RecordOutcome::Accepted | RecordOutcome::Duplicate
        )));
    }

    #[test]
    fn namespaces_subagent_records_separately_from_parent_session() {
        let input = b"{\"type\":\"assistant\",\"uuid\":\"same\",\"parentUuid\":null,\"sessionId\":\"s\",\"agentId\":\"agent-7\"}\n";
        let session = crate::adapters::claude::parse(input.as_slice()).unwrap();
        let events = to_events(&session, "n", "source", "c", "now").unwrap();
        assert_eq!(events[0].event_id, "claude:s:agent:agent-7:same");
        assert_eq!(events[0].lineage.correlation_id, Some(Some("s".into())));
    }
    #[test]
    fn rejects_repeated_tool_result_identity_before_import() {
        let input = concat!(
            "{\"type\":\"user\",\"uuid\":\"first\",\"sessionId\":\"s\",\"message\":{\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"call\",\"content\":\"one\"}]}}\n",
            "{\"type\":\"user\",\"uuid\":\"second\",\"sessionId\":\"s\",\"message\":{\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"call\",\"content\":\"two\"}]}}\n");
        let session = crate::adapters::claude::parse(input.as_bytes()).unwrap();
        assert!(
            matches!(to_events(&session, "n", "s", "c", "now"), Err(ConversionError::DuplicateRecordId(id)) if id == "claude:s:tool_result:call")
        );
    }

    #[test]
    fn rejects_missing_identity_and_unsupported_input() {
        let mut session = ClaudeSession {
            session_id: None,
            records: vec![],
            unsupported: vec![],
            incomplete_tail: false,
            agent_id: None,
        };
        assert_eq!(
            to_events(&session, "n", "s", "c", "now"),
            Err(ConversionError::MissingSessionId)
        );
        session.session_id = Some("s".into());
        session
            .unsupported
            .push(crate::adapters::claude::UnsupportedEntry {
                line: 1,
                entry_type: Some("progress".into()),
                data: Value::Null,
            });
        assert_eq!(
            to_events(&session, "n", "s", "c", "now"),
            Err(ConversionError::UnsupportedEntry("progress".into()))
        );
    }
}
