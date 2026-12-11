use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

mod double_option {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<T, S>(value: &Option<Option<T>>, serializer: S) -> Result<S::Ok, S::Error>
    where
        T: Serialize,
        S: Serializer,
    {
        value.serialize(serializer)
    }

    pub fn deserialize<'de, T, D>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
    where
        T: Deserialize<'de>,
        D: Deserializer<'de>,
    {
        Ok(Some(Option::<T>::deserialize(deserializer)?))
    }
}

type Extensions = BTreeMap<String, Value>;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(untagged)]
pub enum Revision {
    Number(u64),
    String(String),
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ScopeKind {
    Private,
    User,
    Collection,
    Workspace,
    Public,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ContentType {
    Text,
    Json,
    Reference,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum FidelityLevel {
    Verbatim,
    Normalized,
    Summarized,
    Derived,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Lifecycle {
    Active,
    Superseded,
    Withdrawn,
    Expired,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    Message,
    ToolCall,
    ToolResult,
    System,
    User,
    Assistant,
    Observation,
    Decision,
    Artifact,
    Other,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum EventRole {
    System,
    Developer,
    User,
    Assistant,
    Tool,
    Agent,
    Other,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum SourceTimeStatus {
    Known,
    Unknown,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Redaction {
    pub reason: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub field: Option<Option<String>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub reference: Option<Option<String>>,
    #[serde(flatten)]
    pub extensions: Extensions,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Truncation {
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original_length: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retained_length: Option<u64>,
    #[serde(flatten)]
    pub extensions: Extensions,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct UnavailableField {
    pub field: String,
    pub reason: String,
    #[serde(flatten)]
    pub extensions: Extensions,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct EventV1 {
    pub schema_version: u8,
    pub namespace: String,
    pub source_id: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub session_id: Option<Option<String>>,
    pub event_id: String,
    pub revision: u64,
    pub content_hash: String,
    pub retained_payload_hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub kind: EventKind,
    pub role: EventRole,
    pub lineage: EventLineage,
    pub times: EventTimes,
    pub scope: Scope,
    pub content: TypedContent,
    pub provenance: Provenance,
    pub fidelity: Fidelity,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: Extensions,
    #[serde(flatten)]
    pub extensions: Extensions,
}

impl EventV1 {
    pub(crate) fn matches_discovery_scope(
        &self,
        project: Option<&str>,
        harness: Option<&str>,
    ) -> bool {
        project.is_none_or(|value| {
            self.scope.extensions.get("project").and_then(Value::as_str) == Some(value)
        }) && harness.is_none_or(|value| self.provenance.source == value)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct EventLineage {
    pub root_event_id: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub parent_event_id: Option<Option<String>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub causation_id: Option<Option<String>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub correlation_id: Option<Option<String>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub native: Option<Option<Extensions>>,
    #[serde(flatten)]
    pub extensions: Extensions,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct EventTimes {
    pub occurred_at: Option<String>,
    pub ingested_at: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub source_time: Option<Option<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_time_status: Option<SourceTimeStatus>,
    #[serde(flatten)]
    pub extensions: Extensions,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Scope {
    pub kind: ScopeKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audience: Option<Vec<String>>,
    #[serde(flatten)]
    pub extensions: Extensions,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct TypedContent {
    #[serde(rename = "type")]
    pub content_type: ContentType,
    pub value: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media_type: Option<String>,
    #[serde(flatten)]
    pub extensions: Extensions,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Provenance {
    pub source: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub source_id: Option<Option<String>>,
    pub ingestor: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub actor: Option<Option<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transformations: Option<Vec<String>>,
    #[serde(flatten)]
    pub extensions: Extensions,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Fidelity {
    pub level: FidelityLevel,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub losses: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unavailable_artifacts: Option<Vec<UnavailableArtifact>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub redactions: Option<Vec<Redaction>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truncations: Option<Vec<Truncation>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unavailable_fields: Option<Vec<UnavailableField>>,
    #[serde(flatten)]
    pub extensions: Extensions,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct UnavailableArtifact {
    pub reference: String,
    pub reason: String,
    #[serde(flatten)]
    pub extensions: Extensions,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ManagedMemoryV1 {
    pub recall: Recall,
    #[serde(flatten)]
    pub extensions: Extensions,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Recall {
    pub schema_version: u8,
    pub id: String,
    pub kind: String,
    pub scope: RecallScope,
    pub lifecycle: Lifecycle,
    pub evidence: Vec<Evidence>,
    pub timestamps: Timestamps,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_at: Option<VerifiedAt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supersedes: Option<Vec<MemoryRevisionRef>>,
    #[serde(flatten)]
    pub extensions: Extensions,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct RecallScope {
    pub kind: ScopeKind,
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audience: Option<Vec<String>>,
    #[serde(flatten)]
    pub extensions: Extensions,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Timestamps {
    pub created_at: String,
    pub updated_at: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub valid_from: Option<Option<String>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub valid_until: Option<Option<String>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub review_after: Option<Option<String>>,
    #[serde(flatten)]
    pub extensions: Extensions,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct VerifiedAt {
    pub at: String,
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event_revision: Option<Revision>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub document_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub document_revision: Option<Revision>,
    #[serde(flatten)]
    pub extensions: Extensions,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Evidence {
    pub kind: EvidenceKind,
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event_revision: Option<Revision>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub document_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub document_revision: Option<Revision>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub observed_at: Option<Option<String>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub quote: Option<Option<String>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub uri: Option<Option<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derivation: Option<String>,
    #[serde(flatten)]
    pub extensions: Extensions,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceKind {
    Asserted,
    Derived,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct MemoryRevisionRef {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<Revision>,
    #[serde(flatten)]
    pub extensions: Extensions,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use std::{fs, path::Path};

    fn roundtrip(path: &str) {
        let input: Value = serde_json::from_str(
            &fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(path)).unwrap(),
        )
        .unwrap();
        let output = if path.ends_with("event-v1.example.json") {
            serde_json::to_value(serde_json::from_value::<EventV1>(input.clone()).unwrap()).unwrap()
        } else {
            serde_json::to_value(serde_json::from_value::<ManagedMemoryV1>(input.clone()).unwrap())
                .unwrap()
        };
        assert_eq!(output, input);
    }

    #[test]
    fn double_option_distinguishes_absent_and_null() {
        let absent: EventLineage = serde_json::from_value(serde_json::json!({
            "root_event_id": "root"
        }))
        .unwrap();
        let explicit_null: EventLineage = serde_json::from_value(serde_json::json!({
            "root_event_id": "root",
            "parent_event_id": null
        }))
        .unwrap();

        assert_eq!(absent.parent_event_id, None);
        assert_eq!(explicit_null.parent_event_id, Some(None));
        assert_eq!(
            serde_json::to_value(explicit_null).unwrap(),
            serde_json::json!({ "root_event_id": "root", "parent_event_id": null })
        );
    }

    #[test]
    fn event_example_roundtrips() {
        roundtrip("schemas/event-v1.example.json");
    }

    #[test]
    fn managed_memory_example_roundtrips() {
        roundtrip("schemas/managed-memory-v1.example.json");
    }
}
