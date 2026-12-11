use serde_json::Value;
use std::fs;
use std::path::Path;

fn example(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("schemas")
        .join(name);
    let contents = fs::read_to_string(path).expect("example JSON should be readable");
    serde_json::from_str(&contents).expect("example should be valid JSON")
}

fn schema(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("schemas")
        .join(name);
    let contents = fs::read_to_string(path).expect("schema JSON should be readable");
    serde_json::from_str(&contents).expect("schema should be valid JSON")
}

fn required(schema: &Value, fields: &[&str]) {
    let required = schema["required"]
        .as_array()
        .expect("schema required should be an array");
    for field in fields {
        assert!(
            required.iter().any(|value| value.as_str() == Some(field)),
            "schema must require {field}"
        );
    }
}

fn declared(schema: &Value, fields: &[&str]) {
    for field in fields {
        assert!(
            schema["properties"][field].is_object(),
            "schema must declare {field}"
        );
    }
}

#[test]
fn event_schema_requires_identity_scope_content_and_fidelity() {
    let event = schema("event-v1.schema.json");
    required(
        &event,
        &[
            "schema_version",
            "namespace",
            "source_id",
            "session_id",
            "event_id",
            "revision",
            "content_hash",
            "retained_payload_hash",
            "name",
            "kind",
            "role",
            "lineage",
            "times",
            "scope",
            "content",
            "provenance",
            "fidelity",
        ],
    );
    required(
        &event["properties"]["lineage"],
        &["root_event_id", "native"],
    );
    required(
        &event["properties"]["times"],
        &["occurred_at", "ingested_at"],
    );
    required(&event["properties"]["scope"], &["kind", "id"]);
    required(&event["properties"]["content"], &["blocks"]);
    required(&event["properties"]["fidelity"], &["level"]);
    declared(
        &event["properties"]["fidelity"],
        &["losses", "confidence", "unavailable_artifacts"],
    );
}

#[test]
fn managed_memory_schema_requires_nested_recall_contract() {
    let memory = schema("managed-memory-v1.schema.json");
    required(
        &memory,
        &[
            "schema_version",
            "id",
            "kind",
            "scope",
            "lifecycle",
            "evidence",
            "timestamps",
        ],
    );
    required(&memory["properties"]["scope"], &["kind", "id"]);
    required(
        &memory["properties"]["timestamps"],
        &["created_at", "updated_at", "valid_from", "valid_until"],
    );
    declared(
        &memory["properties"]["timestamps"],
        &["valid_from", "valid_until", "review_after"],
    );
    declared(
        &memory["properties"]["evidence"]["items"],
        &["source", "document_revision", "event_revision"],
    );
    required(
        &memory["properties"]["evidence"]["items"]["properties"]["event"],
        &["namespace", "source_id", "event_id", "revision"],
    );
    required(
        &memory["properties"]["verified_at"]["oneOf"][1],
        &["at", "source"],
    );
    assert_eq!(
        memory["properties"]["lifecycle"]["enum"]
            .as_array()
            .unwrap(),
        &[
            Value::String("active".into()),
            Value::String("superseded".into()),
            Value::String("withdrawn".into()),
            Value::String("expired".into())
        ]
    );
}

#[test]
fn event_example_preserves_identity_lineage_scope_content_and_provenance() {
    let event = example("event-v1.example.json");

    assert_eq!(event["schema_version"].as_u64(), Some(1));
    assert_eq!(event["namespace"].as_str(), Some("org.example.notes"));
    assert_eq!(
        event["event_id"].as_str(),
        Some("evt_01J8R6M4Q2N7T5V9K3W1X0Y6ZA")
    );
    assert_eq!(event["revision"].as_u64(), Some(1));
    assert_eq!(
        event["content_hash"].as_str(),
        Some("sha256:2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824")
    );
    assert_eq!(event["kind"].as_str(), Some("message"));

    assert_eq!(
        event["lineage"]["root_event_id"].as_str(),
        Some("evt_01J8R6M4Q2N7T5V9K3W1X0Y6ZA")
    );
    assert!(event["lineage"]["parent_event_id"].is_null());
    assert!(event["lineage"]["causation_id"].is_null());
    assert_eq!(
        event["lineage"]["correlation_id"].as_str(),
        Some("capture_2026_09_14_001")
    );

    assert_eq!(event["scope"]["kind"].as_str(), Some("collection"));
    assert_eq!(event["scope"]["id"].as_str(), Some("project-notes"));
    assert_eq!(
        event["scope"]["audience"].as_array().unwrap(),
        &[Value::String("owner".into())]
    );

    assert_eq!(event["content"]["type"].as_str(), Some("text"));
    let blocks = event["content"]["blocks"]
        .as_array()
        .expect("content blocks should be an array");
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0]["type"].as_str(), Some("text"));
    assert_eq!(
        blocks[0]["value"].as_str(),
        Some("The Northstar release review is scheduled for 2026-10-02.")
    );
    assert_eq!(blocks[0]["role"].as_str(), Some("user"));
    assert_eq!(blocks[0]["fidelity"]["level"].as_str(), Some("normalized"));
    assert_eq!(
        event["content"]["value"].as_str(),
        Some("The Northstar release review is scheduled for 2026-10-02.")
    );
    assert_eq!(
        event["content"]["media_type"].as_str(),
        Some("text/plain; charset=utf-8")
    );
    assert_eq!(
        event["provenance"]["source"].as_str(),
        Some("meeting-notes")
    );
    assert_eq!(
        event["provenance"]["source_id"].as_str(),
        Some("minutes-2026-09-14")
    );
    assert_eq!(
        event["provenance"]["ingestor"].as_str(),
        Some("recall-cli/1.0")
    );
    assert_eq!(event["provenance"]["actor"].as_str(), Some("user:local"));
    assert_eq!(
        event["provenance"]["transformations"].as_array().unwrap(),
        &[Value::String("markdown-extraction".into())]
    );

    assert_eq!(event["fidelity"]["level"].as_str(), Some("normalized"));
    assert_eq!(
        event["fidelity"]["losses"].as_array().unwrap(),
        &[Value::String("formatting".into())]
    );
    assert_eq!(event["fidelity"]["confidence"].as_f64(), Some(1.0));
    assert!(event["fidelity"]["unavailable_artifacts"]
        .as_array()
        .unwrap()
        .is_empty());
}

#[test]
fn managed_memory_example_preserves_nested_metadata_and_ordinary_frontmatter() {
    let document = example("managed-memory-v1.example.json");
    let memory = &document["recall"];
    assert_eq!(memory["schema_version"].as_u64(), Some(1));
    assert_eq!(memory["id"].as_str(), Some("mem_northstar_release_review"));
    assert_eq!(memory["kind"].as_str(), Some("fact"));
    assert_eq!(memory["lifecycle"].as_str(), Some("active"));
    assert_eq!(memory["scope"]["kind"].as_str(), Some("collection"));
    assert_eq!(memory["scope"]["id"].as_str(), Some("project-notes"));
    assert_eq!(
        memory["scope"]["audience"].as_array().unwrap(),
        &[Value::String("owner".into())]
    );
    assert_eq!(
        memory["evidence"][0]["source"].as_str(),
        Some("meeting-notes/2026-09-14.md")
    );
    assert_eq!(memory["evidence"][0]["document_revision"].as_u64(), Some(3));
    assert_eq!(memory["evidence"][0]["event_revision"].as_u64(), Some(1));
    assert_eq!(memory["evidence"][1]["kind"].as_str(), Some("derived"));
    assert_eq!(
        memory["evidence"][1]["derivation"].as_str(),
        Some("Normalized the stated date to ISO 8601.")
    );
    assert_eq!(
        memory["timestamps"]["valid_from"].as_str(),
        Some("2026-09-14T10:42:03Z")
    );
    assert!(memory["timestamps"]["valid_until"].is_null());
    assert_eq!(
        memory["timestamps"]["review_after"].as_str(),
        Some("2026-10-01T09:00:00Z")
    );
    assert_eq!(
        memory["verified_at"]["source"].as_str(),
        Some("meeting-notes/2026-09-14.md")
    );
    assert_eq!(memory["verified_at"]["document_revision"].as_u64(), Some(3));
    assert_eq!(document["date"].as_str(), Some("2026-09-14"));
    assert_eq!(
        document["tags"].as_array().unwrap(),
        &[
            Value::String("release".into()),
            Value::String("northstar".into())
        ]
    );
    assert!(document.get("schema_version").is_none());
    assert!(document.get("id").is_none());
}
