use crate::contracts::{EventV1, Redaction};
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

/// Explicit source/tool policy and named-field redaction rules for retained payloads.
#[derive(Clone, Debug, Default)]
pub struct CapturePolicy {
    pub allowed_sources: BTreeSet<String>,
    pub allowed_tools: BTreeSet<String>,
    pub redacted_fields: BTreeSet<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CapturePolicyConfig {
    allowed_sources: BTreeSet<String>,
    allowed_tools: BTreeSet<String>,
    #[serde(default)]
    redacted_fields: BTreeSet<String>,
}

impl<'de> Deserialize<'de> for CapturePolicy {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let config = CapturePolicyConfig::deserialize(deserializer)?;
        if config.allowed_sources.is_empty() || config.allowed_tools.is_empty() {
            return Err(serde::de::Error::custom(
                "capture policy must explicitly allow at least one source and tool",
            ));
        }
        if config
            .allowed_sources
            .iter()
            .chain(config.allowed_tools.iter())
            .any(|v| v.trim().is_empty())
        {
            return Err(serde::de::Error::custom(
                "capture policy allowlist entries must not be empty",
            ));
        }
        if config.redacted_fields.iter().any(|v| v.trim().is_empty()) {
            return Err(serde::de::Error::custom(
                "redacted field names must not be empty",
            ));
        }
        Ok(Self {
            allowed_sources: config.allowed_sources,
            allowed_tools: config.allowed_tools,
            redacted_fields: config.redacted_fields,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum CaptureDecision {
    Captured(EventV1),
    Disabled { source: String },
    ToolNotAllowed { tool: String },
}

impl CapturePolicy {
    pub fn apply(&self, event: &EventV1, tool: &str) -> CaptureDecision {
        if !self.allowed_sources.contains(&event.provenance.source) {
            return CaptureDecision::Disabled {
                source: event.provenance.source.clone(),
            };
        }
        if !self.allowed_tools.contains(tool) {
            return CaptureDecision::ToolNotAllowed {
                tool: tool.to_owned(),
            };
        }
        let mut event = event.clone();
        let mut payload =
            serde_json::to_value(&event).expect("EventV1 serialization is infallible");
        let mut paths = Vec::new();
        redact_payload(&mut payload, &self.redacted_fields, &mut paths);
        event = serde_json::from_value(payload).expect("redacted EventV1 remains valid");
        if !paths.is_empty() {
            let redactions = event.fidelity.redactions.get_or_insert_with(Vec::new);
            let mut known: BTreeSet<String> = redactions.iter().map(|r| r.reason.clone()).collect();
            for path in paths {
                let marker = format!("capture_policy:{path}");
                if known.insert(marker.clone()) {
                    redactions.push(Redaction {
                        reason: marker,
                        field: None,
                        reference: None,
                        extensions: Default::default(),
                    });
                }
            }
            let transforms = event
                .provenance
                .transformations
                .get_or_insert_with(Vec::new);
            if !transforms
                .iter()
                .any(|v| v == "capture_named_field_redaction")
            {
                transforms.push("capture_named_field_redaction".into());
            }
            let bytes = canonical_json(&retained_payload(&event));
            let hash = format!(
                "sha256:{}",
                Sha256::digest(&bytes)
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>()
            );
            event.content_hash = hash.clone();
            event.retained_payload_hash = hash.clone();
            if content_derived_revision(&event) {
                event.revision = u64::from_str_radix(&hash[7..23], 16).unwrap_or(1).max(1);
            }
        }
        CaptureDecision::Captured(event)
    }
}

fn content_derived_revision(event: &EventV1) -> bool {
    matches!(
        event.provenance.source.as_str(),
        "omp" | "hermes" | "claude"
    )
}

// This is policy-based named-field redaction, not general secret detection.
fn redact_payload(value: &mut Value, fields: &BTreeSet<String>, redacted: &mut Vec<String>) {
    fn walk(value: &mut Value, fields: &BTreeSet<String>, path: &str, redacted: &mut Vec<String>) {
        match value {
            Value::Object(map) => {
                for (key, child) in map.iter_mut() {
                    let next = format!("{path}.{key}");
                    if fields.contains(key) {
                        *child = Value::String("[REDACTED]".into());
                        redacted.push(next);
                    } else {
                        walk(child, fields, &next, redacted);
                    }
                }
            }
            Value::Array(items) => {
                for (i, child) in items.iter_mut().enumerate() {
                    walk(child, fields, &format!("{path}[{i}]"), redacted);
                }
            }
            _ => {}
        }
    }
    if let Value::Object(root) = value {
        for (key, child) in root.iter_mut() {
            match key.as_str() {
                "fidelity" => {
                    if let Value::Object(map) = child {
                        for (name, v) in map.iter_mut() {
                            if matches!(
                                name.as_str(),
                                "redactions"
                                    | "truncations"
                                    | "unavailable_fields"
                                    | "unavailable_artifacts"
                            ) {
                                if let Value::Array(records) = v {
                                    for (i, record) in records.iter_mut().enumerate() {
                                        if let Value::Object(record) = record {
                                            for (field, value) in record.iter_mut() {
                                                if field == "reference" {
                                                    if fields.contains("data")
                                                        || fields.contains("reference")
                                                    {
                                                        *value = Value::String("[REDACTED]".into());
                                                        redacted.push(format!(
                                                            "fidelity.{name}[{i}].{field}"
                                                        ));
                                                    }
                                                    continue;
                                                }
                                                if matches!(
                                                    field.as_str(),
                                                    "reason"
                                                        | "field"
                                                        | "original_length"
                                                        | "retained_length"
                                                ) {
                                                    continue;
                                                }
                                                let path = format!("fidelity.{name}[{i}].{field}");
                                                if fields.contains(field) {
                                                    *value = Value::String("[REDACTED]".into());
                                                    redacted.push(path);
                                                } else {
                                                    walk(value, fields, &path, redacted);
                                                }
                                            }
                                        }
                                    }
                                }
                            } else if !matches!(name.as_str(), "level" | "losses" | "confidence") {
                                let path = format!("fidelity.{name}");
                                if fields.contains(name) {
                                    *v = Value::String("[REDACTED]".into());
                                    redacted.push(path);
                                } else {
                                    walk(v, fields, &path, redacted);
                                }
                            }
                        }
                    }
                }
                "content" | "lineage" | "times" | "scope" | "provenance" => {
                    if let Value::Object(map) = child {
                        for (name, v) in map.iter_mut() {
                            let structural = match key.as_str() {
                                "content" => matches!(name.as_str(), "type" | "media_type"),
                                "lineage" => matches!(
                                    name.as_str(),
                                    "root_event_id"
                                        | "parent_event_id"
                                        | "causation_id"
                                        | "correlation_id"
                                ),
                                "times" => matches!(
                                    name.as_str(),
                                    "occurred_at"
                                        | "ingested_at"
                                        | "source_time"
                                        | "source_time_status"
                                ),
                                "scope" => matches!(name.as_str(), "kind" | "audience" | "id"),
                                "provenance" => matches!(
                                    name.as_str(),
                                    "source"
                                        | "source_id"
                                        | "ingestor"
                                        | "actor"
                                        | "transformations"
                                ),
                                "fidelity" => matches!(
                                    name.as_str(),
                                    "level"
                                        | "losses"
                                        | "confidence"
                                        | "unavailable_artifacts"
                                        | "redactions"
                                        | "truncations"
                                        | "unavailable_fields"
                                ),
                                _ => unreachable!(),
                            };
                            if !structural {
                                let path = format!("{key}.{name}");
                                if fields.contains(name) && name != "value" && name != "native" {
                                    *v = Value::String("[REDACTED]".into());
                                    redacted.push(path);
                                } else {
                                    walk(v, fields, &path, redacted);
                                }
                            }
                        }
                    }
                }
                "metadata" | "extensions" => walk(child, fields, key, redacted),
                "schema_version"
                | "namespace"
                | "source_id"
                | "session_id"
                | "event_id"
                | "revision"
                | "content_hash"
                | "retained_payload_hash"
                | "name"
                | "kind"
                | "role" => {}
                _ => {
                    if fields.contains(key) {
                        *child = Value::String("[REDACTED]".into());
                        redacted.push(key.clone());
                    } else {
                        walk(child, fields, key, redacted);
                    }
                }
            }
        }
    }
    redacted.sort();
    redacted.dedup();
}

fn retained_payload(event: &EventV1) -> Value {
    let mut value = serde_json::to_value(event).expect("EventV1 serialization is infallible");
    if let Value::Object(object) = &mut value {
        object.remove("content_hash");
        object.remove("retained_payload_hash");
        if content_derived_revision(event) {
            object.remove("revision");
        }
        if let Some(Value::Object(times)) = object.get_mut("times") {
            times.remove("ingested_at");
        }
    }
    value
}

fn canonical_json(value: &Value) -> Vec<u8> {
    fn sorted(value: &Value) -> Value {
        match value {
            Value::Object(map) => {
                let mut keys: Vec<_> = map.keys().collect();
                keys.sort();
                let mut output = serde_json::Map::new();
                for key in keys {
                    output.insert(key.clone(), sorted(&map[key]));
                }
                Value::Object(output)
            }
            Value::Array(values) => Value::Array(values.iter().map(sorted).collect()),
            _ => value.clone(),
        }
    }
    serde_json::to_vec(&sorted(value)).expect("JSON serialization is infallible")
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::contracts::*;
    use serde_json::json;

    fn event() -> EventV1 {
        EventV1 {
            schema_version: 1,
            namespace: "ns".into(),
            source_id: "sid".into(),
            session_id: None,
            event_id: "eid".into(),
            revision: 1,
            content_hash: "hash".into(),
            retained_payload_hash: "payload".into(),
            name: None,
            kind: EventKind::User,
            role: EventRole::User,
            lineage: EventLineage {
                parent_event_id: None,
                root_event_id: "root".into(),
                causation_id: None,
                correlation_id: None,
                native: Some(Some(
                    [("credential".into(), json!("duplicate-secret"))].into(),
                )),
                extensions: Default::default(),
            },
            times: EventTimes {
                occurred_at: None,
                ingested_at: "now".into(),
                source_time: None,
                source_time_status: Some(SourceTimeStatus::Known),
                extensions: Default::default(),
            },
            scope: Scope {
                kind: ScopeKind::Private,
                audience: None,
                extensions: Default::default(),
            },
            content: TypedContent {
                content_type: ContentType::Text,
                value: json!({"text":"hello", "nested":{"api_key":"secret"}, "items":[{"password":"pw"}]}),
                media_type: None,
                extensions: Default::default(),
            },
            provenance: Provenance {
                source: "cli".into(),
                source_id: None,
                ingestor: "test".into(),
                actor: None,
                transformations: None,
                extensions: Default::default(),
            },
            fidelity: Fidelity {
                level: FidelityLevel::Verbatim,
                losses: None,
                confidence: None,
                unavailable_artifacts: None,
                redactions: None,
                truncations: None,
                unavailable_fields: None,
                extensions: Default::default(),
            },
            metadata: [("password".into(), json!("duplicate-secret"))].into(),
            extensions: Default::default(),
        }
    }
    fn policy() -> CapturePolicy {
        CapturePolicy {
            allowed_sources: ["cli".into(), "omp".into(), "hermes".into()].into(),
            allowed_tools: ["terminal".into()].into(),
            redacted_fields: ["api_key".into(), "password".into(), "credential".into()].into(),
        }
    }
    #[test]
    fn explicitly_redacts_unavailable_artifact_references() {
        let mut original = event();
        let fidelity = serde_json::json!({"level": "verbatim", "unavailable_artifacts": [{"reference": "blob:sha256:secret", "reason": "not retained"}]});
        original.fidelity = serde_json::from_value(fidelity).unwrap();
        let mut policy = policy();
        policy.redacted_fields = ["reference".into()].into();
        let CaptureDecision::Captured(out) = policy.apply(&original, "terminal") else {
            panic!()
        };
        assert!(!serde_json::to_string(&out)
            .unwrap()
            .contains("blob:sha256:secret"));
        assert_eq!(
            serde_json::to_value(&out.fidelity).unwrap()["unavailable_artifacts"][0]["reference"],
            "[REDACTED]"
        );
    }

    #[test]
    fn recursively_redacts_named_fields_and_preserves_identity() {
        let original = event();
        let CaptureDecision::Captured(out) = policy().apply(&original, "terminal") else {
            panic!()
        };
        assert_eq!(out.content.value["nested"]["api_key"], "[REDACTED]");
        assert_eq!(out.content.value["items"][0]["password"], "[REDACTED]");
        assert_eq!(out.event_id, original.event_id);
        assert_ne!(out.content_hash, original.content_hash);
        assert_eq!(out.content_hash, out.retained_payload_hash);
        assert_eq!(out.fidelity.redactions.as_ref().unwrap().len(), 4);
        let serialized = serde_json::to_string(&out).unwrap();
        assert!(!serialized.contains("duplicate-secret"));
        assert!(!serialized.contains("secret\""));
        let mut changed_ingest = out.clone();
        changed_ingest.times.ingested_at = "later".into();
        changed_ingest.retained_payload_hash = "prior hash".into();
        let CaptureDecision::Captured(again) = policy().apply(&changed_ingest, "terminal") else {
            panic!()
        };
        assert_eq!(out.retained_payload_hash, again.retained_payload_hash);
    }
    #[test]
    fn redacts_flattened_extension_fields_before_capture() {
        let mut e = event();
        e.content
            .extensions
            .insert("api_key".into(), json!("content-secret"));
        e.lineage
            .extensions
            .insert("password".into(), json!("lineage-secret"));
        e.scope.extensions.insert(
            "token_details".into(),
            json!({"credential": "scope-secret"}),
        );
        e.provenance
            .extensions
            .insert("api_key".into(), json!("provenance-secret"));
        e.times
            .extensions
            .insert("password".into(), json!("time-secret"));
        e.extensions.insert("api_key".into(), json!("root-secret"));
        e.extensions
            .insert("extra".into(), json!({"password": "nested-root-secret"}));
        e.fidelity.redactions = Some(vec![Redaction {
            reason: "upstream".into(),
            field: None,
            reference: None,
            extensions: [("api_key".into(), json!("fidelity-record-secret"))].into(),
        }]);
        e.fidelity
            .extensions
            .insert("credential".into(), json!("fidelity-secret"));
        let CaptureDecision::Captured(out) = policy().apply(&e, "terminal") else {
            panic!()
        };
        let serialized = serde_json::to_string(&out).unwrap();
        for secret in [
            "content-secret",
            "lineage-secret",
            "scope-secret",
            "provenance-secret",
            "time-secret",
            "fidelity-secret",
            "root-secret",
            "nested-root-secret",
            "fidelity-record-secret",
        ] {
            assert!(!serialized.contains(secret), "leaked {secret}");
        }
        let CaptureDecision::Captured(retry) = policy().apply(&out, "terminal") else {
            panic!()
        };
        assert_eq!(out, retry);
    }

    #[test]
    fn redacted_secret_does_not_change_hash_or_derived_revision() {
        let mut a = event();
        a.provenance.source = "omp".into();
        a.revision = 42;
        let mut b = a.clone();
        b.content.value["nested"]["api_key"] = json!("different secret");
        b.lineage
            .native
            .as_mut()
            .unwrap()
            .as_mut()
            .unwrap()
            .insert("credential".into(), json!("other secret"));
        let CaptureDecision::Captured(a) = policy().apply(&a, "terminal") else {
            panic!()
        };
        let CaptureDecision::Captured(b) = policy().apply(&b, "terminal") else {
            panic!()
        };
        assert_eq!(a.content_hash, b.content_hash);
        assert_eq!(a.retained_payload_hash, b.retained_payload_hash);
        assert_eq!(a.revision, b.revision);
        let mut changed = b.clone();
        changed.content.value["text"] = json!("changed public content");
        let CaptureDecision::Captured(changed) = policy().apply(&changed, "terminal") else {
            panic!()
        };
        assert_ne!(a.content_hash, changed.content_hash);
        assert_ne!(a.revision, changed.revision);
    }
    #[test]
    fn externally_supplied_revision_is_preserved() {
        let mut e = event();
        e.revision = 99;
        let CaptureDecision::Captured(out) = policy().apply(&e, "terminal") else {
            panic!()
        };
        assert_eq!(out.revision, 99);
    }
    #[test]
    fn disabled_source_is_not_captured() {
        assert_eq!(
            policy().apply(
                &{
                    let mut e = event();
                    e.provenance.source = "other".into();
                    e
                },
                "terminal"
            ),
            CaptureDecision::Disabled {
                source: "other".into()
            }
        );
    }
    #[test]
    fn applying_policy_twice_is_idempotent() {
        let p = policy();
        let CaptureDecision::Captured(first) = p.apply(&event(), "terminal") else {
            panic!()
        };
        let CaptureDecision::Captured(second) = p.apply(&first, "terminal") else {
            panic!()
        };
        assert_eq!(first, second);
        let mut derived = event();
        derived.provenance.source = "omp".into();
        let CaptureDecision::Captured(first) = p.apply(&derived, "terminal") else {
            panic!()
        };
        let CaptureDecision::Captured(second) = p.apply(&first, "terminal") else {
            panic!()
        };
        assert_eq!(first, second);
    }
    #[test]
    fn omp_adapter_redaction_is_stable_across_repeated_application() {
        let transcript = |secret: &str| {
            format!("{{\"type\":\"session\",\"version\":3,\"id\":\"session\"}}\n{{\"type\":\"message\",\"id\":\"m\",\"message\":{{\"role\":\"user\",\"content\":{{\"api_key\":\"{secret}\",\"text\":\"visible\"}}}}}}\n")
        };
        let normalize = |secret: &str| {
            let session = crate::adapters::omp::parse(transcript(secret).as_bytes()).unwrap();
            crate::adapters::omp::to_events(&session, "ns", "sid", "notes", "now")
                .unwrap()
                .remove(0)
        };
        let p = policy();
        let CaptureDecision::Captured(first) = p.apply(&normalize("one"), "terminal") else {
            panic!()
        };
        let CaptureDecision::Captured(second) = p.apply(&first, "terminal") else {
            panic!()
        };
        let CaptureDecision::Captured(other) = p.apply(&normalize("two"), "terminal") else {
            panic!()
        };
        assert_eq!(first, second);
        assert_eq!(first, other);
    }

    #[test]
    fn claude_redacted_changes_do_not_create_new_revisions() {
        let transcript = |secret: &str| {
            format!("{{\"type\":\"user\",\"uuid\":\"record\",\"sessionId\":\"session\",\"message\":{{\"role\":\"user\",\"content\":{{\"api_key\":\"{secret}\",\"text\":\"visible\"}}}}}}\n")
        };
        let normalize = |secret: &str| {
            let session = crate::adapters::claude::parse(transcript(secret).as_bytes()).unwrap();
            crate::adapters::claude_events::to_events(&session, "ns", "sid", "notes", "now")
                .unwrap()
                .remove(0)
        };
        let mut p = policy();
        p.allowed_sources.insert("claude".into());
        let CaptureDecision::Captured(first) = p.apply(&normalize("one"), "terminal") else {
            panic!()
        };
        let CaptureDecision::Captured(second) = p.apply(&normalize("two"), "terminal") else {
            panic!()
        };
        let CaptureDecision::Captured(retry) = p.apply(&first, "terminal") else {
            panic!()
        };
        assert_eq!(first, second);
        assert_eq!(first, retry);
    }

    #[test]
    fn config_requires_explicit_nonempty_allowlists() {
        assert!(serde_json::from_str::<CapturePolicy>(r#"{"allowed_sources":["cli"],"allowed_tools":["terminal"],"redacted_fields":["password"]}"#).is_ok());
        for config in [
            r#"{}"#,
            r#"{"allowed_sources":[],"allowed_tools":["terminal"]}"#,
            r#"{"allowed_sources":["cli"],"allowed_tools":[]}"#,
            r#"{"allowed_sources":[" "],"allowed_tools":["terminal"]}"#,
            r#"{"allowed_sources":["cli"],"allowed_tools":["terminal"],"redacted_fields":[""]}"#,
            r#"{"allowed_sources":["cli"],"allowed_tools":["terminal"],"unexpected":true}"#,
        ] {
            assert!(
                serde_json::from_str::<CapturePolicy>(config).is_err(),
                "accepted {config}"
            );
        }
    }

    #[test]
    fn config_policy_denies_unlisted_source_and_tool() {
        let p: CapturePolicy =
            serde_json::from_value(json!({"allowed_sources":["cli"],"allowed_tools":["terminal"]}))
                .unwrap();
        assert_eq!(
            p.apply(
                &{
                    let mut e = event();
                    e.provenance.source = "browser".into();
                    e
                },
                "terminal"
            ),
            CaptureDecision::Disabled {
                source: "browser".into()
            }
        );
        assert_eq!(
            p.apply(&event(), "editor"),
            CaptureDecision::ToolNotAllowed {
                tool: "editor".into()
            }
        );
    }
}
