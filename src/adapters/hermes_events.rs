use crate::adapters::hermes::{HermesMessage, HermesSession};
use crate::contracts::{
    ContentType, EventKind, EventLineage, EventRole, EventTimes, EventV1, Fidelity, FidelityLevel,
    Provenance, Scope, ScopeKind, SourceTimeStatus, TypedContent,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// Convert a Unix timestamp in seconds without inventing precision beyond the source.
fn timestamp(value: f64) -> Option<String> {
    if !value.is_finite() || value < 0.0 {
        return None;
    }
    let seconds = value.floor() as i64;
    let nanos = ((value - seconds as f64) * 1_000_000_000.0).round() as u32;
    let (seconds, nanos) = if nanos == 1_000_000_000 {
        (seconds.checked_add(1)?, 0)
    } else {
        (seconds, nanos)
    };
    let days = seconds / 86_400;
    let day_seconds = seconds % 86_400;
    let (year, month, day) = civil_from_days(days);
    Some(format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{nanos:09}Z",
        day_seconds / 3600,
        day_seconds % 3600 / 60,
        day_seconds % 60
    ))
}

fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    year += i64::from(month <= 2);
    (year, month, day)
}

fn role(value: &str) -> EventRole {
    match value.to_ascii_lowercase().as_str() {
        "system" => EventRole::System,
        "developer" => EventRole::Developer,
        "user" => EventRole::User,
        "assistant" => EventRole::Assistant,
        "tool" | "function" => EventRole::Tool,
        "agent" => EventRole::Agent,
        _ => EventRole::Other,
    }
}

fn kind(role: &EventRole) -> EventKind {
    match role {
        EventRole::System => EventKind::System,
        EventRole::User => EventKind::User,
        EventRole::Assistant => EventKind::Assistant,
        EventRole::Tool => EventKind::ToolResult,
        _ => EventKind::Message,
    }
}

fn native_fields(session: &HermesSession, message: &HermesMessage) -> Value {
    let mut fields = BTreeMap::new();
    for (key, value) in &message.fields {
        fields.insert(key.clone(), value.clone().unwrap_or(Value::Null));
    }
    json!({
        "adapter": "hermes",
        "session_id": session.id,
        "session_source": session.source,
        "session_title": session.title,
        "parent_session_id": session.parent_session_id,
        "message_fields": fields,
        "active": message.active,
        "compacted": message.compacted,
    })
}

pub(crate) fn is_compression_summary(marker: &Value) -> bool {
    matches!(marker.as_i64(), Some(value) if value != 0) || marker.as_bool() == Some(true)
}

fn hash_payload(event: &EventV1) -> String {
    let mut retained = event.clone();
    retained.content_hash.clear();
    retained.retained_payload_hash.clear();
    retained.times.ingested_at.clear();
    let bytes = serde_json::to_vec(&retained).expect("EventV1 serialization is infallible");
    format!(
        "sha256:{}",
        Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    )
}

/// Normalize one Hermes session using explicit archive identity and scope.
pub fn to_events(
    session: &HermesSession,
    namespace: &str,
    source_id: &str,
    collection_id: &str,
    ingested_at: &str,
) -> Vec<EventV1> {
    session
        .messages
        .iter()
        .map(|message| {
            let occurred_at = timestamp(message.timestamp);
            let message_id = format!("{}:{}", session.id, message.id);
            let native = native_fields(session, message);
            let mut event = EventV1 {
                schema_version: 1,
                namespace: namespace.to_owned(),
                source_id: source_id.to_owned(),
                session_id: Some(Some(session.id.clone())),
                event_id: message_id.clone(),
                revision: 1,
                content_hash: String::new(),
                retained_payload_hash: String::new(),
                name: Some(format!("hermes.{}", message.role.to_ascii_lowercase())),
                kind: kind(&role(&message.role)),
                role: role(&message.role),
                lineage: EventLineage {
                    root_event_id: message_id,
                    parent_event_id: None,
                    causation_id: None,
                    correlation_id: Some(Some(session.id.clone())),
                    native: Some(Some(
                        [
                            ("adapter".to_owned(), json!("hermes")),
                            ("session".to_owned(), native),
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
                    content_type: ContentType::Text,
                    value: message
                        .content
                        .as_ref()
                        .map(|text| json!(text))
                        .unwrap_or(Value::Null),
                    media_type: Some("text/plain".to_owned()),
                    extensions: BTreeMap::new(),
                },
                provenance: Provenance {
                    source: "hermes".to_owned(),
                    source_id: Some(Some(session.source.clone())),
                    ingestor: "recall.hermes".to_owned(),
                    actor: Some(Some(message.role.clone())),
                    transformations: None,
                    extensions: BTreeMap::new(),
                },
                fidelity: Fidelity {
                    level: if message
                        .fields
                        .get("_compressed_summary")
                        .and_then(Option::as_ref)
                        .is_some_and(is_compression_summary)
                    {
                        FidelityLevel::Summarized
                    } else {
                        FidelityLevel::Verbatim
                    },
                    losses: None,
                    confidence: None,
                    unavailable_artifacts: None,
                    redactions: None,
                    truncations: None,
                    unavailable_fields: None,
                    extensions: BTreeMap::new(),
                },
                metadata: [
                    ("active".to_owned(), json!(message.active)),
                    ("compacted".to_owned(), json!(message.compacted)),
                ]
                .into_iter()
                .collect(),
                extensions: BTreeMap::new(),
            };
            let hash = hash_payload(&event);
            event.revision = u64::from_str_radix(&hash[7..23], 16).unwrap_or(1).max(1);
            event.content_hash = hash.clone();
            event.retained_payload_hash = hash;
            event
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> HermesSession {
        HermesSession {
            id: "sess-7".into(),
            source: "terminal".into(),
            title: Some("Example".into()),
            parent_session_id: Some("parent".into()),
            messages: vec![HermesMessage {
                id: 12,
                role: "assistant".into(),
                content: Some("hello".into()),
                timestamp: 1_700_000_000.25,
                active: Some(true),
                compacted: Some(false),
                fields: [
                    ("model".into(), Some(json!("test"))),
                    ("extra".into(), None),
                ]
                .into_iter()
                .collect(),
            }],
        }
    }

    #[test]
    fn maps_identity_scope_content_native_fields_and_time() {
        let events = to_events(
            &sample(),
            "private",
            "hermes-host",
            "collection-a",
            "2026-01-02T03:04:05Z",
        );
        let event = &events[0];
        assert_eq!(event.event_id, "sess-7:12");
        assert_eq!(event.session_id, Some(Some("sess-7".into())));
        assert_eq!(event.scope.extensions["id"], json!("collection-a"));
        assert_eq!(event.content.value, json!("hello"));
        assert_eq!(
            event.times.occurred_at.as_deref(),
            Some("2023-11-14T22:13:20.250000000Z")
        );
        assert_eq!(
            event.times.source_time,
            Some(event.times.occurred_at.clone())
        );
        let native = event.lineage.native.as_ref().unwrap().as_ref().unwrap();
        assert_eq!(native["session"]["message_fields"]["model"], json!("test"));
        assert_eq!(event.metadata["compacted"], json!(false));
        let mut generations = sample();
        generations.messages = vec![
            HermesMessage {
                id: 1,
                role: "assistant".into(),
                content: Some("compacted".into()),
                timestamp: 2.0,
                active: Some(false),
                compacted: Some(true),
                fields: BTreeMap::new(),
            },
            HermesMessage {
                id: 2,
                role: "assistant".into(),
                content: Some("active".into()),
                timestamp: 3.0,
                active: Some(true),
                compacted: Some(false),
                fields: BTreeMap::new(),
            },
        ];
        let events = to_events(
            &generations,
            "private",
            "hermes-host",
            "collection-a",
            "now",
        );
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].metadata["active"], json!(false));
        assert_eq!(events[0].metadata["compacted"], json!(true));
        assert_eq!(events[1].metadata["active"], json!(true));
        assert_eq!(events[1].metadata["compacted"], json!(false));
    }

    #[test]
    fn revision_tracks_session_title_and_message_state() {
        let session = sample();
        let original =
            to_events(&session, "private", "hermes-host", "collection-a", "now")[0].revision;
        assert_ne!(original, 0);

        let mut changed = session.clone();
        changed.title = Some("Renamed".into());
        assert_ne!(
            original,
            to_events(&changed, "private", "hermes-host", "collection-a", "now")[0].revision
        );

        let mut changed = session.clone();
        changed.messages[0].active = Some(false);
        assert_ne!(
            original,
            to_events(&changed, "private", "hermes-host", "collection-a", "now")[0].revision
        );

        let mut changed = session;
        changed.messages[0].compacted = Some(true);
        assert_ne!(
            original,
            to_events(&changed, "private", "hermes-host", "collection-a", "now")[0].revision
        );
    }
    #[test]
    fn hash_is_stable_across_ingestion_times_and_changes_with_retained_content() {
        let session = sample();
        let a = to_events(
            &session,
            "private",
            "hermes-host",
            "collection-a",
            "2026-01-01T00:00:00Z",
        );
        let b = to_events(
            &session,
            "private",
            "hermes-host",
            "collection-a",
            "2026-02-01T00:00:00Z",
        );
        assert_eq!(a[0].retained_payload_hash, b[0].retained_payload_hash);
        let mut changed = session;
        changed.messages[0].content = Some("changed".into());
        assert_ne!(
            a[0].retained_payload_hash,
            to_events(
                &changed,
                "private",
                "hermes-host",
                "collection-a",
                "2026-01-01T00:00:00Z"
            )[0]
            .retained_payload_hash
        );
    }

    #[test]
    fn invalid_source_time_is_not_claimed_as_known() {
        let mut session = sample();
        session.messages[0].timestamp = f64::NAN;
        let event = &to_events(&session, "private", "hermes-host", "collection-a", "now")[0];
        assert_eq!(event.times.source_time, Some(None));
        assert_eq!(
            event.times.source_time_status,
            Some(SourceTimeStatus::Unknown)
        );
    }
}
