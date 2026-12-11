use crate::archive::{ArchiveError, EventArchive};
use serde::Serialize;
use std::collections::BTreeMap;

pub const MAX_SESSION_DISCOVERY_PAGES: usize = 100;
pub const MAX_SESSION_DISCOVERY_EVENTS: usize = 10_000;
pub const MAX_SESSION_RESULTS: usize = 1000;
pub const MAX_SESSION_RESULT_BYTES: usize = 256 * 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SessionFilters<'a> {
    pub namespace: Option<&'a str>,
    pub source_id: Option<&'a str>,
    pub project: Option<&'a str>,
    pub harness: Option<&'a str>,
    pub after: Option<&'a str>,
    pub before: Option<&'a str>,
    pub outcome: Option<&'a str>,
    pub cursor: Option<u64>,
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct SessionSummary {
    pub namespace: String,
    pub source_id: String,
    pub session_id: String,
    pub event_count: usize,
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct SessionDiscoveryResult {
    pub sessions: Vec<SessionSummary>,
    pub scanned_events: usize,
    pub truncated: bool,
    pub counts_partial: bool,
    pub next_cursor: Option<u64>,
}

impl SessionDiscoveryResult {
    pub fn into_output(self, collection: &str) -> serde_json::Value {
        serde_json::json!({"historical":true,"label":"Archived historical evidence; not live state","collection":collection,"session_count":self.sessions.len(),"sessions":self.sessions,"scanned_events":self.scanned_events,"counts_partial":self.counts_partial,"truncated":self.truncated,"next_cursor":self.next_cursor})
    }
}

fn event_outcome(event: &crate::contracts::EventV1) -> Option<&str> {
    if let Some(value) = event.metadata.get("outcome") {
        return value.as_str();
    }
    if event.kind != crate::contracts::EventKind::ToolResult {
        return None;
    }
    let payload = &event.content.value;
    let failed = match event.provenance.source.as_str() {
        "omp" => payload
            .get("isError")
            .and_then(serde_json::Value::as_bool)
            .or_else(|| {
                payload
                    .get("exitCode")
                    .and_then(serde_json::Value::as_i64)
                    .map(|code| code != 0)
            }),
        "claude" => payload
            .pointer("/part/is_error")
            .and_then(serde_json::Value::as_bool),
        _ => None,
    }?;
    Some(if failed { "failure" } else { "success" })
}

/// Summarizes sessions from authorized collection events without returning event payloads.
pub fn discover_sessions(
    archive: &EventArchive,
    authorized_collection_id: &str,
    filters: SessionFilters<'_>,
) -> Result<SessionDiscoveryResult, ArchiveError> {
    let parse_bound = |bound: Option<&str>| {
        bound
            .map(|value| {
                chrono::DateTime::parse_from_rfc3339(value).map_err(|_| {
                    ArchiveError::Invalid("session date bounds must be RFC3339 timestamps".into())
                })
            })
            .transpose()
    };
    let after = parse_bound(filters.after)?;
    let before = parse_bound(filters.before)?;
    if matches!((after, before), (Some(start), Some(end)) if start > end) {
        return Err(ArchiveError::Invalid(
            "session date bounds are reversed".into(),
        ));
    }
    if filters
        .outcome
        .is_some_and(|value| !matches!(value, "success" | "failure"))
    {
        return Err(ArchiveError::Invalid(
            "session outcome must be success or failure".into(),
        ));
    }
    let mut counts: BTreeMap<(String, String, String), usize> = BTreeMap::new();
    let mut scanned_events = 0usize;
    let mut truncated = false;
    let mut pages = 0usize;
    let mut result_bytes = 0usize;
    let offset = filters.cursor.unwrap_or_default();
    let mut skipped = 0;
    let mut next_cursor = None;
    archive.with_discovery_snapshot(authorized_collection_id, |page| {
        if (offset - skipped) >= page.events.len() as u64 {
            skipped += page.events.len() as u64;
            return Ok(true);
        }
        pages += 1;
        for event in &page.events {
            if skipped < offset {
                skipped += 1;
                continue;
            }
            if scanned_events == MAX_SESSION_DISCOVERY_EVENTS {
                truncated = true;
                next_cursor = Some(offset + scanned_events as u64);
                return Ok(false);
            }
            scanned_events += 1;
            if filters
                .namespace
                .is_some_and(|value| value != event.namespace)
                || filters
                    .source_id
                    .is_some_and(|value| value != event.source_id)
                || filters
                    .outcome
                    .is_some_and(|value| event_outcome(event) != Some(value))
                || !event.matches_discovery_scope(filters.project, filters.harness)
            {
                continue;
            }
            let occurred_at = event
                .times
                .occurred_at
                .as_deref()
                .and_then(|value| chrono::DateTime::parse_from_rfc3339(value).ok());
            if (after.is_some() || before.is_some()) && occurred_at.is_none() {
                continue;
            }
            if after.is_some_and(|bound| occurred_at.is_some_and(|value| value < bound))
                || before.is_some_and(|bound| occurred_at.is_some_and(|value| value >= bound))
            {
                continue;
            }
            if let Some(session_id) = event
                .session_id
                .as_ref()
                .and_then(Option::as_ref)
                .filter(|id| !id.is_empty())
            {
                let key = (
                    event.namespace.clone(),
                    event.source_id.clone(),
                    session_id.clone(),
                );
                if let Some(count) = counts.get_mut(&key) {
                    *count += 1;
                } else {
                    let summary = SessionSummary {
                        namespace: key.0.clone(),
                        source_id: key.1.clone(),
                        session_id: key.2.clone(),
                        event_count: MAX_SESSION_DISCOVERY_EVENTS,
                    };
                    let size = serde_json::to_vec(&summary)
                        .map_err(|e| ArchiveError::Invalid(e.to_string()))?
                        .len()
                        + 1;
                    if size > MAX_SESSION_RESULT_BYTES - 256 {
                        truncated = true;
                        continue;
                    }
                    if counts.len() == MAX_SESSION_RESULTS
                        || result_bytes + size > MAX_SESSION_RESULT_BYTES - 256
                    {
                        truncated = true;
                        next_cursor = Some(offset + (scanned_events - 1) as u64);
                        return Ok(false);
                    }
                    result_bytes += size;
                    counts.insert(key, 1);
                }
            }
        }
        if pages == MAX_SESSION_DISCOVERY_PAGES && page.next_cursor.is_some() {
            truncated = true;
            next_cursor = Some(offset + scanned_events as u64);
            return Ok(false);
        }
        Ok(true)
    })?;
    let sessions = counts
        .into_iter()
        .map(
            |((namespace, source_id, session_id), event_count)| SessionSummary {
                namespace,
                source_id,
                session_id,
                event_count,
            },
        )
        .collect();
    Ok(SessionDiscoveryResult {
        sessions,
        scanned_events,
        truncated,
        counts_partial: truncated || offset != 0,
        next_cursor,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contracts::EventV1;

    fn event(source: &str, id: &str, collection: &str, session: Option<&str>) -> EventV1 {
        let mut value: serde_json::Value =
            serde_json::from_str(include_str!("../schemas/event-v1.example.json")).unwrap();
        value["namespace"] = "n".into();
        value["source_id"] = source.into();
        value["event_id"] = id.into();
        value["scope"]["id"] = collection.into();
        value["session_id"] = session.map_or(serde_json::Value::Null, |v| v.into());
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn reversed_date_bounds_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        let filters = SessionFilters {
            after: Some("2026-12-02T00:00:00Z"),
            before: Some("2026-12-01T00:00:00Z"),
            ..SessionFilters::default()
        };
        assert!(matches!(
            discover_sessions(&archive, "c", filters),
            Err(ArchiveError::Invalid(_))
        ));
    }

    #[test]
    fn summarizes_distinct_scoped_sessions_without_payloads() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        for (id, session, source, collection) in [
            ("1", Some("s"), "src", "c"),
            ("2", Some("s"), "src", "c"),
            ("3", Some("other"), "src", "c"),
            ("4", Some("foreign"), "foreign-src", "x"),
            ("5", None, "src", "c"),
        ] {
            archive
                .append(event(source, id, collection, session))
                .unwrap();
        }
        archive.suppress("n", "src", "1").unwrap();
        let result = discover_sessions(&archive, "c", SessionFilters::default()).unwrap();
        assert_eq!(result.scanned_events, 3);
        assert!(!result.truncated);
        assert_eq!(
            result.sessions,
            vec![
                SessionSummary {
                    namespace: "n".into(),
                    source_id: "src".into(),
                    session_id: "other".into(),
                    event_count: 1
                },
                SessionSummary {
                    namespace: "n".into(),
                    source_id: "src".into(),
                    session_id: "s".into(),
                    event_count: 1
                },
            ]
        );
        assert!(!serde_json::to_string(&result)
            .unwrap()
            .contains("must not escape"));
    }

    #[test]
    fn filters_before_aggregation_and_excludes_suppressed_events() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        for (id, source, collection) in [
            ("1", "src", "c"),
            ("2", "src", "c"),
            ("3", "other", "c"),
            ("4", "src", "c"),
        ] {
            archive
                .append(event(source, id, collection, Some("shared")))
                .unwrap();
        }
        archive.suppress("n", "src", "1").unwrap();

        let result = discover_sessions(
            &archive,
            "c",
            SessionFilters {
                namespace: Some("n"),
                source_id: Some("src"),
                ..SessionFilters::default()
            },
        )
        .unwrap();
        assert_eq!(result.scanned_events, 3);
        assert!(!result.truncated);
        assert_eq!(
            result.sessions,
            vec![SessionSummary {
                namespace: "n".into(),
                source_id: "src".into(),
                session_id: "shared".into(),
                event_count: 2,
            }]
        );
    }

    #[test]
    fn filters_sessions_by_occurrence_bounds_and_excludes_undated_events() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        for (id, date) in [
            ("old", Some("2026-12-01T00:00:00Z")),
            ("start", Some("2026-12-02T00:00:00Z")),
            ("end", Some("2026-12-03T00:00:00Z")),
            ("missing", None),
        ] {
            let mut value = event("src", id, "c", Some("shared"));
            value.times.occurred_at = date.map(str::to_owned);
            archive.append(value).unwrap();
        }
        let result = discover_sessions(
            &archive,
            "c",
            SessionFilters {
                after: Some("2026-12-02T00:00:00Z"),
                before: Some("2026-12-03T00:00:00Z"),
                ..SessionFilters::default()
            },
        )
        .unwrap();
        assert_eq!(result.scanned_events, 4);
        assert_eq!(result.sessions[0].event_count, 1);
    }

    #[test]
    fn date_bounds_preserve_submillisecond_precision() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        for (id, time) in [
            ("before", "2026-12-02T00:00:00.000100Z"),
            ("inside", "2026-12-02T00:00:00.000200Z"),
            ("end", "2026-12-02T00:00:00.000300Z"),
        ] {
            let mut value = event("src", id, "c", Some("shared"));
            value.times.occurred_at = Some(time.into());
            archive.append(value).unwrap();
        }
        let result = discover_sessions(
            &archive,
            "c",
            SessionFilters {
                after: Some("2026-12-02T00:00:00.000200Z"),
                before: Some("2026-12-02T00:00:00.000300Z"),
                ..SessionFilters::default()
            },
        )
        .unwrap();
        assert_eq!(result.sessions[0].event_count, 1);
    }

    #[test]
    fn invalid_event_timestamp_is_included_without_date_bounds() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        let mut value = event("src", "invalid", "c", Some("shared"));
        value.times.occurred_at = Some("not-a-date".into());
        archive.append(value).unwrap();
        let result = discover_sessions(&archive, "c", SessionFilters::default()).unwrap();
        assert_eq!(
            result.sessions,
            vec![SessionSummary {
                namespace: "n".into(),
                source_id: "src".into(),
                session_id: "shared".into(),
                event_count: 1,
            }]
        );
    }

    #[test]
    fn invalid_event_timestamp_is_excluded_when_date_bound_is_present() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        let mut value = event("src", "invalid", "c", Some("shared"));
        value.times.occurred_at = Some("not-a-date".into());
        archive.append(value).unwrap();
        let result = discover_sessions(
            &archive,
            "c",
            SessionFilters {
                after: Some("2026-12-01T00:00:00Z"),
                ..SessionFilters::default()
            },
        )
        .unwrap();
        assert!(result.sessions.is_empty());
    }

    #[test]
    fn oversized_session_id_marks_summary_partial() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        let oversized = "x".repeat(MAX_SESSION_RESULT_BYTES);
        archive
            .append(event("src", "large", "c", Some(&oversized)))
            .unwrap();
        archive
            .append(event("src", "next", "c", Some("small")))
            .unwrap();
        let result = discover_sessions(&archive, "c", SessionFilters::default()).unwrap();
        assert!(result.truncated);
        assert_eq!(result.scanned_events, 2);
        assert_eq!(result.sessions[0].session_id, "small");
        assert!(result.next_cursor.is_none());
        let output = result.into_output("collection");
        assert_eq!(output["counts_partial"], true);
        assert!(serde_json::to_vec(&output).unwrap().len() < MAX_SESSION_RESULT_BYTES);
    }

    #[test]
    fn summary_byte_limit_preserves_earlier_session_and_marks_partial() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        let first = "a".repeat(150_000);
        let second = "b".repeat(150_000);
        archive
            .append(event("src", "1", "c", Some(&first)))
            .unwrap();
        archive
            .append(event("src", "2", "c", Some(&second)))
            .unwrap();
        let result = discover_sessions(&archive, "c", SessionFilters::default()).unwrap();
        assert!(result.truncated);
        assert_eq!(result.scanned_events, 2);
        assert_eq!(result.sessions.len(), 1);
        assert_eq!(result.sessions[0].session_id, first);
        let output = result.into_output("collection");
        assert_eq!(output["counts_partial"], true);
        let cursor = output["next_cursor"].as_u64().expect("continuation cursor");
        let next = discover_sessions(
            &archive,
            "c",
            SessionFilters {
                cursor: Some(cursor),
                ..Default::default()
            },
        )
        .unwrap()
        .into_output("collection");
        assert_eq!(next["sessions"][0]["session_id"], second);
        assert_eq!(next["counts_partial"], true);
        assert!(next["next_cursor"].is_null());
        assert!(serde_json::to_vec(&output).unwrap().len() <= MAX_SESSION_RESULT_BYTES);
    }

    #[test]
    fn rejects_empty_collection_scope() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        assert!(discover_sessions(&archive, "", SessionFilters::default()).is_err());
    }
}
