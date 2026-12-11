use crate::archive::{ArchiveError, EventArchive};
use crate::auth::{Capability, Principal};
use crate::contracts::EventV1;
use serde::Serialize;
use std::collections::HashSet;

pub const MAX_SEARCH_RESULTS: usize = 50;
pub const MAX_SEARCH_PAGES: usize = 100;
pub const MAX_SEARCH_BYTES: usize = 256 * 1024;
pub const MAX_EVENT_BYTES: usize = 16 * 1024;
pub const MAX_QUERY_BYTES: usize = 4096;

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct SearchHit {
    pub namespace: String,
    pub source_id: String,
    pub session_id: Option<String>,
    pub event_id: String,
    pub revision: u64,
    pub name: Option<String>,
    pub kind: crate::contracts::EventKind,
    pub role: crate::contracts::EventRole,
    pub lineage: crate::contracts::EventLineage,
    pub times: crate::contracts::EventTimes,
    pub provenance: crate::contracts::Provenance,
    pub fidelity: crate::contracts::Fidelity,
    pub content: crate::contracts::TypedContent,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub content_truncated: bool,
    pub historical: bool,
    pub label: &'static str,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct EventSearchResult {
    pub historical: bool,
    pub label: &'static str,
    pub query: String,
    pub result_count: usize,
    pub events: Vec<SearchHit>,
    pub truncated: bool,
}

#[derive(Debug)]
pub enum EventSearchError {
    Forbidden,
    Invalid(String),
    Archive(ArchiveError),
}
impl From<ArchiveError> for EventSearchError {
    fn from(error: ArchiveError) -> Self {
        Self::Archive(error)
    }
}

/// Filters use the source's `occurred_at` timestamp; absent or invalid timestamps do not match a bounded range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EventSearchFilters<'a> {
    pub source_id: Option<&'a str>,
    pub session_id: Option<&'a str>,
    pub project: Option<&'a str>,
    pub harness: Option<&'a str>,
    pub after: Option<&'a str>,
    pub before: Option<&'a str>,
}

/// Backward-compatible search without source or date restrictions.
pub fn search_events(
    archive: &EventArchive,
    principal: &Principal,
    collection: &str,
    collection_id: &str,
    query: &str,
    limit: usize,
) -> Result<EventSearchResult, EventSearchError> {
    search_events_filtered(
        archive,
        principal,
        collection,
        collection_id,
        query,
        limit,
        EventSearchFilters::default(),
    )
}

pub(crate) fn validate_event_query(
    query: &str,
    collection_id: &str,
) -> Result<(), EventSearchError> {
    let query = query.trim();
    if collection_id.trim().is_empty() || query.is_empty() {
        return Err(EventSearchError::Invalid(
            "collection and nonempty query are required".into(),
        ));
    }
    if query.len() > MAX_QUERY_BYTES {
        return Err(EventSearchError::Invalid(format!(
            "query exceeds {MAX_QUERY_BYTES} bytes"
        )));
    }
    Ok(())
}

pub(crate) fn event_date_bounds(
    filters: EventSearchFilters<'_>,
) -> Result<impl Fn(Option<&str>) -> bool, EventSearchError> {
    let parse_bound = |value: Option<&str>| {
        value
            .map(|date| {
                chrono::DateTime::parse_from_rfc3339(date).map_err(|_| {
                    EventSearchError::Invalid("date filters must be RFC3339 timestamps".into())
                })
            })
            .transpose()
    };
    let after = parse_bound(filters.after)?;
    let before = parse_bound(filters.before)?;
    if matches!((after, before), (Some(start), Some(end)) if start > end) {
        return Err(EventSearchError::Invalid(
            "after must not be later than before".into(),
        ));
    }
    Ok(move |timestamp: Option<&str>| {
        if after.is_none() && before.is_none() {
            return true;
        }
        timestamp
            .and_then(|value| chrono::DateTime::parse_from_rfc3339(value).ok())
            .is_some_and(|timestamp| {
                after.is_none_or(|bound| timestamp >= bound)
                    && before.is_none_or(|bound| timestamp <= bound)
            })
    })
}

/// Searches historical evidence with optional source and inclusive source-date bounds.
pub fn search_events_filtered(
    archive: &EventArchive,
    principal: &Principal,
    collection: &str,
    collection_id: &str,
    query: &str,
    limit: usize,
    filters: EventSearchFilters<'_>,
) -> Result<EventSearchResult, EventSearchError> {
    let matches_date = event_date_bounds(filters)?;
    if !principal.allows(Capability::Search) || !principal.can_access_collection(collection) {
        return Err(EventSearchError::Forbidden);
    }
    validate_event_query(query, collection_id)?;
    let query = query.trim();
    let terms: Vec<String> = query.split_whitespace().map(str::to_lowercase).collect();
    let limit = limit.clamp(1, MAX_SEARCH_RESULTS);
    let mut pages = 0;
    // Reserve for the echoed query, fixed result envelope, and JSON escaping of the query.
    let query_json_bytes = serde_json::to_vec(query)
        .map_err(|e| ArchiveError::Invalid(e.to_string()))?
        .len();
    let envelope_bytes = serde_json::to_vec(&EventSearchResult {
        historical: true,
        label: "Archived historical evidence; not live state",
        query: String::new(),
        result_count: 0,
        events: Vec::new(),
        truncated: false,
    })
    .map_err(|e| ArchiveError::Invalid(e.to_string()))?
    .len();
    let result_budget = MAX_SEARCH_BYTES
        .saturating_sub(envelope_bytes)
        .saturating_sub(query_json_bytes);
    let mut bytes = 0usize;
    let mut seen_sessions = HashSet::new();
    let mut hits = Vec::new();
    let mut deferred = Vec::new();
    let mut deferred_bytes = 0usize;
    let mut truncated = false;
    let mut skipped_match = false;
    archive.with_prioritized_discovery_snapshot(collection_id, Some(query), |page| {
        pages += 1;
        for (index, event) in page.events.iter().enumerate() {
            if !event.matches_discovery_scope(filters.project, filters.harness) {
                continue;
            }
            if filters.session_id.is_some_and(|session| {
                event.session_id.as_ref().and_then(Option::as_deref) != Some(session)
            }) {
                continue;
            }
            if filters
                .source_id
                .is_some_and(|source| event.source_id != source)
            {
                continue;
            }
            if !matches_date(event.times.occurred_at.as_deref()) {
                continue;
            }
            let searchable = searchable_text(event);
            if !event.event_id.eq_ignore_ascii_case(query)
                && terms.iter().any(|term| !searchable.contains(term))
            {
                continue;
            }
            let session = event.session_id.as_ref().and_then(Option::as_ref).cloned();
            let duplicate_session = filters.session_id.is_none()
                && session.as_ref().is_some_and(|id| {
                    seen_sessions.contains(&(
                        event.namespace.clone(),
                        event.source_id.clone(),
                        id.clone(),
                    ))
                });
            let mut candidate = hit(event.clone(), session.clone());
            let serialized_size = |hit: &SearchHit| {
                serde_json::to_vec(hit)
                    .map(|bytes| bytes.len())
                    .map_err(|e| ArchiveError::Invalid(e.to_string()))
            };
            let mut hit_size = serialized_size(&candidate)?;
            if hit_size > MAX_EVENT_BYTES {
                let value = &candidate.content.value;
                let text = match value {
                    serde_json::Value::String(text) => std::borrow::Cow::Borrowed(text.as_str()),
                    value => std::borrow::Cow::Owned(value.to_string()),
                };
                let snippet = matching_excerpt(&text, &terms);
                candidate.content = crate::contracts::TypedContent {
                    content_type: crate::contracts::ContentType::Text,
                    value: snippet.into(),
                    media_type: None,
                    extensions: Default::default(),
                };
                candidate.content_truncated = true;
                hit_size = serialized_size(&candidate)?;
            }
            let separator = usize::from(!hits.is_empty());
            if hit_size > MAX_EVENT_BYTES
                || bytes.saturating_add(hit_size).saturating_add(separator) > result_budget
            {
                truncated = true;
                skipped_match = true;
                continue;
            }
            if duplicate_session {
                if deferred.len() < limit
                    && deferred_bytes.saturating_add(hit_size + 1) <= result_budget
                {
                    deferred_bytes += hit_size + 1;
                    deferred.push(candidate);
                } else {
                    skipped_match = true;
                }
                continue;
            }
            if filters.session_id.is_none() {
                if let Some(id) = &session {
                    seen_sessions.insert((
                        event.namespace.clone(),
                        event.source_id.clone(),
                        id.clone(),
                    ));
                }
            }
            bytes += hit_size + separator;
            hits.push(candidate);
            if hits.len() == limit {
                truncated = !deferred.is_empty()
                    || skipped_match
                    || index + 1 < page.events.len()
                    || page.next_cursor.is_some();
                return Ok(false);
            }
        }
        if page.next_cursor.is_some() && pages == MAX_SEARCH_PAGES {
            truncated = true;
            return Ok(false);
        }
        Ok(true)
    })?;
    for candidate in deferred {
        let size = serde_json::to_vec(&candidate)
            .map_err(|e| ArchiveError::Invalid(e.to_string()))?
            .len();
        let separator = usize::from(!hits.is_empty());
        if hits.len() == limit {
            truncated = true;
            break;
        }
        if bytes.saturating_add(size).saturating_add(separator) > result_budget {
            truncated = true;
            continue;
        }
        bytes += size + separator;
        hits.push(candidate);
    }
    truncated |= skipped_match;
    Ok(EventSearchResult {
        historical: true,
        label: "Archived historical evidence; not live state",
        query: query.to_owned(),
        result_count: hits.len(),
        events: hits,
        truncated,
    })
}

fn hit(mut event: EventV1, session_id: Option<String>) -> SearchHit {
    if event.provenance.source == "omp" {
        if let Some(Some(native)) = &mut event.lineage.native {
            native.remove("payload");
        }
    }
    SearchHit {
        namespace: event.namespace,
        source_id: event.source_id,
        session_id,
        event_id: event.event_id,
        revision: event.revision,
        name: event.name,
        kind: event.kind,
        lineage: event.lineage,
        role: event.role,
        times: event.times,
        provenance: event.provenance,
        fidelity: event.fidelity,
        content: event.content,
        content_truncated: false,
        historical: true,
        label: "Archived historical evidence; not live state",
    }
}

fn searchable_text(event: &EventV1) -> String {
    let mut text = match &event.content.value {
        serde_json::Value::String(value) => value.clone(),
        value => value.to_string(),
    };
    if let Some(name) = &event.name {
        text.push(' ');
        text.push_str(name);
    }
    text.to_lowercase()
}

fn matching_excerpt<'a>(text: &'a str, terms: &[String]) -> &'a str {
    const BYTES: usize = 1024;
    if text.len() <= BYTES {
        return text;
    }
    let folded = text.to_lowercase();
    let start = terms
        .iter()
        .filter_map(|term| folded.find(term))
        .min()
        .map_or(0, |offset| {
            // Case folding can expand a character, so translate the offset before slicing the original.
            let mut folded_bytes = 0;
            let original = text
                .char_indices()
                .find_map(|(index, ch)| {
                    folded_bytes += ch.to_lowercase().map(char::len_utf8).sum::<usize>();
                    (folded_bytes > offset).then_some(index)
                })
                .unwrap_or(0);
            text.ceil_char_boundary(original.saturating_sub(128))
        });
    let end = text.floor_char_boundary(text.len().min(start + BYTES));
    &text[start..end]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contracts::*;
    use std::collections::BTreeMap;

    fn event(collection: &str, session: &str, id: &str, content: &str) -> EventV1 {
        EventV1 {
            schema_version: 1,
            namespace: "n".into(),
            source_id: "s".into(),
            session_id: Some(Some(session.into())),
            event_id: id.into(),
            revision: 1,
            content_hash: "c".into(),
            retained_payload_hash: "r".into(),
            name: Some("note".into()),
            kind: EventKind::Observation,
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
                source_time_status: None,
                extensions: BTreeMap::new(),
            },
            scope: Scope {
                kind: ScopeKind::Collection,
                audience: None,
                extensions: BTreeMap::from([("id".into(), serde_json::json!(collection))]),
            },
            content: TypedContent {
                content_type: ContentType::Text,
                value: serde_json::Value::String(content.into()),
                media_type: None,
                extensions: BTreeMap::new(),
            },
            provenance: Provenance {
                source: "test".into(),
                source_id: None,
                ingestor: "test".into(),
                actor: None,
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
        }
    }
    fn principal() -> Principal {
        Principal::new("test", [Capability::Search], ["vault".into()])
    }
    #[test]
    fn non_omp_native_payload_is_preserved_in_search() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events")).unwrap();
        let mut value = event("vault", "session", "1", "amber");
        value.lineage.native = Some(Some(BTreeMap::from([(
            "payload".into(),
            serde_json::json!({"marker":"native evidence"}),
        )])));
        archive.append(value).unwrap();
        let result = search_events(&archive, &principal(), "vault", "vault", "amber", 1).unwrap();
        assert_eq!(
            result.events[0]
                .lineage
                .native
                .as_ref()
                .unwrap()
                .as_ref()
                .unwrap()["payload"]["marker"],
            "native evidence"
        );
    }

    #[test]
    fn session_filter_returns_multiple_matching_events() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events")).unwrap();
        archive
            .append(event("vault", "wanted", "1", "amber first"))
            .unwrap();
        archive
            .append(event("vault", "wanted", "2", "amber second"))
            .unwrap();
        archive
            .append(event("vault", "other", "3", "amber elsewhere"))
            .unwrap();
        let result = search_events_filtered(
            &archive,
            &principal(),
            "vault",
            "vault",
            "amber",
            10,
            EventSearchFilters {
                session_id: Some("wanted"),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            result
                .events
                .iter()
                .map(|hit| hit.event_id.as_str())
                .collect::<Vec<_>>(),
            ["1", "2"]
        );
        let mut other_source = event("vault", "wanted", "4", "amber foreign source");
        other_source.source_id = "other-source".into();
        archive.append(other_source).unwrap();
        let scoped = search_events_filtered(
            &archive,
            &principal(),
            "vault",
            "vault",
            "amber",
            10,
            EventSearchFilters {
                source_id: Some("s"),
                session_id: Some("wanted"),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            scoped
                .events
                .iter()
                .map(|hit| hit.event_id.as_str())
                .collect::<Vec<_>>(),
            ["1", "2"]
        );
    }

    #[test]
    fn searches_only_authorized_collection_and_diversifies_sessions() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events")).unwrap();
        archive
            .append(event("vault", "session-a", "1", "amber phrase first"))
            .unwrap();
        archive
            .append(event("vault", "session-a", "2", "amber phrase second"))
            .unwrap();
        archive
            .append(event("vault", "session-b", "3", "amber phrase third"))
            .unwrap();
        let mut other = event("other", "session-c", "4", "amber phrase secret");
        other.source_id = "other-source".into();
        archive.append(other).unwrap();
        archive.suppress("n", "s", "1").unwrap();
        let result =
            search_events(&archive, &principal(), "vault", "vault", "amber phrase", 10).unwrap();
        assert_eq!(
            result
                .events
                .iter()
                .map(|e| e.event_id.as_str())
                .collect::<Vec<_>>(),
            ["2", "3"]
        );
        assert!(result
            .events
            .iter()
            .all(|e| e.historical && e.label.contains("historical")));
        assert_eq!(result.events[0].revision, 1);
        assert!(matches!(
            search_events(&archive, &principal(), "vault", "vault", "  ", 10),
            Err(EventSearchError::Invalid(_))
        ));
        let denied = Principal::new("denied", [Capability::Search], std::iter::empty::<String>());
        assert!(matches!(
            search_events(&archive, &denied, "vault", "vault", "amber", 10),
            Err(EventSearchError::Forbidden)
        ));
    }

    #[test]
    fn diverse_search_backfills_remaining_matches_from_same_session() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events")).unwrap();
        archive
            .append(event("vault", "a", "1", "amber first"))
            .unwrap();
        archive
            .append(event("vault", "a", "2", "amber second"))
            .unwrap();
        archive
            .append(event("vault", "b", "3", "amber third"))
            .unwrap();
        let result = search_events(&archive, &principal(), "vault", "vault", "amber", 3).unwrap();
        assert_eq!(
            result
                .events
                .iter()
                .map(|hit| hit.event_id.as_str())
                .collect::<Vec<_>>(),
            ["1", "3", "2"]
        );
        assert!(!result.truncated);
        let limited = search_events(&archive, &principal(), "vault", "vault", "amber", 2).unwrap();
        assert_eq!(
            limited
                .events
                .iter()
                .map(|hit| hit.event_id.as_str())
                .collect::<Vec<_>>(),
            ["1", "3"]
        );
        assert!(limited.truncated);
    }

    #[test]
    fn reaching_limit_with_more_events_in_page_reports_truncation() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events")).unwrap();
        archive
            .append(event("vault", "session-a", "1", "amber phrase first"))
            .unwrap();
        archive
            .append(event("vault", "session-b", "2", "amber phrase second"))
            .unwrap();
        let result = search_events(&archive, &principal(), "vault", "vault", "amber", 1).unwrap();
        assert_eq!(result.events.len(), 1);
        assert!(result.truncated);
    }
    #[test]
    fn limit_truncation_uses_remaining_results_in_current_page() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events")).unwrap();
        for n in 0..100 {
            archive
                .append(event(
                    "vault",
                    &format!("session-{n}"),
                    &format!("{n:03}"),
                    "amber",
                ))
                .unwrap();
        }
        let result = search_events(&archive, &principal(), "vault", "vault", "amber", 50).unwrap();
        assert_eq!(result.events.len(), 50);
        assert!(result.truncated);
    }

    #[test]
    fn final_matching_event_does_not_report_unvisited_events() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events")).unwrap();
        archive
            .append(event("vault", "a", "1", "unrelated"))
            .unwrap();
        archive.append(event("vault", "b", "2", "amber")).unwrap();
        let result = search_events(&archive, &principal(), "vault", "vault", "amber", 1).unwrap();
        assert_eq!(result.events[0].event_id, "2");
        assert!(!result.truncated);
    }

    #[test]
    fn duplicate_session_events_do_not_hide_distinct_sessions_on_later_pages() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events")).unwrap();
        for n in 0..260 {
            archive
                .append(event("vault", "session-a", &format!("{n:03}"), "amber"))
                .unwrap();
        }
        archive
            .append(event("vault", "session-b", "zzz", "amber"))
            .unwrap();
        let result = search_events(&archive, &principal(), "vault", "vault", "amber", 2).unwrap();
        assert_eq!(
            result
                .events
                .iter()
                .map(|hit| hit.session_id.as_deref())
                .collect::<Vec<_>>(),
            [Some("session-a"), Some("session-b")]
        );
    }

    #[test]
    fn deferred_large_match_does_not_hide_smaller_match() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events")).unwrap();
        for n in 0..18 {
            archive
                .append(event(
                    "vault",
                    &format!("session-{n}"),
                    &format!("{n:02}"),
                    &format!("amber {}", "x".repeat(14_000)),
                ))
                .unwrap();
        }
        archive
            .append(event(
                "vault",
                "session-0",
                "00a",
                &format!("amber {}", "x".repeat(14_000)),
            ))
            .unwrap();
        archive
            .append(event("vault", "session-0", "00b", "amber small"))
            .unwrap();
        let result = search_events(&archive, &principal(), "vault", "vault", "amber", 50).unwrap();
        assert!(result.truncated);
        assert!(!result.events.iter().any(|hit| hit.event_id == "00a"));
        assert!(result.events.iter().any(|hit| hit.event_id == "00b"));
    }

    #[test]
    fn oversized_matching_event_returns_a_bounded_citation_and_keeps_later_match() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events")).unwrap();
        archive
            .append(event(
                "vault",
                "large",
                "1",
                &format!("{} AMBER near the end", "İ".repeat(MAX_EVENT_BYTES)),
            ))
            .unwrap();
        archive
            .append(event("vault", "small", "2", "amber later"))
            .unwrap();
        let result = search_events(&archive, &principal(), "vault", "vault", "amber", 10).unwrap();
        assert_eq!(
            result
                .events
                .iter()
                .map(|hit| hit.event_id.as_str())
                .collect::<Vec<_>>(),
            ["1", "2"]
        );
        assert!(result.events[0].content_truncated);
        assert!(result.events[0]
            .content
            .value
            .as_str()
            .unwrap()
            .contains("AMBER near the end"));
        assert!(!result.events[1].content_truncated);
        assert!(serde_json::to_vec(&result.events[0]).unwrap().len() <= MAX_EVENT_BYTES);
        assert!(!result.truncated);
    }

    #[test]
    fn exact_event_id_outranks_earlier_mentions_with_a_one_result_budget() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events")).unwrap();
        archive
            .append(event("vault", "session", "a-mention", "See review-123"))
            .unwrap();
        archive
            .append(event(
                "vault",
                "session",
                "review-123",
                "Transaction failed",
            ))
            .unwrap();
        let search =
            || search_events(&archive, &principal(), "vault", "vault", "REVIEW-123", 1).unwrap();
        assert_eq!(search().events[0].event_id, "review-123");
        archive.suppress("n", "s", "review-123").unwrap();
        assert_eq!(search().events[0].event_id, "a-mention");
    }

    #[test]
    fn finds_an_event_by_identity_and_error_code_inside_authorized_scope() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events")).unwrap();
        archive
            .append(event(
                "vault",
                "session-alpha",
                "review-123",
                "transaction failed: EBUSY",
            ))
            .unwrap();
        archive
            .append(event(
                "vault",
                "session-beta",
                "review-789",
                "transaction failed: EBUSY",
            ))
            .unwrap();
        let mut foreign = event(
            "other",
            "session-alpha",
            "review-456",
            "transaction failed: EBUSY",
        );
        foreign.source_id = "other-source".into();
        archive.append(foreign).unwrap();
        for query in ["review-123", "EBUSY"] {
            let results =
                search_events(&archive, &principal(), "vault", "vault", query, 10).unwrap();
            assert_eq!(
                results
                    .events
                    .iter()
                    .map(|hit| hit.event_id.as_str())
                    .collect::<Vec<_>>(),
                if query == "EBUSY" {
                    vec!["review-123", "review-789"]
                } else {
                    vec!["review-123"]
                }
            );
        }
    }

    #[test]
    fn many_large_hits_remain_within_serialized_result_budget() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events")).unwrap();
        let content = format!("amber {}", "x".repeat(15_000));
        for n in 0..20 {
            archive
                .append(event(
                    "vault",
                    &format!("session-{n}"),
                    &format!("{n:02}"),
                    &content,
                ))
                .unwrap();
        }
        let result = search_events(&archive, &principal(), "vault", "vault", "amber", 50).unwrap();
        assert!(result.truncated);
        assert!(!result.events.is_empty());
        assert!(serde_json::to_vec(&result).unwrap().len() <= MAX_SEARCH_BYTES);
    }

    #[test]
    fn rejects_excessive_query_before_echoing_it() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events")).unwrap();
        let query = "x".repeat(MAX_QUERY_BYTES + 1);
        assert!(matches!(
            search_events(&archive, &principal(), "vault", "vault", &query, 10),
            Err(EventSearchError::Invalid(_))
        ));
    }
}
