//! End-to-end search pipeline: BM25 / vector / RRF fusion, optional LLM
//! reranking, and recency decay. One entry point — [`search`] — that both the
//! CLI and the MCP server call. Renders nothing; callers decide how to display
//! the [`SearchOutcome`] (compact, JSON, MCP envelope, etc.).
//!
//! Keeping the pipeline in one module is the whole point: the rules
//! ("fetch `RERANK_CANDIDATES` when reranking", "fall back to BM25 when no
//! embeddings exist", "carry traces through reranking") live here, not in
//! both call sites.

use std::collections::HashMap;

use anyhow::{Context, Result};
use chrono::{NaiveDate, Utc};
use tracing::warn;

use crate::auth::{Capability, Principal};
use crate::embedder::Embedder;
use crate::intent;
use crate::reranker;
use crate::store::{SearchOptions, SearchResult, SearchTrace, Store};

/// Half-life for a collection that has no `half_life_days` of its own. Ninety
/// days is a working default for a notes vault; `recall collection half-life`
/// is the one place to say otherwise, because corpora age at wildly different
/// rates and one number cannot serve them all.
const DEFAULT_HALF_LIFE_DAYS: f64 = 90.0;

/// How many RRF candidates a reranking search fetches. Twenty is what fits in
/// one Haiku prompt without truncating snippets; the number is a property of
/// the prompt, so it lives next to the code that builds it.
const RERANK_CANDIDATES: usize = 20;

/// Inputs to a single search invocation. The caller fills in everything;
/// the year bound that a temporal query implies is filled in by [`search`].
pub struct SearchRequest {
    pub query: String,
    pub limit: usize,
    pub collection: Option<String>,
    pub after: Option<String>,
    pub before: Option<String>,
    pub rerank: bool,
    pub view: crate::store::NoteView,
}

/// Outcome of a search: the original query and the ranked results paired with
/// their per-result trace.
#[derive(Debug)]
pub struct SearchOutcome {
    pub query: String,
    pub results: Vec<(SearchResult, SearchTrace)>,
}

#[derive(
    Clone, Copy, Debug, Default, clap::ValueEnum, serde::Deserialize, rmcp::schemars::JsonSchema,
)]
#[schemars(crate = "rmcp::schemars")]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    #[default]
    Note,
    Event,
    Memory,
}

#[derive(Debug, Default, clap::Args, serde::Deserialize, rmcp::schemars::JsonSchema)]
#[schemars(crate = "rmcp::schemars")]
pub struct SourceSelection {
    #[arg(long, value_enum, default_value = "note")]
    #[serde(default)]
    pub source_kind: SourceKind,
    #[arg(long)]
    pub source_id: Option<String>,
    #[arg(long)]
    pub session_id: Option<String>,
    #[arg(long)]
    pub project: Option<String>,
    #[arg(long)]
    pub harness: Option<String>,
    /// Start with 0, then pass next_cursor with the same search filters.
    #[arg(long)]
    pub cursor: Option<usize>,
}

impl SourceSelection {
    pub fn selects_notes(&self) -> bool {
        matches!(self.source_kind, SourceKind::Note)
    }

    pub fn validate(&self) -> Result<()> {
        anyhow::ensure!(
            self.cursor.is_none_or(|offset| offset <= 100),
            "search cursor must be between 0 and 100"
        );
        for value in [&self.source_id, &self.session_id, &self.harness]
            .into_iter()
            .flatten()
        {
            anyhow::ensure!(!value.trim().is_empty(), "event filters must be nonempty");
            anyhow::ensure!(
                matches!(self.source_kind, SourceKind::Event),
                "source, session and harness filters require source_kind=event"
            );
        }
        if let Some(project) = &self.project {
            anyhow::ensure!(
                !project.trim().is_empty(),
                "project filter must be nonempty"
            );
            anyhow::ensure!(
                !self.selects_notes(),
                "project filter requires source_kind=event or memory"
            );
        }
        Ok(())
    }
}

/// Page a bounded ranked window without changing legacy search responses.
pub fn render_search_page(
    query: &str,
    rows: impl IntoIterator<Item = Result<serde_json::Value>>,
    cursor: usize,
    limit: usize,
    max_bytes: usize,
    incomplete: bool,
) -> Result<serde_json::Value> {
    use serde_json::json;
    anyhow::ensure!(limit > 0, "limit must be positive");
    let mut output =
        json!({"query":query,"result_count":0,"results":[],"truncated":false,"next_cursor":null});
    let mut bytes = output.to_string().len();
    anyhow::ensure!(
        bytes <= max_bytes,
        "max_bytes is too small for the search page envelope"
    );
    let mut results = Vec::new();
    let mut next = None;
    let mut truncated = incomplete;
    for row in rows.into_iter().skip(cursor) {
        let count = results.len() + 1;
        if count > limit {
            next = Some(cursor + results.len());
            truncated = true;
            break;
        }
        let row = row?;
        bytes += row.to_string().len() + usize::from(count > 1);
        // The numeric cursor is at most three digits, smaller than the reserved null.
        if bytes + count.ilog10() as usize > max_bytes {
            if !results.is_empty() {
                next = Some(cursor + results.len());
            }
            truncated = true;
            break;
        }
        results.push(row);
    }
    output["result_count"] = json!(results.len());
    output["results"] = json!(results);
    output["truncated"] = json!(truncated);
    output["next_cursor"] = json!(next);
    Ok(output)
}

/// Reuse the scoped archive and memory services for non-note search.
pub fn search_selected_source(
    store: &Store,
    request: &SearchRequest,
    selection: &SourceSelection,
    principal: Option<&Principal>,
    max_bytes: usize,
) -> Result<serde_json::Value> {
    use crate::{
        archive::EventArchive,
        event_search,
        manifest::Manifest,
        memory::{MemoryStore, MemoryView},
        store::NoteView,
    };
    use serde_json::json;
    selection.validate()?;
    anyhow::ensure!(!request.rerank, "reranking is only available for notes");
    let collection = request
        .collection
        .as_deref()
        .context("collection is required for event and memory search")?;
    let local;
    let principal = match principal {
        Some(principal) => principal,
        None => {
            local = Principal::new("local", [Capability::Search], [collection.to_owned()]);
            &local
        }
    };
    anyhow::ensure!(
        principal.allows(Capability::Search) && principal.permits_collection(collection),
        "Collection access denied"
    );
    let envelope = crate::mcp::search_envelope_size(&request.query, max_bytes)?;
    let manifest = Manifest::load(Manifest::path_for_database(store.identity_database_path()))
        .map_err(|_| anyhow::anyhow!("Collection unavailable"))?;
    let entry = manifest
        .collections
        .iter()
        .find(|entry| entry.name == collection)
        .context("Collection unavailable")?;
    let limit = request.limit.min(event_search::MAX_SEARCH_RESULTS);
    anyhow::ensure!(limit > 0, "limit must be positive");
    let fetch = if selection.cursor.is_some() {
        event_search::MAX_SEARCH_RESULTS
    } else {
        limit
    };
    let event_error = |error| match error {
        event_search::EventSearchError::Invalid(message) => anyhow::anyhow!(message),
        _ => anyhow::anyhow!("Event evidence unavailable"),
    };
    if matches!(selection.source_kind, SourceKind::Event)
        && matches!(request.view, NoteView::Current)
    {
        event_search::validate_event_query(&request.query, &entry.id).map_err(event_error)?;
        let _matches_date = event_search::event_date_bounds(event_search::EventSearchFilters {
            after: request.after.as_deref(),
            before: request.before.as_deref(),
            ..Default::default()
        })
        .map_err(event_error)?;
        if let Some(cursor) = selection.cursor {
            return render_search_page(&request.query, [], cursor, limit, max_bytes, false);
        }
        return Ok(json!({"query":request.query,"result_count":0,"results":[],"truncated":false}));
    }
    let archive = EventArchive::open(
        store
            .identity_database_path()
            .with_file_name("events.jsonl"),
    )
    .map_err(|_| anyhow::anyhow!("Evidence archive unavailable"))?;
    let (rows, mut truncated, kind) = match selection.source_kind {
        SourceKind::Note => anyhow::bail!("use the note search pipeline for notes"),
        SourceKind::Event => {
            let result = event_search::search_events_filtered(
                &archive,
                principal,
                collection,
                &entry.id,
                &request.query,
                fetch,
                event_search::EventSearchFilters {
                    source_id: selection.source_id.as_deref(),
                    session_id: selection.session_id.as_deref(),
                    project: selection.project.as_deref(),
                    harness: selection.harness.as_deref(),
                    after: request.after.as_deref(),
                    before: request.before.as_deref(),
                },
            )
            .map_err(event_error)?;
            (
                result
                    .events
                    .into_iter()
                    .map(serde_json::to_value)
                    .collect::<serde_json::Result<Vec<_>>>()?,
                result.truncated,
                "event",
            )
        }
        SourceKind::Memory => {
            let matches_date = event_search::event_date_bounds(event_search::EventSearchFilters {
                after: request.after.as_deref(),
                before: request.before.as_deref(),
                ..Default::default()
            })
            .map_err(event_error)?;
            let view = match request.view {
                NoteView::All => MemoryView::All,
                NoteView::Current => MemoryView::Current,
                NoteView::History => MemoryView::History,
            };
            let (hits, truncated) = MemoryStore::with_collection_evidence(
                &archive,
                &entry.id,
                store,
                principal,
                collection,
                |memory| {
                    memory.search_with_omissions(
                        &request.query,
                        fetch,
                        if selection.cursor.is_some() {
                            262144
                        } else {
                            max_bytes
                        },
                        view,
                        selection.project.as_deref(),
                        matches_date,
                    )
                },
            )
            .map_err(|error| match error {
                crate::memory::MemoryError::DiscoveryBoundsExceeded => {
                    anyhow::anyhow!("Managed memory scan exceeded its bounds")
                }
                _ => anyhow::anyhow!("Managed memory unavailable"),
            })?;
            (
                hits.into_iter()
                    .map(serde_json::to_value)
                    .collect::<serde_json::Result<Vec<_>>>()?,
                truncated,
                "memory",
            )
        }
    };
    if let Some(cursor) = selection.cursor {
        let rows = rows.into_iter().map(|mut row| {
            row["source_kind"] = json!(kind);
            row["collection"] = json!(collection);
            Ok(row)
        });
        return render_search_page(&request.query, rows, cursor, limit, max_bytes, truncated);
    }
    let mut results = Vec::new();
    let mut bytes = envelope;
    for mut row in rows {
        row["source_kind"] = json!(kind);
        row["collection"] = json!(collection);
        let count = results.len() + 1;
        bytes += row.to_string().len() + usize::from(count > 1);
        if count > limit || bytes + count.ilog10() as usize > max_bytes {
            truncated = true;
            break;
        }
        results.push(row);
    }
    Ok(
        json!({"query":request.query,"result_count":results.len(),"results":results,"truncated":truncated}),
    )
}

/// Run the full pipeline against a fresh store handle. Convenience entry point
/// for callers that don't already hold a `Store`.
pub async fn search(request: SearchRequest) -> Result<SearchOutcome> {
    let store = Store::open()?;
    search_with_store(&store, request).await
}

/// Same as [`search`] but takes an explicit store. Exposed so callers that
/// already hold one (or want to share it with index/status/etc.) can avoid
/// re-opening the database.
pub async fn search_with_store(store: &Store, request: SearchRequest) -> Result<SearchOutcome> {
    let collection_id = match request.collection.as_deref() {
        Some(name) => Some(
            store
                .get_collection(name)?
                .with_context(|| format!("Collection {:?} not found", name))?
                .id,
        ),
        None => None,
    };
    run_search(store, request, collection_id, None).await
}

/// Run search with the caller's collection grants applied in retrieval.
pub async fn search_scoped(
    store: &Store,
    request: SearchRequest,
    principal: &Principal,
) -> Result<SearchOutcome> {
    anyhow::ensure!(
        principal.allows(Capability::Search),
        "Search capability denied"
    );
    if let Some(name) = request.collection.as_deref() {
        anyhow::ensure!(
            principal.permits_collection(name),
            "Collection access denied"
        );
    }

    let allowed_collection_ids = store
        .list_collections()?
        .into_iter()
        .filter(|collection| principal.permits_collection(&collection.name))
        .map(|collection| collection.id)
        .collect();
    let collection_id = match request.collection.as_deref() {
        Some(name) => Some(
            store
                .get_collection(name)?
                .with_context(|| format!("Collection {:?} not found", name))?
                .id,
        ),
        None => None,
    };
    run_search(store, request, collection_id, Some(allowed_collection_ids)).await
}

async fn run_search(
    store: &Store,
    mut request: SearchRequest,
    collection_id: Option<i64>,
    allowed_collection_ids: Option<Vec<i64>>,
) -> Result<SearchOutcome> {
    let parse_bound = |name, value: Option<&str>| {
        value
            .map(|date| {
                let parsed = NaiveDate::parse_from_str(date, "%Y-%m-%d");
                match parsed {
                    Ok(day) if day.format("%Y-%m-%d").to_string() == date => Ok(day),
                    _ => anyhow::bail!("{name} must be a valid YYYY-MM-DD date"),
                }
            })
            .transpose()
    };
    let after = parse_bound("after", request.after.as_deref())?;
    let before = parse_bound("before", request.before.as_deref())?;
    anyhow::ensure!(
        !matches!((after, before), (Some(start), Some(end)) if start > end),
        "after must not be later than before"
    );
    // Only an explicit caller bound overrides the year inferred from the query.
    if request.after.is_none() {
        if let Some(year) = intent::year(&request.query) {
            request.after = Some(format!("{year}-01-01"));
        }
    }
    let temporal = intent::is_temporal(&request.query);
    let fetch_limit = if request.limit > 0 && (request.rerank || !temporal) {
        RERANK_CANDIDATES.max(request.limit)
    } else {
        request.limit
    };
    let options = SearchOptions {
        after: request.after,
        before: request.before,
        collection_id,
        allowed_collection_ids,
        view: request.view,
    };
    let mut traced = run_retrieval(store, &request.query, fetch_limit, &options).await?;
    if request.rerank && !traced.is_empty() {
        traced = apply_reranking(traced, &request.query, fetch_limit).await?;
    }
    apply_decay(store, &request.query, &mut traced)?;
    traced.truncate(request.limit);
    Ok(SearchOutcome {
        query: request.query,
        results: traced,
    })
}

/// Hybrid retrieval uses available vectors and falls back to BM25 when none exist.
///
/// An empty vector table is a normal state, not a broken one — `recall index`
/// writes chunks and `recall embed` writes vectors, so a freshly indexed vault
/// lands here until the second command runs. The model itself is in-process
/// and always available, so the warning names the missing step rather than
/// suggesting anything is wrong with the host.
async fn run_retrieval(
    store: &Store,
    query: &str,
    fetch_limit: usize,
    options: &SearchOptions,
) -> Result<Vec<(SearchResult, SearchTrace)>> {
    let (embedded, _) = store.get_embedding_stats()?;
    if embedded == 0 {
        warn!("This index has no embeddings yet, so this search is keyword-only. Run 'recall embed' to add them.");
        return store.search_fts_traced(query, fetch_limit, options);
    }

    let embedder = Embedder::load()?;
    let query_embedding = embedder.embed_query(query)?;
    store.search_hybrid_traced(query, &query_embedding, fetch_limit, options)
}

/// Floored multiplicative recency factor:
/// `f = 0.5 + 0.5 * exp(-ln2 * age / half_life)`, range `[0.5, 1.0]`.
///
/// The factor bounds the age penalty; it does not guarantee rank preservation
/// or establish whether a result is correct. Collection half-lives are validated on write.
fn recency_factor(age_days: f64, half_life_days: f64) -> f64 {
    let age = age_days.max(0.0);
    0.5 + 0.5 * (-std::f64::consts::LN_2 * age / half_life_days).exp()
}

/// Multiply the recency factor into the final scores and re-sort.
///
/// Runs after optional reranking but before the final result limit. Dates stay
/// out of the rerank prompt so the model does not apply a second recency bias.
fn apply_decay(
    store: &Store,
    query: &str,
    traced: &mut [(SearchResult, SearchTrace)],
) -> Result<()> {
    if traced.is_empty() {
        return Ok(());
    }
    // A temporal query ("when did I switch to Postgres", "notes from 2023")
    // asks for old material on purpose. Demoting age would answer the
    // opposite question, so decay is skipped outright.
    if intent::is_temporal(query) {
        return Ok(());
    }

    let half_lives: HashMap<String, Option<f64>> = store
        .list_collections()?
        .into_iter()
        .map(|c| (c.name, c.half_life_days))
        .collect();
    let today = Utc::now().date_naive();

    for (result, trace) in traced.iter_mut() {
        // No usable date means no evidence of age. Treat the chunk as
        // neutral (factor 1.0) rather than guessing: an undated chunk is
        // never demoted, only out-ranked by something genuinely fresher.
        let Some(age_days) = result.date.as_deref().and_then(|d| age_in_days(d, today)) else {
            continue;
        };
        let half_life = result
            .collection_name
            .as_deref()
            .and_then(|name| half_lives.get(name).copied())
            .flatten()
            .unwrap_or(DEFAULT_HALF_LIFE_DAYS);

        let factor = recency_factor(age_days, half_life);
        trace.pre_decay_score = Some(result.score);
        trace.decay_factor = Some(factor);
        result.score *= factor;
    }

    traced.sort_by(|a, b| {
        b.0.score
            .partial_cmp(&a.0.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    Ok(())
}

fn age_in_days(date: &str, today: NaiveDate) -> Option<f64> {
    NaiveDate::parse_from_str(date, "%Y-%m-%d")
        .ok()
        .map(|d| (today - d).num_days() as f64)
}

async fn apply_reranking(
    traced: Vec<(SearchResult, SearchTrace)>,
    query: &str,
    limit: usize,
) -> Result<Vec<(SearchResult, SearchTrace)>> {
    // Snapshot pre-rerank traces by chunk identity so we can re-pair after
    // the reranker reorders + truncates.
    let mut trace_by_key: HashMap<(String, i64, i64), SearchTrace> = HashMap::new();
    for (r, t) in &traced {
        trace_by_key.insert((r.file_path.clone(), r.start_line, r.end_line), t.clone());
    }

    let plain: Vec<SearchResult> = traced.into_iter().map(|(r, _)| r).collect();
    let reranked = reranker::rerank(query, plain, limit).await?;

    Ok(reranked
        .into_iter()
        .map(|r| {
            let key = (r.file_path.clone(), r.start_line, r.end_line);
            let mut t = trace_by_key.remove(&key).unwrap_or_default();
            t.rerank_score = Some(r.score);
            (r, t)
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scoped_store() -> (tempfile::TempDir, Store) {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open_at(dir.path().join("memory.sqlite")).unwrap();
        for (name, note) in [("public", "shared quokka"), ("private", "shared quokka")] {
            let root = dir.path().join(name);
            std::fs::create_dir_all(&root).unwrap();
            std::fs::write(root.join("note.md"), format!("# {name}\n\n{note}\n")).unwrap();
            let collection = store
                .create_collection(name, root.to_str().unwrap())
                .unwrap();
            store.index(collection.id, root.to_str().unwrap()).unwrap();
        }
        (dir, store)
    }

    fn request(collection: Option<&str>) -> SearchRequest {
        SearchRequest {
            query: "shared quokka".into(),
            limit: 10,
            collection: collection.map(str::to_owned),
            after: None,
            before: None,
            rerank: false,
            view: Default::default(),
        }
    }

    #[tokio::test]
    async fn scoped_search_denies_missing_capability_and_empty_grants() {
        let (_dir, store) = scoped_store();
        let no_capability = Principal::new("client", [], ["public".to_string()]);
        assert!(search_scoped(&store, request(None), &no_capability)
            .await
            .is_err());
        let no_grants = Principal::new("client", [Capability::Search], Vec::<String>::new());
        let outcome = search_scoped(&store, request(None), &no_grants)
            .await
            .unwrap();
        assert!(outcome.results.is_empty());
    }

    #[tokio::test]
    async fn scoped_search_denies_private_collection_without_disclosing_existence() {
        let (_dir, store) = scoped_store();
        let principal = Principal::new("client", [Capability::Search], ["public".to_string()]);
        let denied = search_scoped(&store, request(Some("private")), &principal)
            .await
            .unwrap_err();
        let unknown = search_scoped(&store, request(Some("does-not-exist")), &principal)
            .await
            .unwrap_err();
        assert_eq!(denied.to_string(), unknown.to_string());
    }

    #[tokio::test]
    async fn scoped_search_returns_only_granted_hits_in_mixed_results() {
        let (_dir, store) = scoped_store();
        let principal = Principal::new("client", [Capability::Search], ["public".to_string()]);
        let outcome = search_scoped(&store, request(None), &principal)
            .await
            .unwrap();
        assert_eq!(outcome.results.len(), 1);
        assert_eq!(
            outcome.results[0].0.collection_name.as_deref(),
            Some("public")
        );
    }

    #[test]
    fn factor_is_one_at_age_zero() {
        assert!((recency_factor(0.0, 90.0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn factor_is_three_quarters_at_one_half_life() {
        assert!((recency_factor(90.0, 90.0) - 0.75).abs() < 1e-12);
        assert!((recency_factor(19.0, 19.0) - 0.75).abs() < 1e-12);
    }

    #[test]
    fn factor_never_falls_below_the_floor() {
        assert!(recency_factor(1e6, 90.0) >= 0.5);
        assert!((recency_factor(1e6, 90.0) - 0.5).abs() < 1e-9);
        // A future date must not be rewarded above 1.0.
        assert!((recency_factor(-500.0, 90.0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn factor_decreases_monotonically_with_age() {
        let mut previous = f64::INFINITY;
        for age in 0..400 {
            let factor = recency_factor(age as f64, 90.0);
            assert!(factor < previous, "factor did not decrease at age {age}");
            previous = factor;
        }
    }

    #[test]
    fn age_in_days_counts_whole_days_and_ignores_junk() {
        let today = NaiveDate::from_ymd_opt(2026, 1, 11).unwrap();
        assert_eq!(age_in_days("2026-01-01", today), Some(10.0));
        assert_eq!(age_in_days("2026-01-11", today), Some(0.0));
        assert_eq!(age_in_days("not-a-date", today), None);
    }
}
