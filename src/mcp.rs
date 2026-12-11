//! MCP (Model Context Protocol) server over stdio.
//!
//! Exposes recall's search, index, and status capabilities as MCP tools.

use anyhow::Result;
use rmcp::{
    handler::server::tool::ToolRouter,
    model::{
        CallToolResult, ContentBlock, Implementation, InitializeResult, ServerCapabilities,
        ServerConfig,
    },
    schemars::{self, JsonSchema},
    service::ServiceExt,
    tool, tool_handler, tool_router,
    transport::stdio,
    ServerHandler,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;
use tracing::{error, info};

use crate::search;
use crate::store::Store;

const RETRIEVAL_CONTRACT: &str = "Results are dated digests, not live state; dates and metadata are evidence whose reliability depends on their source; when evidence conflicts or is inconclusive, do not assume the newer date is correct — report the conflict or uncertainty; volatile facts — versions, ports, hostnames, current status — must be verified live.";

pub(crate) const FORGET_EVENT_DESCRIPTION: &str = "Erase all retained revisions of an event and its linked managed-memory histories, and prevent replay within the authorized collection. External copies, including backups and spools, are not erased.";

struct ToolOutput {
    text: String,
    structured: Option<Value>,
}
impl ToolOutput {
    fn text_only(text: String) -> Self {
        Self {
            text,
            structured: None,
        }
    }
}

#[derive(Deserialize, JsonSchema)]
struct SearchArgs {
    #[schemars(
        description = "What to look for. Keywords plus concept; see the examples in this tool's description."
    )]
    query: String,
    #[serde(default = "default_limit")]
    #[schemars(description = "Maximum number of results (default: 5)")]
    limit: usize,
    #[serde(default)]
    #[schemars(
        description = "Re-score candidates with an LLM for precision. Costs seconds per call (default: false)."
    )]
    rerank: bool,
    #[serde(default)]
    #[schemars(
        description = "Only return chunks dated on or after this day. ISO date, YYYY-MM-DD."
    )]
    after: Option<String>,
    #[serde(default)]
    #[schemars(
        description = "Only return chunks dated on or before this day. ISO date, YYYY-MM-DD."
    )]
    before: Option<String>,
    #[serde(default)]
    #[schemars(
        description = "Restrict to a single collection by name (default: all collections). Names are listed in the server instructions and by recall_status."
    )]
    collection: Option<String>,
    /// Filter indexed notes by declared lifecycle status (default: all).
    #[serde(default)]
    view: crate::store::NoteView,
    #[serde(flatten)]
    selection: search::SourceSelection,
    /// Maximum serialized bytes per response channel, excluding MCP framing.
    #[serde(default = "default_search_bytes")]
    #[schemars(range(min = 1, max = 262144))]
    max_bytes: usize,
}
fn default_limit() -> usize {
    5
}

#[derive(Deserialize, JsonSchema)]
struct IndexArgs {
    #[serde(default)]
    #[schemars(description = "Index just this collection (by name)")]
    collection: Option<String>,
    #[serde(default)]
    #[schemars(description = "Override the collection's root_path (requires 'collection')")]
    path: Option<String>,
}
#[derive(Deserialize, JsonSchema)]
struct EmptyArgs {}
#[derive(Deserialize, JsonSchema)]
struct MemorySearchArgs {
    collection: String,
    query: String,
    #[serde(default = "memory_search_limit")]
    limit: usize,
    #[serde(default)]
    view: crate::memory::MemoryView,
}
fn memory_search_limit() -> usize {
    10
}
#[derive(Deserialize, JsonSchema)]
struct ContextArgs {
    collection: String,
    project: Option<String>,
    #[serde(default = "context_limit")]
    limit: usize,
    #[serde(default = "context_bytes")]
    max_bytes: usize,
}
fn context_limit() -> usize {
    20
}
fn context_bytes() -> usize {
    64 * 1024
}
#[derive(Deserialize, JsonSchema)]
struct EventSearchArgs {
    collection: String,
    query: String,
    #[serde(default = "event_search_limit")]
    limit: usize,
    #[serde(default)]
    source_id: Option<String>,
    #[serde(default)]
    session_id: Option<String>,
    /// Exact project label recorded in the event scope.
    project: Option<String>,
    /// Exact source name recorded in event provenance.
    harness: Option<String>,
    #[serde(default)]
    after: Option<String>,
    #[serde(default)]
    before: Option<String>,
}
fn event_search_limit() -> usize {
    10
}
#[derive(Deserialize, JsonSchema)]
struct EventGetArgs {
    collection: String,
    namespace: String,
    source_id: String,
    event_id: String,
    revision: u64,
    /// Byte offset in the compact event JSON; pass 0 to start a paged read.
    cursor: Option<u64>,
}
#[derive(Deserialize, JsonSchema)]
struct EventContextArgs {
    collection: String,
    namespace: String,
    source_id: String,
    event_id: String,
    revision: u64,
    #[serde(default = "event_context_max_events")]
    max_events: usize,
    #[serde(default = "event_context_max_bytes")]
    max_bytes: usize,
    #[serde(default)]
    cursor: Option<String>,
}
fn event_context_max_events() -> usize {
    20
}
fn event_context_max_bytes() -> usize {
    65536
}
#[derive(Deserialize, JsonSchema)]
struct SessionsArgs {
    collection: String,
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    source_id: Option<String>,
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    cursor: Option<String>,
}
#[derive(Deserialize, JsonSchema)]
struct SessionSummaryArgs {
    collection: String,
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    source_id: Option<String>,
    /// Exact project label recorded in the event scope.
    project: Option<String>,
    /// Exact source name recorded in event provenance.
    harness: Option<String>,
    #[serde(default)]
    after: Option<String>,
    #[serde(default)]
    before: Option<String>,
    /// Match an event's explicitly recorded outcome: success or failure.
    #[serde(default)]
    outcome: Option<String>,
    /// Continue with the next cursor using the same filters.
    cursor: Option<u64>,
}
#[derive(Deserialize, JsonSchema)]
struct MemoryGetArgs {
    collection: String,
    id: String,
    #[serde(default)]
    revision: Option<String>,
}
#[derive(Deserialize, JsonSchema)]
struct MemoryHistoryArgs {
    collection: String,
    id: String,
    #[serde(default = "memory_history_limit")]
    limit: usize,
}
fn memory_history_limit() -> usize {
    50
}
#[derive(Deserialize, JsonSchema)]
struct RememberArgs {
    collection: String,
    id: String,
    content: String,
    namespace: String,
    /// Shared claim identifier; omit on update to preserve it.
    claim_key: Option<String>,
    project: Option<String>,
    environment: Option<String>,
    branch: Option<String>,
    idempotency_key: String,
    #[serde(default)]
    expected_revision: Option<String>,
    #[serde(default)]
    sources: Option<Vec<crate::memory::SourceReference>>,
    /// Omit to preserve the window on update; use an empty object to clear it.
    validity: Option<crate::memory::Validity>,
}
#[derive(Deserialize, JsonSchema)]
pub(crate) struct ForgetMemoryArgs {
    pub collection: String,
    pub id: String,
    pub expected_revision: Option<String>,
}
#[derive(Deserialize, JsonSchema)]
struct WithdrawArgs {
    collection: String,
    id: String,
    expected_revision: String,
    reason: String,
    idempotency_key: String,
    replacement: Option<crate::memory::MemoryReference>,
}
#[derive(Deserialize, JsonSchema)]
pub(crate) struct ForgetEventArgs {
    pub collection: String,
    pub namespace: String,
    pub source_id: String,
    pub event_id: String,
    /// Exact set of visible revisions from a reviewed erasure preview
    #[serde(default, deserialize_with = "reviewed_revisions")]
    #[schemars(length(min = 1))]
    pub expected_revisions: Vec<u64>,
}

fn reviewed_revisions<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Vec<u64>, D::Error> {
    let mut revisions = Vec::<u64>::deserialize(deserializer)?;
    revisions.sort_unstable();
    if revisions.is_empty() || revisions[0] == 0 || revisions.windows(2).any(|p| p[0] == p[1]) {
        return Err(serde::de::Error::custom(
            "expected positive, distinct revisions",
        ));
    }
    Ok(revisions)
}

#[derive(Clone)]
pub struct RecallServer {
    tool_router: ToolRouter<Self>,
}

#[tool_router]
impl RecallServer {
    fn new() -> Self {
        Self {
            tool_router: Self::tool_router(),
        }
    }

    #[tool(name = "recall_search", description = SEARCH_DESCRIPTION, annotations(read_only_hint = true, open_world_hint = false), output_schema = Arc::new(search_output_schema().as_object().expect("object schema").clone()))]
    async fn recall_search(
        &self,
        rmcp::handler::server::wrapper::Parameters(args): rmcp::handler::server::wrapper::Parameters<SearchArgs>,
    ) -> CallToolResult {
        let task =
            tokio::task::spawn_blocking(move || futures::executor::block_on(tool_search(args)));
        match task.await {
            Ok(Ok(output)) => to_result(output),
            Ok(Err(e)) => {
                error!("Tool recall_search failed: {e}");
                CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))])
            }
            Err(e) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
        }
    }
    #[tool(
        name = "recall_note_get",
        description = "Read a bounded page of a note by stable ID and content revision",
        annotations(read_only_hint = true, open_world_hint = false)
    )]
    async fn recall_note_get(
        &self,
        rmcp::handler::server::wrapper::Parameters(args): rmcp::handler::server::wrapper::Parameters<NoteGetArgs>,
    ) -> CallToolResult {
        let task = tokio::task::spawn_blocking(move || -> Result<ToolOutput> {
            let store = Store::open()?;
            let principal = crate::auth::Principal::new(
                "stdio-local",
                [crate::auth::Capability::Search],
                [args.collection.clone()],
            );
            let note = crate::evidence::read_note(
                &store,
                &principal,
                &args.collection,
                &args.document_id,
                &args.revision,
                args.cursor,
            )
            .map_err(|error| anyhow::anyhow!("Note read failed: {error:?}"))?;
            let value = serde_json::to_value(note)?;
            Ok(ToolOutput {
                text: serde_json::to_string_pretty(&value)?,
                structured: Some(value),
            })
        });
        match task.await {
            Ok(Ok(output)) => to_result(output),
            Ok(Err(error)) => CallToolResult::error(vec![ContentBlock::text(error.to_string())]),
            Err(error) => CallToolResult::error(vec![ContentBlock::text(error.to_string())]),
        }
    }
    #[tool(
        name = "recall_index",
        description = "Reconcile the index with the filesystem: re-read changed files and forget deleted ones. With no args, does this for every collection at its root_path. Only needed when files changed and the watcher is not running."
    )]
    async fn recall_index(
        &self,
        rmcp::handler::server::wrapper::Parameters(args): rmcp::handler::server::wrapper::Parameters<IndexArgs>,
    ) -> CallToolResult {
        let args = json!({"collection":args.collection,"path":args.path});
        match tool_index(&args).await {
            Ok(output) => to_result(output),
            Err(e) => {
                error!("Tool recall_index failed: {e}");
                CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))])
            }
        }
    }
    #[tool(
        name = "recall_status",
        description = "Report index health: file count, chunk count, embedding coverage, last indexed time, and the registered collections with their root paths. Use it to check whether vector search is available and whether the index is stale.",
        annotations(read_only_hint = true, open_world_hint = false)
    )]
    async fn recall_status(
        &self,
        _args: rmcp::handler::server::wrapper::Parameters<EmptyArgs>,
    ) -> CallToolResult {
        match tool_status().await {
            Ok(output) => to_result(output),
            Err(e) => {
                error!("Tool recall_status failed: {e}");
                CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))])
            }
        }
    }
    #[tool(
        name = "recall_memory_search",
        description = "Search current, historical, or all managed memory revisions in a registered collection (default: current). No filesystem paths are accepted.",
        annotations(read_only_hint = true, open_world_hint = false)
    )]
    async fn recall_memory_search(
        &self,
        rmcp::handler::server::wrapper::Parameters(args): rmcp::handler::server::wrapper::Parameters<MemorySearchArgs>,
    ) -> CallToolResult {
        let task = tokio::task::spawn_blocking(move || tool_memory_search(args));
        match task.await {
            Ok(Ok(output)) => to_result(output),
            Ok(Err(e)) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
            Err(e) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
        }
    }
    #[tool(
        name = "recall_context",
        description = "List a bounded set of current managed memories in a registered collection. Freshness is needs_review; no filesystem paths are accepted.",
        annotations(read_only_hint = true, open_world_hint = false)
    )]
    async fn recall_context(
        &self,
        rmcp::handler::server::wrapper::Parameters(args): rmcp::handler::server::wrapper::Parameters<ContextArgs>,
    ) -> CallToolResult {
        let task = tokio::task::spawn_blocking(move || tool_context(args));
        match task.await {
            Ok(Ok(output)) => to_result(output),
            Ok(Err(e))
                if matches!(
                    e.downcast_ref(),
                    Some(crate::memory::MemoryError::DiscoveryBoundsExceeded)
                ) =>
            {
                let value = json!({"message":"Memory context scan bounds exceeded; no results returned","omissions":{"scan_bounds_exceeded":true}});
                let mut result = CallToolResult::error(vec![ContentBlock::text(value.to_string())]);
                result.structured_content = Some(value);
                result
            }
            Ok(Err(e)) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
            Err(e) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
        }
    }
    #[tool(
        name = "recall_event_search",
        description = "Search authorized archived events; results are historical evidence, not live state",
        annotations(read_only_hint = true, open_world_hint = false)
    )]
    async fn recall_event_search(
        &self,
        rmcp::handler::server::wrapper::Parameters(args): rmcp::handler::server::wrapper::Parameters<EventSearchArgs>,
    ) -> CallToolResult {
        let task = tokio::task::spawn_blocking(move || tool_event_search(args));
        match task.await {
            Ok(Ok(output)) => to_result(output),
            Ok(Err(e)) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
            Err(e) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
        }
    }
    #[tool(
        name = "recall_get",
        description = "Read one authorized archived event revision",
        annotations(read_only_hint = true, open_world_hint = false)
    )]
    async fn recall_get(
        &self,
        rmcp::handler::server::wrapper::Parameters(args): rmcp::handler::server::wrapper::Parameters<EventGetArgs>,
    ) -> CallToolResult {
        let task = tokio::task::spawn_blocking(move || tool_event_get(args));
        match task.await {
            Ok(Ok(output)) => to_result(output),
            Ok(Err(e)) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
            Err(e) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
        }
    }
    #[tool(
        name = "recall_sessions",
        description = "List authorized historical session events with optional source and session filters; results are archived evidence, not live state",
        annotations(read_only_hint = true, open_world_hint = false)
    )]
    async fn recall_sessions(
        &self,
        rmcp::handler::server::wrapper::Parameters(args): rmcp::handler::server::wrapper::Parameters<SessionsArgs>,
    ) -> CallToolResult {
        let task = tokio::task::spawn_blocking(move || tool_sessions(args));
        match task.await {
            Ok(Ok(output)) => to_result(output),
            Ok(Err(e)) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
            Err(e) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
        }
    }
    #[tool(
        name = "recall_session_summary",
        description = "Summarize authorized archived sessions in a registered collection. Optional after (inclusive) and before (exclusive) RFC3339 occurrence-time bounds filter source events; undated or invalid timestamps are excluded when a bound is set. Counts are historical evidence, not live state; if discovery is truncated, reported counts are partial.",
        annotations(read_only_hint = true, open_world_hint = false)
    )]
    async fn recall_session_summary(
        &self,
        rmcp::handler::server::wrapper::Parameters(args): rmcp::handler::server::wrapper::Parameters<SessionSummaryArgs>,
    ) -> CallToolResult {
        let task = tokio::task::spawn_blocking(move || tool_session_summary(args));
        match task.await {
            Ok(Ok(output)) => to_result(output),
            Ok(Err(e)) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
            Err(e) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
        }
    }
    #[tool(
        name = "recall_memory_get",
        description = "Read a managed memory by ID, optionally at a historical revision. Freshness is needs_review; storage paths are not exposed.",
        annotations(read_only_hint = true, open_world_hint = false)
    )]
    async fn recall_memory_get(
        &self,
        rmcp::handler::server::wrapper::Parameters(args): rmcp::handler::server::wrapper::Parameters<MemoryGetArgs>,
    ) -> CallToolResult {
        let task = tokio::task::spawn_blocking(move || tool_memory_get(args));
        match task.await {
            Ok(Ok(output)) => to_result(output),
            Ok(Err(e)) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
            Err(e) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
        }
    }
    #[tool(
        name = "recall_memory_history",
        description = "List bounded revision history for managed memory in a registered collection. No storage paths are exposed.",
        annotations(read_only_hint = true, open_world_hint = false)
    )]
    async fn recall_memory_history(
        &self,
        rmcp::handler::server::wrapper::Parameters(args): rmcp::handler::server::wrapper::Parameters<MemoryHistoryArgs>,
    ) -> CallToolResult {
        let task = tokio::task::spawn_blocking(move || tool_memory_history(args));
        match task.await {
            Ok(Ok(output)) => to_result(output),
            Ok(Err(e)) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
            Err(e) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
        }
    }
    #[tool(
        name = "recall_remember",
        description = "Create or revision-checked update of managed memory in a registered collection. No filesystem path is accepted."
    )]
    async fn recall_remember(
        &self,
        rmcp::handler::server::wrapper::Parameters(args): rmcp::handler::server::wrapper::Parameters<RememberArgs>,
    ) -> CallToolResult {
        let task = tokio::task::spawn_blocking(move || tool_remember(args));
        match task.await {
            Ok(Ok(output)) => to_result(output),
            Ok(Err(e)) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
            Err(e) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
        }
    }
    #[tool(
        name = "recall_withdraw",
        description = "Withdraw or supersede managed memory while preserving history. An optional replacement names another active memory and its exact revision in the same scope."
    )]
    async fn recall_withdraw(
        &self,
        rmcp::handler::server::wrapper::Parameters(args): rmcp::handler::server::wrapper::Parameters<WithdrawArgs>,
    ) -> CallToolResult {
        let task = tokio::task::spawn_blocking(move || tool_withdraw(args));
        match task.await {
            Ok(Ok(output)) => to_result(output),
            Ok(Err(e)) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
            Err(e) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
        }
    }
    #[tool(
        name = "recall_forget_memory",
        description = "Forget managed memory and its revision history. Exported copies and derivatives are not erased; no storage path is accepted."
    )]
    async fn recall_forget_memory(
        &self,
        rmcp::handler::server::wrapper::Parameters(args): rmcp::handler::server::wrapper::Parameters<ForgetMemoryArgs>,
    ) -> CallToolResult {
        let task = tokio::task::spawn_blocking(move || tool_forget_memory(args));
        match task.await {
            Ok(Ok(output)) => to_result(output),
            Ok(Err(e)) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
            Err(e) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
        }
    }
    #[tool(
        name = "recall_forget_event",
        description = FORGET_EVENT_DESCRIPTION
    )]
    async fn recall_forget_event(
        &self,
        rmcp::handler::server::wrapper::Parameters(args): rmcp::handler::server::wrapper::Parameters<ForgetEventArgs>,
    ) -> CallToolResult {
        let task = tokio::task::spawn_blocking(move || tool_forget_event(args));
        match task.await {
            Ok(Ok(output)) => to_result(output),
            Ok(Err(e)) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
            Err(e) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
        }
    }
    #[tool(
        name = "recall_event_context",
        description = "Expand one authorized historical event with nearby same-session evidence. Missing timestamps use identity order; results are not live state",
        annotations(read_only_hint = true, open_world_hint = false)
    )]
    async fn recall_event_context(
        &self,
        rmcp::handler::server::wrapper::Parameters(args): rmcp::handler::server::wrapper::Parameters<EventContextArgs>,
    ) -> CallToolResult {
        let task = tokio::task::spawn_blocking(move || tool_event_context(args));
        match task.await {
            Ok(Ok(output)) => to_result(output),
            Ok(Err(e)) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
            Err(e) => CallToolResult::error(vec![ContentBlock::text(format!("Error: {e}"))]),
        }
    }
}

fn managed_collection_id(store: &Store, name: &str) -> Result<String> {
    let manifest = crate::manifest::Manifest::load(crate::manifest::Manifest::path_for_database(
        store.identity_database_path(),
    ))?;
    manifest
        .collections
        .iter()
        .find(|item| item.name == name)
        .filter(|item| {
            !item.id.is_empty()
                && item
                    .id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        })
        .map(|item| item.id.clone())
        .ok_or_else(|| anyhow::anyhow!("Collection {:?} not found", name))
}
fn open_event_archive(store: &Store) -> Result<crate::archive::EventArchive> {
    Ok(crate::archive::EventArchive::open(
        std::path::Path::new(&store.path()).with_file_name("events.jsonl"),
    )?)
}
fn with_local_evidence<T>(
    archive: &crate::archive::EventArchive,
    collection_id: &str,
    store: &Store,
    collection: &str,
    callback: impl FnOnce(&crate::memory::MemoryStore<'_>) -> Result<T, crate::memory::MemoryError>,
) -> Result<T, crate::memory::MemoryError> {
    let principal = crate::auth::Principal::new(
        "stdio-local",
        [crate::auth::Capability::Search],
        [collection.to_owned()],
    );
    crate::memory::MemoryStore::with_collection_evidence(
        archive,
        collection_id,
        store,
        &principal,
        collection,
        callback,
    )
}

fn tool_memory_search(args: MemorySearchArgs) -> Result<ToolOutput> {
    anyhow::ensure!(
        (1..=50).contains(&args.limit),
        "limit must be between 1 and 50"
    );
    let store = Store::open()?;
    anyhow::ensure!(
        store.get_collection(&args.collection)?.is_some(),
        "Collection {:?} not found",
        args.collection
    );
    let archive = open_event_archive(&store)?;
    let collection_id = managed_collection_id(&store, &args.collection)?;
    let results = with_local_evidence(
        &archive,
        &collection_id,
        &store,
        &args.collection,
        |memories| memories.search(&args.query, args.limit, 64 * 1024, args.view),
    )?;
    let value = json!({"query":args.query,"result_count":results.len(),"results":results});
    Ok(ToolOutput {
        text: serde_json::to_string_pretty(&value)?,
        structured: Some(value),
    })
}
fn tool_context(args: ContextArgs) -> Result<ToolOutput> {
    anyhow::ensure!(
        (1..=100).contains(&args.limit),
        "limit must be between 1 and 100"
    );
    anyhow::ensure!(
        (1..=256 * 1024).contains(&args.max_bytes),
        "max_bytes must be between 1 and 262144"
    );
    anyhow::ensure!(
        args.project.as_deref().is_none_or(|p| !p.trim().is_empty()),
        "project filter must be nonempty"
    );
    let store = Store::open()?;
    anyhow::ensure!(
        store.get_collection(&args.collection)?.is_some(),
        "Collection {:?} not found",
        args.collection
    );
    let archive = open_event_archive(&store)?;
    let collection_id = managed_collection_id(&store, &args.collection)?;
    let (results, truncated) = with_local_evidence(
        &archive,
        &collection_id,
        &store,
        &args.collection,
        |memories| {
            memories.list_current_with_omissions(
                args.limit,
                args.max_bytes,
                args.project.as_deref(),
            )
        },
    )?;
    let value = json!({"collection":args.collection,"result_count":results.len(),"results":results,"truncated":truncated,"omissions":{"scan_bounds_exceeded":false}});
    Ok(ToolOutput {
        text: serde_json::to_string_pretty(&value)?,
        structured: Some(value),
    })
}
fn memory_output(value: Value) -> Result<ToolOutput> {
    let text = serde_json::to_string_pretty(&value)?;
    Ok(ToolOutput {
        text,
        structured: Some(value),
    })
}
fn tool_memory_get(args: MemoryGetArgs) -> Result<ToolOutput> {
    let store = Store::open()?;
    anyhow::ensure!(
        store.get_collection(&args.collection)?.is_some(),
        "Collection {:?} not found",
        args.collection
    );
    let archive = open_event_archive(&store)?;
    let collection_id = managed_collection_id(&store, &args.collection)?;
    let memory = with_local_evidence(
        &archive,
        &collection_id,
        &store,
        &args.collection,
        |memories| match args.revision.as_deref() {
            Some(revision) => memories.read_history(&args.id, revision),
            None => memories.read(&args.id),
        },
    )?;
    let mut value = serde_json::to_value(memory)?;
    value
        .as_object_mut()
        .expect("memory object")
        .insert("freshness".into(), json!("needs_review"));
    memory_output(value)
}
fn tool_memory_history(args: MemoryHistoryArgs) -> Result<ToolOutput> {
    anyhow::ensure!(
        (1..=100).contains(&args.limit),
        "limit must be between 1 and 100"
    );
    let store = Store::open()?;
    anyhow::ensure!(
        store.get_collection(&args.collection)?.is_some(),
        "Collection {:?} not found",
        args.collection
    );
    let archive = open_event_archive(&store)?;
    let collection_id = managed_collection_id(&store, &args.collection)?;
    let revisions = with_local_evidence(
        &archive,
        &collection_id,
        &store,
        &args.collection,
        |memories| memories.list_history(&args.id),
    )?;
    let total = revisions.len();
    let revisions: Vec<_> = revisions.into_iter().take(args.limit).collect();
    memory_output(
        json!({"collection":args.collection,"id":args.id,"result_count":revisions.len(),"total_revisions":total,"revisions":revisions,"truncated":total > args.limit}),
    )
}
fn tool_remember(args: RememberArgs) -> Result<ToolOutput> {
    let _writer = Store::writer_lease(false)?;
    let store = Store::open()?;
    anyhow::ensure!(
        store.get_collection(&args.collection)?.is_some(),
        "Collection {:?} not found",
        args.collection
    );
    let archive = open_event_archive(&store)?;
    let collection_id = managed_collection_id(&store, &args.collection)?;
    let recall = crate::memory::RecallNamespace::with_scope(
        args.namespace,
        args.claim_key,
        args.project,
        args.environment,
        args.branch,
    )?
    .with_revision_author("stdio-local");
    let memory = with_local_evidence(
        &archive,
        &collection_id,
        &store,
        &args.collection,
        |memories| match args.expected_revision.as_deref() {
            Some(revision) => memories.update_with_validity(
                &args.id,
                revision,
                &args.content,
                args.sources,
                recall,
                args.validity,
                &args.idempotency_key,
            ),
            None => memories.create_with_validity(
                &args.id,
                &args.content,
                args.sources.unwrap_or_default(),
                recall,
                args.validity.unwrap_or_default(),
                &args.idempotency_key,
            ),
        },
    )?;
    let mut value = serde_json::to_value(memory)?;
    value
        .as_object_mut()
        .expect("memory object")
        .insert("freshness".into(), json!("needs_review"));
    memory_output(value)
}
fn tool_withdraw(args: WithdrawArgs) -> Result<ToolOutput> {
    let _writer = Store::writer_lease(false)?;
    let store = Store::open()?;
    anyhow::ensure!(
        store.get_collection(&args.collection)?.is_some(),
        "Collection {:?} not found",
        args.collection
    );
    let archive = open_event_archive(&store)?;
    let collection_id = managed_collection_id(&store, &args.collection)?;
    let memory = with_local_evidence(
        &archive,
        &collection_id,
        &store,
        &args.collection,
        |memories| {
            memories.withdraw_with_replacement(
                &args.id,
                &args.expected_revision,
                &args.reason,
                &args.idempotency_key,
                args.replacement.as_ref(),
            )
        },
    )?;
    memory_output(serde_json::to_value(memory)?)
}
fn tool_forget_memory(args: ForgetMemoryArgs) -> Result<ToolOutput> {
    let _writer = Store::writer_lease(false)?;
    let store = Store::open()?;
    anyhow::ensure!(
        store.get_collection(&args.collection)?.is_some(),
        "Collection {:?} not found",
        args.collection
    );
    let archive = open_event_archive(&store)?;
    let collection_id = managed_collection_id(&store, &args.collection)?;
    with_local_evidence(
        &archive,
        &collection_id,
        &store,
        &args.collection,
        |memories| match args.expected_revision.as_deref() {
            Some(revision) => memories.forget_if_revision(&args.id, revision),
            None => memories.forget(&args.id),
        },
    )?;
    memory_output(
        json!({"erased":true,"scope":"managed memory and its revision history","exported_copies_and_derivatives":"not erased"}),
    )
}
fn tool_forget_event(args: ForgetEventArgs) -> Result<ToolOutput> {
    let _writer = Store::writer_lease(false)?;
    let store = Store::open()?;
    store
        .get_collection(&args.collection)?
        .ok_or_else(|| anyhow::anyhow!("Collection {:?} not found", args.collection))?;
    let archive = open_event_archive(&store)?;
    let collection_id = managed_collection_id(&store, &args.collection)?;
    let erased = crate::memory::erase_reviewed_event_and_derivatives(
        &archive,
        &collection_id,
        (&args.namespace, &args.source_id, &args.event_id),
        None,
        &args.expected_revisions,
    )
    .map_err(anyhow::Error::new)?;
    memory_output(forget_event_output(erased))
}

pub(crate) fn forget_event_output(erased: bool) -> Value {
    json!({
        "erased": erased,
        "scope": "all retained event revisions and linked managed-memory histories in this collection",
        "replay_suppressed": erased,
        "tracked_cleanup_complete": erased,
        "external_copies": "not erased"
    })
}

fn tool_event_search(args: EventSearchArgs) -> Result<ToolOutput> {
    let store = Store::open()?;
    anyhow::ensure!(
        (1..=crate::event_search::MAX_SEARCH_RESULTS).contains(&args.limit),
        "limit must be between 1 and 50"
    );
    let collection = store
        .get_collection(&args.collection)?
        .ok_or_else(|| anyhow::anyhow!("Collection {:?} not found", args.collection))?;
    let archive = crate::archive::EventArchive::open(
        std::path::Path::new(&store.path()).with_file_name("events.jsonl"),
    )?;
    let principal = crate::auth::Principal::new(
        "stdio-local",
        [crate::auth::Capability::Search],
        [collection.name.clone()],
    );
    let filters = crate::event_search::EventSearchFilters {
        source_id: args.source_id.as_deref(),
        session_id: args.session_id.as_deref(),
        project: args.project.as_deref(),
        harness: args.harness.as_deref(),
        after: args.after.as_deref(),
        before: args.before.as_deref(),
    };
    let result = crate::event_search::search_events_filtered(
        &archive,
        &principal,
        &collection.name,
        &managed_collection_id(&store, &args.collection)?,
        &args.query,
        args.limit,
        filters,
    )
    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let value = serde_json::to_value(result)?;
    Ok(ToolOutput {
        text: serde_json::to_string_pretty(&value)?,
        structured: Some(value),
    })
}
fn tool_event_get(args: EventGetArgs) -> Result<ToolOutput> {
    anyhow::ensure!(args.revision > 0, "revision must be positive");
    let store = Store::open()?;
    let collection = store
        .get_collection(&args.collection)?
        .ok_or_else(|| anyhow::anyhow!("Collection {:?} not found", args.collection))?;
    let archive = crate::archive::EventArchive::open(
        std::path::Path::new(&store.path()).with_file_name("events.jsonl"),
    )?;
    let principal = crate::auth::Principal::new(
        "stdio-local",
        [crate::auth::Capability::Search],
        [collection.name.clone()],
    );
    let reference = crate::evidence::EventRevisionRef {
        collection: collection.name,
        collection_id: Some(managed_collection_id(&store, &args.collection)?),
        namespace: args.namespace,
        source_id: args.source_id,
        event_id: args.event_id,
        revision: args.revision,
    };
    let value =
        crate::evidence::event_revision_output(&archive, &principal, &reference, args.cursor)
            .map_err(|error| match error {
                crate::evidence::EvidenceError::OverLimit => {
                    anyhow::anyhow!("Event exceeds the single response limit; start with cursor 0")
                }
                crate::evidence::EvidenceError::InvalidCursor => {
                    anyhow::anyhow!("Invalid event cursor")
                }
                _ => anyhow::anyhow!("Evidence unavailable"),
            })?;
    Ok(ToolOutput {
        text: serde_json::to_string_pretty(&value)?,
        structured: Some(value),
    })
}
fn tool_event_context(args: EventContextArgs) -> Result<ToolOutput> {
    anyhow::ensure!(args.revision > 0, "revision must be positive");
    anyhow::ensure!(
        (1..=50).contains(&args.max_events),
        "max_events must be between 1 and 50"
    );
    anyhow::ensure!(
        (1..=262144).contains(&args.max_bytes),
        "max_bytes must be between 1 and 262144"
    );
    let store = Store::open()?;
    store
        .get_collection(&args.collection)?
        .ok_or_else(|| anyhow::anyhow!("Collection {:?} not found", args.collection))?;
    let collection_id = managed_collection_id(&store, &args.collection)?;
    let archive = crate::archive::EventArchive::open(
        std::path::Path::new(&store.path()).with_file_name("events.jsonl"),
    )?;
    let context = archive
        .expand_context_page(
            &collection_id,
            &args.namespace,
            &args.source_id,
            &args.event_id,
            args.revision,
            crate::archive::EventContextLimits {
                max_events: args.max_events,
                max_bytes: args.max_bytes,
            },
            args.cursor.as_deref(),
        )?
        .ok_or_else(|| anyhow::anyhow!("Evidence unavailable"))?;
    let value = context.into_output();
    Ok(ToolOutput {
        text: serde_json::to_string_pretty(&value)?,
        structured: Some(value),
    })
}
fn tool_sessions(args: SessionsArgs) -> Result<ToolOutput> {
    let store = Store::open()?;
    store
        .get_collection(&args.collection)?
        .ok_or_else(|| anyhow::anyhow!("Collection {:?} not found", args.collection))?;
    let archive = crate::archive::EventArchive::open(
        std::path::Path::new(&store.path()).with_file_name("events.jsonl"),
    )?;
    let page = archive.discover(
        &managed_collection_id(&store, &args.collection)?,
        args.namespace.as_deref(),
        args.source_id.as_deref(),
        args.session_id.as_deref(),
        args.cursor.as_deref(),
    )?;
    let events: Vec<_> = page.events.into_iter().map(|event| json!({"namespace":event.namespace,"source_id":event.source_id,"session_id":event.session_id,"event_id":event.event_id,"revision":event.revision,"name":event.name,"kind":event.kind,"role":event.role,"lineage":event.lineage,"times":event.times,"content":event.content,"fidelity":event.fidelity,"historical":true})).collect();
    let value = json!({"historical":true,"label":"Archived historical evidence; not live state","result_count":events.len(),"events":events,"next_cursor":page.next_cursor});
    Ok(ToolOutput {
        text: serde_json::to_string_pretty(&value)?,
        structured: Some(value),
    })
}
fn tool_session_summary(args: SessionSummaryArgs) -> Result<ToolOutput> {
    let store = Store::open()?;
    store
        .get_collection(&args.collection)?
        .ok_or_else(|| anyhow::anyhow!("Collection {:?} not found", args.collection))?;
    let archive = crate::archive::EventArchive::open(
        std::path::Path::new(&store.path()).with_file_name("events.jsonl"),
    )?;
    let filters = crate::session_discovery::SessionFilters {
        namespace: args.namespace.as_deref(),
        source_id: args.source_id.as_deref(),
        project: args.project.as_deref(),
        harness: args.harness.as_deref(),
        after: args.after.as_deref(),
        before: args.before.as_deref(),
        outcome: args.outcome.as_deref(),
        cursor: args.cursor,
    };
    let result = crate::session_discovery::discover_sessions(
        &archive,
        &managed_collection_id(&store, &args.collection)?,
        filters,
    )?;
    let value = result.into_output(&args.collection);
    Ok(ToolOutput {
        text: serde_json::to_string_pretty(&value)?,
        structured: Some(value),
    })
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for RecallServer {
    fn get_info(&self) -> ServerConfig {
        InitializeResult::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new("recall", env!("CARGO_PKG_VERSION")))
            .with_instructions(build_instructions())
    }
}

const SEARCH_DESCRIPTION: &str = r#"Search the user's indexed markdown notes (Obsidian vault, memory files, project docs) and return ranked excerpts.

Search phrases are tested literally. Include distinctive vocabulary from the note alongside the concept you're looking for; concept-only paraphrases are poor BM25 queries.

Examples:
- `approval?` (query the transaction context, not only the question)
- `property 2022 year?` (a fact bounded by time)
- `bank account number?` (a direct lookup)

Results include `id`, `revision`, `path`, `line`, `date`, `date_source`, `status`, `collection`, `section`, `score`, and `content`. For exact evidence, pass `id` as `document_id` to `recall_note_get` with `collection` and `revision`. The local path and 1-indexed line describe where the indexed excerpt came from, not proof that today's file has the same content. Dates and metadata are evidence, not a way to resolve conflicting claims. Use `view: "current"` to exclude declared historical notes, `view: "history"` to search them, or `view: "all"` (default) for both. A current result does not establish freshness. Use `after` and `before` only when the question is time-bounded. If there are no hits and `truncated` is false, retry once with different terms before concluding the note does not exist."#;

fn to_result(output: ToolOutput) -> CallToolResult {
    let content = vec![ContentBlock::text(output.text)];
    if let Some(value) = output.structured {
        let mut result = CallToolResult::structured(value);
        result.content = content;
        result
    } else {
        CallToolResult::success(content)
    }
}
pub async fn serve_mcp() -> Result<()> {
    info!("Starting Recall MCP server (stdio)");
    RecallServer::new().serve(stdio()).await?.waiting().await?;
    Ok(())
}

fn build_instructions() -> String {
    let mut lines = Vec::new();
    let state = Store::open().and_then(|store| {
        let stats = store.get_stats()?;
        let (embedded, total) = store.get_embedding_stats()?;
        let names = store
            .list_collections()?
            .into_iter()
            .map(|c| c.name)
            .collect::<Vec<_>>();
        Ok((stats, embedded, total, names))
    });
    match state {
        Ok((stats, embedded, total, names)) => {
            lines.push(format!(
                "recall is a local search index over your markdown notes: {} files, {} chunks.",
                stats.file_count, stats.chunk_count
            ));
            if let Some(last) = &stats.last_indexed {
                lines.push(format!("Last indexed: {last}."));
            }
            if !names.is_empty() {
                lines.push(String::new());
                lines.push(format!(
                    "Collections (scope with the `collection` parameter): {}",
                    names.join(", ")
                ));
            }
            lines.push(String::new());
            if stats.chunk_count == 0 {
                lines.push("The index is empty. Run `recall index` before searching.".to_string());
            } else if embedded == 0 {
                lines.push(
                    "No vector embeddings; BM25-only. Run `recall embed` to enable hybrid search."
                        .to_string(),
                );
            } else if embedded < total {
                lines.push(format!("{} of {total} chunks have no embedding and are reachable by keyword search only. Run `recall embed` to complete coverage.", total - embedded));
            } else {
                lines.push(
                    "Hybrid search is available: BM25 and vector candidates are fused per query."
                        .to_string(),
                );
            }
        }
        Err(e) => {
            lines.push("recall is a local search index over your markdown notes.".to_string());
            lines.push(String::new());
            lines.push(format!("The index is currently unreadable ({e}). `recall_search` will fail until this is fixed; try `recall_status`."));
        }
    }
    lines.push(String::new());
    lines.push(format!("Retrieval contract: {RETRIEVAL_CONTRACT}"));
    lines.push(String::new());
    lines.push("Reading results:".to_string());
    lines.push("  - Use `recall_note_get` with the hit's `collection`, `id` (as `document_id`) and `revision` to read exact evidence. A local path and line alone do not identify a revision.".to_string());
    lines.push("  - `date_source` says where `date` came from: \"frontmatter\" (the author declared it), \"filename\" (a dated note), \"mtime\" (the file was merely touched — weak evidence of when the content was written).".to_string());
    lines.push("  - `view: current` filters out declared historical notes; `view: history` finds them. Neither a lifecycle status nor a recent date proves a claim is current.".to_string());
    lines.push("  - Ranking already accounts for recency, so do not re-sort by date; use `after` / `before` when the question itself is bounded in time.".to_string());
    lines.join("\n")
}

#[derive(Deserialize, JsonSchema)]
struct NoteGetArgs {
    collection: String,
    document_id: String,
    revision: String,
    #[serde(default)]
    cursor: u64,
}

fn search_output_schema() -> Value {
    json!({"type":"object","properties":{"query":{"type":"string"},"result_count":{"type":"integer"},"truncated":{"type":"boolean"},"next_cursor":{"type":["integer","null"],"minimum":0,"maximum":100},"results":{"type":"array","items":{"type":"object","properties":{"source_kind":{"enum":["event","memory"]},"id":{"type":["string","null"]},"revision":{"type":["string","integer","null"]},"path":{"type":["string","null"],"description":"Source file path; collection-relative in paged searches"},"line":{"type":"integer","description":"Absolute 1-indexed start line of the chunk"},"date":{"type":["string","null"]},"date_source":{"type":["string","null"],"enum":["frontmatter","filename","mtime",null]},"status":{"type":["string","null"]},"collection":{"type":["string","null"]},"section":{"type":["string","null"]},"score":{"type":"number"}},"if":{"required":["source_kind"]},"then":{"required":["collection","revision","content"]},"else":{"required":["id","revision","path","line","date","date_source","status","collection","score","content"],"properties":{"content":{"type":"string"}}}}}},"required":["query","result_count","results","truncated"]})
}

pub(crate) fn default_search_bytes() -> usize {
    64 * 1024
}

pub(crate) fn search_envelope_size(query: &str, max_bytes: usize) -> Result<usize> {
    anyhow::ensure!(
        (1..=262144).contains(&max_bytes),
        "max_bytes must be between 1 and 262144"
    );
    let size = json!({"query":query,"result_count":0,"results":[],"truncated":false})
        .to_string()
        .len();
    anyhow::ensure!(
        size <= max_bytes,
        "max_bytes is too small for the search response envelope"
    );
    Ok(size)
}

pub fn render_note_page(
    store: &Store,
    outcome: search::SearchOutcome,
    cursor: usize,
    limit: usize,
    max_bytes: usize,
) -> Result<Value> {
    search::render_search_page(
        &outcome.query,
        outcome
            .results
            .iter()
            .map(|(hit, _)| note_row(store, hit, false)),
        cursor,
        limit,
        max_bytes,
        outcome.results.len() == 100,
    )
}

fn note_row(store: &Store, hit: &crate::store::SearchResult, local_paths: bool) -> Result<Value> {
    let identity = store.search_result_identity(hit)?;
    let path = if local_paths {
        Some(hit.file_path.as_str())
    } else {
        identity.as_ref().map(|doc| doc.path.as_str())
    };
    Ok(
        json!({"id":identity.as_ref().map(|doc| &doc.id),"revision":identity.as_ref().map(|doc| &doc.revision),"path":path,"line":hit.start_line,"date":hit.date,"date_source":hit.date_source,"status":hit.status,"collection":hit.collection_name,"section":hit.section,"score":hit.score,"content":hit.content}),
    )
}

pub(crate) fn render_note_search(
    store: &Store,
    outcome: search::SearchOutcome,
    max_bytes: usize,
    envelope_size: usize,
    local_paths: bool,
) -> Result<Value> {
    let mut bytes = envelope_size;
    let mut results = Vec::new();
    let mut truncated = false;
    for (hit, _) in &outcome.results {
        let row = note_row(store, hit, local_paths)?;
        let count = results.len() + 1;
        bytes += row.to_string().len() + usize::from(count > 1);
        if bytes + count.ilog10() as usize > max_bytes {
            truncated = true;
            break;
        }
        results.push(row);
    }
    Ok(
        json!({"query":outcome.query,"result_count":results.len(),"results":results,"truncated":truncated}),
    )
}

async fn tool_search(args: SearchArgs) -> Result<ToolOutput> {
    let envelope_size = search_envelope_size(&args.query, args.max_bytes)?;
    let store = Store::open()?;
    args.selection.validate()?;
    let request = search::SearchRequest {
        query: args.query,
        limit: args.limit.min(100),
        collection: args.collection,
        after: args.after,
        before: args.before,
        rerank: args.rerank,
        view: args.view,
    };
    if !args.selection.selects_notes() {
        let value = search::search_selected_source(
            &store,
            &request,
            &args.selection,
            None,
            args.max_bytes,
        )?;
        return Ok(ToolOutput {
            text: value.to_string(),
            structured: Some(value),
        });
    }
    if let Some(cursor) = args.selection.cursor {
        anyhow::ensure!(!request.rerank, "paged search does not support reranking");
        let outcome = search::search_with_store(
            &store,
            search::SearchRequest {
                limit: 100,
                ..request
            },
        )
        .await?;
        let value = render_note_page(&store, outcome, cursor, args.limit.min(100), args.max_bytes)?;
        return Ok(ToolOutput {
            text: value.to_string(),
            structured: Some(value),
        });
    }
    let outcome = search::search_with_store(&store, request).await?;
    let empty_message = outcome.results.is_empty().then(|| {
        format!("No results for {:?}.\nTry different vocabulary before concluding the note does not exist.", outcome.query)
    });
    let structured = render_note_search(&store, outcome, args.max_bytes, envelope_size, true)?;
    let mut text = match empty_message.filter(|message| message.len() <= args.max_bytes) {
        Some(message) => message,
        None => serde_json::to_string_pretty(&structured)?,
    };
    if text.len() > args.max_bytes {
        text = structured.to_string();
    }
    Ok(ToolOutput {
        text,
        structured: Some(structured),
    })
}

async fn tool_index(args: &Value) -> Result<ToolOutput> {
    let _writer = Store::writer_lease(false)?;
    let store = Store::open()?;
    let collection = args["collection"].as_str();
    let path_arg = args["path"].as_str();
    let targets = if let Some(name) = collection {
        vec![store
            .get_collection(name)?
            .ok_or_else(|| anyhow::anyhow!("Collection {:?} not found", name))?]
    } else if path_arg.is_some() {
        anyhow::bail!("'path' requires 'collection' to specify which collection to index into.");
    } else {
        let cs = store.list_collections()?;
        if cs.is_empty() {
            anyhow::bail!(
                "No collections registered. Add one with `recall collection add` and re-run."
            );
        }
        cs
    };
    let mut count = 0usize;
    for target in &targets {
        let dir = path_arg
            .map(crate::expand_home)
            .unwrap_or_else(|| target.root_path.clone());
        if !dir.is_empty() {
            store.index(target.id, &dir)?;
            count += 1;
        }
    }
    let stats = store.get_stats()?;
    Ok(ToolOutput::text_only(format!(
        "Indexed {} files, {} chunks across {} collection(s)",
        stats.file_count, stats.chunk_count, count
    )))
}

async fn tool_status() -> Result<ToolOutput> {
    let store = Store::open()?;
    let stats = store.get_stats()?;
    let (embedded, total) = store.get_embedding_stats()?;
    let collections = store.list_collections()?;
    let coverage = if total > 0 {
        embedded as f64 / total as f64 * 100.0
    } else {
        0.0
    };
    let structured = json!({"files":stats.file_count,"chunks":stats.chunk_count,"embeddings":embedded,"embedding_coverage":format!("{coverage:.1}%"),"vector_search_available":embedded>0,"last_indexed":stats.last_indexed,"database":store.path(),"collections":collections.iter().map(|c|json!({"name":c.name,"root_path":c.root_path,"description":c.description,"half_life_days":c.half_life_days})).collect::<Vec<_>>()});
    let mut text=format!("recall index: {} files, {} chunks, {} embeddings ({:.1}% coverage).\nVector search: {}.\nLast indexed: {}.\nDatabase: {}\n",stats.file_count,stats.chunk_count,embedded,coverage,if embedded>0 {"available"} else {"unavailable (BM25-only; run `recall embed`)"},stats.last_indexed.as_deref().unwrap_or("never"),store.path());
    if collections.is_empty() {
        text.push_str("Collections: none registered.\n");
    } else {
        text.push_str("Collections:\n");
        for c in &collections {
            text.push_str(&format!("  - {}: {}\n", c.name, c.root_path));
        }
    }
    Ok(ToolOutput {
        text,
        structured: Some(structured),
    })
}
