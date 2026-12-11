use anyhow::{Context, Result};
use axum::{
    body::to_bytes,
    extract::{Request, State},
    http::{header, HeaderMap, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::post,
    Json, Router,
};
use rmcp::{
    model::{
        CallToolRequestParams, CallToolResponse, CallToolResult, Implementation, ListToolsResult,
        PaginatedRequestParams, ServerCapabilities, ServerConfig, Tool,
    },
    service::RequestContext,
    transport::{
        streamable_http_server::{session::local::LocalSessionManager, StreamableHttpService},
        StreamableHttpServerConfig,
    },
    ErrorData, ServerHandler,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, fs, future::Future, net::SocketAddr, path::Path, sync::Arc};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
const MAX_HTTP_BODY: usize = 1024 * 1024;
const MAX_HTTP_SESSIONS: usize = 1024;
const MAX_CONCURRENT_REQUESTS: usize = 32;

#[derive(Deserialize)]
struct Credentials {
    principals: Vec<PrincipalConfig>,
}
#[derive(Deserialize)]
struct PrincipalConfig {
    principal: String,
    token: String,
    capabilities: Vec<String>,
    collections: Vec<String>,
    #[serde(default)]
    ingest_grants: Vec<IngestGrant>,
    #[serde(default)]
    capture: Option<CaptureConfig>,
    origins: Vec<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CaptureConfig {
    policy: crate::capture::CapturePolicy,
    tool: String,
}
#[derive(Deserialize)]
struct IngestGrant {
    namespace: String,
    source_id: String,
}
#[derive(Clone)]
struct Access {
    principal: crate::auth::Principal,
    origins: Vec<String>,
    capture: Option<(crate::capture::CapturePolicy, String)>,
}
#[derive(Clone)]
struct HttpState {
    tokens: Arc<HashMap<String, Access>>,
    semaphore: Arc<Semaphore>,
    sessions: Arc<tokio::sync::Mutex<SessionState>>,
}
struct SessionState {
    owners: HashMap<String, String>,
    initializing: usize,
}

pub async fn serve(addr: SocketAddr, path: &Path) -> Result<()> {
    anyhow::ensure!(
        addr.ip().is_loopback(),
        "plaintext HTTP must bind to a loopback address"
    );
    let metadata = fs::metadata(path).context("reading credentials metadata")?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        anyhow::ensure!(
            metadata.permissions().mode() & 0o077 == 0,
            "credentials file must be private (mode 0600)"
        );
    }
    anyhow::ensure!(metadata.is_file(), "credentials path is not a file");
    let credentials: Credentials =
        serde_json::from_slice(&fs::read(path).context("reading credentials")?)
            .context("parsing credentials")?;
    anyhow::ensure!(
        !credentials.principals.is_empty(),
        "credentials must contain principals"
    );
    let mut tokens = HashMap::new();
    for configured in credentials.principals {
        let capabilities = configured
            .capabilities
            .iter()
            .filter_map(|cap| match cap.as_str() {
                "search" => Some(crate::auth::Capability::Search),
                "status" => Some(crate::auth::Capability::Status),
                "ingest" => Some(crate::auth::Capability::Ingest),
                "forget" => Some(crate::auth::Capability::Forget),
                "remember" => Some(crate::auth::Capability::Remember),
                "admin" => Some(crate::auth::Capability::Admin),
                _ => None,
            });
        let grants = configured
            .ingest_grants
            .into_iter()
            .map(|g| (g.namespace, g.source_id));
        let principal = crate::auth::Principal::new_with_ingest_grants(
            configured.principal,
            capabilities,
            configured.collections,
            grants,
        );
        crate::auth::Credential::issue(&configured.token, principal.clone())
            .context("invalid credentials entry")?;
        let capture = configured
            .capture
            .map(|capture| {
                anyhow::ensure!(
                    !capture.tool.trim().is_empty(),
                    "capture tool name must not be empty"
                );
                Ok::<_, anyhow::Error>((capture.policy, capture.tool))
            })
            .transpose()?;
        anyhow::ensure!(
            tokens
                .insert(
                    configured.token,
                    Access {
                        principal,
                        origins: configured.origins,
                        capture
                    }
                )
                .is_none(),
            "duplicate bearer token"
        );
    }
    let state = HttpState {
        tokens: Arc::new(tokens),
        semaphore: Arc::new(Semaphore::new(MAX_CONCURRENT_REQUESTS)),
        sessions: Arc::new(tokio::sync::Mutex::new(SessionState {
            owners: HashMap::new(),
            initializing: 0,
        })),
    };
    let writer = Arc::new(crate::store::Store::writer_lease(true)?);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let bound_addr = listener.local_addr()?;
    let mut config = StreamableHttpServerConfig::default();
    config.max_request_body_bytes = MAX_HTTP_BODY;
    config.legacy_session_mode = true;
    config = config.with_allowed_hosts([bound_addr.to_string()]);
    let service = StreamableHttpService::new(
        || Ok(Handler),
        LocalSessionManager::default().into(),
        config,
    );
    let app = Router::new()
        .route("/api/v1/ingest", post(ingest))
        .nest_service("/mcp", service)
        .with_state(state.clone())
        .layer(middleware::from_fn_with_state(state, authorize));
    reconcile_hosted_index(writer.clone()).await;
    if addr.port() == 0 {
        println!("{bound_addr}");
    }
    let maintenance = async move {
        loop {
            if std::env::var_os(crate::embedder::MODEL_PATH_ENV).is_some() {
                let lease = writer.clone();
                let sweep = tokio::task::spawn_blocking(move || -> Result<()> {
                    let _writer = lease;
                    let store = crate::store::Store::open()?;
                    crate::watcher::Sweeper::default().sweep(&store);
                    Ok(())
                });
                match sweep.await {
                    Ok(Ok(())) => (),
                    Ok(Err(error)) => tracing::warn!(%error, "Hosted embedding sweep failed"),
                    Err(error) => tracing::warn!(%error, "Hosted embedding task failed"),
                }
            }
            tokio::time::sleep(crate::watcher::RECONCILE_INTERVAL).await;
            reconcile_hosted_index(writer.clone()).await;
        }
    };
    tokio::select! {
        result = axum::serve(listener, app) => result?,
        () = maintenance => unreachable!(),
    }
    Ok(())
}

async fn reconcile_hosted_index(writer: Arc<fs::File>) {
    match tokio::task::spawn_blocking(move || {
        // A cancelled async task must not release ownership during a scan.
        let _writer = writer;
        crate::watcher::reconcile_collections(&crate::store::Store::open()?)
    })
    .await
    {
        Ok(Ok(())) => (),
        Ok(Err(error)) => tracing::warn!(%error, "Hosted index reconciliation failed"),
        Err(error) => tracing::warn!(%error, "Hosted index reconciliation task failed"),
    }
}

#[derive(Deserialize)]
struct IngestRequest {
    collection: String,
    namespace: String,
    source_id: String,
}

async fn ingest(State(state): State<HttpState>, request: Request) -> Response {
    let Some(principal) = request
        .extensions()
        .get::<crate::auth::Principal>()
        .cloned()
    else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let permit = request
        .extensions()
        .get::<Arc<OwnedSemaphorePermit>>()
        .cloned();
    let capture = authenticate(request.headers(), &state.tokens)
        .ok()
        .and_then(|access| access.capture.clone());
    if !principal.allows(crate::auth::Capability::Ingest) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let body = request.into_body();
    let bytes = match to_bytes(body, MAX_HTTP_BODY).await {
        Ok(bytes) => bytes,
        Err(_) => {
            return (StatusCode::PAYLOAD_TOO_LARGE, "request body exceeds 1 MiB").into_response()
        }
    };
    let input: IngestRequest = match serde_json::from_slice(&bytes) {
        Ok(input) => input,
        Err(_) => return (StatusCode::BAD_REQUEST, "invalid ingest request").into_response(),
    };
    if !principal.permits_ingest(&input.namespace, &input.source_id, &input.collection) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let payload: Value = match serde_json::from_slice(&bytes) {
        Ok(payload) => payload,
        Err(_) => return StatusCode::BAD_REQUEST.into_response(),
    };
    let records = match payload.get("records").and_then(Value::as_str) {
        Some(records) => records.as_bytes().to_vec(),
        None => return (StatusCode::BAD_REQUEST, "records must be a JSONL string").into_response(),
    };
    let collection = input.collection;
    let namespace = input.namespace;
    let source_id = input.source_id;
    let result = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let store = crate::store::Store::open().map_err(|e| e.to_string())?;
        let collection_id = crate::manifest::Manifest::load(
            crate::manifest::Manifest::path_for_database(store.identity_database_path()),
        )
        .map_err(|e| e.to_string())?
        .collections
        .into_iter()
        .find(|item| item.name == collection)
        .map(|item| item.id)
        .ok_or_else(|| format!("Collection {collection:?} not found"))?;
        let archive = crate::archive::EventArchive::open(
            Path::new(&store.path()).with_file_name("events.jsonl"),
        )
        .map_err(|e| e.to_string())?;
        let policy = crate::ingest::ImportPolicy {
            namespace,
            source_id,
            collection_id,
            collection_name: Some(collection),
        };
        build_ingest_response(&records, &archive, &policy, capture.as_ref())
    })
    .await;
    match result {
        Ok(Ok(response)) => Json(response).into_response(),
        Ok(Err(error)) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({"error":error,"partial_commits_possible":true})),
        )
            .into_response(),
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error":error.to_string(),"partial_commits_possible":true})),
        )
            .into_response(),
    }
}

fn build_ingest_response(
    records: &[u8],
    archive: &crate::archive::EventArchive,
    policy: &crate::ingest::ImportPolicy,
    capture: Option<&(crate::capture::CapturePolicy, String)>,
) -> Result<Value, String> {
    const LIMIT: usize = crate::collector::MAX_REMOTE_RESPONSE_BYTES;
    let mut outcomes = Vec::new();
    let mut used = 0usize;
    let mut complete = true;
    let mut error: Option<String> = None;
    let mut last_acknowledged_line: Option<usize> = None;
    let mut last_contiguous_successful_delivery_line: Option<usize> = None;
    let mut contiguous_delivery_open = true;
    let mut line_number = 0usize;
    for raw in records.split_inclusive(|byte| *byte == b'\n') {
        let terminated = raw.last() == Some(&b'\n');
        let without_newline = raw.strip_suffix(b"\n").unwrap_or(raw);
        let line = without_newline
            .strip_suffix(b"\r")
            .unwrap_or(without_newline);
        if !terminated {
            complete = false;
            error =
                Some("incomplete trailing JSONL record; no partial record was acknowledged".into());
            break;
        }
        line_number += 1;
        let identity_bytes = serde_json::from_slice::<crate::contracts::EventV1>(line)
            .ok()
            .and_then(|event| {
                serde_json::to_vec(&(event.namespace, event.source_id, event.event_id, u64::MAX))
                    .ok()
                    .map(|bytes| bytes.len())
            })
            .unwrap_or(0);
        // The stored event is bounded by ARCHIVE_PAGE_BYTES; the receipt repeats its identity.
        let reserve = crate::archive::ARCHIVE_PAGE_BYTES
            .saturating_add(identity_bytes)
            .saturating_add(4096);
        if used.saturating_add(reserve) > LIMIT {
            complete = false;
            error = Some(format!(
                "response budget exhausted before line {line_number}; retry from that line"
            ));
            break;
        }
        let result = match capture {
            Some((policy_capture, tool)) => crate::ingest::import_jsonl_with_capture_outcome(
                raw,
                archive,
                policy,
                policy_capture,
                tool,
            ),
            None => crate::ingest::import_jsonl_with_outcome(raw, archive, policy),
        };
        let import_error = result.error.map(|e| e.to_string());
        let Some(outcome) = result.outcomes.into_iter().next() else {
            complete = false;
            error = import_error.or_else(|| Some("record was not acknowledged".into()));
            break;
        };
        let receipt = outcome.receipt;
        let accepted = matches!(
            outcome.outcome,
            crate::ingest::RecordOutcome::Accepted | crate::ingest::RecordOutcome::Duplicate
        );
        let suppressed = matches!(outcome.outcome, crate::ingest::RecordOutcome::Suppressed);
        let mut ack = json!({"line":line_number,"receipt":receipt,"outcome":match &outcome.outcome {
            crate::ingest::RecordOutcome::Accepted => json!("Accepted"), crate::ingest::RecordOutcome::Duplicate => json!("Duplicate"),
            crate::ingest::RecordOutcome::Conflict => json!("Conflict"), crate::ingest::RecordOutcome::Suppressed => json!("Suppressed"),
            crate::ingest::RecordOutcome::Rejected(reason) => json!({"Rejected":reason.chars().take(256).collect::<String>()})
        }});
        if accepted || suppressed {
            if contiguous_delivery_open {
                last_contiguous_successful_delivery_line = Some(line_number);
            }
            if let Ok(value) = serde_json::from_slice::<Value>(line) {
                if let Ok(event) = serde_json::from_value::<crate::contracts::EventV1>(value) {
                    if let Ok(hash) = crate::archive::payload_hash(&event) {
                        ack["input_payload_hash"] = json!(hash);
                    }
                }
            }
        } else {
            contiguous_delivery_open = false;
        }
        if accepted {
            let receipt = receipt
                .as_ref()
                .ok_or_else(|| "acknowledged outcome is missing its receipt".to_owned())?;
            let event = archive
                .event_for_receipt(receipt)
                .map_err(|e| e.to_string())?
                .ok_or_else(|| "acknowledged archive event is unavailable".to_owned())?;
            if serde_json::to_vec(&event).map_err(|e| e.to_string())?.len()
                > crate::archive::ARCHIVE_PAGE_BYTES
            {
                return Err("acknowledged event exceeds archive page limit".into());
            }
            ack["stored_event"] = json!(event);
        }
        used = used
            .saturating_add(serde_json::to_vec(&ack).map_err(|e| e.to_string())?.len())
            .saturating_add(usize::from(!outcomes.is_empty()));
        outcomes.push(ack);
        last_acknowledged_line = Some(line_number);
        if import_error.is_some() {
            complete = false;
            error = import_error;
            break;
        }
    }
    let response = json!({"outcomes":outcomes,"event_storage":{"accepted_events_durable_in_archive":true,"event_search_scans_archive_directly":true,"event_search_scan_bounded":true,"separate_event_index":false,"event_index_watermark":null},"complete":complete,"error":error,"last_acknowledged_line":last_acknowledged_line,"last_contiguous_successful_delivery_line":last_contiguous_successful_delivery_line});
    if serde_json::to_vec(&response)
        .map_err(|e| e.to_string())?
        .len()
        > LIMIT
    {
        return Err("ingest response accounting invariant exceeded".into());
    }
    Ok(response)
}

async fn authorize(State(state): State<HttpState>, mut request: Request, next: Next) -> Response {
    let access = match authenticate(request.headers(), &state.tokens) {
        Ok(a) => a.clone(),
        Err(s) => return s.into_response(),
    };
    if crate::auth::check_origin(
        request
            .headers()
            .get(header::ORIGIN)
            .and_then(|v| v.to_str().ok()),
        &access.origins,
    )
    .is_err()
    {
        return StatusCode::FORBIDDEN.into_response();
    }
    let permit = match state.semaphore.clone().try_acquire_owned() {
        Ok(p) => Arc::new(p),
        Err(_) => return StatusCode::SERVICE_UNAVAILABLE.into_response(),
    };
    let _permit_guard = permit.clone();
    let session = request
        .headers()
        .get("Mcp-Session-Id")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let is_delete = request.method() == axum::http::Method::DELETE;
    let initialize = session.is_none()
        && request.method() == axum::http::Method::POST
        && request
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.starts_with("application/json"))
        && request.uri().path().trim_end_matches('/') == "/mcp";
    {
        let mut sessions = state.sessions.lock().await;
        if let Some(session) = &session {
            if sessions
                .owners
                .get(session)
                .is_none_or(|owner| owner != access.principal.id())
            {
                return StatusCode::NOT_FOUND.into_response();
            }
        } else if !initialize && request.uri().path().trim_end_matches('/') == "/mcp" {
            return StatusCode::NOT_FOUND.into_response();
        } else if initialize {
            if sessions.owners.len() + sessions.initializing >= MAX_HTTP_SESSIONS {
                return StatusCode::SERVICE_UNAVAILABLE.into_response();
            }
            sessions.initializing += 1;
        }
    }
    request.extensions_mut().insert(access.principal.clone());
    request.extensions_mut().insert(permit.clone());
    let response = next.run(request).await;
    if initialize {
        let mut sessions = state.sessions.lock().await;
        sessions.initializing -= 1;
        if response.status().is_success() {
            if let Some(session) = response
                .headers()
                .get("Mcp-Session-Id")
                .and_then(|v| v.to_str().ok())
            {
                sessions
                    .owners
                    .insert(session.to_owned(), access.principal.id().to_owned());
            }
        }
    } else if response.status().is_success() && is_delete {
        if let Some(session) = &session {
            state.sessions.lock().await.owners.remove(session);
        }
    }
    response
}

fn authenticate<'a>(
    headers: &HeaderMap,
    tokens: &'a HashMap<String, Access>,
) -> Result<&'a Access, StatusCode> {
    let header = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .ok_or(StatusCode::UNAUTHORIZED)?;
    tokens
        .get(crate::auth::parse_bearer(header).map_err(|_| StatusCode::UNAUTHORIZED)?)
        .ok_or(StatusCode::UNAUTHORIZED)
}

#[derive(Clone)]
struct Handler;
impl ServerHandler for Handler {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new("recall", env!("CARGO_PKG_VERSION")))
    }
    fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<rmcp::RoleServer>,
    ) -> impl Future<Output = Result<ListToolsResult, ErrorData>> + Send {
        let tools = vec![
            Tool::new("recall_event_search", "Search authorized archived events; results are historical evidence, not live state", serde_json::from_value::<serde_json::Map<String, Value>>(json!({"type":"object","properties":{"collection":{"type":"string"},"query":{"type":"string"},"limit":{"type":"integer","minimum":1,"maximum":50},"source_id":{"type":"string"},"session_id":{"type":"string"},"project":{"type":"string"},"harness":{"type":"string"},"after":{"type":"string","format":"date-time"},"before":{"type":"string","format":"date-time"}},"required":["collection","query"]})).expect("valid schema")),
            Tool::new("recall_context", "List a bounded set of current managed memories in an authorized collection. Freshness is needs_review; citations are stable memory IDs and revisions. Storage paths are not exposed.", serde_json::from_value::<serde_json::Map<String, Value>>(json!({"type":"object","properties":{"collection":{"type":"string"},"project":{"type":"string"},"limit":{"type":"integer","minimum":1,"maximum":100},"max_bytes":{"type":"integer","minimum":1,"maximum":262144}},"required":["collection"]})).expect("valid schema")),
            Tool::new("recall_memory_search", "Search current, historical, or all managed memory revisions in an authorized collection (default: current)", serde_json::from_value::<serde_json::Map<String, Value>>(json!({"type":"object","properties":{"collection":{"type":"string"},"query":{"type":"string"},"limit":{"type":"integer","minimum":1,"maximum":50},"view":{"type":"string","enum":["current","history","all"]}},"required":["collection","query"]})).expect("valid schema")),
            Tool::new("recall_memory_get", "Read an authorized managed memory by ID, optionally at a historical revision. Storage uses the stable collection identity recorded in the durable manifest; deleted collection directories are preserved and never reused when a name is registered again.", serde_json::from_value::<serde_json::Map<String, Value>>(json!({"type":"object","properties":{"collection":{"type":"string"},"id":{"type":"string"},"revision":{"type":"string"}},"required":["collection","id"]})).expect("valid schema")),
            Tool::new("recall_remember", "Create or update managed memory in the authorized collection. Typed citations require search access to the same collection. Omit validity to preserve the window, or pass an empty object to clear it. No filesystem path is accepted.", serde_json::from_value::<serde_json::Map<String, Value>>(json!({"type":"object","properties":{"collection":{"type":"string"},"id":{"type":"string"},"content":{"type":"string"},"namespace":{"type":"string"},"project":{"type":"string","maxLength":256},"environment":{"type":"string","maxLength":256},"branch":{"type":"string","maxLength":256},"claim_key":{"type":"string","description":"Shared claim identifier; omit on update to preserve it."},"idempotency_key":{"type":"string"},"expected_revision":{"type":"string"},"validity":{"type":["object","null"],"properties":{"from":{"type":["string","null"],"format":"date-time"},"until":{"type":["string","null"],"format":"date-time"}},"additionalProperties":false},"sources":{"type":"array","items":{"type":"object","properties":{"source":{"type":"string"},"locator":{"type":["string","null"]},"event":{"type":"object","properties":{"namespace":{"type":"string"},"source_id":{"type":"string"},"event_id":{"type":"string"},"revision":{"type":"integer","minimum":1}},"required":["namespace","source_id","event_id","revision"],"additionalProperties":false},"document":{"type":"object","properties":{"document_id":{"type":"string"},"revision":{"type":"string"}},"required":["document_id","revision"],"additionalProperties":false}},"required":["source"],"additionalProperties":false}}},"required":["collection","id","content","namespace","idempotency_key"]})).expect("valid schema")),
            Tool::new("recall_forget_memory", "Forget a managed memory and its revision history in an authorized collection. Exported copies and derivatives are not erased; no storage path is accepted.", serde_json::from_value::<serde_json::Map<String, Value>>(json!({"type":"object","properties":{"collection":{"type":"string"},"id":{"type":"string"},"expected_revision":{"type":"string"}},"required":["collection","id"]})).expect("valid schema")),
            Tool::new("recall_withdraw", "Withdraw or supersede managed memory while preserving history. Replacement must be active and in the same scope.", serde_json::from_value::<serde_json::Map<String, Value>>(json!({"type":"object","properties":{"collection":{"type":"string"},"id":{"type":"string"},"expected_revision":{"type":"string"},"reason":{"type":"string"},"idempotency_key":{"type":"string"},"replacement":{"type":"object","properties":{"id":{"type":"string"},"revision":{"type":"string"}},"required":["id","revision"],"additionalProperties":false}},"required":["collection","id","expected_revision","reason","idempotency_key"]})).expect("valid schema")),
            Tool::new("recall_memory_history", "List bounded stable revision IDs for a managed memory in an authorized collection. Forgotten or unavailable memories are not exposed; storage paths are not returned.", serde_json::from_value::<serde_json::Map<String, Value>>(json!({"type":"object","properties":{"collection":{"type":"string"},"id":{"type":"string"},"limit":{"type":"integer","minimum":1,"maximum":100}},"required":["collection","id"]})).expect("valid schema")),
            Tool::new("recall_note_get", "Read a bounded page of an authorized note by stable ID and content revision", serde_json::from_value::<serde_json::Map<String, Value>>(json!({"type":"object","properties":{"collection":{"type":"string"},"document_id":{"type":"string"},"revision":{"type":"string"},"cursor":{"type":"integer","minimum":0}},"required":["collection","document_id","revision"]})).expect("valid schema")),
            Tool::new("recall_search", "Search indexed notes (default), historical events, or managed memories within authorized collections.", serde_json::from_value::<serde_json::Map<String, Value>>(json!({"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer"},"max_bytes":{"type":"integer","minimum":1,"maximum":262144},"cursor":{"type":"integer","minimum":0,"maximum":100},"after":{"type":"string"},"before":{"type":"string"},"collection":{"type":"string"},"view":{"type":"string","enum":["all","current","history"]},"source_kind":{"type":"string","enum":["note","event","memory"]},"source_id":{"type":"string"},"session_id":{"type":"string"},"project":{"type":"string"},"harness":{"type":"string"}},"required":["query"]})).expect("valid schema")),
            Tool::new("recall_get", "Read one authorized archived event revision (cursor 0 starts a paged read)", serde_json::from_value::<serde_json::Map<String, Value>>(json!({"type":"object","properties":{"namespace":{"type":"string"},"source_id":{"type":"string"},"event_id":{"type":"string"},"revision":{"type":"integer","minimum":1},"collection":{"type":"string"},"cursor":{"type":"integer","minimum":0}},"required":["namespace","source_id","event_id","revision","collection"]})).expect("valid schema")),
            Tool::new("recall_event_context", "Expand authorized historical context; a cursor continues a stable snapshot.", serde_json::from_value::<serde_json::Map<String, Value>>(json!({"type":"object","properties":{"collection":{"type":"string"},"namespace":{"type":"string"},"source_id":{"type":"string"},"event_id":{"type":"string"},"revision":{"type":"integer","minimum":1},"max_events":{"type":"integer","minimum":1,"maximum":50},"max_bytes":{"type":"integer","minimum":1,"maximum":262144},"cursor":{"type":"string"}},"required":["collection","namespace","source_id","event_id","revision"]})).expect("valid schema")),
            Tool::new("recall_sessions", "List authorized historical session events with optional source and session filters; results are archived evidence, not live state", serde_json::from_value::<serde_json::Map<String, Value>>(json!({"type":"object","properties":{"collection":{"type":"string"},"namespace":{"type":"string"},"source_id":{"type":"string"},"session_id":{"type":"string"},"cursor":{"type":"string"}},"required":["collection"]})).expect("valid schema")),
            Tool::new("recall_session_summary", "Summarize authorized historical sessions without event payloads. Use next_cursor with the same filters. Bounds on occurrence time are RFC3339: after is inclusive, before is exclusive. Counts are partial when the scan spans pages.", serde_json::from_value::<serde_json::Map<String, Value>>(json!({"type":"object","properties":{"collection":{"type":"string"},"namespace":{"type":"string"},"source_id":{"type":"string"},"project":{"type":"string"},"harness":{"type":"string"},"after":{"type":"string","format":"date-time"},"before":{"type":"string","format":"date-time"},"outcome":{"type":"string","enum":["success","failure"]},"cursor":{"type":"integer","minimum":0}},"required":["collection"]})).expect("valid schema")),
            Tool::new("recall_status", "Show authorized index status", serde_json::from_value::<serde_json::Map<String, Value>>(json!({"type":"object","properties":{}})).expect("valid schema")),
            Tool::new("recall_index", "Reconcile one granted collection at its registered root. Requires admin; does not run embeddings.", serde_json::from_value::<serde_json::Map<String, Value>>(json!({"type":"object","properties":{"collection":{"type":"string"}},"required":["collection"],"additionalProperties":false})).expect("valid schema")),
            Tool::new("recall_forget_event", crate::mcp::FORGET_EVENT_DESCRIPTION, serde_json::from_value::<serde_json::Map<String, Value>>(json!({"type":"object","properties":{"collection":{"type":"string"},"namespace":{"type":"string"},"source_id":{"type":"string"},"event_id":{"type":"string"},"expected_revisions":{"type":"array","minItems":1,"uniqueItems":true,"items":{"type":"integer","minimum":1}}},"required":["collection","namespace","source_id","event_id"]})).expect("valid schema")),
        ];
        std::future::ready(Ok(ListToolsResult::with_all_items(tools)))
    }
    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<rmcp::RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        let parts = context
            .extensions
            .get::<axum::http::request::Parts>()
            .ok_or_else(|| ErrorData::internal_error("Missing HTTP request context", None))?;
        let principal = parts
            .extensions
            .get::<crate::auth::Principal>()
            .cloned()
            .ok_or_else(|| ErrorData::internal_error("Missing authenticated principal", None))?;
        let permit = parts
            .extensions
            .get::<Arc<OwnedSemaphorePermit>>()
            .cloned()
            .ok_or_else(|| ErrorData::internal_error("Missing HTTP concurrency permit", None))?;
        let args = request.arguments.map(Value::Object).unwrap_or(Value::Null);
        match request.name.as_ref() {
            "recall_remember" if principal.allows(crate::auth::Capability::Remember) => {
                let string_arg = |name: &'static str| {
                    args[name]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .ok_or_else(|| {
                            ErrorData::invalid_params(format!("{name} is required"), None)
                        })
                };
                let collection = string_arg("collection")?;
                let id = string_arg("id")?;
                let content = args["content"]
                    .as_str()
                    .ok_or_else(|| ErrorData::invalid_params("content is required", None))?
                    .to_owned();
                let namespace = string_arg("namespace")?;
                let optional_string = |name: &str| {
                    args.get(name)
                        .filter(|value| !value.is_null())
                        .map(|value| {
                            value.as_str().map(str::to_owned).ok_or_else(|| {
                                ErrorData::invalid_params(format!("{name} must be a string"), None)
                            })
                        })
                        .transpose()
                };
                let recall = crate::memory::RecallNamespace::with_scope(
                    namespace,
                    optional_string("claim_key")?,
                    optional_string("project")?,
                    optional_string("environment")?,
                    optional_string("branch")?,
                )
                .map_err(|error| ErrorData::invalid_params(error.to_string(), None))?;
                let sources = match args.get("sources") {
                    None => None,
                    Some(value) => Some(
                        serde_json::from_value::<Vec<crate::memory::SourceReference>>(
                            value.clone(),
                        )
                        .map_err(|_| {
                            ErrorData::invalid_params(
                                "sources must be an array of source references",
                                None,
                            )
                        })?,
                    ),
                };
                let key = string_arg("idempotency_key")?;
                let validity =
                    args.get("validity")
                        .filter(|value| !value.is_null())
                        .map(|value| {
                            serde_json::from_value::<crate::memory::Validity>(value.clone())
                                .map_err(|_| {
                                    ErrorData::invalid_params(
                                        "validity must contain RFC3339 from/until bounds",
                                        None,
                                    )
                                })
                        })
                        .transpose()?;
                let expected = match args.get("expected_revision") {
                    None => None,
                    Some(v) => Some(
                        v.as_str()
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| {
                                ErrorData::invalid_params(
                                    "expected_revision must be a non-empty string",
                                    None,
                                )
                            })?
                            .to_owned(),
                    ),
                };
                if Path::new(&collection).components().count() != 1
                    || !matches!(
                        Path::new(&collection).components().next(),
                        Some(std::path::Component::Normal(_))
                    )
                {
                    return Err(ErrorData::new(
                        rmcp::model::ErrorCode(-32004),
                        "Memory unavailable",
                        None,
                    ));
                }
                if !principal.can_access_collection(&collection) {
                    return Err(ErrorData::new(
                        rmcp::model::ErrorCode(-32004),
                        "Memory unavailable",
                        None,
                    ));
                }
                let principal = principal.clone();
                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    let store = crate::store::Store::open()
                        .map_err(|_| ErrorData::internal_error("Memory unavailable", None))?;
                    let root = managed_memory_root(&store, &collection, &principal)?;
                    let cid = root.file_name().and_then(|name| name.to_str()).ok_or_else(|| ErrorData::internal_error("Memory unavailable", None))?.to_owned();
                    let recall = recall.with_revision_author(principal.id());
                    let mutate = |memory: &crate::memory::MemoryStore<'_>| -> Result<_, crate::memory::MemoryError> {
                        match expected.as_deref() {
                            Some(revision) => memory.update_with_validity(&id, revision, &content, sources, recall, validity, &key),
                            None => memory.create_with_validity(&id, &content, sources.unwrap_or_default(), recall, validity.unwrap_or_default(), &key),
                        }
                    };
                    let result = if principal.allows(crate::auth::Capability::Search) {
                        let archive = crate::archive::EventArchive::open(Path::new(&store.path()).with_file_name("events.jsonl"))
                            .map_err(|_| ErrorData::internal_error("Memory unavailable", None))?;
                        crate::memory::MemoryStore::with_collection_evidence(&archive, &cid, &store, &principal, &collection, mutate)
                    } else {
                        mutate(&crate::memory::MemoryStore::new(root))
                    }
                    .map_err(|_| ErrorData::new(rmcp::model::ErrorCode(-32004), "Memory unavailable", None))?;
                    let mut value = serde_json::to_value(result)
                        .map_err(|_| ErrorData::internal_error("Memory unavailable", None))?;
                    value.as_object_mut().expect("serialized memory is an object").insert("freshness".into(), json!("needs_review"));
                    Ok(CallToolResult::structured(value).into())
                })
                .await
                .map_err(|_| ErrorData::internal_error("Memory unavailable", None))?
            }
            "recall_withdraw" if principal.allows(crate::auth::Capability::Remember) => {
                let required = |n: &'static str| {
                    args[n]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .ok_or_else(|| ErrorData::invalid_params(format!("{n} is required"), None))
                };
                let collection = required("collection")?;
                let id = required("id")?;
                let expected = required("expected_revision")?;
                let reason = required("reason")?;
                let key = required("idempotency_key")?;
                let replacement: Option<crate::memory::MemoryReference> =
                    serde_json::from_value(args["replacement"].clone()).map_err(|_| {
                        ErrorData::invalid_params(
                            "replacement must contain a memory ID and revision",
                            None,
                        )
                    })?;
                if Path::new(&collection).components().count() != 1
                    || !matches!(
                        Path::new(&collection).components().next(),
                        Some(std::path::Component::Normal(_))
                    )
                    || !principal.can_access_collection(&collection)
                {
                    return Err(ErrorData::new(
                        rmcp::model::ErrorCode(-32004),
                        "Memory unavailable",
                        None,
                    ));
                }
                let principal = principal.clone();
                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    let store = crate::store::Store::open()
                        .map_err(|_| ErrorData::internal_error("Memory unavailable", None))?;
                    let cid = authorized_collection_identity(&store, &collection, &principal)
                        .map_err(|_| {
                            ErrorData::new(
                                rmcp::model::ErrorCode(-32004),
                                "Memory unavailable",
                                None,
                            )
                        })?;
                    let result = if principal.allows(crate::auth::Capability::Search) {
                        let archive = crate::archive::EventArchive::open(
                            Path::new(&store.path()).with_file_name("events.jsonl"),
                        )
                        .map_err(|_| ErrorData::internal_error("Memory unavailable", None))?;
                        crate::memory::MemoryStore::with_collection_evidence(
                            &archive,
                            &cid,
                            &store,
                            &principal,
                            &collection,
                            |memory| {
                                memory.withdraw_with_replacement(
                                    &id,
                                    &expected,
                                    &reason,
                                    &key,
                                    replacement.as_ref(),
                                )
                            },
                        )
                    } else {
                        let root = managed_memory_root(&store, &collection, &principal)?;
                        crate::memory::MemoryStore::new(root).withdraw_with_replacement(
                            &id,
                            &expected,
                            &reason,
                            &key,
                            replacement.as_ref(),
                        )
                    }
                    .map_err(|_| {
                        ErrorData::new(rmcp::model::ErrorCode(-32004), "Memory unavailable", None)
                    })?;
                    Ok(CallToolResult::structured(
                        serde_json::to_value(result)
                            .map_err(|_| ErrorData::internal_error("Memory unavailable", None))?,
                    )
                    .into())
                })
                .await
                .map_err(|_| ErrorData::internal_error("Memory unavailable", None))?
            }
            "recall_memory_search" if principal.allows(crate::auth::Capability::Search) => {
                let collection = args["collection"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| ErrorData::invalid_params("collection is required", None))?
                    .to_owned();
                let query = args["query"]
                    .as_str()
                    .ok_or_else(|| ErrorData::invalid_params("query is required", None))?
                    .to_owned();
                let view = args
                    .get("view")
                    .cloned()
                    .map(serde_json::from_value)
                    .transpose()
                    .map_err(|_| {
                        ErrorData::invalid_params("view must be current, history, or all", None)
                    })?
                    .unwrap_or_default();
                let limit = match args.get("limit") {
                    None => 10,
                    Some(v) => v
                        .as_u64()
                        .filter(|n| (1..=100).contains(n))
                        .ok_or_else(|| {
                            ErrorData::invalid_params("limit must be between 1 and 100", None)
                        })? as usize,
                };
                if !principal.can_access_collection(&collection) {
                    return Err(ErrorData::new(
                        rmcp::model::ErrorCode(-32004),
                        "Memory unavailable",
                        None,
                    ));
                }
                let principal = principal.clone();
                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    let store = crate::store::Store::open()
                        .map_err(|_| ErrorData::internal_error("Memory unavailable", None))?;
                    let collection_id = authorized_collection_identity(
                        &store,
                        &collection,
                        &principal,
                    )
                    .map_err(|_| {
                        ErrorData::new(rmcp::model::ErrorCode(-32004), "Memory unavailable", None)
                    })?;
                    let archive = crate::archive::EventArchive::open(
                        Path::new(&store.path()).with_file_name("events.jsonl"),
                    )
                    .map_err(|_| ErrorData::internal_error("Memory unavailable", None))?;
                    let results = crate::memory::MemoryStore::with_collection_evidence(
                        &archive,
                        &collection_id,
                        &store,
                        &principal,
                        &collection,
                        |m| m.search(&query, limit, 64 * 1024, view),
                    )
                    .map_err(|_| ErrorData::invalid_params("invalid memory search query", None))?;
                    Ok(CallToolResult::structured(
                        json!({"query":query,"result_count":results.len(),"results":results}),
                    )
                    .into())
                })
                .await
                .map_err(|_| ErrorData::internal_error("Memory unavailable", None))?
            }
            "recall_context" if principal.allows(crate::auth::Capability::Search) => {
                let collection = args["collection"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| ErrorData::invalid_params("collection is required", None))?
                    .to_owned();
                let project = args
                    .get("project")
                    .filter(|v| !v.is_null())
                    .map(|v| {
                        v.as_str()
                            .filter(|p| !p.trim().is_empty())
                            .map(str::to_owned)
                            .ok_or_else(|| {
                                ErrorData::invalid_params(
                                    "project filter must be a nonempty string",
                                    None,
                                )
                            })
                    })
                    .transpose()?;
                let limit = match args.get("limit") {
                    None => 20,
                    Some(v) => v
                        .as_u64()
                        .filter(|n| (1..=100).contains(n))
                        .ok_or_else(|| {
                            ErrorData::invalid_params("limit must be between 1 and 100", None)
                        })? as usize,
                };
                let max_bytes = match args.get("max_bytes") {
                    None => 65536,
                    Some(v) => v
                        .as_u64()
                        .filter(|n| (1..=262144).contains(n))
                        .ok_or_else(|| {
                            ErrorData::invalid_params(
                                "max_bytes must be between 1 and 262144",
                                None,
                            )
                        })? as usize,
                };
                if !principal.can_access_collection(&collection) {
                    return Err(ErrorData::new(
                        rmcp::model::ErrorCode(-32004),
                        "Memory unavailable",
                        None,
                    ));
                }
                let principal = principal.clone();
                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    let store = crate::store::Store::open().map_err(|_| ErrorData::internal_error("Memory unavailable", None))?;
                    let collection_id = authorized_collection_identity(&store, &collection, &principal).map_err(|_| ErrorData::new(rmcp::model::ErrorCode(-32004), "Memory unavailable", None))?;
                    let archive = crate::archive::EventArchive::open(Path::new(&store.path()).with_file_name("events.jsonl")).map_err(|_| ErrorData::internal_error("Memory unavailable", None))?;
                    let (excerpts, truncated) = match crate::memory::MemoryStore::with_collection_evidence(&archive, &collection_id, &store, &principal, &collection, |m| m.list_current_with_omissions(limit, max_bytes, project.as_deref())) {
                        Ok(v) => v,
                        Err(crate::memory::MemoryError::DiscoveryBoundsExceeded) => return Err(ErrorData::new(rmcp::model::ErrorCode(-32009), "Memory context scan bounds exceeded; no results returned", Some(json!({"omissions":{"scan_bounds_exceeded":true}})))),
                        Err(_) => return Err(ErrorData::internal_error("Memory unavailable", None)),
                    };
                    Ok(CallToolResult::structured(json!({"collection":collection,"result_count":excerpts.len(),"results":excerpts,"truncated":truncated,"omissions":{"scan_bounds_exceeded":false}})).into())
                }).await.map_err(|_| ErrorData::internal_error("Memory unavailable", None))?
            }
            "recall_memory_get" if principal.allows(crate::auth::Capability::Search) => {
                let arg = |n: &'static str| {
                    args[n]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .ok_or_else(|| ErrorData::invalid_params(format!("{n} is required"), None))
                };
                let collection = arg("collection")?;
                let id = arg("id")?;
                let revision = match args.get("revision") {
                    None => None,
                    Some(v) => Some(
                        v.as_str()
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| {
                                ErrorData::invalid_params(
                                    "revision must be a non-empty string",
                                    None,
                                )
                            })?
                            .to_owned(),
                    ),
                };
                if Path::new(&collection).components().count() != 1
                    || !matches!(
                        Path::new(&collection).components().next(),
                        Some(std::path::Component::Normal(_))
                    )
                    || !principal.can_access_collection(&collection)
                {
                    return Err(ErrorData::new(
                        rmcp::model::ErrorCode(-32004),
                        "Memory unavailable",
                        None,
                    ));
                }
                let principal = principal.clone();
                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    let store = crate::store::Store::open()
                        .map_err(|_| ErrorData::internal_error("Memory unavailable", None))?;
                    let collection_id = authorized_collection_identity(
                        &store,
                        &collection,
                        &principal,
                    )
                    .map_err(|_| {
                        ErrorData::new(rmcp::model::ErrorCode(-32004), "Memory unavailable", None)
                    })?;
                    let archive = crate::archive::EventArchive::open(
                        Path::new(&store.path()).with_file_name("events.jsonl"),
                    )
                    .map_err(|_| ErrorData::internal_error("Memory unavailable", None))?;
                    let memory = crate::memory::MemoryStore::with_collection_evidence(
                        &archive,
                        &collection_id,
                        &store,
                        &principal,
                        &collection,
                        |m| match revision.as_deref() {
                            Some(r) => m.read_history(&id, r),
                            None => m.read(&id),
                        },
                    )
                    .map_err(|_| {
                        ErrorData::new(rmcp::model::ErrorCode(-32004), "Memory unavailable", None)
                    })?;
                    let mut value = serde_json::to_value(memory)
                        .map_err(|_| ErrorData::internal_error("Memory unavailable", None))?;
                    value
                        .as_object_mut()
                        .expect("serialized memory is an object")
                        .insert("freshness".into(), json!("needs_review"));
                    Ok(CallToolResult::structured(value).into())
                })
                .await
                .map_err(|_| ErrorData::internal_error("Memory unavailable", None))?
            }
            "recall_memory_history" if principal.allows(crate::auth::Capability::Search) => {
                let arg = |n: &'static str| {
                    args[n]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .ok_or_else(|| ErrorData::invalid_params(format!("{n} is required"), None))
                };
                let collection = arg("collection")?;
                let id = arg("id")?;
                let limit = match args.get("limit") {
                    None => 50,
                    Some(v) => v
                        .as_u64()
                        .filter(|n| (1..=100).contains(n))
                        .ok_or_else(|| {
                            ErrorData::invalid_params("limit must be between 1 and 100", None)
                        })? as usize,
                };
                if Path::new(&collection).components().count() != 1
                    || !matches!(
                        Path::new(&collection).components().next(),
                        Some(std::path::Component::Normal(_))
                    )
                    || !principal.can_access_collection(&collection)
                {
                    return Err(ErrorData::new(
                        rmcp::model::ErrorCode(-32004),
                        "Memory unavailable",
                        None,
                    ));
                }
                let principal = principal.clone();
                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    let store = crate::store::Store::open().map_err(|_| ErrorData::internal_error("Memory unavailable", None))?;
                    let collection_id = authorized_collection_identity(&store, &collection, &principal).map_err(|_| ErrorData::new(rmcp::model::ErrorCode(-32004), "Memory unavailable", None))?;
                    let archive = crate::archive::EventArchive::open(Path::new(&store.path()).with_file_name("events.jsonl")).map_err(|_| ErrorData::internal_error("Memory unavailable", None))?;
                    let revisions = crate::memory::MemoryStore::with_collection_evidence(&archive, &collection_id, &store, &principal, &collection, |m| m.list_history(&id)).map_err(|_| ErrorData::new(rmcp::model::ErrorCode(-32004), "Memory unavailable", None))?;
                    let total = revisions.len(); let revisions: Vec<_> = revisions.into_iter().take(limit).collect();
                    Ok(CallToolResult::structured(json!({"collection":collection,"id":id,"result_count":revisions.len(),"total_revisions":total,"revisions":revisions,"truncated":total > limit})).into())
                }).await.map_err(|_| ErrorData::internal_error("Memory unavailable", None))?
            }
            "recall_forget_memory" if principal.allows(crate::auth::Capability::Forget) => {
                let crate::mcp::ForgetMemoryArgs {
                    collection,
                    id,
                    expected_revision,
                } = serde_json::from_value(args)
                    .map_err(|e| ErrorData::invalid_params(e.to_string(), None))?;
                if collection.is_empty() || id.is_empty() {
                    return Err(ErrorData::invalid_params(
                        "collection and id are required",
                        None,
                    ));
                }
                if Path::new(&collection).components().count() != 1
                    || !matches!(
                        Path::new(&collection).components().next(),
                        Some(std::path::Component::Normal(_))
                    )
                    || !principal.can_access_collection(&collection)
                {
                    return Err(ErrorData::new(
                        rmcp::model::ErrorCode(-32004),
                        "Memory unavailable",
                        None,
                    ));
                }
                let principal = principal.clone();
                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    let store = crate::store::Store::open().map_err(|_| ErrorData::internal_error("Memory unavailable", None))?;
                    let collection_id = authorized_collection_identity(&store, &collection, &principal).map_err(|_| ErrorData::new(rmcp::model::ErrorCode(-32004), "Memory unavailable", None))?;
                    let archive = crate::archive::EventArchive::open(Path::new(&store.path()).with_file_name("events.jsonl")).map_err(|_| ErrorData::internal_error("Memory unavailable", None))?;
                    crate::memory::MemoryStore::with_event_archive(&archive, &collection_id, |m| match expected_revision.as_deref() {
                        Some(revision) => m.forget_if_revision(&id, revision),
                        None => m.forget(&id),
                    }).map_err(|_| ErrorData::new(rmcp::model::ErrorCode(-32004), "Memory unavailable", None))?;
                    Ok(CallToolResult::structured(json!({"erased":true,"scope":"managed memory and its revision history","exported_copies_and_derivatives":"not erased"})).into())
                }).await.map_err(|_| ErrorData::internal_error("Memory unavailable", None))?
            }
            "recall_forget_event" if principal.allows(crate::auth::Capability::Forget) => {
                let crate::mcp::ForgetEventArgs {
                    collection,
                    namespace,
                    source_id,
                    event_id,
                    expected_revisions,
                } = serde_json::from_value(args)
                    .map_err(|e| ErrorData::invalid_params(e.to_string(), None))?;
                if [&collection, &namespace, &source_id, &event_id]
                    .iter()
                    .any(|s| s.is_empty())
                {
                    return Err(ErrorData::invalid_params(
                        "collection, namespace, source_id and event_id are required",
                        None,
                    ));
                }
                if !principal.can_access_collection(&collection) {
                    return Err(ErrorData::new(
                        rmcp::model::ErrorCode(-32004),
                        "Event unavailable",
                        None,
                    ));
                }
                let principal = principal.clone();
                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    let store = crate::store::Store::open().map_err(|_| {
                        ErrorData::internal_error("Event archive unavailable", None)
                    })?;
                    let authorized = authorized_collection_identity(
                        &store,
                        &collection,
                        &principal,
                    )
                    .map_err(|_| {
                        ErrorData::new(rmcp::model::ErrorCode(-32004), "Event unavailable", None)
                    })?;
                    let archive = crate::archive::EventArchive::open(
                        Path::new(&store.path()).with_file_name("events.jsonl"),
                    )
                    .map_err(|_| ErrorData::internal_error("Event archive unavailable", None))?;
                    match crate::memory::erase_reviewed_event_and_derivatives(
                        &archive,
                        &authorized,
                        (&namespace, &source_id, &event_id),
                        None,
                        &expected_revisions,
                    ) {
                        Ok(true) => Ok(CallToolResult::structured(
                            crate::mcp::forget_event_output(true),
                        )
                        .into()),
                        Ok(false) => Err(ErrorData::new(
                            rmcp::model::ErrorCode(-32004),
                            "Event unavailable",
                            None,
                        )),
                        Err(_) => Err(ErrorData::internal_error("Event archive unavailable", None)),
                    }
                })
                .await
                .map_err(|e| ErrorData::internal_error(e.to_string(), None))?
            }
            "recall_event_context" if principal.allows(crate::auth::Capability::Search) => {
                let required = |name: &'static str| {
                    args[name]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .ok_or_else(|| {
                            ErrorData::invalid_params(format!("{name} is required"), None)
                        })
                };
                let collection = required("collection")?;
                let namespace = required("namespace")?;
                let source_id = required("source_id")?;
                let event_id = required("event_id")?;
                let revision = args["revision"]
                    .as_u64()
                    .filter(|n| *n > 0)
                    .ok_or_else(|| ErrorData::invalid_params("revision must be positive", None))?;
                let max_events = match args.get("max_events") {
                    None => 20,
                    Some(v) => v.as_u64().filter(|n| (1..=50).contains(n)).ok_or_else(|| {
                        ErrorData::invalid_params("max_events must be between 1 and 50", None)
                    })? as usize,
                };
                let max_bytes = match args.get("max_bytes") {
                    None => 65536,
                    Some(v) => v
                        .as_u64()
                        .filter(|n| (1..=262144).contains(n))
                        .ok_or_else(|| {
                            ErrorData::invalid_params(
                                "max_bytes must be between 1 and 262144",
                                None,
                            )
                        })? as usize,
                };
                let cursor = args
                    .get("cursor")
                    .map(|v| {
                        v.as_str().map(str::to_owned).ok_or_else(|| {
                            ErrorData::invalid_params("cursor must be a string", None)
                        })
                    })
                    .transpose()?;
                if !principal.can_access_collection(&collection) {
                    return Err(ErrorData::new(
                        rmcp::model::ErrorCode(-32004),
                        "Evidence unavailable",
                        None,
                    ));
                }
                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    let store = crate::store::Store::open().map_err(|_| {
                        ErrorData::internal_error("Event archive unavailable", None)
                    })?;
                    let collection_id = authorized_collection_identity(
                        &store,
                        &collection,
                        &principal,
                    )
                    .map_err(|_| {
                        ErrorData::new(rmcp::model::ErrorCode(-32004), "Evidence unavailable", None)
                    })?;
                    let archive = crate::archive::EventArchive::open(
                        Path::new(&store.path()).with_file_name("events.jsonl"),
                    )
                    .map_err(|_| ErrorData::internal_error("Event archive unavailable", None))?;
                    let context = archive
                        .expand_context_page(
                            &collection_id,
                            &namespace,
                            &source_id,
                            &event_id,
                            revision,
                            crate::archive::EventContextLimits {
                                max_events,
                                max_bytes,
                            },
                            cursor.as_deref(),
                        )
                        .map_err(|_| {
                            ErrorData::invalid_params(
                                "event context exceeds limits or is invalid",
                                None,
                            )
                        })?
                        .ok_or_else(|| {
                            ErrorData::new(
                                rmcp::model::ErrorCode(-32004),
                                "Evidence unavailable",
                                None,
                            )
                        })?;
                    Ok(CallToolResult::structured(context.into_output()).into())
                })
                .await
                .map_err(|_| ErrorData::internal_error("Event archive unavailable", None))?
            }
            "recall_sessions" if principal.allows(crate::auth::Capability::Search) => {
                let collection = args["collection"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| ErrorData::invalid_params("collection is required", None))?
                    .to_owned();
                if !principal.can_access_collection(&collection) {
                    return Err(ErrorData::new(
                        rmcp::model::ErrorCode(-32004),
                        "Session history unavailable",
                        None,
                    ));
                }
                let optional = |name: &'static str| -> Result<Option<String>, ErrorData> {
                    match args[name].as_str() {
                        Some(s) => Ok(Some(s.to_owned())),
                        None if args.get(name).is_none() => Ok(None),
                        _ => Err(ErrorData::invalid_params(
                            format!("{name} must be a string"),
                            None,
                        )),
                    }
                };
                let namespace = optional("namespace")?;
                let source_id = optional("source_id")?;
                let session_id = optional("session_id")?;
                let cursor = optional("cursor")?;
                let principal = principal.clone();
                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    let store = crate::store::Store::open().map_err(|e| ErrorData::internal_error(e.to_string(), None))?;
                    let collection_id = authorized_collection_identity(&store, &collection, &principal).map_err(|_| ErrorData::new(rmcp::model::ErrorCode(-32004), "Session history unavailable", None))?;
                    let archive = crate::archive::EventArchive::open(Path::new(&store.path()).with_file_name("events.jsonl")).map_err(|e| ErrorData::internal_error(e.to_string(), None))?;
                    let page = archive.discover(&collection_id, namespace.as_deref(), source_id.as_deref(), session_id.as_deref(), cursor.as_deref()).map_err(|_| ErrorData::invalid_params("invalid session cursor or filter", None))?;
                    let events: Vec<_> = page.events.iter().map(|event| json!({"namespace":event.namespace,"source_id":event.source_id,"session_id":event.session_id,"event_id":event.event_id,"revision":event.revision,"name":event.name,"kind":event.kind,"role":event.role,"lineage":event.lineage,"times":event.times,"content":event.content,"fidelity":event.fidelity,"historical":true})).collect();
                    let value=json!({"historical":true,"label":"Archived historical evidence; not live state","result_count":events.len(),"events":events,"next_cursor":page.next_cursor});
                    Ok(CallToolResult::structured(value).into())
                }).await.map_err(|e| ErrorData::internal_error(e.to_string(), None))?
            }
            "recall_session_summary" if principal.allows(crate::auth::Capability::Search) => {
                let collection = args["collection"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| ErrorData::invalid_params("collection is required", None))?
                    .to_owned();
                if !principal.can_access_collection(&collection) {
                    return Err(ErrorData::new(
                        rmcp::model::ErrorCode(-32004),
                        "Session history unavailable",
                        None,
                    ));
                }
                let optional = |name: &'static str| -> Result<Option<String>, ErrorData> {
                    match args.get(name) {
                        None => Ok(None),
                        Some(value) => {
                            value.as_str().map(str::to_owned).map(Some).ok_or_else(|| {
                                ErrorData::invalid_params(format!("{name} must be a string"), None)
                            })
                        }
                    }
                };
                let namespace = optional("namespace")?;
                let source_id = optional("source_id")?;
                let project = optional("project")?;
                let harness = optional("harness")?;
                let after = optional("after")?;
                let before = optional("before")?;
                let outcome = optional("outcome")?;
                let cursor = args
                    .get("cursor")
                    .map(|value| {
                        value.as_u64().ok_or_else(|| {
                            ErrorData::invalid_params("cursor must be a nonnegative integer", None)
                        })
                    })
                    .transpose()?;
                let principal = principal.clone();
                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    let store = crate::store::Store::open()
                        .map_err(|e| ErrorData::internal_error(e.to_string(), None))?;
                    let collection_id =
                        authorized_collection_identity(&store, &collection, &principal).map_err(
                            |_| {
                                ErrorData::new(
                                    rmcp::model::ErrorCode(-32004),
                                    "Session history unavailable",
                                    None,
                                )
                            },
                        )?;
                    let archive = crate::archive::EventArchive::open(
                        Path::new(&store.path()).with_file_name("events.jsonl"),
                    )
                    .map_err(|e| ErrorData::internal_error(e.to_string(), None))?;
                    let filters = crate::session_discovery::SessionFilters {
                        namespace: namespace.as_deref(),
                        source_id: source_id.as_deref(),
                        project: project.as_deref(),
                        harness: harness.as_deref(),
                        after: after.as_deref(),
                        before: before.as_deref(),
                        outcome: outcome.as_deref(),
                        cursor,
                    };
                    let summary = crate::session_discovery::discover_sessions(
                        &archive,
                        &collection_id,
                        filters,
                    )
                    .map_err(|error| match error {
                        crate::archive::ArchiveError::Invalid(message)
                            if message.starts_with("session date bounds")
                                || message.starts_with("session outcome") =>
                        {
                            ErrorData::invalid_params(message, None)
                        }
                        _ => ErrorData::internal_error("Session history unavailable", None),
                    })?;
                    Ok(CallToolResult::structured(summary.into_output(&collection)).into())
                })
                .await
                .map_err(|e| ErrorData::internal_error(e.to_string(), None))?
            }
            "recall_event_search" if principal.allows(crate::auth::Capability::Search) => {
                let collection = args["collection"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| ErrorData::invalid_params("collection is required", None))?
                    .to_owned();
                let query = args["query"]
                    .as_str()
                    .ok_or_else(|| ErrorData::invalid_params("query is required", None))?
                    .to_owned();
                let limit = match args.get("limit") {
                    None => 10,
                    Some(value) => value
                        .as_u64()
                        .filter(|n| {
                            (1..=crate::event_search::MAX_SEARCH_RESULTS as u64).contains(n)
                        })
                        .ok_or_else(|| {
                            ErrorData::invalid_params("limit must be between 1 and 50", None)
                        })? as usize,
                };
                let optional = |name: &'static str| match args.get(name) {
                    None => Ok(None),
                    Some(value) => value.as_str().map(str::to_owned).map(Some).ok_or_else(|| {
                        ErrorData::invalid_params(format!("{name} must be a string"), None)
                    }),
                };
                let source_id = optional("source_id")?;
                let session_id = optional("session_id")?;
                let project = optional("project")?;
                let harness = optional("harness")?;
                let after = optional("after")?;
                let before = optional("before")?;
                if !principal.can_access_collection(&collection) {
                    return Err(ErrorData::new(
                        rmcp::model::ErrorCode(-32004),
                        "Event history unavailable",
                        None,
                    ));
                }
                let principal = principal.clone();
                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    let store = crate::store::Store::open().map_err(|_| {
                        ErrorData::internal_error("Event archive unavailable", None)
                    })?;
                    let authorized =
                        authorized_collection_identity(&store, &collection, &principal).map_err(
                            |_| {
                                ErrorData::new(
                                    rmcp::model::ErrorCode(-32004),
                                    "Event history unavailable",
                                    None,
                                )
                            },
                        )?;
                    let archive = crate::archive::EventArchive::open(
                        Path::new(&store.path()).with_file_name("events.jsonl"),
                    )
                    .map_err(|_| ErrorData::internal_error("Event archive unavailable", None))?;
                    let filters = crate::event_search::EventSearchFilters {
                        source_id: source_id.as_deref(),
                        session_id: session_id.as_deref(),
                        project: project.as_deref(),
                        harness: harness.as_deref(),
                        after: after.as_deref(),
                        before: before.as_deref(),
                    };
                    match crate::event_search::search_events_filtered(
                        &archive,
                        &principal,
                        &collection,
                        &authorized,
                        &query,
                        limit,
                        filters,
                    ) {
                        Ok(result) => Ok(CallToolResult::structured(
                            serde_json::to_value(result).map_err(|_| {
                                ErrorData::internal_error("Event search failed", None)
                            })?,
                        )
                        .into()),
                        Err(crate::event_search::EventSearchError::Forbidden) => {
                            Err(ErrorData::new(
                                rmcp::model::ErrorCode(-32004),
                                "Event history unavailable",
                                None,
                            ))
                        }
                        Err(crate::event_search::EventSearchError::Invalid(_)) => {
                            Err(ErrorData::invalid_params(
                                "invalid event search query or filters",
                                None,
                            ))
                        }
                        Err(crate::event_search::EventSearchError::Archive(_)) => {
                            Err(ErrorData::internal_error("Event archive unavailable", None))
                        }
                    }
                })
                .await
                .map_err(|e| ErrorData::internal_error(e.to_string(), None))?
            }
            "recall_status" if principal.allows(crate::auth::Capability::Status) => {
                let principal = principal.clone();
                let permit = permit.clone();
                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    tool_status(&principal)
                })
                .await
                .map_err(|e| ErrorData::internal_error(e.to_string(), None))?
            }
            "recall_note_get" if principal.allows(crate::auth::Capability::Search) => {
                let string_arg = |name: &'static str| {
                    args[name]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .ok_or_else(|| {
                            ErrorData::invalid_params(format!("{name} is required"), None)
                        })
                };
                let collection = string_arg("collection")?;
                let document_id = string_arg("document_id")?;
                let revision = string_arg("revision")?;
                let cursor = match args.get("cursor") {
                    None => 0,
                    Some(value) => value.as_u64().ok_or_else(|| {
                        ErrorData::invalid_params("cursor must be a non-negative integer", None)
                    })?,
                };
                if !principal.can_access_collection(&collection) {
                    return Err(ErrorData::new(
                        rmcp::model::ErrorCode(-32004),
                        "Note unavailable",
                        None,
                    ));
                }
                let principal = principal.clone();
                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    let store = crate::store::Store::open().map_err(|_| ErrorData::internal_error("Note unavailable", None))?;
                    match crate::evidence::read_note(&store, &principal, &collection, &document_id, &revision, cursor) {
                        Ok(note) => {
                            let value = json!({"document_id":note.document_id,"revision":note.revision,"content_hash":note.content_hash,"cursor":note.cursor,"next_cursor":note.next_cursor,"content":note.content});
                            let text = serde_json::to_string_pretty(&value).map_err(|_| ErrorData::internal_error("Note unavailable", None))?;
                            let mut result = CallToolResult::structured(value);
                            result.content = vec![rmcp::model::ContentBlock::text(text)];
                            Ok(result.into())
                        }
                        Err(crate::evidence::NoteReadError::Forbidden | crate::evidence::NoteReadError::Unavailable) => Err(ErrorData::new(rmcp::model::ErrorCode(-32004), "Note unavailable", None)),
                        Err(crate::evidence::NoteReadError::SourceChanged) => Err(ErrorData::new(rmcp::model::ErrorCode(-32009), "Note changed; refresh its revision", None)),
                        Err(crate::evidence::NoteReadError::InvalidCursor) => Err(ErrorData::invalid_params("invalid note cursor", None)),
                    }
                }).await.map_err(|_| ErrorData::internal_error("Note unavailable", None))?
            }
            "recall_get" if principal.allows(crate::auth::Capability::Search) => {
                let string_arg = |name: &'static str| {
                    args[name].as_str().map(str::to_owned).ok_or_else(|| {
                        ErrorData::invalid_params(format!("{name} is required"), None)
                    })
                };
                let reference = crate::evidence::EventRevisionRef {
                    namespace: string_arg("namespace")?,
                    source_id: string_arg("source_id")?,
                    event_id: string_arg("event_id")?,
                    revision: args["revision"]
                        .as_u64()
                        .filter(|v| *v > 0)
                        .ok_or_else(|| {
                            ErrorData::invalid_params("revision must be a positive integer", None)
                        })?,
                    collection: string_arg("collection")?,
                    collection_id: None,
                };
                let cursor = args
                    .get("cursor")
                    .map(|value| {
                        value.as_u64().ok_or_else(|| {
                            ErrorData::invalid_params("cursor must be a nonnegative integer", None)
                        })
                    })
                    .transpose()?;
                let principal = principal.clone();
                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    let store = crate::store::Store::open()
                        .map_err(|e| ErrorData::internal_error(e.to_string(), None))?;
                    let collection_id =
                        authorized_collection_identity(&store, &reference.collection, &principal)
                            .map_err(|_| {
                            ErrorData::new(
                                rmcp::model::ErrorCode(-32004),
                                "Evidence unavailable",
                                None,
                            )
                        })?;
                    let archive = crate::archive::EventArchive::open(
                        Path::new(&store.path()).with_file_name("events.jsonl"),
                    )
                    .map_err(|e| ErrorData::internal_error(e.to_string(), None))?;
                    let reference = crate::evidence::EventRevisionRef {
                        collection_id: Some(collection_id),
                        ..reference
                    };
                    use crate::evidence::{event_revision_output, EvidenceError};
                    match event_revision_output(&archive, &principal, &reference, cursor) {
                        Ok(value) => Ok(CallToolResult::structured(value).into()),
                        Err(EvidenceError::OverLimit) => Err(ErrorData::invalid_params(
                            "Event exceeds the single response limit; start with cursor 0",
                            None,
                        )),
                        Err(EvidenceError::InvalidCursor) => {
                            Err(ErrorData::invalid_params("Invalid event cursor", None))
                        }
                        Err(EvidenceError::Forbidden | EvidenceError::Missing) => {
                            Err(ErrorData::new(
                                rmcp::model::ErrorCode(-32004),
                                "Evidence unavailable",
                                None,
                            ))
                        }
                        Err(EvidenceError::Archive(_)) => Err(ErrorData::internal_error(
                            "Evidence archive unavailable",
                            None,
                        )),
                    }
                })
                .await
                .map_err(|e| ErrorData::internal_error(e.to_string(), None))?
            }
            "recall_search" if principal.allows(crate::auth::Capability::Search) => {
                let query = args["query"]
                    .as_str()
                    .ok_or_else(|| ErrorData::invalid_params("query is required", None))?
                    .to_owned();
                let limit = args["limit"].as_u64().unwrap_or(5).min(100) as usize;
                let max_bytes = match args.get("max_bytes") {
                    None => crate::mcp::default_search_bytes(),
                    Some(value) => value
                        .as_u64()
                        .filter(|n| (1..=262144).contains(n))
                        .ok_or_else(|| {
                            ErrorData::invalid_params(
                                "max_bytes must be between 1 and 262144",
                                None,
                            )
                        })? as usize,
                };
                let envelope_size = crate::mcp::search_envelope_size(&query, max_bytes)
                    .map_err(|e| ErrorData::invalid_params(e.to_string(), None))?;
                let optional_filter = |name: &'static str| {
                    args.get(name)
                        .map(|value| {
                            value
                                .as_str()
                                .filter(|value| !value.trim().is_empty())
                                .map(str::to_owned)
                                .ok_or_else(|| {
                                    ErrorData::invalid_params(
                                        format!("{name} must be a nonempty string"),
                                        None,
                                    )
                                })
                        })
                        .transpose()
                };
                let collection = optional_filter("collection")?;
                let after = optional_filter("after")?;
                let before = optional_filter("before")?;
                let selection = crate::search::SourceSelection {
                    source_kind: args
                        .get("source_kind")
                        .cloned()
                        .map(serde_json::from_value)
                        .transpose()
                        .map_err(|_| {
                            ErrorData::invalid_params(
                                "source_kind must be note, event, or memory",
                                None,
                            )
                        })?
                        .unwrap_or_default(),
                    source_id: optional_filter("source_id")?,
                    session_id: optional_filter("session_id")?,
                    project: optional_filter("project")?,
                    harness: optional_filter("harness")?,
                    cursor: args
                        .get("cursor")
                        .map(|value| {
                            value
                                .as_u64()
                                .filter(|n| *n <= 100)
                                .map(|n| n as usize)
                                .ok_or_else(|| {
                                    ErrorData::invalid_params(
                                        "search cursor must be between 0 and 100",
                                        None,
                                    )
                                })
                        })
                        .transpose()?,
                };
                selection
                    .validate()
                    .map_err(|e| ErrorData::invalid_params(e.to_string(), None))?;
                let view = args
                    .get("view")
                    .cloned()
                    .map(serde_json::from_value)
                    .transpose()
                    .map_err(|_| {
                        ErrorData::invalid_params("view must be all, current, or history", None)
                    })?
                    .unwrap_or_default();
                let principal = principal.clone();
                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    tokio::runtime::Handle::current().block_on(async move {
                        let store = crate::store::Store::open()
                            .map_err(|e| ErrorData::internal_error(e.to_string(), None))?;
                        let request = crate::search::SearchRequest {
                            query,
                            limit,
                            collection,
                            after,
                            before,
                            rerank: false,
                            view,
                        };
                        if !selection.selects_notes() {
                            let value = crate::search::search_selected_source(
                                &store,
                                &request,
                                &selection,
                                Some(&principal),
                                max_bytes,
                            )
                            .map_err(|e| ErrorData::invalid_params(e.to_string(), None))?;
                            let text = value.to_string();
                            let mut output = CallToolResult::structured(value);
                            output.content = vec![rmcp::model::ContentBlock::text(text)];
                            return Ok(output.into());
                        }
                        if let Some(cursor) = selection.cursor {
                            let outcome = crate::search::search_scoped(
                                &store,
                                crate::search::SearchRequest {
                                    limit: 100,
                                    ..request
                                },
                                &principal,
                            )
                            .await
                            .map_err(|e| ErrorData::invalid_params(e.to_string(), None))?;
                            let value = crate::mcp::render_note_page(
                                &store, outcome, cursor, limit, max_bytes,
                            )
                            .map_err(|e| ErrorData::invalid_params(e.to_string(), None))?;
                            return Ok(CallToolResult::structured(value).into());
                        }
                        let outcome = crate::search::search_scoped(&store, request, &principal)
                            .await
                            .map_err(|e| ErrorData::invalid_params(e.to_string(), None))?;
                        let value = crate::mcp::render_note_search(
                            &store,
                            outcome,
                            max_bytes,
                            envelope_size,
                            false,
                        )
                        .map_err(|_| {
                            ErrorData::internal_error("Note identity unavailable", None)
                        })?;
                        Ok(CallToolResult::structured(value).into())
                    })
                })
                .await
                .map_err(|e| ErrorData::internal_error(e.to_string(), None))?
            }
            "recall_index" if principal.allows(crate::auth::Capability::Admin) => {
                let collection = args["collection"]
                    .as_str()
                    .filter(|name| !name.is_empty())
                    .filter(|_| args.as_object().is_some_and(|args| args.len() == 1))
                    .ok_or_else(|| {
                        ErrorData::invalid_params(
                            "Only a registered collection name is accepted",
                            None,
                        )
                    })?
                    .to_owned();
                if !principal.permits_collection(&collection) {
                    return Err(ErrorData::new(
                        rmcp::model::ErrorCode(-32004),
                        "Collection unavailable",
                        None,
                    ));
                }
                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    let unavailable = || {
                        ErrorData::new(
                            rmcp::model::ErrorCode(-32004),
                            "Collection unavailable",
                            None,
                        )
                    };
                    let store = crate::store::Store::open().map_err(|_| unavailable())?;
                    let target = store
                        .get_collection(&collection)
                        .map_err(|_| unavailable())?
                        .ok_or_else(unavailable)?;
                    store.index(target.id, &target.root_path).map_err(|_| {
                        ErrorData::internal_error("Collection indexing failed", None)
                    })?;
                    Ok(CallToolResult::structured(
                        json!({"collection": collection, "indexed": true}),
                    )
                    .into())
                })
                .await
                .map_err(|_| ErrorData::internal_error("Collection indexing failed", None))?
            }
            "recall_status"
            | "recall_get"
            | "recall_note_get"
            | "recall_search"
            | "recall_index"
            | "recall_event_search"
            | "recall_memory_search"
            | "recall_memory_history"
            | "recall_memory_get"
            | "recall_context"
            | "recall_forget_event"
            | "recall_forget_memory"
            | "recall_remember" => Err(ErrorData::new(
                rmcp::model::ErrorCode(-32003),
                "Capability denied",
                None,
            )),
            "recall_session_summary" => Err(ErrorData::new(
                rmcp::model::ErrorCode(-32003),
                "Capability denied",
                None,
            )),
            _ => Err(ErrorData::method_not_found::<
                rmcp::model::CallToolRequestMethod,
            >()),
        }
    }
}
fn managed_memory_root(
    store: &crate::store::Store,
    name: &str,
    principal: &crate::auth::Principal,
) -> Result<std::path::PathBuf, ErrorData> {
    if Path::new(name).components().count() != 1
        || !matches!(
            Path::new(name).components().next(),
            Some(std::path::Component::Normal(_))
        )
        || !principal.can_access_collection(name)
    {
        return Err(ErrorData::new(
            rmcp::model::ErrorCode(-32004),
            "Memory unavailable",
            None,
        ));
    }
    let manifest_path =
        crate::manifest::Manifest::path_for_database(store.identity_database_path());
    let manifest = crate::manifest::Manifest::load(manifest_path)
        .map_err(|_| ErrorData::internal_error("Memory identity unavailable", None))?;
    let identity = manifest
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
        .ok_or_else(|| ErrorData::internal_error("Memory identity unavailable", None))?;
    let base = Path::new(&store.path())
        .parent()
        .ok_or_else(|| ErrorData::internal_error("Memory unavailable", None))?
        .join("managed");
    Ok(base.join(&identity.id))
}
fn authorized_collection_identity(
    store: &crate::store::Store,
    name: &str,
    principal: &crate::auth::Principal,
) -> Result<String, ErrorData> {
    if Path::new(name).components().count() != 1
        || !matches!(
            Path::new(name).components().next(),
            Some(std::path::Component::Normal(_))
        )
        || !principal.can_access_collection(name)
    {
        return Err(ErrorData::new(
            rmcp::model::ErrorCode(-32004),
            "Collection unavailable",
            None,
        ));
    }
    let path = crate::manifest::Manifest::path_for_database(store.identity_database_path());
    let manifest = crate::manifest::Manifest::load(path)
        .map_err(|_| ErrorData::internal_error("Collection identity unavailable", None))?;
    manifest
        .collections
        .into_iter()
        .find(|entry| entry.name == name)
        .filter(|entry| {
            !entry.id.is_empty()
                && entry
                    .id
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
        })
        .map(|entry| entry.id)
        .ok_or_else(|| {
            ErrorData::new(
                rmcp::model::ErrorCode(-32004),
                "Collection unavailable",
                None,
            )
        })
}

fn tool_status(principal: &crate::auth::Principal) -> Result<CallToolResponse, ErrorData> {
    let store =
        crate::store::Store::open().map_err(|e| ErrorData::internal_error(e.to_string(), None))?;
    let authorized: Vec<_> = store
        .list_collections()
        .map_err(|e| ErrorData::internal_error(e.to_string(), None))?
        .into_iter()
        .filter(|collection| principal.permits_collection(&collection.name))
        .collect();
    let ids: Vec<_> = authorized.iter().map(|collection| collection.id).collect();
    let collections = store
        .get_scoped_stats(&ids)
        .map_err(|e| ErrorData::internal_error(e.to_string(), None))?;
    let files: i64 = collections.iter().map(|c| c.file_count).sum();
    let chunks: i64 = collections.iter().map(|c| c.chunk_count).sum();
    let collection_ids = authorized
        .iter()
        .map(|c| authorized_collection_identity(&store, &c.name, principal))
        .collect::<Result<std::collections::HashSet<_>, _>>();
    let path = Path::new(&store.path()).with_file_name("events.jsonl");
    let managed_erasure_pending = collection_ids.as_ref().ok().and_then(|ids| {
        let mut pending = false;
        let mut unknown = false;
        for id in ids {
            match crate::memory::MemoryStore::erasure_pending(&path, id) {
                Ok(value) => pending |= value,
                Err(_) => unknown = true,
            }
        }
        (pending || !unknown).then_some(pending)
    });
    let archive_health = (|| -> Result<_, ErrorData> {
        let ids = collection_ids?;
        let (count, retained, last_ingested_at) =
            crate::archive::EventArchive::health_for_collections(&path, &ids)
                .map_err(|_| ErrorData::internal_error("Event archive unavailable", None))?;
        Ok(
            json!({"available":true,"source_count":count,"suppressed_payloads_retained":retained,"latest_retained_ingested_at":last_ingested_at}),
        )
    })();
    let archive = archive_health.unwrap_or_else(
        |_| json!({"available":false,"source_count":null,"suppressed_payloads_retained":null,"latest_retained_ingested_at":null}),
    );
    use crate::auth::Capability;
    let capabilities: Vec<_> = [
        ("admin", Capability::Admin),
        ("forget", Capability::Forget),
        ("ingest", Capability::Ingest),
        ("remember", Capability::Remember),
        ("search", Capability::Search),
        ("status", Capability::Status),
    ]
    .into_iter()
    .filter_map(|(name, capability)| principal.allows(capability).then_some(name))
    .collect();
    Ok(CallToolResult::structured(
        json!({"capabilities":capabilities,"files":files,"chunks":chunks,"collections":collections,"archive":archive,"managed_erasure_pending":managed_erasure_pending}),
    )
    .into())
}
