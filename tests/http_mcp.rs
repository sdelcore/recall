//! Black-box tests for the authenticated HTTP MCP transport.
//!
//! The server binds an ephemeral loopback port, uses a per-test database and
//! credentials file, and is always killed and reaped when the client drops.

mod common;

use common::{write_fixture_vault, RecallSandbox};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Child, Stdio};
use std::thread;
use std::time::{Duration, Instant};
use tempfile::{tempdir, TempDir};

const TOKEN: &str = "test-secret-token";
const ORIGIN: &str = "https://client.example";

struct HttpServer {
    child: Child,
    address: String,
}

impl HttpServer {
    fn spawn(sandbox: &RecallSandbox, credentials: &Path) -> Self {
        let mut child = sandbox
            .raw_cmd()
            .args(["serve", "--http", "127.0.0.1:0", "--credentials"])
            .arg(credentials)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn HTTP MCP server");
        let stdout = child.stdout.take().unwrap();
        let mut server = Self {
            child,
            address: String::new(),
        };
        let (ready, address) = std::sync::mpsc::channel();
        thread::spawn(move || {
            let line = BufReader::new(stdout).lines().next();
            let _ = ready.send(line);
        });
        let line = address
            .recv_timeout(Duration::from_secs(10))
            .expect("HTTP MCP server did not report its bound address")
            .expect("HTTP MCP server exited before reporting its bound address")
            .expect("read HTTP MCP server address");
        server.address = line
            .parse::<std::net::SocketAddr>()
            .expect("valid bound address")
            .to_string();
        server
    }
    fn url(&self) -> String {
        format!("http://{}/mcp", self.address)
    }
}

impl Drop for HttpServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn indexed_sandbox(sandbox: &RecallSandbox) -> TempDir {
    let vault = tempdir().unwrap();
    write_fixture_vault(vault.path());
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "test"])
        .assert()
        .success();
    sandbox
        .cmd()
        .args(["index", "--collection", "test"])
        .assert()
        .success();
    vault
}

fn credentials(path: &Path, principals: Value) {
    std::fs::write(
        path,
        serde_json::to_vec(&json!({"principals": principals})).unwrap(),
    )
    .unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)).unwrap();
}

fn principal(
    name: &str,
    token: &str,
    origin: &str,
    capabilities: &[&str],
    collections: &[&str],
) -> Value {
    json!({"principal":name,"token":token,"capabilities":capabilities,"collections":collections,"origins":[origin]})
}

fn request(
    server: &HttpServer,
    bearer: Option<&str>,
    origin: Option<&str>,
    session: Option<&str>,
    body: Value,
) -> (u16, Value, Option<String>) {
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .build()
        .unwrap();
    let mut req = client
        .post(server.url())
        .json(&body)
        .header("Accept", "application/json, text/event-stream")
        .header("MCP-Protocol-Version", "2025-03-26");
    if let Some(token) = bearer {
        req = req.bearer_auth(token);
    }
    if let Some(origin) = origin {
        req = req.header("Origin", origin);
    }
    if let Some(session) = session {
        req = req.header("Mcp-Session-Id", session);
    }
    let response = req.send().expect("loopback HTTP request");
    let status = response.status().as_u16();
    let session = response
        .headers()
        .get("Mcp-Session-Id")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let text = if response
        .headers()
        .get("Content-Type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("text/event-stream"))
    {
        response
            .text()
            .unwrap_or_default()
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .next_back()
            .unwrap_or_default()
            .to_owned()
    } else {
        response.text().unwrap_or_default()
    };
    (
        status,
        serde_json::from_str(&text).unwrap_or(Value::Null),
        session,
    )
}

fn initialize_request(id: u64) -> Value {
    json!({"jsonrpc":"2.0","id":id,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"http-mcp-test","version":"1.0"}}})
}

fn initialized_notification() -> Value {
    json!({"jsonrpc":"2.0","method":"notifications/initialized"})
}

fn search_request(id: u64) -> Value {
    json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"recall_search","arguments":{"query":"quick brown fox"}}})
}

fn initialize(server: &HttpServer, token: &str, origin: Option<&str>, id: u64) -> String {
    let (status, _, session) = request(server, Some(token), origin, None, initialize_request(id));
    assert_eq!(status, 200);
    let session = session.expect("initialize returns session id");
    let (status, _, _) = request(
        server,
        Some(token),
        origin,
        Some(&session),
        initialized_notification(),
    );
    assert_eq!(status, 202, "initialized notification is accepted");
    session
}

#[test]
fn hosted_writer_excludes_local_writes_until_shutdown() {
    let sandbox = RecallSandbox::new();
    let vault = indexed_sandbox(&sandbox);
    std::fs::write(vault.path().join("offline.md"), "# heliotropegap\n").unwrap();
    let path = sandbox.home.path().join("credentials.json");
    credentials(
        &path,
        json!([principal("reader", TOKEN, ORIGIN, &["search"], &["test"])]),
    );
    let server = HttpServer::spawn(&sandbox, &path);
    sandbox
        .cmd()
        .args(["index", "--collection", "test"])
        .assert()
        .failure()
        .stderr(predicates::str::contains(
            "Hosted Recall owns this data root",
        ));
    sandbox.cmd().args(["search", "start"]).assert().success();
    sandbox
        .cmd()
        .args(["search", "heliotropegap", "--format", "json"])
        .assert()
        .success()
        .stdout(predicates::str::contains("offline.md"));
    sandbox
        .cmd()
        .args(["serve", "--http", "127.0.0.1:0", "--credentials"])
        .arg(&path)
        .assert()
        .failure()
        .stderr(predicates::str::contains("already has an active writer"));
    drop(server);
    sandbox
        .cmd()
        .args(["index", "--collection", "test"])
        .assert()
        .success();
}

#[test]
fn http_tools_list_exposes_all_registered_tools() {
    let sandbox = RecallSandbox::new();
    let credentials_path = sandbox.home.path().join("credentials.json");
    credentials(
        &credentials_path,
        json!([principal(
            "test",
            TOKEN,
            ORIGIN,
            &["search", "remember", "forget"],
            &["test"]
        )]),
    );
    let server = HttpServer::spawn(&sandbox, &credentials_path);
    let session = initialize(&server, TOKEN, Some(ORIGIN), 1);

    let (status, response, _) = request(
        &server,
        Some(TOKEN),
        Some(ORIGIN),
        Some(&session),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}),
    );

    assert_eq!(status, 200);
    let names: Vec<&str> = response["result"]["tools"]
        .as_array()
        .expect("tools/list returns tools")
        .iter()
        .map(|tool| tool["name"].as_str().expect("tool has a name"))
        .collect();
    for expected in [
        "recall_session_summary",
        "recall_withdraw",
        "recall_event_search",
        "recall_context",
        "recall_remember",
        "recall_memory_search",
        "recall_memory_get",
        "recall_memory_history",
        "recall_get",
        "recall_sessions",
        "recall_forget_event",
        "recall_note_get",
        "recall_search",
        "recall_status",
        "recall_index",
    ] {
        assert!(
            names.contains(&expected),
            "missing HTTP MCP tool {expected}"
        );
    }
    let remember = response["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "recall_remember")
        .unwrap();
    let event = &remember["inputSchema"]["properties"]["sources"]["items"]["properties"]["event"];
    assert_eq!(
        event["required"],
        json!(["namespace", "source_id", "event_id", "revision"])
    );
}

#[test]
fn http_index_reconciles_only_granted_registered_roots() {
    let sandbox = RecallSandbox::new();
    let vault = indexed_sandbox(&sandbox);
    let other = tempdir().unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(other.path())
        .args(["--name", "other"])
        .assert()
        .success();
    let path = sandbox.home.path().join("credentials.json");
    let admin = "admin-token";
    credentials(
        &path,
        json!([
            principal("reader", TOKEN, ORIGIN, &["search"], &["test"]),
            principal("admin", admin, ORIGIN, &["admin"], &["test"])
        ]),
    );
    let server = HttpServer::spawn(&sandbox, &path);
    std::fs::write(vault.path().join("new.md"), "quasarcorpus").unwrap();
    let reader = initialize(&server, TOKEN, Some(ORIGIN), 20);
    let operator = initialize(&server, admin, Some(ORIGIN), 21);
    let call = |token, session, id, name, arguments| {
        request(&server, Some(token), Some(ORIGIN), Some(session), json!({
            "jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":name,"arguments":arguments}
        })).1
    };
    let idx = |token, session, id, args| call(token, session, id, "recall_index", args);
    let search = |id| {
        call(
            TOKEN,
            &reader,
            id,
            "recall_search",
            json!({"collection":"test","query":"quasarcorpus"}),
        )
    };
    assert_eq!(
        idx(TOKEN, &reader, 22, json!({"collection":"test"}))["error"]["code"],
        -32003
    );
    assert_eq!(
        idx(admin, &operator, 23, json!({"collection":"other"}))["error"]["code"],
        -32004
    );
    assert_eq!(
        idx(
            admin,
            &operator,
            24,
            json!({"collection":"test","path":other.path()})
        )["error"]["code"],
        -32602
    );
    assert_eq!(search(25)["result"]["structuredContent"]["result_count"], 0);
    assert_eq!(
        idx(admin, &operator, 26, json!({"collection":"test"}))["result"]["structuredContent"]
            ["indexed"],
        true
    );
    assert_eq!(search(27)["result"]["structuredContent"]["result_count"], 1);
}

#[test]
fn http_recall_sessions_is_collection_scoped_and_cursor_checked() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let other = tempdir().unwrap();
    write_fixture_vault(other.path());
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(other.path())
        .args(["--name", "other"])
        .assert()
        .success();
    sandbox
        .cmd()
        .args(["index", "--collection", "other"])
        .assert()
        .success();
    let input = sandbox.home.path().join("events.jsonl.input");
    let mut data = std::fs::read_to_string("tests/fixtures/http-event.jsonl").unwrap();
    data = data.replace("event-allowed", "event-test");
    std::fs::write(&input, &data).unwrap();
    sandbox
        .cmd()
        .args([
            "ingest",
            "--namespace",
            "test-ns",
            "--source-id",
            "test-source",
            "--collection",
            "test",
        ])
        .arg(&input)
        .assert()
        .success();
    let other_data = data
        .replace("event-test", "event-other")
        .replace("test-source", "other-source")
        .replace("\"id\":\"test\"", "\"id\":\"other\"");
    std::fs::write(&input, other_data).unwrap();
    sandbox
        .cmd()
        .args([
            "ingest",
            "--namespace",
            "test-ns",
            "--source-id",
            "other-source",
            "--collection",
            "other",
        ])
        .arg(&input)
        .assert()
        .success();
    let creds = sandbox.home.path().join("credentials.json");
    credentials(
        &creds,
        json!([
            principal("reader", TOKEN, ORIGIN, &["search"], &["test"]),
            principal("limited", "limited-token", ORIGIN, &[], &["test"])
        ]),
    );
    let server = HttpServer::spawn(&sandbox, &creds);
    let session = initialize(&server, TOKEN, Some(ORIGIN), 990);
    let body = json!({"jsonrpc":"2.0","id":991,"method":"tools/call","params":{"name":"recall_sessions","arguments":{"collection":"test","namespace":"test-ns","source_id":"test-source"}}});
    let (status, response, _) = request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), body);
    assert_eq!(status, 200);
    let result = &response["result"];
    let structured = &result["structuredContent"];
    assert_eq!(structured["historical"], true);
    assert_eq!(structured["events"][0]["event_id"], "event-test");
    assert!(structured["events"]
        .as_array()
        .unwrap()
        .iter()
        .all(|e| e["event_id"] != "event-other"));
    let text: Value = serde_json::from_str(result["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(&text, structured);
    let bad = json!({"jsonrpc":"2.0","id":992,"method":"tools/call","params":{"name":"recall_sessions","arguments":{"collection":"test","cursor":"not-json"}}});
    let (_, response, _) = request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), bad);
    assert!(response.get("error").is_some());
    let forbidden = json!({"jsonrpc":"2.0","id":993,"method":"tools/call","params":{"name":"recall_sessions","arguments":{"collection":"other"}}});
    let (_, response, _) = request(
        &server,
        Some(TOKEN),
        Some(ORIGIN),
        Some(&session),
        forbidden,
    );
    assert!(response.get("error").is_some());
    let limited_session = initialize(&server, "limited-token", Some(ORIGIN), 994);
    let denied_call = json!({"jsonrpc":"2.0","id":995,"method":"tools/call","params":{"name":"recall_sessions","arguments":{"collection":"test"}}});
    let (_, response, _) = request(
        &server,
        Some("limited-token"),
        Some(ORIGIN),
        Some(&limited_session),
        denied_call,
    );
    assert!(response.get("error").is_some());
}
#[test]
fn http_recall_get_reads_only_authorized_unsuppressed_event_revisions() {
    let sandbox = RecallSandbox::new();
    let vault = indexed_sandbox(&sandbox);
    let input = sandbox.home.path().join("events.jsonl.input");
    std::fs::write(&input, include_bytes!("fixtures/http-event.jsonl")).unwrap();
    sandbox
        .cmd()
        .args([
            "ingest",
            "--source-id",
            "test-source",
            "--namespace",
            "test-ns",
            "--collection",
            "test",
        ])
        .arg(&input)
        .assert()
        .success();
    let creds = sandbox.home.path().join("credentials.json");
    credentials(
        &creds,
        json!([
            principal("allowed", TOKEN, ORIGIN, &["search"], &["test"]),
            principal("other", "other-token", ORIGIN, &["search"], &["elsewhere"]),
        ]),
    );
    let server = HttpServer::spawn(&sandbox, &creds);
    let session = initialize(&server, TOKEN, Some(ORIGIN), 80);
    let read = |id, event_id: &str, collection: &str| {
        request(
            &server,
            Some(TOKEN),
            Some(ORIGIN),
            Some(&session),
            json!({
                "jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"recall_get","arguments":{
                    "namespace":"test-ns","source_id":"test-source","event_id":event_id,"revision":1,"collection":collection
                }}
            }),
        )
    };
    let (status, permitted, _) = read(81, "event-allowed", "test");
    assert_eq!(status, 200);
    assert_eq!(
        permitted["result"]["structuredContent"]["content"]["value"],
        "secret fixture evidence payload"
    );
    assert!(permitted["result"]["content"][0]["text"]
        .as_str()
        .is_some_and(|text| text.contains("secret fixture evidence payload")));
    let (status, spoofed, _) = read(82, "event-allowed", "elsewhere");
    assert_eq!(status, 200);
    assert_eq!(spoofed["error"]["message"], "Evidence unavailable");
    assert!(!spoofed
        .to_string()
        .contains("secret fixture evidence payload"));
    let archive =
        recall::archive::EventArchive::open(sandbox.db_path().with_file_name("events.jsonl"))
            .unwrap();
    archive
        .suppress("test-ns", "test-source", "event-allowed")
        .unwrap();
    let (status, suppressed, _) = read(83, "event-allowed", "test");
    assert_eq!(status, 200);
    assert_eq!(suppressed["error"]["message"], "Evidence unavailable");
    assert!(!suppressed
        .to_string()
        .contains("secret fixture evidence payload"));
    let (status, missing, _) = read(84, "no-such-event", "test");
    assert_eq!(status, 200);
    assert_eq!(missing["error"]["message"], "Evidence unavailable");
    assert!(!missing
        .to_string()
        .contains("secret fixture evidence payload"));
    drop(vault);
}
#[test]
fn http_event_search_is_collection_scoped_bounded_and_historically_labeled() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let input = sandbox.home.path().join("events.jsonl.input");
    std::fs::write(&input, include_bytes!("fixtures/http-event.jsonl")).unwrap();
    sandbox
        .cmd()
        .args([
            "ingest",
            "--source-id",
            "test-source",
            "--namespace",
            "test-ns",
            "--collection",
            "test",
        ])
        .arg(&input)
        .assert()
        .success();
    let creds = sandbox.home.path().join("credentials.json");
    credentials(
        &creds,
        json!([
            principal("allowed", TOKEN, ORIGIN, &["search"], &["test"]),
            principal("other", "other-token", ORIGIN, &["search"], &["elsewhere"]),
        ]),
    );
    let server = HttpServer::spawn(&sandbox, &creds);
    let session = initialize(&server, TOKEN, Some(ORIGIN), 84);
    let call = |id, collection: &str, limit| {
        request(
            &server,
            Some(TOKEN),
            Some(ORIGIN),
            Some(&session),
            json!({
                "jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"recall_event_search","arguments":{"collection":collection,"query":"secret fixture evidence","limit":limit}}
            }),
        )
    };
    let (status, body, _) = call(85, "test", 5);
    assert_eq!(status, 200);
    let result = &body["result"]["structuredContent"];
    assert_eq!(result["historical"], true);
    assert!(result["label"].as_str().unwrap().contains("not live state"));
    assert_eq!(result["result_count"], 1);
    assert_eq!(
        result["events"][0]["content"]["value"],
        "secret fixture evidence payload"
    );
    assert_eq!(
        call(86, "elsewhere", 5).1["error"]["message"],
        "Event history unavailable"
    );
    assert!(!call(87, "elsewhere", 5)
        .1
        .to_string()
        .contains("secret fixture evidence payload"));
    assert_eq!(
        call(88, "test", 51).1["error"]["message"],
        "limit must be between 1 and 50"
    );
}
#[test]
fn http_requires_a_valid_bearer_for_search() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let dir = tempdir().unwrap();
    let path = dir.path().join("credentials.json");
    credentials(
        &path,
        json!([principal(
            "integration-test",
            TOKEN,
            ORIGIN,
            &["search"],
            &["test"]
        )]),
    );
    let server = HttpServer::spawn(&sandbox, &path);

    let (status, _, _) = request(&server, None, Some(ORIGIN), None, search_request(1));
    assert_eq!(status, 401, "missing bearer must be rejected");
    let (status, _, _) = request(
        &server,
        Some("wrong-token"),
        Some(ORIGIN),
        None,
        search_request(2),
    );
    assert_eq!(status, 401, "invalid bearer must be rejected");
    let session = initialize(&server, TOKEN, Some(ORIGIN), 3);
    let (status, body, _) = request(
        &server,
        Some(TOKEN),
        Some(ORIGIN),
        Some(&session),
        search_request(4),
    );
    assert_eq!(status, 200, "authorized bearer must reach MCP");
    assert!(body["result"]["content"].is_array());

    drop(server);
    let replacement = "replacement-token";
    credentials(
        &path,
        json!([principal(
            "integration-test",
            replacement,
            ORIGIN,
            &["search"],
            &["test"]
        )]),
    );
    let server = HttpServer::spawn(&sandbox, &path);
    let (status, _, _) = request(
        &server,
        Some(TOKEN),
        Some(ORIGIN),
        Some(&session),
        search_request(5),
    );
    assert_eq!(status, 401, "revoked token must not retain access");
    let new_session = initialize(&server, replacement, Some(ORIGIN), 6);
    let (status, body, _) = request(
        &server,
        Some(replacement),
        Some(ORIGIN),
        Some(&new_session),
        search_request(7),
    );
    assert_eq!(status, 200);
    assert!(body["result"]["content"].is_array());
}

#[test]
fn http_rejects_origins_outside_the_principal_allowlist() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let dir = tempdir().unwrap();
    let path = dir.path().join("credentials.json");
    credentials(
        &path,
        json!([principal(
            "integration-test",
            TOKEN,
            ORIGIN,
            &["search"],
            &["test"]
        )]),
    );
    let server = HttpServer::spawn(&sandbox, &path);
    let (status, _, _) = request(
        &server,
        Some(TOKEN),
        Some("https://attacker.example"),
        None,
        search_request(1),
    );
    assert_eq!(status, 403);
    let session = initialize(&server, TOKEN, Some(ORIGIN), 2);
    let (status, body, _) = request(
        &server,
        Some(TOKEN),
        Some(ORIGIN),
        Some(&session),
        search_request(3),
    );
    assert_eq!(status, 200);
    assert!(body["result"]["content"].is_array());
}

#[test]
fn http_denies_search_without_search_capability() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let dir = tempdir().unwrap();
    let path = dir.path().join("credentials.json");
    credentials(
        &path,
        json!([principal(
            "integration-test",
            TOKEN,
            ORIGIN,
            &["status"],
            &["test"]
        )]),
    );
    let server = HttpServer::spawn(&sandbox, &path);
    let session = initialize(&server, TOKEN, Some(ORIGIN), 1);
    let (status, body, _) = request(
        &server,
        Some(TOKEN),
        Some(ORIGIN),
        Some(&session),
        search_request(2),
    );
    assert_eq!(status, 200);
    assert_eq!(body["error"]["message"], "Capability denied");
}

#[test]
fn http_sessions_are_bound_to_their_authenticating_principal() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let dir = tempdir().unwrap();
    let path = dir.path().join("credentials.json");
    credentials(
        &path,
        json!([
            principal("first", TOKEN, ORIGIN, &["search"], &["test"]),
            principal("second", "other-secret", ORIGIN, &["search"], &["test"]),
        ]),
    );
    let server = HttpServer::spawn(&sandbox, &path);
    let session = initialize(&server, TOKEN, Some(ORIGIN), 10);
    let (status, _, _) = request(
        &server,
        Some("other-secret"),
        Some(ORIGIN),
        Some(&session),
        search_request(11),
    );
    assert_eq!(status, 404, "another principal cannot use the session");
    let (status, body, _) = request(
        &server,
        Some(TOKEN),
        Some(ORIGIN),
        Some(&session),
        search_request(12),
    );
    assert_eq!(status, 200);
    assert!(body["result"]["content"].is_array());
}

#[test]
fn http_sessions_reject_unknown_ids_and_delete_releases_them() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let dir = tempdir().unwrap();
    let path = dir.path().join("credentials.json");
    credentials(
        &path,
        json!([principal("first", TOKEN, ORIGIN, &["search"], &["test"])]),
    );
    let server = HttpServer::spawn(&sandbox, &path);
    let (status, _, _) = request(
        &server,
        Some(TOKEN),
        Some(ORIGIN),
        Some("unknown-session"),
        search_request(1),
    );
    assert_eq!(status, 404);
    let session = initialize(&server, TOKEN, Some(ORIGIN), 2);
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .build()
        .unwrap();
    let response = client
        .delete(server.url())
        .bearer_auth(TOKEN)
        .header("Origin", ORIGIN)
        .header("Mcp-Session-Id", &session)
        .send()
        .unwrap();
    assert!(response.status().is_success());
    let (status, _, _) = request(
        &server,
        Some(TOKEN),
        Some(ORIGIN),
        Some(&session),
        search_request(3),
    );
    assert_eq!(status, 404, "deleted session is no longer registered");
}

#[test]
fn http_session_capacity_rejects_extra_initialization() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let dir = tempdir().unwrap();
    let path = dir.path().join("credentials.json");
    credentials(
        &path,
        json!([principal("first", TOKEN, ORIGIN, &["search"], &["test"])]),
    );
    let server = HttpServer::spawn(&sandbox, &path);
    for id in 1..=1024 {
        let (status, _, session) = request(
            &server,
            Some(TOKEN),
            Some(ORIGIN),
            None,
            initialize_request(id),
        );
        assert_eq!(status, 200);
        assert!(session.is_some());
    }
    let (status, _, _) = request(
        &server,
        Some(TOKEN),
        Some(ORIGIN),
        None,
        initialize_request(1025),
    );
    assert_eq!(status, 503);
}

#[test]
fn http_allows_requests_without_origin() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let dir = tempdir().unwrap();
    let path = dir.path().join("credentials.json");
    credentials(
        &path,
        json!([principal(
            "integration-test",
            TOKEN,
            ORIGIN,
            &["search"],
            &["test"]
        )]),
    );
    let server = HttpServer::spawn(&sandbox, &path);
    let session = initialize(&server, TOKEN, None, 20);
    let (status, body, _) = request(
        &server,
        Some(TOKEN),
        None,
        Some(&session),
        search_request(21),
    );
    assert_eq!(status, 200);
    assert!(body["result"]["content"].is_array());
}

#[test]
fn http_ingest_enforces_capability_grants_origin_and_body_limit() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let dir = tempdir().unwrap();
    let path = dir.path().join("credentials.json");
    let granted = json!({"principal":"ingest","token":TOKEN,"capabilities":["ingest"],"collections":["test"],"ingest_grants":[{"namespace":"test-ns","source_id":"test-source"}],"origins":[ORIGIN]});
    let no_capability = json!({"principal":"no-capability","token":"no-ingest","capabilities":["search"],"collections":["test"],"ingest_grants":[{"namespace":"test-ns","source_id":"test-source"}],"origins":[ORIGIN]});
    credentials(&path, json!([granted, no_capability]));
    let server = HttpServer::spawn(&sandbox, &path);
    let event = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/http-event.jsonl"),
    )
    .unwrap();
    let post = |token: &str,
                origin: Option<&str>,
                collection: &str,
                namespace: &str,
                source_id: &str,
                records: &str| {
        reqwest::blocking::Client::builder().no_proxy().build().unwrap().post(format!("http://{}/api/v1/ingest", server.address))
            .bearer_auth(token).header("Content-Type", "application/json").json(&json!({"collection":collection,"namespace":namespace,"source_id":source_id,"records":records}))
            .headers(origin.map(|origin| [(reqwest::header::ORIGIN, origin.parse().unwrap())].into_iter().collect()).unwrap_or_default())
            .send().unwrap()
    };
    let response = post(
        TOKEN,
        Some(ORIGIN),
        "test",
        "test-ns",
        "test-source",
        &event,
    );
    assert_eq!(response.status(), 200);
    let body = response.json::<Value>().unwrap();
    assert_eq!(body["outcomes"][0]["outcome"], "Accepted");
    assert_eq!(
        body["event_storage"]["accepted_events_durable_in_archive"],
        true
    );
    assert_eq!(
        body["event_storage"]["event_search_scans_archive_directly"],
        true
    );
    assert_eq!(body["event_storage"]["event_search_scan_bounded"], true);
    assert_eq!(body["event_storage"]["separate_event_index"], false);
    assert!(body["event_storage"]["event_index_watermark"].is_null());
    let response = post(
        TOKEN,
        Some(ORIGIN),
        "test",
        "test-ns",
        "test-source",
        &event,
    );
    let duplicate = response.json::<Value>().unwrap();
    assert_eq!(duplicate["outcomes"][0]["outcome"], "Duplicate");
    assert!(body["outcomes"][0]["receipt"]["payload_hash"].is_string());
    assert_eq!(
        body["outcomes"][0]["receipt"],
        duplicate["outcomes"][0]["receipt"]
    );
    let mixed = format!("{}{}", event, "{}\n");
    let response = post(
        TOKEN,
        Some(ORIGIN),
        "test",
        "test-ns",
        "test-source",
        &mixed,
    );
    let outcomes = response.json::<Value>().unwrap();
    assert_eq!(outcomes["outcomes"][0]["outcome"], "Duplicate");
    assert!(outcomes["outcomes"][1]["outcome"].get("Rejected").is_some());
    assert!(outcomes["outcomes"][1]["receipt"].is_null());
    assert_eq!(
        post(
            TOKEN,
            Some(ORIGIN),
            "test",
            "other-ns",
            "test-source",
            &event
        )
        .status(),
        403
    );
    assert_eq!(
        post(
            TOKEN,
            Some(ORIGIN),
            "test",
            "test-ns",
            "other-source",
            &event
        )
        .status(),
        403
    );
    assert_eq!(
        post(
            TOKEN,
            Some(ORIGIN),
            "elsewhere",
            "test-ns",
            "test-source",
            &event
        )
        .status(),
        403
    );
    assert_eq!(
        post(
            "no-ingest",
            Some(ORIGIN),
            "test",
            "test-ns",
            "test-source",
            &event
        )
        .status(),
        403
    );
    assert_eq!(
        post(
            TOKEN,
            Some("https://attacker.example"),
            "test",
            "test-ns",
            "test-source",
            &event
        )
        .status(),
        403
    );
    assert_eq!(
        post(
            TOKEN,
            Some(ORIGIN),
            "test",
            "test-ns",
            "test-source",
            &"x".repeat(1024 * 1024 + 1)
        )
        .status(),
        413
    );
}
#[test]
fn http_ingest_reports_durable_partial_acceptance_and_idempotent_retry() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let dir = tempdir().unwrap();
    let path = dir.path().join("credentials.json");
    let granted = json!({"principal":"ingest","token":TOKEN,"capabilities":["ingest"],"collections":["test"],"ingest_grants":[{"namespace":"test-ns","source_id":"test-source"}],"origins":[ORIGIN]});
    credentials(&path, json!([granted]));
    let server = HttpServer::spawn(&sandbox, &path);
    let event = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/http-event.jsonl"),
    )
    .unwrap();
    let post = |records: &str| {
        reqwest::blocking::Client::builder().no_proxy().build().unwrap()
        .post(format!("http://{}/api/v1/ingest", server.address)).bearer_auth(TOKEN)
        .header("Content-Type", "application/json")
        .json(&json!({"collection":"test","namespace":"test-ns","source_id":"test-source","records":records}))
        .send().unwrap()
    };

    let incomplete_tail = format!("{}{{\"schema_version\":1", event);
    let response = post(&incomplete_tail);
    assert_eq!(response.status(), 200);
    let partial = response.json::<Value>().unwrap();
    assert_eq!(partial["complete"], false);
    assert_eq!(partial["outcomes"].as_array().unwrap().len(), 1);
    assert_eq!(partial["outcomes"][0]["outcome"], "Accepted");
    assert!(partial["outcomes"][0]["receipt"]["payload_hash"].is_string());
    assert!(partial["error"]
        .as_str()
        .unwrap()
        .contains("incomplete trailing JSONL record"));
    assert!(partial["outcomes"][0].get("stored_event").is_some());

    let retry = post(&event);
    assert_eq!(retry.status(), 200);
    let duplicate = retry.json::<Value>().unwrap();
    assert_eq!(duplicate["outcomes"][0]["outcome"], "Duplicate");
    assert_eq!(duplicate["last_contiguous_successful_delivery_line"], 1);
    let accepted_receipt = duplicate["outcomes"][0]["receipt"].clone();
    assert!(accepted_receipt["payload_hash"].is_string());

    let mut conflict: Value = serde_json::from_str(event.trim()).unwrap();
    conflict["content"]["value"] = json!("conflicting retained payload");
    let mut rejected: Value = conflict.clone();
    rejected["event_id"] = json!("event-rejected");
    rejected["schema_version"] = json!(2);
    let mixed = format!("{}\n{}\n{}\n{{}}\n", event.trim(), conflict, rejected);
    let response = post(&mixed);
    assert_eq!(response.status(), 200);
    let outcome_body = response.json::<Value>().unwrap();
    let outcomes = outcome_body["outcomes"].clone();
    assert_eq!(outcomes[0]["outcome"], "Duplicate");
    assert_eq!(outcomes[0]["receipt"], accepted_receipt);
    assert_eq!(outcomes[1]["outcome"], "Conflict");
    assert!(outcomes[1]["receipt"].is_null());
    assert!(outcomes[2]["outcome"].get("Rejected").is_some());
    assert!(outcomes[2]["receipt"].is_null());
    assert!(outcomes[3]["outcome"].get("Rejected").is_some());
    assert!(outcomes[3]["receipt"].is_null());

    let archive =
        recall::archive::EventArchive::open(sandbox.db_path().with_file_name("events.jsonl"))
            .unwrap();
    let retained = archive
        .get("test-ns", "test-source", "event-allowed", 1)
        .unwrap()
        .unwrap();
    assert_eq!(retained.content.value, "secret fixture evidence payload");
    archive
        .erase_event("test-ns", "test-source", "event-allowed")
        .unwrap();
    let suppressed = post(&event).json::<Value>().unwrap();
    let row = &suppressed["outcomes"][0];
    assert_eq!(row["outcome"], "Suppressed");
    assert_eq!(
        row["input_payload_hash"],
        recall::archive::payload_hash(
            &serde_json::from_str::<recall::contracts::EventV1>(event.trim()).unwrap()
        )
        .unwrap()
    );
    assert!(row["receipt"].is_null());
    assert!(row.get("stored_event").is_none());

    assert_eq!(partial["last_contiguous_successful_delivery_line"], 1);
    assert_eq!(duplicate["last_contiguous_successful_delivery_line"], 1);
    assert_eq!(suppressed["last_contiguous_successful_delivery_line"], 1);
    assert_eq!(outcome_body["last_contiguous_successful_delivery_line"], 1);
    assert_eq!(outcome_body["last_acknowledged_line"], 4);
    let rejected_then_duplicate = format!("{}\n{}\n", rejected, event.trim());
    let response = post(&rejected_then_duplicate).json::<Value>().unwrap();
    assert!(response["last_contiguous_successful_delivery_line"].is_null());
    assert_eq!(response["last_acknowledged_line"], 2);
    assert_eq!(response["outcomes"][1]["outcome"], "Suppressed");
}

#[test]
fn http_ingest_stops_before_unacknowledgeable_record_and_retries_in_order() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let dir = tempdir().unwrap();
    let path = dir.path().join("credentials.json");
    let mut granted = principal("ingest", TOKEN, ORIGIN, &["ingest"], &["test"]);
    granted["ingest_grants"] = json!([{"namespace":"test-ns","source_id":"test-source"}]);
    credentials(&path, json!([granted]));
    let server = HttpServer::spawn(&sandbox, &path);
    let template: Value =
        serde_json::from_slice(include_bytes!("fixtures/http-event.jsonl")).unwrap();
    let records = (0..7)
        .map(|i| {
            let mut event = template.clone();
            event["event_id"] = json!(format!("budget-event-{i}-{}", "x".repeat(90_000)));
            format!("{event}\n")
        })
        .collect::<String>();
    let post = |records: &str| {
        reqwest::blocking::Client::builder().no_proxy().build().unwrap()
        .post(format!("http://{}/api/v1/ingest", server.address)).bearer_auth(TOKEN)
        .header("Content-Type", "application/json")
        .json(&json!({"collection":"test","namespace":"test-ns","source_id":"test-source","records":records}))
        .send().unwrap()
    };
    let response = post(&records);
    assert_eq!(response.status(), 200);
    let body = response.json::<Value>().unwrap();
    assert_eq!(body["complete"], false);
    assert!(!body["outcomes"].as_array().unwrap().is_empty());
    let acked = body["last_acknowledged_line"].as_u64().unwrap() as usize;
    assert_eq!(body["outcomes"].as_array().unwrap().len(), acked);
    assert!(body["error"]
        .as_str()
        .unwrap()
        .contains(&format!("line {}", acked + 1)));
    let archive =
        recall::archive::EventArchive::open(sandbox.db_path().with_file_name("events.jsonl"))
            .unwrap();
    let unprocessed_id = format!("budget-event-{acked}-{}", "x".repeat(90_000));
    assert!(archive
        .get("test-ns", "test-source", &unprocessed_id, 1)
        .unwrap()
        .is_none());
    let suffix = records.lines().skip(acked).collect::<Vec<_>>().join("\n") + "\n";
    let retry = post(&suffix).json::<Value>().unwrap();
    assert_eq!(retry["outcomes"][0]["line"], 1);
    assert_eq!(retry["outcomes"][0]["outcome"], "Accepted");
}

#[test]
fn http_ingest_reserves_for_redaction_expansion_before_import() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let dir = tempdir().unwrap();
    let path = dir.path().join("credentials.json");
    let mut granted = principal("ingest", TOKEN, ORIGIN, &["ingest"], &["test"]);
    granted["ingest_grants"] = json!([{"namespace":"test-ns","source_id":"test-source"}]);
    granted["capture"] = json!({"policy":{"allowed_sources":["test"],"allowed_tools":["http-import"],"redacted_fields":["password"]},"tool":"http-import"});
    credentials(&path, json!([granted]));
    let server = HttpServer::spawn(&sandbox, &path);
    let mut event: Value =
        serde_json::from_slice(include_bytes!("fixtures/http-event.jsonl")).unwrap();
    event["event_id"] = json!("redaction-budget-event");
    event["content"]["value"] = json!({"password":"x".repeat(850_000)});
    let records = format!("{event}\n");
    let response = reqwest::blocking::Client::builder().no_proxy().build().unwrap()
        .post(format!("http://{}/api/v1/ingest", server.address)).bearer_auth(TOKEN)
        .header("Content-Type", "application/json")
        .json(&json!({"collection":"test","namespace":"test-ns","source_id":"test-source","records":records}))
        .send().unwrap();
    assert_eq!(response.status(), 200);
    let body = response.json::<Value>().unwrap();
    assert_eq!(body["complete"], true);
    assert_eq!(body["outcomes"][0]["outcome"], "Accepted");
    assert_eq!(
        body["outcomes"][0]["stored_event"]["content"]["value"]["password"],
        "[REDACTED]"
    );
}

#[test]
fn http_ingest_accepts_many_small_records_with_ordered_receipts() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let dir = tempdir().unwrap();
    let path = dir.path().join("credentials.json");
    let mut granted = principal("ingest", TOKEN, ORIGIN, &["ingest"], &["test"]);
    granted["ingest_grants"] = json!([{"namespace":"test-ns","source_id":"test-source"}]);
    credentials(&path, json!([granted]));
    let server = HttpServer::spawn(&sandbox, &path);
    let template: Value =
        serde_json::from_slice(include_bytes!("fixtures/http-event.jsonl")).unwrap();
    let records = (0..32)
        .map(|i| {
            let mut event = template.clone();
            event["event_id"] = json!(format!("small-event-{i}"));
            format!("{event}\n")
        })
        .collect::<String>();
    let response = reqwest::blocking::Client::builder().no_proxy().build().unwrap()
        .post(format!("http://{}/api/v1/ingest", server.address)).bearer_auth(TOKEN)
        .header("Content-Type", "application/json")
        .json(&json!({"collection":"test","namespace":"test-ns","source_id":"test-source","records":records}))
        .send().unwrap();
    assert_eq!(response.status(), 200);
    let body = response.json::<Value>().unwrap();
    assert_eq!(body["complete"], true);
    let outcomes = body["outcomes"].as_array().unwrap();
    assert_eq!(outcomes.len(), 32);
    for (index, outcome) in outcomes.iter().enumerate() {
        assert_eq!(outcome["line"], index + 1);
        assert_eq!(outcome["outcome"], "Accepted");
        assert_eq!(
            outcome["receipt"]["identity"][2],
            format!("small-event-{index}")
        );
    }
}
#[test]
fn http_ingest_capture_policy_denies_and_redacts_without_weakening_grants() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let dir = tempdir().unwrap();
    let path = dir.path().join("credentials.json");
    let mut configured = principal("ingest", TOKEN, ORIGIN, &["ingest"], &["test"]);
    configured["ingest_grants"] = json!([{"namespace":"test-ns","source_id":"test-source"}]);
    configured["capture"] = json!({"policy":{"allowed_sources":["test"],"allowed_tools":["http-import"],"redacted_fields":["password"]},"tool":"http-import"});
    credentials(&path, json!([configured]));
    let server = HttpServer::spawn(&sandbox, &path);
    let mut event: Value =
        serde_json::from_slice(include_bytes!("fixtures/http-event.jsonl")).unwrap();
    event["event_id"] = json!("capture-policy-event");
    event["content"]["value"] = json!({"password":"top-secret","public":"visible"});
    let records = format!("{}\n", event);
    let post = |namespace: &str, source: &str, records: &str| {
        reqwest::blocking::Client::builder().no_proxy().build().unwrap()
        .post(format!("http://{}/api/v1/ingest", server.address)).bearer_auth(TOKEN).header("Content-Type", "application/json")
        .json(&json!({"collection":"test","namespace":namespace,"source_id":source,"records":records})).send().unwrap()
    };
    assert_eq!(post("other-ns", "test-source", &records).status(), 403);
    assert_eq!(post("test-ns", "other-source", &records).status(), 403);
    let response = post("test-ns", "test-source", &records);
    assert_eq!(response.status(), 200);
    let archive =
        recall::archive::EventArchive::open(sandbox.db_path().with_file_name("events.jsonl"))
            .unwrap();
    let stored = archive
        .get("test-ns", "test-source", "capture-policy-event", 1)
        .unwrap()
        .unwrap();
    assert_eq!(stored.content.value["password"], "[REDACTED]");
    assert_eq!(stored.content.value["public"], "visible");
    assert!(stored
        .fidelity
        .redactions
        .as_ref()
        .unwrap()
        .iter()
        .any(|r| r.reason == "capture_policy:content.value.password"));
}
#[test]
fn http_search_and_status_are_scoped_to_each_principals_collections() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let other = tempdir().unwrap();
    write_fixture_vault(other.path());
    std::fs::write(
        other.path().join("alpha.md"),
        "# Alpha\n\nThe violet otter guards a private harbor.\n",
    )
    .unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(other.path())
        .args(["--name", "other"])
        .assert()
        .success();
    sandbox
        .cmd()
        .args(["index", "--collection", "other"])
        .assert()
        .success();
    let manifest = recall::manifest::Manifest::load(recall::manifest::Manifest::path_for_database(
        sandbox.db_path(),
    ))
    .unwrap();
    let other_id = &manifest
        .collections
        .iter()
        .find(|c| c.name == "other")
        .unwrap()
        .id;
    let archive =
        recall::archive::EventArchive::open(sandbox.home.path().join("events.jsonl")).unwrap();
    let mut event: Value =
        serde_json::from_slice(include_bytes!("fixtures/http-event.jsonl")).unwrap();
    event["scope"]["id"] = json!(other_id);
    event["times"]["ingested_at"] = json!("2026-12-02T11:00:00+01:00");
    archive
        .append(serde_json::from_value(event.clone()).unwrap())
        .unwrap();
    let managed = sandbox.home.path().join("managed").join(other_id);
    std::fs::create_dir_all(&managed).unwrap();
    std::fs::write(
        managed.join("state.json"),
        r#"{"memories":{},"requests":{},"pending_erasure":["private-memory-id"]}"#,
    )
    .unwrap();

    let creds = sandbox.home.path().join("credentials.json");
    credentials(
        &creds,
        json!([
            principal("reader", TOKEN, ORIGIN, &["search", "status"], &["test"]),
            principal(
                "other-reader",
                "other-token",
                ORIGIN,
                &["search", "status", "admin"],
                &["other"]
            ),
        ]),
    );
    let server = HttpServer::spawn(&sandbox, &creds);
    let test_session = initialize(&server, TOKEN, Some(ORIGIN), 400);
    let other_session = initialize(&server, "other-token", Some(ORIGIN), 410);

    let search = |token: &str, session: &str, id, query: &str, collection: Option<&str>| {
        let mut arguments = json!({"query":query});
        if let Some(collection) = collection {
            arguments["collection"] = json!(collection);
        }
        request(
            &server,
            Some(token),
            Some(ORIGIN),
            Some(session),
            json!({
                "jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"recall_search","arguments":arguments}
            }),
        )
    };
    let (status, test_results, _) = search(TOKEN, &test_session, 401, "violet otter", None);
    assert_eq!(status, 200);
    assert_eq!(
        test_results["result"]["structuredContent"]["results"]
            .as_array()
            .unwrap()
            .len(),
        0
    );
    let (status, other_results, _) =
        search("other-token", &other_session, 411, "violet otter", None);
    assert_eq!(status, 200);
    assert!(other_results["result"]["structuredContent"]["results"]
        .to_string()
        .contains("violet otter"));

    let status_call = |token: &str, session: &str, id| {
        request(
            &server,
            Some(token),
            Some(ORIGIN),
            Some(session),
            json!({
                "jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"recall_status","arguments":{}}
            }),
        )
    };
    let test_response = status_call(TOKEN, &test_session, 402).1;
    let other_response = status_call("other-token", &other_session, 412).1;
    assert!(test_response.get("error").is_none());
    assert!(other_response.get("error").is_none());
    assert_eq!(
        test_response["result"]["structuredContent"]["capabilities"],
        json!(["search", "status"])
    );
    assert_eq!(
        other_response["result"]["structuredContent"]["capabilities"],
        json!(["admin", "search", "status"])
    );
    assert_eq!(
        test_response["result"]["structuredContent"]["collections"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        test_response["result"]["structuredContent"]["collections"][0]["name"],
        "test"
    );
    assert_eq!(
        other_response["result"]["structuredContent"]["collections"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        other_response["result"]["structuredContent"]["collections"][0]["name"],
        "other"
    );
    assert_eq!(test_response["result"]["structuredContent"]["files"], 3);
    assert_eq!(other_response["result"]["structuredContent"]["files"], 3);
    assert_eq!(
        test_response["result"]["structuredContent"]["managed_erasure_pending"],
        false
    );
    assert_eq!(
        other_response["result"]["structuredContent"]["managed_erasure_pending"],
        true
    );
    assert!(!other_response.to_string().contains("private-memory-id"));
    assert!(managed.join("state.json").exists());
    std::fs::write(managed.join("state.json"), "invalid").unwrap();
    let broken = status_call("other-token", &other_session, 416).1;
    assert_eq!(
        broken["result"]["structuredContent"].get("managed_erasure_pending"),
        Some(&Value::Null)
    );
    assert_eq!(
        test_response["result"]["structuredContent"]["archive"],
        json!({"available":true,"source_count":0,"suppressed_payloads_retained":false,"latest_retained_ingested_at":null})
    );
    assert_eq!(
        other_response["result"]["structuredContent"]["archive"],
        json!({"available":true,"source_count":1,"suppressed_payloads_retained":false,"latest_retained_ingested_at":"2026-12-02T10:00:00Z"})
    );
    archive
        .suppress(
            event["namespace"].as_str().unwrap(),
            event["source_id"].as_str().unwrap(),
            event["event_id"].as_str().unwrap(),
        )
        .unwrap();
    for (token, session, id, expected) in [
        (TOKEN, &test_session, 414, false),
        ("other-token", &other_session, 415, true),
    ] {
        let response = status_call(token, session, id).1;
        let health = &response["result"]["structuredContent"]["archive"];
        assert_eq!(health["suppressed_payloads_retained"], expected);
        assert_eq!(health["latest_retained_ingested_at"], Value::Null);
    }
    let test_health = &test_response["result"]["structuredContent"]["collections"][0];
    assert_eq!(test_health["root_available"], true);
    assert_eq!(test_health["embedded_chunks"], 0);
    assert!(
        chrono::DateTime::parse_from_rfc3339(test_health["last_indexed"].as_str().unwrap()).is_ok()
    );
    std::fs::rename(other.path(), other.path().with_extension("offline")).unwrap();
    let offline = status_call("other-token", &other_session, 413).1;
    let health = &offline["result"]["structuredContent"]["collections"][0];
    assert_eq!(health["root_available"], false);
    assert_eq!(health["file_count"], 3);
    assert!(!offline.to_string().contains(other.path().to_str().unwrap()));
    std::fs::rename(other.path().with_extension("offline"), other.path()).unwrap();

    let (status, unauthorized, _) =
        search(TOKEN, &test_session, 403, "quick brown fox", Some("other"));
    assert_eq!(status, 200);
    assert!(unauthorized.get("error").is_some());
    assert!(!unauthorized.to_string().contains("violet otter"));
}

#[test]
fn http_event_reference_cannot_spoof_collection_ownership() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let other = tempdir().unwrap();
    write_fixture_vault(other.path());
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(other.path())
        .args(["--name", "other"])
        .assert()
        .success();
    sandbox
        .cmd()
        .args(["index", "--collection", "other"])
        .assert()
        .success();
    let input = sandbox.home.path().join("events.jsonl.input");
    std::fs::write(&input, include_bytes!("fixtures/http-event.jsonl")).unwrap();
    let granted = json!({"principal":"writer","token":"writer-token","capabilities":["ingest"],"collections":["test"],"ingest_grants":[{"namespace":"shared-ns","source_id":"shared-source"}],"origins":[ORIGIN]});
    let ingest_creds = sandbox.home.path().join("ingest-credentials.json");
    credentials(&ingest_creds, json!([granted]));
    let ingest_server = HttpServer::spawn(&sandbox, &ingest_creds);
    let response = reqwest::blocking::Client::builder().no_proxy().build().unwrap()
        .post(format!("http://{}/api/v1/ingest", ingest_server.address))
        .bearer_auth("writer-token").header("Content-Type", "application/json")
        .json(&json!({"collection":"test","namespace":"shared-ns","source_id":"shared-source","records":std::fs::read_to_string(&input).unwrap()}))
        .send().unwrap();
    assert_eq!(response.status(), 200);
    drop(ingest_server);

    let creds = sandbox.home.path().join("credentials.json");
    credentials(
        &creds,
        json!([principal("reader", TOKEN, ORIGIN, &["search"], &["other"]),]),
    );
    let server = HttpServer::spawn(&sandbox, &creds);
    let session = initialize(&server, TOKEN, Some(ORIGIN), 420);
    let spoof = json!({"jsonrpc":"2.0","id":421,"method":"tools/call","params":{"name":"recall_get","arguments":{
        "namespace":"shared-ns","source_id":"shared-source","event_id":"event-allowed","revision":1,"collection":"other"
    }}});
    let (status, response, _) = request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), spoof);
    assert_eq!(status, 200);
    assert_eq!(response["error"]["message"], "Evidence unavailable");
    assert!(!response
        .to_string()
        .contains("secret fixture evidence payload"));
}

#[test]
fn http_forget_event_requires_capability_and_erases_only_authorized_collection() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let other = tempdir().unwrap();
    write_fixture_vault(other.path());
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(other.path())
        .args(["--name", "other"])
        .assert()
        .success();
    sandbox
        .cmd()
        .args(["index", "--collection", "other"])
        .assert()
        .success();

    let input = sandbox.home.path().join("events.jsonl.input");
    let mut event: Value =
        serde_json::from_slice(&std::fs::read("tests/fixtures/http-event.jsonl").unwrap()).unwrap();
    let manifest_path = recall::manifest::Manifest::path_for_database(sandbox.db_path());
    let collection_id = recall::manifest::Manifest::load(&manifest_path)
        .unwrap()
        .collections
        .iter()
        .find(|c| c.name == "test")
        .unwrap()
        .id
        .clone();
    event["scope"]["id"] = json!(collection_id);
    let data = format!("{}\n", event);
    std::fs::write(&input, &data).unwrap();
    sandbox
        .cmd()
        .args([
            "ingest",
            "--source-id",
            "test-source",
            "--namespace",
            "test-ns",
            "--collection",
            "test",
        ])
        .arg(&input)
        .assert()
        .success();
    let other_id = recall::manifest::Manifest::load(&manifest_path)
        .unwrap()
        .collections
        .iter()
        .find(|c| c.name == "other")
        .unwrap()
        .id
        .clone();
    let mut other_event = event.clone();
    other_event["scope"]["id"] = json!(other_id);
    other_event["event_id"] = json!("event-other");
    other_event["source_id"] = json!("other-source");
    let other_input = sandbox.home.path().join("other-events.jsonl.input");
    std::fs::write(&other_input, format!("{}\n", other_event)).unwrap();
    sandbox
        .cmd()
        .args([
            "ingest",
            "--source-id",
            "other-source",
            "--namespace",
            "test-ns",
            "--collection",
            "other",
        ])
        .arg(&other_input)
        .assert()
        .success();

    let creds = sandbox.home.path().join("credentials.json");
    credentials(
        &creds,
        json!([
            principal("reader", TOKEN, ORIGIN, &["search"], &["test", "other"]),
            principal(
                "eraser",
                "erase-token",
                ORIGIN,
                &["search", "forget"],
                &["test"]
            ),
        ]),
    );
    let server = HttpServer::spawn(&sandbox, &creds);
    let session = initialize(&server, TOKEN, Some(ORIGIN), 810);
    let call = |id, token: &str, collection: &str, event_id: &str| {
        request(
            &server,
            Some(token),
            Some(ORIGIN),
            Some(&session),
            json!({
                "jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"recall_forget_event","arguments":{
                    "collection":collection,"namespace":"test-ns","source_id":"test-source","event_id":event_id
                }}
            }),
        )
    };

    let (_, tools, _) = request(
        &server,
        Some(TOKEN),
        Some(ORIGIN),
        Some(&session),
        json!({"jsonrpc":"2.0","id":811,"method":"tools/list"}),
    );
    let forget = tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "recall_forget_event")
        .unwrap();
    assert_eq!(
        forget["inputSchema"]["required"],
        json!(["collection", "namespace", "source_id", "event_id"])
    );

    let (_, denied, _) = call(812, TOKEN, "test", "event-allowed");
    assert!(
        denied.get("error").is_some(),
        "forget without capability must fail"
    );
    let eraser_session = initialize(&server, "erase-token", Some(ORIGIN), 813);
    let erase = |id, collection: &str, event_id: &str, revisions: Value| {
        request(
            &server,
            Some("erase-token"),
            Some(ORIGIN),
            Some(&eraser_session),
            json!({
                "jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"recall_forget_event","arguments":{
                    "collection":collection,"namespace":"test-ns","source_id":"test-source","event_id":event_id,"expected_revisions":revisions
                }}
            }),
        )
    };
    let (_, wrong_scope, _) = erase(814, "other", "event-allowed", json!([1]));
    assert_eq!(wrong_scope["error"]["message"], "Event unavailable");
    let (_, unknown, _) = erase(815, "test", "missing-event", json!([1]));
    assert_eq!(unknown["error"]["message"], "Event unavailable");
    let (_, empty, _) = erase(819, "test", "event-allowed", json!([]));
    assert_eq!(empty["error"]["code"], -32602);
    let (_, stale, _) = erase(820, "test", "event-allowed", json!([2]));
    assert!(stale.get("error").is_some());
    let (_, erased, _) = erase(816, "test", "event-allowed", json!([1]));
    assert_eq!(erased["result"]["structuredContent"]["erased"], true);

    let archive = sandbox.db_path().with_file_name("events.jsonl");
    drop(server);
    let reopened = recall::archive::EventArchive::open(&archive).unwrap();
    assert_eq!(
        reopened
            .append(serde_json::from_str(data.trim()).unwrap())
            .unwrap(),
        recall::archive::Outcome::Suppressed
    );
    drop(reopened);

    let restarted = HttpServer::spawn(&sandbox, &creds);
    let replay_session = initialize(&restarted, "erase-token", Some(ORIGIN), 817);
    let (_, replayed, _) = request(
        &restarted,
        Some("erase-token"),
        Some(ORIGIN),
        Some(&replay_session),
        json!({
            "jsonrpc":"2.0","id":818,"method":"tools/call","params":{"name":"recall_forget_event","arguments":{
                "collection":"test","namespace":"test-ns","source_id":"test-source","event_id":"event-allowed"
            }}
        }),
    );
    assert_eq!(replayed["result"]["structuredContent"]["erased"], true);
    let read = request(&restarted, Some("erase-token"), Some(ORIGIN), Some(&replay_session), json!({
        "jsonrpc":"2.0","id":819,"method":"tools/call","params":{"name":"recall_get","arguments":{
            "namespace":"test-ns","source_id":"test-source","event_id":"event-allowed","revision":1,"collection":"test"
        }}
    })).1;
    assert_eq!(read["error"]["message"], "Evidence unavailable");
}
#[test]
fn http_note_get_checks_revision_and_collection() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    let note = vault.path().join("identity.md");
    std::fs::write(&note, "start 🐈 end\n").unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "test"])
        .assert()
        .success();
    sandbox
        .cmd()
        .args(["index", "--collection", "test"])
        .assert()
        .success();
    let creds = sandbox.home.path().join("credentials.json");
    credentials(
        &creds,
        json!([
            principal("allowed", TOKEN, ORIGIN, &["search", "remember"], &["test"]),
            principal(
                "writer",
                "remember-only-token",
                ORIGIN,
                &["remember"],
                &["test"]
            )
        ]),
    );
    let server = HttpServer::spawn(&sandbox, &creds);
    let session = initialize(&server, TOKEN, Some(ORIGIN), 801);
    let search = request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), json!({"jsonrpc":"2.0","id":800,"method":"tools/call","params":{"name":"recall_search","arguments":{"query":"start","collection":"test"}}})).1;
    let hit = &search["result"]["structuredContent"]["results"][0];
    assert_eq!(hit["path"], "identity.md");
    let bounded = request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), json!({"jsonrpc":"2.0","id":810,"method":"tools/call","params":{"name":"recall_search","arguments":{"query":"start","collection":"test","max_bytes":128}}})).1;
    let payload = &bounded["result"]["structuredContent"];
    assert_eq!(payload["truncated"], true);
    assert_eq!(payload["results"], json!([]));
    assert!(payload.to_string().len() <= 128);
    for (id, field, value) in [
        (811, "collection", json!(true)),
        (812, "after", json!(42)),
        (813, "before", json!("")),
        (814, "after", json!("2025-02-29")),
    ] {
        let mut arguments = json!({"query":"start"});
        arguments[field] = value;
        let invalid = request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"recall_search","arguments":arguments}})).1;
        assert_eq!(
            invalid["error"]["code"], -32602,
            "{field} must not be silently ignored"
        );
    }
    let reversed = request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), json!({"jsonrpc":"2.0","id":815,"method":"tools/call","params":{"name":"recall_search","arguments":{"query":"start","after":"2025-02-03","before":"2025-02-02"}}})).1;
    assert_eq!(reversed["error"]["code"], -32602);
    let document_id = hit["id"].as_str().unwrap();
    let revision = hit["revision"].as_str().unwrap();
    let call = |id, collection: &str, cursor| {
        request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), json!({
        "jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"recall_note_get","arguments":{"collection":collection,"document_id":document_id,"revision":revision,"cursor":cursor}}
    })).1
    };
    let result = call(802, "test", 0);
    assert_eq!(
        result["result"]["structuredContent"]["content"],
        "start 🐈 end\n"
    );
    assert!(call(803, "other", 0).get("error").is_some());
    assert!(call(804, "test", 7).get("error").is_some());
    let writer_session = initialize(&server, "remember-only-token", Some(ORIGIN), 806);
    let remember = |token, session: &str, id, claim| {
        request(&server, Some(token), Some(ORIGIN), Some(session), json!({
            "jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"recall_remember","arguments":{
                "collection":"test","id":claim,"namespace":"project","content":"Start claim","idempotency_key":claim,
                "sources":[{"source":"note","document":{"document_id":document_id,"revision":revision}}]
            }}
        })).1
    };
    assert!(
        remember("remember-only-token", &writer_session, 807, "denied")
            .get("error")
            .is_some()
    );
    let remembered = remember(TOKEN, &session, 808, "accepted");
    assert_eq!(
        remembered["result"]["structuredContent"]["sources"][0]["document"]["revision"],
        revision
    );
    std::fs::write(&note, "changed").unwrap();
    assert!(call(805, "test", 0).get("error").is_some());
    let context = request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), json!({
        "jsonrpc":"2.0","id":809,"method":"tools/call","params":{"name":"recall_context","arguments":{"collection":"test"}}
    })).1;
    assert_eq!(
        context["result"]["structuredContent"]["results"][0]["source_revision_changed"],
        true
    );
}

#[test]
fn cancelled_memory_requests_hold_concurrency_slots_until_lock_released() {
    use std::os::fd::AsRawFd;
    use std::sync::{Arc, Barrier};
    unsafe extern "C" {
        fn flock(fd: i32, operation: i32) -> i32;
    }
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "test"])
        .assert()
        .success();
    let manifest = recall::manifest::Manifest::load(recall::manifest::Manifest::path_for_database(
        sandbox.db_path(),
    ))
    .unwrap();
    let root = sandbox
        .home
        .path()
        .join("managed")
        .join(&manifest.collections[0].id);
    let memory = recall::memory::MemoryStore::new(&root);
    memory
        .create(
            "locked",
            "fact",
            vec![],
            recall::memory::RecallNamespace {
                namespace: "test".into(),
                attributes: Default::default(),
            },
            "initial",
        )
        .unwrap();
    let creds = sandbox.home.path().join("credentials.json");
    credentials(
        &creds,
        json!([principal(
            "allowed",
            TOKEN,
            ORIGIN,
            &["search", "remember"],
            &["test"]
        )]),
    );
    for (batch, (name, arguments)) in [
        (
            "recall_remember",
            json!({"collection":"test","id":"new","content":"fact","namespace":"test","idempotency_key":"new"}),
        ),
        (
            "recall_memory_search",
            json!({"collection":"test","query":"fact"}),
        ),
        (
            "recall_memory_get",
            json!({"collection":"test","id":"locked"}),
        ),
    ].into_iter().enumerate() {
    let server = HttpServer::spawn(&sandbox, &creds);
    let session = initialize(&server, TOKEN, Some(ORIGIN), 3000);
        let lock = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(root.join(".lock"))
            .unwrap();
        assert_eq!(unsafe { flock(lock.as_raw_fd(), 2) }, 0);
        let barrier = Arc::new(Barrier::new(33));
        let mut workers = Vec::new();
        for id in 0..32 {
            let barrier = barrier.clone();
            let url = server.url();
            let session = session.clone();
            let arguments = arguments.clone();
            let request_id = 3100 + batch * 32 + id;
            workers.push(thread::spawn(move || {
                let client = reqwest::blocking::Client::builder().no_proxy().timeout(Duration::from_secs(2)).build().unwrap();
                barrier.wait();
                let response = client.post(url).bearer_auth(TOKEN).header("Origin", ORIGIN).header("Mcp-Session-Id", session).header("Accept", "application/json, text/event-stream").header("MCP-Protocol-Version", "2025-03-26")
                    .json(&json!({"jsonrpc":"2.0","id":request_id,"method":"tools/call","params":{"name":name,"arguments":arguments}})).send();
                response.and_then(|response| {
                    let status = response.status();
                    response.text().map(|body| (status, body))
                })
            }));
        }
        barrier.wait();
        for worker in workers {
            let response = worker.join().unwrap();
            assert!(
                response.is_err(),
                "{name} unexpectedly finished before lock release: {response:?}"
            );
        }
        let client = reqwest::blocking::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(2))
            .build()
            .unwrap();
        let response = client
            .post(format!("http://{}/api/v1/ingest", server.address))
            .bearer_auth(TOKEN)
            .send()
            .unwrap();
        assert_eq!(
            response.status(),
            503,
            "{name} released a slot while work was blocked"
        );
        assert_eq!(unsafe { flock(lock.as_raw_fd(), 8) }, 0);
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let response = client
                .post(format!("http://{}/api/v1/ingest", server.address))
                .bearer_auth(TOKEN)
                .send()
                .unwrap();
            if response.status() != 503 {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "{name} did not release its slots"
            );
            thread::sleep(Duration::from_millis(10));
        }
    }
}

#[test]
fn http_memory_get_is_collection_scoped_and_rejects_traversal() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "test"])
        .assert()
        .success();
    let manifest = recall::manifest::Manifest::load(recall::manifest::Manifest::path_for_database(
        sandbox.db_path(),
    ))
    .unwrap();
    let root = sandbox
        .home
        .path()
        .join("managed")
        .join(&manifest.collections[0].id);
    let memory_store = recall::memory::MemoryStore::new(&root);
    let memory = memory_store
        .create(
            "memory-1",
            "managed fact",
            vec![],
            recall::memory::RecallNamespace {
                namespace: "test".into(),
                attributes: Default::default(),
            },
            "create-key",
        )
        .unwrap();
    let prior_revision = memory.revision.clone();
    memory_store
        .update(
            "memory-1",
            &prior_revision,
            "updated fact",
            vec![],
            recall::memory::RecallNamespace {
                namespace: "test".into(),
                attributes: Default::default(),
            },
            "update-key",
        )
        .unwrap();
    let creds = sandbox.home.path().join("credentials.json");
    credentials(
        &creds,
        json!([
            principal("allowed", TOKEN, ORIGIN, &["search"], &["test"]),
            principal("denied", "denied-token", ORIGIN, &["search"], &["other"])
        ]),
    );
    let server = HttpServer::spawn(&sandbox, &creds);
    let session = initialize(&server, TOKEN, Some(ORIGIN), 900);
    let call = |id, token: &str, collection: &str, memory_id: &str, revision: Option<&str>| {
        let mut arguments = json!({"collection":collection,"id":memory_id});
        if let Some(revision) = revision {
            arguments["revision"] = json!(revision);
        }
        request(&server, Some(token), Some(ORIGIN), Some(&session), json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"recall_memory_get","arguments":arguments}})).1
    };
    let result = call(901, TOKEN, "test", "memory-1", None);
    assert_eq!(
        result["result"]["structuredContent"]["freshness"],
        "needs_review"
    );
    assert_eq!(
        result["result"]["structuredContent"]["content"],
        "updated fact"
    );
    let denied_session = initialize(&server, "denied-token", Some(ORIGIN), 906);
    assert!(request(&server, Some("denied-token"), Some(ORIGIN), Some(&denied_session), json!({"jsonrpc":"2.0","id":902,"method":"tools/call","params":{"name":"recall_memory_get","arguments":{"collection":"test","id":"memory-1"}}})).1.get("error").is_some());
    assert!(call(903, TOKEN, "../test", "memory-1", None)
        .get("error")
        .is_some());
    assert!(call(904, TOKEN, "test", "../memory-1", None)
        .get("error")
        .is_some());
    assert_eq!(
        call(905, TOKEN, "test", "memory-1", Some(&prior_revision))["result"]["structuredContent"]
            ["content"],
        "managed fact"
    );
}

#[test]
fn http_memory_search_discovers_only_authorized_content_without_paths() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "test"])
        .assert()
        .success();
    let creds = sandbox.home.path().join("credentials.json");
    credentials(
        &creds,
        json!([
            principal("writer", TOKEN, ORIGIN, &["remember", "search"], &["test"]),
            principal("denied", "denied-token", ORIGIN, &["search"], &["other"])
        ]),
    );
    let server = HttpServer::spawn(&sandbox, &creds);
    let session = initialize(&server, TOKEN, Some(ORIGIN), 1100);
    let created = request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), json!({"jsonrpc":"2.0","id":1101,"method":"tools/call","params":{"name":"recall_remember","arguments":{"collection":"test","id":"known-secret-id","content":"unique managed rediscoverable fact","namespace":"project","project":"work","environment":"test","branch":"main","claim_key":"decision","revision_author":"claimed-author","idempotency_key":"search-key"}}})).1;
    assert_eq!(
        created["result"]["structuredContent"]["content"],
        "unique managed rediscoverable fact"
    );
    assert_eq!(
        created["result"]["structuredContent"]["recall"]["attributes"]["revision_author"],
        "writer"
    );
    let alternative = request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), json!({"jsonrpc":"2.0","id":1105,"method":"tools/call","params":{"name":"recall_remember","arguments":{"collection":"test","id":"alternative","content":"Different decision","namespace":"project","project":"work","environment":"test","branch":"main","claim_key":"decision","idempotency_key":"alternative"}}})).1;
    assert_eq!(
        alternative["result"]["structuredContent"]["id"],
        "alternative"
    );
    let search = request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), json!({"jsonrpc":"2.0","id":1102,"method":"tools/call","params":{"name":"recall_memory_search","arguments":{"collection":"test","query":"rediscoverable"}}})).1;
    let result = &search["result"]["structuredContent"];
    assert_eq!(result["result_count"], 1);
    assert_eq!(
        result["results"][0]["content"],
        "unique managed rediscoverable fact"
    );
    let serialized = serde_json::to_string(result).unwrap();
    assert_eq!(result["results"][0]["id"], "known-secret-id");
    assert_eq!(
        result["results"][0]["recall"]["attributes"]["revision_author"],
        "writer"
    );
    assert_eq!(
        result["results"][0]["revision"],
        created["result"]["structuredContent"]["revision"]
    );
    assert_eq!(result["results"][0]["possible_claim_conflict"], true);
    assert_eq!(
        result["results"][0]["recall"]["attributes"]["project"],
        "work"
    );
    let wrong_scope = request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), json!({"jsonrpc":"2.0","id":1106,"method":"tools/call","params":{"name":"recall_remember","arguments":{"collection":"test","id":"known-secret-id","content":"Wrong branch","namespace":"project","project":"work","environment":"test","branch":"other","idempotency_key":"wrong-branch","expected_revision":result["results"][0]["revision"]}}})).1;
    assert!(wrong_scope.get("error").is_some());
    for (request_id, project, expected) in [(1107, "work", 2), (1108, "other", 0)] {
        let context = request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), json!({"jsonrpc":"2.0","id":request_id,"method":"tools/call","params":{"name":"recall_context","arguments":{"collection":"test","project":project}}})).1;
        assert_eq!(
            context["result"]["structuredContent"]["result_count"],
            expected
        );
    }
    assert!(!serialized.contains("managed/test"));
    let denied_session = initialize(&server, "denied-token", Some(ORIGIN), 1103);
    let denied = request(&server, Some("denied-token"), Some(ORIGIN), Some(&denied_session), json!({"jsonrpc":"2.0","id":1104,"method":"tools/call","params":{"name":"recall_memory_search","arguments":{"collection":"test","query":"rediscoverable"}}})).1;
    assert!(denied.get("error").is_some());
}

#[test]
fn http_memory_history_is_bounded_authorized_and_hides_storage_paths() {
    let sandbox = RecallSandbox::new();
    let first = tempdir().unwrap();
    let second = tempdir().unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(first.path())
        .args(["--name", "first"])
        .assert()
        .success();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(second.path())
        .args(["--name", "second"])
        .assert()
        .success();
    let manifest = recall::manifest::Manifest::load(recall::manifest::Manifest::path_for_database(
        sandbox.db_path(),
    ))
    .unwrap();
    let root = sandbox.home.path().join("managed").join(
        &manifest
            .collections
            .iter()
            .find(|item| item.name == "first")
            .unwrap()
            .id,
    );
    let memories = recall::memory::MemoryStore::new(&root);
    let memory = memories
        .create(
            "memory-1",
            "initial",
            vec![],
            recall::memory::RecallNamespace {
                namespace: "n".into(),
                attributes: Default::default(),
            },
            "create-key",
        )
        .unwrap();
    memories
        .update(
            "memory-1",
            &memory.revision,
            "updated",
            vec![],
            recall::memory::RecallNamespace {
                namespace: "n".into(),
                attributes: Default::default(),
            },
            "update-key",
        )
        .unwrap();
    let expected = memories.list_history("memory-1").unwrap();
    let creds = sandbox.home.path().join("credentials.json");
    credentials(
        &creds,
        json!([
            principal("reader", TOKEN, ORIGIN, &["search"], &["first"]),
            principal(
                "wrong-collection",
                "wrong-token",
                ORIGIN,
                &["search"],
                &["second"]
            ),
            principal(
                "forgetter",
                "forget-token",
                ORIGIN,
                &["search", "forget"],
                &["first"]
            ),
        ]),
    );
    let server = HttpServer::spawn(&sandbox, &creds);
    let session = initialize(&server, TOKEN, Some(ORIGIN), 1500);
    let call = |id,
                token: &str,
                session: &str,
                collection: &str,
                memory_id: &str,
                limit: Option<u64>| {
        let mut arguments = json!({"collection":collection,"id":memory_id});
        if let Some(limit) = limit {
            arguments["limit"] = json!(limit);
        }
        request(&server, Some(token), Some(ORIGIN), Some(session), json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"recall_memory_history","arguments":arguments}})).1
    };
    let listed = call(1501, TOKEN, &session, "first", "memory-1", None);
    let result = &listed["result"]["structuredContent"];
    assert_eq!(result["revisions"], json!(expected));
    assert_eq!(result["total_revisions"], expected.len());
    assert!(!serde_json::to_string(result)
        .unwrap()
        .contains(root.to_str().unwrap()));
    let bounded = call(1502, TOKEN, &session, "first", "memory-1", Some(1));
    assert_eq!(bounded["result"]["structuredContent"]["result_count"], 1);
    assert_eq!(
        bounded["result"]["structuredContent"]["truncated"],
        expected.len() > 1
    );
    assert_eq!(
        call(1503, TOKEN, &session, "first", "missing", None)["error"]["message"],
        "Memory unavailable"
    );
    assert_eq!(
        call(1504, TOKEN, &session, "first", "../memory-1", None)["error"]["message"],
        "Memory unavailable"
    );
    let wrong_session = initialize(&server, "wrong-token", Some(ORIGIN), 1505);
    assert_eq!(
        call(
            1506,
            "wrong-token",
            &wrong_session,
            "first",
            "memory-1",
            None
        )["error"]["message"],
        "Memory unavailable"
    );
    let forget_session = initialize(&server, "forget-token", Some(ORIGIN), 1507);
    let forgotten = request(&server, Some("forget-token"), Some(ORIGIN), Some(&forget_session), json!({"jsonrpc":"2.0","id":1508,"method":"tools/call","params":{"name":"recall_forget_memory","arguments":{"collection":"first","id":"memory-1"}}})).1;
    assert_eq!(forgotten["result"]["structuredContent"]["erased"], true);
    assert_eq!(
        call(1509, TOKEN, &session, "first", "memory-1", None)["error"]["message"],
        "Memory unavailable"
    );
}

#[test]
fn http_recall_context_is_bounded_authorized_and_path_free() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "test"])
        .assert()
        .success();
    let manifest = recall::manifest::Manifest::load(recall::manifest::Manifest::path_for_database(
        sandbox.db_path(),
    ))
    .unwrap();
    let root = sandbox
        .home
        .path()
        .join("managed")
        .join(&manifest.collections[0].id);
    let memories = recall::memory::MemoryStore::new(&root);
    for i in 0..3 {
        memories
            .create(
                &format!("memory-{i}"),
                &format!("bounded fact {i}"),
                vec![],
                recall::memory::RecallNamespace {
                    namespace: "test".into(),
                    attributes: Default::default(),
                },
                &format!("key-{i}"),
            )
            .unwrap();
    }
    memories.forget("memory-2").unwrap();
    let creds = sandbox.home.path().join("credentials.json");
    credentials(
        &creds,
        json!([
            principal("allowed", TOKEN, ORIGIN, &["search"], &["test"]),
            principal("no-search", "no-search-token", ORIGIN, &[], &["test"]),
            principal("denied", "denied-token", ORIGIN, &["search"], &["other"])
        ]),
    );
    let server = HttpServer::spawn(&sandbox, &creds);
    let session = initialize(&server, TOKEN, Some(ORIGIN), 1300);
    let call = |id, arguments| {
        request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"recall_context","arguments":arguments}})).1
    };
    let result = call(1301, json!({"collection":"test","limit":1}));
    let context = &result["result"]["structuredContent"];
    assert_eq!(context["result_count"], 1);
    assert_eq!(context["results"][0]["id"], "memory-0");
    assert_eq!(context["results"][0]["freshness"], "needs_review");
    assert!(context["results"][0]["revision"].as_str().is_some());
    assert_eq!(context["omissions"]["scan_bounds_exceeded"], false);
    assert_eq!(context["truncated"], true);
    let serialized = serde_json::to_string(context).unwrap();
    assert!(!serialized.contains("managed/"));
    assert!(!serialized.contains("memory-2"));
    let bytes_limited = call(1302, json!({"collection":"test","max_bytes":1}));
    assert_eq!(
        bytes_limited["result"]["structuredContent"]["result_count"],
        0
    );
    assert_eq!(
        bytes_limited["result"]["structuredContent"]["truncated"],
        true
    );
    let no_search = initialize(&server, "no-search-token", Some(ORIGIN), 1303);
    assert!(request(&server, Some("no-search-token"), Some(ORIGIN), Some(&no_search), json!({"jsonrpc":"2.0","id":1304,"method":"tools/call","params":{"name":"recall_context","arguments":{"collection":"test"}}})).1.get("error").is_some());
    let denied = initialize(&server, "denied-token", Some(ORIGIN), 1305);
    assert!(request(&server, Some("denied-token"), Some(ORIGIN), Some(&denied), json!({"jsonrpc":"2.0","id":1306,"method":"tools/call","params":{"name":"recall_context","arguments":{"collection":"test"}}})).1.get("error").is_some());
}

#[test]
fn http_recall_context_missing_managed_state_returns_empty_without_paths() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "test"])
        .assert()
        .success();
    let creds = sandbox.home.path().join("credentials.json");
    credentials(
        &creds,
        json!([principal("allowed", TOKEN, ORIGIN, &["search"], &["test"])]),
    );
    let server = HttpServer::spawn(&sandbox, &creds);
    let session = initialize(&server, TOKEN, Some(ORIGIN), 1310);
    let result = request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), json!({"jsonrpc":"2.0","id":1311,"method":"tools/call","params":{"name":"recall_context","arguments":{"collection":"test"}}})).1;
    assert_eq!(result["result"]["structuredContent"]["result_count"], 0);
    assert!(result["result"]["structuredContent"]["results"]
        .as_array()
        .unwrap()
        .is_empty());
    assert!(!serde_json::to_string(&result).unwrap().contains("managed/"));
}

#[test]
fn http_remember_requires_grant_and_supports_idempotent_revision_updates() {
    let sandbox = RecallSandbox::new();
    let first = tempdir().unwrap();
    let second = tempdir().unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(first.path())
        .args(["--name", "first"])
        .assert()
        .success();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(second.path())
        .args(["--name", "second"])
        .assert()
        .success();
    let creds = sandbox.home.path().join("credentials.json");
    credentials(
        &creds,
        json!([
            principal("writer", TOKEN, ORIGIN, &["remember"], &["first"]),
            principal(
                "no-grant",
                "no-grant-token",
                ORIGIN,
                &["search"],
                &["first"]
            )
        ]),
    );
    let server = HttpServer::spawn(&sandbox, &creds);
    let session = initialize(&server, TOKEN, Some(ORIGIN), 1000);
    let call = |id, extra: Value, collection: &str| {
        let mut arguments = json!({"collection":collection,"id":"fact-1","content":"first content","namespace":"project","idempotency_key":"create-key"});
        for (key, value) in extra.as_object().unwrap() {
            arguments[key] = value.clone();
        }
        request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"recall_remember","arguments":arguments}})).1
    };
    let plain = call(
        1009,
        json!({"id":"plain","content":"ordinary remembered fact","namespace":"project","idempotency_key":"plain-create","validity":{"until":"1901-01-01T00:00:00Z"}}),
        "first",
    );
    assert_eq!(
        plain["result"]["structuredContent"]["content"],
        "ordinary remembered fact"
    );
    assert_eq!(plain["result"]["structuredContent"]["sources"], json!([]));
    assert_eq!(
        plain["result"]["structuredContent"]["validity"]["until"],
        "1901-01-01T00:00:00Z"
    );
    let malformed = call(
        1011,
        json!({"id":"invalid","idempotency_key":"invalid","validity":{"until":"yesterday"}}),
        "first",
    );
    assert_eq!(malformed["error"]["code"], -32602);
    let source = json!([{"source":"note:note-1","locator":"rev-1"}]);
    let created = call(
        1001,
        json!({"sources":source,"idempotency_key":"create-key"}),
        "first",
    );
    let memory = &created["result"]["structuredContent"];
    assert_eq!(memory["freshness"], "needs_review");
    assert_eq!(memory["content"], "first content");
    assert_eq!(memory["sources"], source);
    let revision = memory["revision"].as_str().unwrap().to_owned();
    assert!(created["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("first content"));
    let typed = call(
        1010,
        json!({"id":"typed", "idempotency_key":"typed", "sources":[{"source":"session", "event":{"namespace":"n", "source_id":"s", "event_id":"e", "revision":1}}]}),
        "first",
    );
    assert!(
        typed.get("error").is_some() || typed["result"]["isError"] == true,
        "{typed}"
    );
    let unsupported = call(
        1012,
        json!({"id":"unsupported", "idempotency_key":"unsupported", "sources":[{"source":"note", "document_id":"note-id", "document_revision":"note-revision"}]}),
        "first",
    );
    assert_eq!(unsupported["error"]["code"], -32602);
    assert_eq!(
        call(1002, json!({"sources":source}), "first")["result"]["structuredContent"]["revision"],
        revision
    );
    let update_args = json!({"content":"updated content","expected_revision":revision,"idempotency_key":"update-key"});
    let updated = call(1003, update_args.clone(), "first");
    assert_eq!(
        updated["result"]["structuredContent"]["freshness"],
        "needs_review"
    );
    assert_eq!(
        updated["result"]["structuredContent"]["content"],
        "updated content"
    );
    assert_eq!(updated["result"]["structuredContent"]["sources"], source);
    let update_revision = updated["result"]["structuredContent"]["revision"]
        .as_str()
        .unwrap()
        .to_owned();
    let changed_sources = json!([{"source":"note:note-2","locator":"rev-2"}]);
    let later = call(
        1007,
        json!({"content":"later", "expected_revision":update_revision, "idempotency_key":"later-key", "sources":changed_sources}),
        "first",
    );
    assert_eq!(
        later["result"]["structuredContent"]["sources"],
        changed_sources
    );
    let retried = call(1008, update_args, "first");
    assert_eq!(
        retried["result"]["structuredContent"]["revision"],
        update_revision
    );
    assert_eq!(retried["result"]["structuredContent"]["sources"], source);
    let stale = call(
        1004,
        json!({"content":"stale","expected_revision":revision,"idempotency_key":"stale-key"}),
        "first",
    );
    assert!(stale.get("error").is_some());
    assert!(call(1005, json!({}), "second").get("error").is_some());
    let denied_session = initialize(&server, "no-grant-token", Some(ORIGIN), 1006);
    let denied = request(&server, Some("no-grant-token"), Some(ORIGIN), Some(&denied_session), json!({"jsonrpc":"2.0","id":1007,"method":"tools/call","params":{"name":"recall_remember","arguments":{"collection":"first","id":"x","content":"x","namespace":"n","idempotency_key":"k"}}})).1;
    assert!(denied.get("error").is_some());
}
#[test]
fn http_remember_event_citation_requires_search_and_forget_erases_derivative() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let input = sandbox.home.path().join("events.jsonl.input");
    std::fs::write(&input, include_bytes!("fixtures/http-event.jsonl")).unwrap();
    sandbox
        .cmd()
        .args([
            "ingest",
            "--source-id",
            "test-source",
            "--namespace",
            "test-ns",
            "--collection",
            "test",
        ])
        .arg(&input)
        .assert()
        .success();

    let credentials_path = sandbox.home.path().join("credentials.json");
    credentials(
        &credentials_path,
        json!([
            principal(
                "writer",
                TOKEN,
                ORIGIN,
                &["search", "remember", "forget"],
                &["test"]
            ),
            principal(
                "remember-only",
                "remember-token",
                ORIGIN,
                &["remember"],
                &["test"]
            ),
        ]),
    );
    let server = HttpServer::spawn(&sandbox, &credentials_path);
    let writer = initialize(&server, TOKEN, Some(ORIGIN), 2200);
    let call = |session: &str, token: &str, id: u64, name: &str, arguments: Value| {
        request(
            &server,
            Some(token),
            Some(ORIGIN),
            Some(session),
            json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":name,"arguments":arguments}}),
        )
        .1
    };
    let citation = json!([{"source":"session","locator":null,"event":{"namespace":"test-ns","source_id":"test-source","event_id":"event-allowed","revision":1}}]);
    let args = json!({"collection":"test","id":"event-derived-memory","content":"secret fixture evidence payload remembered","namespace":"project","idempotency_key":"create","sources":citation});
    let created = call(&writer, TOKEN, 2201, "recall_remember", args.clone());
    assert_eq!(created["result"]["structuredContent"]["sources"], citation);
    let revision = created["result"]["structuredContent"]["revision"]
        .as_str()
        .unwrap()
        .to_owned();
    let wrong_event_revision = call(
        &writer,
        TOKEN,
        2211,
        "recall_remember",
        json!({"collection":"test","id":"wrong-event-revision","content":"must not cite a different event revision","namespace":"project","idempotency_key":"wrong-event-revision","sources":[{"source":"session","event":{"namespace":"test-ns","source_id":"test-source","event_id":"event-allowed","revision":2}}]}),
    );
    assert!(
        wrong_event_revision.get("error").is_some()
            || wrong_event_revision["result"]["isError"] == true,
        "wrong event revision was accepted: {wrong_event_revision}"
    );

    let restricted = initialize(&server, "remember-token", Some(ORIGIN), 2209);
    let denied = call(
        &restricted,
        "remember-token",
        2210,
        "recall_remember",
        json!({"collection":"test","id":"restricted-live-event","content":"cannot cite while event is live","namespace":"project","idempotency_key":"restricted-live-event","sources":citation}),
    );
    assert!(
        denied.get("error").is_some() || denied["result"]["isError"] == true,
        "Remember-only principal cited a live event: {denied}"
    );
    let ordinary = call(
        &restricted,
        "remember-token",
        2212,
        "recall_remember",
        json!({"collection":"test","id":"remember-only-ordinary","content":"ordinary fact without event citation","namespace":"project","idempotency_key":"remember-only-ordinary"}),
    );
    assert_eq!(
        ordinary["result"]["structuredContent"]["content"],
        "ordinary fact without event citation"
    );

    let restricted_forget = call(
        &restricted,
        "remember-token",
        2213,
        "recall_withdraw",
        json!({"collection":"test","id":"event-derived-memory","expected_revision":revision,"reason":"withdrawn","idempotency_key":"restricted-withdraw"}),
    );
    assert!(
        restricted_forget.get("error").is_some() || restricted_forget["result"]["isError"] == true,
        "Remember-only principal withdrew a live event: {restricted_forget}"
    );

    let ordinary_forget = call(
        &restricted,
        "remember-token",
        2214,
        "recall_withdraw",
        json!({"collection":"test","id":"remember-only-ordinary","expected_revision":ordinary["result"]["structuredContent"]["revision"],"reason":"withdrawn","idempotency_key":"ordinary-withdraw"}),
    );
    assert_eq!(
        ordinary_forget["result"]["structuredContent"]["lifecycle"],
        "withdrawn"
    );
    let stale = call(
        &writer,
        TOKEN,
        2202,
        "recall_remember",
        json!({"collection":"test","id":"event-derived-memory","content":"stale update","namespace":"project","idempotency_key":"stale","expected_revision":"wrong-revision"}),
    );
    assert!(stale.get("error").is_some() || stale["result"]["isError"] == true);

    let update = json!({"collection":"test","id":"event-derived-memory","content":"updated event-derived memory","namespace":"project","idempotency_key":"update","expected_revision":revision});
    let updated = call(&writer, TOKEN, 2203, "recall_remember", update.clone());
    let updated_revision = updated["result"]["structuredContent"]["revision"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_ne!(updated_revision, revision);
    assert_eq!(updated["result"]["structuredContent"]["sources"], citation);
    let retried = call(&writer, TOKEN, 2204, "recall_remember", update);
    assert_eq!(
        retried["result"]["structuredContent"]["revision"],
        updated_revision
    );

    let forget = call(
        &writer,
        TOKEN,
        2205,
        "recall_forget_event",
        json!({"collection":"test","namespace":"test-ns","source_id":"test-source","event_id":"event-allowed"}),
    );
    assert_eq!(forget["result"]["structuredContent"]["erased"], true);
    let history = call(
        &writer,
        TOKEN,
        2206,
        "recall_memory_history",
        json!({"collection":"test","id":"event-derived-memory"}),
    );
    assert_eq!(history["error"]["message"], "Memory unavailable");
    let current = call(
        &writer,
        TOKEN,
        2207,
        "recall_memory_search",
        json!({"collection":"test","query":"updated event-derived memory"}),
    );
    assert_eq!(current["result"]["structuredContent"]["result_count"], 0);
    let replay = call(
        &writer,
        TOKEN,
        2208,
        "recall_get",
        json!({"collection":"test","namespace":"test-ns","source_id":"test-source","event_id":"event-allowed","revision":1}),
    );
    assert_eq!(replay["error"]["message"], "Evidence unavailable");

    let replay = call(
        &writer,
        TOKEN,
        2208,
        "recall_get",
        json!({"collection":"test","namespace":"test-ns","source_id":"test-source","event_id":"event-allowed","revision":1}),
    );
    assert_eq!(replay["error"]["message"], "Evidence unavailable");
}

#[test]
fn http_managed_memory_identity_survives_reindex_but_not_name_reuse() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "test"])
        .assert()
        .success();
    let manifest_path = recall::manifest::Manifest::path_for_database(sandbox.db_path());
    let first_id = recall::manifest::Manifest::load(&manifest_path)
        .unwrap()
        .collections[0]
        .id
        .clone();
    let first_root = sandbox.home.path().join("managed").join(&first_id);
    recall::memory::MemoryStore::new(&first_root)
        .create(
            "secret",
            "old private memory",
            vec![],
            recall::memory::RecallNamespace {
                namespace: "n".into(),
                attributes: Default::default(),
            },
            "old-key",
        )
        .unwrap();
    sandbox
        .cmd()
        .args(["index", "--collection", "test"])
        .assert()
        .success();
    assert_eq!(
        recall::manifest::Manifest::load(&manifest_path)
            .unwrap()
            .collections[0]
            .id,
        first_id
    );
    sandbox
        .cmd()
        .args(["collection", "remove", "test"])
        .assert()
        .success();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "test"])
        .assert()
        .success();
    let new_id = recall::manifest::Manifest::load(&manifest_path)
        .unwrap()
        .collections[0]
        .id
        .clone();
    assert_ne!(new_id, first_id);
    assert!(first_root.exists());
    let creds = sandbox.home.path().join("credentials.json");
    credentials(
        &creds,
        json!([principal(
            "writer",
            TOKEN,
            ORIGIN,
            &["remember", "search"],
            &["test"]
        )]),
    );
    let server = HttpServer::spawn(&sandbox, &creds);
    let session = initialize(&server, TOKEN, Some(ORIGIN), 1200);
    let get = request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), json!({"jsonrpc":"2.0","id":1201,"method":"tools/call","params":{"name":"recall_memory_get","arguments":{"collection":"test","id":"secret"}}})).1;
    assert!(get.get("error").is_some());
    let search = request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), json!({"jsonrpc":"2.0","id":1202,"method":"tools/call","params":{"name":"recall_memory_search","arguments":{"collection":"test","query":"private"}}})).1;
    assert_eq!(search["result"]["structuredContent"]["result_count"], 0);
}
#[test]
fn http_event_archive_isolated_after_collection_name_reuse() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "test"])
        .assert()
        .success();
    let input = sandbox.home.path().join("event-input.jsonl");
    std::fs::write(
        &input,
        std::fs::read("tests/fixtures/http-event.jsonl").unwrap(),
    )
    .unwrap();
    sandbox
        .cmd()
        .args([
            "ingest",
            "--source-id",
            "test-source",
            "--namespace",
            "test-ns",
            "--collection",
            "test",
        ])
        .arg(&input)
        .assert()
        .success();
    sandbox
        .cmd()
        .args(["collection", "remove", "test"])
        .assert()
        .success();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "test"])
        .assert()
        .success();
    let creds = sandbox.home.path().join("credentials.json");
    credentials(
        &creds,
        json!([principal("reader", TOKEN, ORIGIN, &["search"], &["test"])]),
    );
    let server = HttpServer::spawn(&sandbox, &creds);
    let session = initialize(&server, TOKEN, Some(ORIGIN), 1230);
    let call = |id, name: &str, args: Value| {
        request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":name,"arguments":args}})).1
    };
    let search = call(
        1231,
        "recall_event_search",
        json!({"collection":"test","query":"quick"}),
    );
    assert_eq!(search["result"]["structuredContent"]["result_count"], 0);
    let sessions = call(1232, "recall_sessions", json!({"collection":"test"}));
    assert_eq!(sessions["result"]["structuredContent"]["result_count"], 0);
    let event = call(
        1233,
        "recall_get",
        json!({"collection":"test","namespace":"test-ns","source_id":"test-source","event_id":"event-allowed","revision":1}),
    );
    assert_eq!(event["error"]["message"], "Evidence unavailable");
}

#[test]
fn http_forget_memory_requires_grant_and_erases_managed_history() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "test"])
        .assert()
        .success();
    let manifest = recall::manifest::Manifest::load(recall::manifest::Manifest::path_for_database(
        sandbox.db_path(),
    ))
    .unwrap();
    let root = sandbox
        .home
        .path()
        .join("managed")
        .join(&manifest.collections[0].id);
    let memories = recall::memory::MemoryStore::new(&root);
    let memory = memories
        .create(
            "erase-me",
            "unique forgettable fact",
            vec![],
            recall::memory::RecallNamespace {
                namespace: "n".into(),
                attributes: Default::default(),
            },
            "create-key",
        )
        .unwrap();
    let prior_revision = memory.revision.clone();
    let current = memories
        .update(
            "erase-me",
            &prior_revision,
            "revised forgettable fact",
            vec![],
            recall::memory::RecallNamespace {
                namespace: "n".into(),
                attributes: Default::default(),
            },
            "update-key",
        )
        .unwrap();
    let creds = sandbox.home.path().join("credentials.json");
    credentials(
        &creds,
        json!([
            principal("eraser", TOKEN, ORIGIN, &["search", "forget"], &["test"]),
            principal("reader", "reader-token", ORIGIN, &["search"], &["test"]),
            principal(
                "wrong-collection",
                "wrong-token",
                ORIGIN,
                &["forget"],
                &["other"]
            ),
        ]),
    );
    let server = HttpServer::spawn(&sandbox, &creds);
    let session = initialize(&server, TOKEN, Some(ORIGIN), 1400);
    let call = |id, token: &str, session: &str, name: &str, arguments: Value| {
        request(&server, Some(token), Some(ORIGIN), Some(session), json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":name,"arguments":arguments}})).1
    };
    let no_grant_session = initialize(&server, "reader-token", Some(ORIGIN), 1401);
    assert!(call(
        1402,
        "reader-token",
        &no_grant_session,
        "recall_forget_memory",
        json!({"collection":"test","id":"erase-me"})
    )
    .get("error")
    .is_some());
    let wrong_session = initialize(&server, "wrong-token", Some(ORIGIN), 1403);
    assert_eq!(
        call(
            1404,
            "wrong-token",
            &wrong_session,
            "recall_forget_memory",
            json!({"collection":"test","id":"erase-me"})
        )["error"]["message"],
        "Memory unavailable"
    );
    let (_, tools, _) = request(
        &server,
        Some(TOKEN),
        Some(ORIGIN),
        Some(&session),
        json!({"jsonrpc":"2.0","id":1405,"method":"tools/list"}),
    );
    let tool = tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "recall_forget_memory")
        .unwrap();
    assert_eq!(tool["inputSchema"]["required"], json!(["collection", "id"]));
    let stale = call(
        1407,
        TOKEN,
        &session,
        "recall_forget_memory",
        json!({"collection":"test","id":"erase-me","expected_revision":prior_revision}),
    );
    assert!(stale.get("error").is_some());
    assert_eq!(memories.read("erase-me").unwrap(), current);
    let erased = call(
        1406,
        TOKEN,
        &session,
        "recall_forget_memory",
        json!({"collection":"test","id":"erase-me","expected_revision":current.revision}),
    );
    assert_eq!(erased["result"]["structuredContent"]["erased"], true);
    assert_eq!(
        erased["result"]["structuredContent"]["scope"],
        "managed memory and its revision history"
    );
    assert_eq!(
        erased["result"]["structuredContent"]["exported_copies_and_derivatives"],
        "not erased"
    );
    assert!(!root.join("erase-me.md").exists());
    assert!(!root
        .join("history")
        .join("erase-me")
        .join(format!("{prior_revision}.md"))
        .exists());
    let search = call(
        1407,
        TOKEN,
        &session,
        "recall_memory_search",
        json!({"collection":"test","query":"forgettable fact"}),
    );
    assert_eq!(search["result"]["structuredContent"]["result_count"], 0);
    assert_eq!(
        call(
            1408,
            TOKEN,
            &session,
            "recall_memory_get",
            json!({"collection":"test","id":"erase-me"})
        )["error"]["message"],
        "Memory unavailable"
    );
    let replay = call(
        1409,
        TOKEN,
        &session,
        "recall_forget_memory",
        json!({"collection":"test","id":"erase-me"}),
    );
    assert!(
        replay.get("result").is_some(),
        "forget retries are idempotent"
    );
    let retry = memories.create(
        "erase-me",
        "new fact",
        vec![],
        recall::memory::RecallNamespace {
            namespace: "n".into(),
            attributes: Default::default(),
        },
        "create-key",
    );
    assert!(matches!(retry, Err(recall::memory::MemoryError::Forgotten)));
}

#[test]
fn http_withdraw_requires_remember_and_preserves_history_but_hides_current() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let credentials_path = sandbox.home.path().join("credentials.json");
    credentials(
        &credentials_path,
        json!([
            principal("writer", TOKEN, ORIGIN, &["search", "remember"], &["test"]),
            principal("reader", "reader-token", ORIGIN, &["search"], &["test"]),
        ]),
    );
    let server = HttpServer::spawn(&sandbox, &credentials_path);
    let writer = initialize(&server, TOKEN, Some(ORIGIN), 1);
    let call = |session: &str, id: u64, name: &str, args: Value, token: &str| {
        request(
            &server,
            Some(token),
            Some(ORIGIN),
            Some(session),
            json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":name,"arguments":args}}),
        )
    };
    let created = call(&writer, 2, "recall_remember", json!({"collection":"test","id":"memory-withdraw","content":"obsolete kestrel policy","namespace":"project","idempotency_key":"create"}), TOKEN).1;
    let revision = created["result"]["structuredContent"]["revision"]
        .as_str()
        .unwrap()
        .to_owned();
    let reader = initialize(&server, "reader-token", Some(ORIGIN), 3);
    let replacement = call(&writer, 10, "recall_remember", json!({"collection":"test","id":"replacement","content":"new kestrel policy","namespace":"project","idempotency_key":"replacement-create"}), TOKEN).1;
    let target = json!({"id":"replacement","revision":replacement["result"]["structuredContent"]["revision"]});
    let withdrawal = json!({"collection":"test","id":"memory-withdraw","expected_revision":revision,"reason":"superseded","idempotency_key":"withdraw","replacement":target});
    let denied = call(
        &reader,
        4,
        "recall_withdraw",
        withdrawal.clone(),
        "reader-token",
    )
    .1;
    assert!(denied.get("error").is_some());
    let stale = call(&writer, 5, "recall_withdraw", json!({"collection":"test","id":"memory-withdraw","expected_revision":"stale","reason":"superseded","idempotency_key":"withdraw-stale"}), TOKEN).1;
    assert!(stale.get("error").is_some());
    let withdrawn = call(&writer, 6, "recall_withdraw", withdrawal, TOKEN).1;
    let withdrawn_value = &withdrawn["result"]["structuredContent"];
    assert_eq!(withdrawn_value["lifecycle"], "superseded");
    assert_eq!(withdrawn_value["replaced_by"], target);
    let withdrawn_revision = withdrawn_value["revision"].as_str().unwrap();
    assert_ne!(withdrawn_revision, revision);
    let history = call(
        &writer,
        7,
        "recall_memory_history",
        json!({"collection":"test","id":"memory-withdraw"}),
        TOKEN,
    )
    .1;
    let history_value = &history["result"]["structuredContent"];
    assert_eq!(history_value["total_revisions"], 1);
    assert!(history_value["revisions"]
        .as_array()
        .unwrap()
        .iter()
        .any(|value| value == &json!(revision)));
    let current = call(
        &writer,
        8,
        "recall_memory_search",
        json!({"collection":"test","query":"obsolete kestrel policy"}),
        TOKEN,
    )
    .1;
    assert_eq!(current["result"]["structuredContent"]["result_count"], 0);
    let history_search = call(
        &reader,
        9,
        "recall_memory_search",
        json!({"collection":"test","query":"obsolete kestrel policy","view":"history"}),
        "reader-token",
    )
    .1;
    let results = history_search["result"]["structuredContent"]["results"]
        .as_array()
        .unwrap();
    assert_eq!(results.len(), 2);
    assert!(results.iter().all(|result| result["historical"] == true));
    let prior = results
        .iter()
        .find(|result| result["revision"] == revision)
        .unwrap();
    assert_eq!(prior["superseded_by_revision"], withdrawn_revision);
    assert!(results
        .iter()
        .any(|result| result["revision"] == withdrawn_revision
            && result["lifecycle"] == "superseded"
            && result["replaced_by"] == target));
}

#[test]
fn http_remote_capture_delivers_redacted_events_and_retries_pending_spool() {
    let server_sandbox = RecallSandbox::new();
    let dir = tempdir().unwrap();
    let _vault = indexed_sandbox(&server_sandbox);
    let credentials_path = dir.path().join("credentials.json");
    let mut configured = principal("capture", TOKEN, ORIGIN, &["ingest"], &["test"]);
    configured["ingest_grants"] = json!([{"namespace":"test-ns","source_id":"test-source"}]);
    configured["capture"] = json!({"policy":{"allowed_sources":["test"],"allowed_tools":["http-import"],"redacted_fields":["password"]},"tool":"http-import"});
    credentials(&credentials_path, json!([configured]));
    let server = HttpServer::spawn(&server_sandbox, &credentials_path);
    let client = RecallSandbox::new();
    let client_dir = tempdir().unwrap();
    let event_path = client_dir.path().join("event.jsonl");
    let policy_path = client_dir.path().join("policy.json");
    let token_path = client_dir.path().join("token");
    let spool_path = client_dir.path().join("capture.spool");
    let mut event: Value =
        serde_json::from_slice(include_bytes!("fixtures/http-event.jsonl")).unwrap();
    event["event_id"] = json!("remote-capture-event");
    event["content"]["value"] = json!({"password":"private-value","public":"retained"});
    std::fs::write(&event_path, format!("{}\n", event)).unwrap();
    std::fs::write(&policy_path, r#"{"allowed_sources":["test"],"allowed_tools":["http-import"],"redacted_fields":["password"]}"#).unwrap();
    std::fs::write(&token_path, "wrong-token").unwrap();
    std::fs::set_permissions(&token_path, std::fs::Permissions::from_mode(0o600)).unwrap();

    let capture = |token_file: &Path, url: &str| {
        client
            .cmd()
            .args([
                "capture",
                "--source-id",
                "test-source",
                "--namespace",
                "test-ns",
                "--collection",
                "test",
                "--tool",
                "http-import",
                "--policy",
            ])
            .arg(&policy_path)
            .args(["--spool"])
            .arg(&spool_path)
            .args([
                "--remote-url",
                url.strip_suffix("/mcp").unwrap_or(url),
                "--token-file",
            ])
            .arg(token_file)
            .arg(&event_path)
            .output()
            .unwrap()
    };
    let denied = capture(&token_path, &server.url());
    assert!(
        !denied.status.success(),
        "unauthorized remote delivery leaves the event queued"
    );
    let pending = recall::collector::CollectorSpool::inspect_read_only(&spool_path)
        .unwrap()
        .unwrap();
    assert_eq!(pending.0, 1);

    std::fs::write(&token_path, TOKEN).unwrap();
    let delivered = capture(&token_path, &server.url());
    assert!(
        delivered.status.success(),
        "{}",
        String::from_utf8_lossy(&delivered.stderr)
    );
    let report: Value = serde_json::from_slice(&delivered.stdout).unwrap();
    assert_eq!(report["accepted"], 1);
    assert_eq!(report["pending"], 0);
    assert_eq!(
        recall::collector::CollectorSpool::inspect_read_only(&spool_path)
            .unwrap()
            .unwrap()
            .0,
        0
    );

    let repeated = capture(&token_path, &server.url());
    assert!(
        repeated.status.success(),
        "{}",
        String::from_utf8_lossy(&repeated.stderr)
    );
    let report: Value = serde_json::from_slice(&repeated.stdout).unwrap();
    assert_eq!(report["duplicate"], 1);
    assert_eq!(report["pending"], 0);

    let archive = recall::archive::EventArchive::open(
        server_sandbox.db_path().with_file_name("events.jsonl"),
    )
    .unwrap();
    let stored = archive
        .get("test-ns", "test-source", "remote-capture-event", 1)
        .unwrap()
        .unwrap();
    let manifest = recall::manifest::Manifest::load(recall::manifest::Manifest::path_for_database(
        server_sandbox.db_path(),
    ))
    .unwrap();
    let collection_id = manifest
        .collections
        .iter()
        .find(|collection| collection.name == "test")
        .unwrap()
        .id
        .clone();
    assert_eq!(stored.scope.extensions["id"], collection_id);
    assert_eq!(stored.content.value["password"], "[REDACTED]");
    assert_eq!(stored.content.value["public"], "retained");
    assert!(stored
        .fidelity
        .redactions
        .as_ref()
        .unwrap()
        .iter()
        .any(|r| r.reason == "capture_policy:content.value.password"));
    archive
        .erase_event("test-ns", "test-source", "remote-capture-event")
        .unwrap();
    let suppressed = capture(&token_path, &server.url());
    assert!(
        suppressed.status.success(),
        "{}",
        String::from_utf8_lossy(&suppressed.stderr)
    );
    let report: Value = serde_json::from_slice(&suppressed.stdout).unwrap();
    assert_eq!(report["pending"], 0);
    assert_eq!(report["delivery"][0]["outcome"], "suppressed");
    assert_eq!(
        recall::collector::CollectorSpool::inspect_read_only(&spool_path)
            .unwrap()
            .unwrap()
            .0,
        0
    );
    assert!(
        !std::fs::read_to_string(&spool_path)
            .unwrap()
            .contains("retained"),
        "suppressed payload must not remain in spool log"
    );
    assert!(
        !client.db_path().exists(),
        "remote mode does not require a local database"
    );
}

#[test]
fn http_session_summary_is_collection_scoped_and_marks_partial_counts() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let other = tempdir().unwrap();
    write_fixture_vault(other.path());
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(other.path())
        .args(["--name", "other"])
        .assert()
        .success();
    sandbox
        .cmd()
        .args(["index", "--collection", "other"])
        .assert()
        .success();
    let input = sandbox.home.path().join("events.jsonl.input");
    let mut data = std::fs::read_to_string("tests/fixtures/http-event.jsonl").unwrap();
    data = data.replace("event-allowed", "event-test");
    std::fs::write(&input, &data).unwrap();
    sandbox
        .cmd()
        .args([
            "ingest",
            "--namespace",
            "test-ns",
            "--source-id",
            "test-source",
            "--collection",
            "test",
        ])
        .arg(&input)
        .assert()
        .success();
    let alternate = data
        .replace("event-test", "event-alternate")
        .replace("test-source", "alternate-source")
        .replace(
            "\"session_id\":null",
            "\"session_id\":\"alternate-session\"",
        );
    std::fs::write(&input, alternate).unwrap();
    sandbox
        .cmd()
        .args([
            "ingest",
            "--namespace",
            "test-ns",
            "--source-id",
            "alternate-source",
            "--collection",
            "test",
        ])
        .arg(&input)
        .assert()
        .success();
    let other_data = data
        .replace("event-test", "event-other")
        .replace("test-source", "other-source")
        .replace("\"id\":\"test\"", "\"id\":\"other\"");
    std::fs::write(&input, other_data).unwrap();
    sandbox
        .cmd()
        .args([
            "ingest",
            "--namespace",
            "test-ns",
            "--source-id",
            "other-source",
            "--collection",
            "other",
        ])
        .arg(&input)
        .assert()
        .success();
    let creds = sandbox.home.path().join("credentials.json");
    credentials(
        &creds,
        json!([principal("reader", TOKEN, ORIGIN, &["search"], &["test"])]),
    );
    let server = HttpServer::spawn(&sandbox, &creds);
    let session = initialize(&server, TOKEN, Some(ORIGIN), 996);
    let body = json!({"jsonrpc":"2.0","id":997,"method":"tools/call","params":{"name":"recall_session_summary","arguments":{"collection":"test","namespace":"test-ns","source_id":"test-source"}}});
    let (status, response, _) = request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), body);
    assert_eq!(status, 200);
    let summary = &response["result"]["structuredContent"];
    assert_eq!(summary["historical"], true);
    assert_eq!(summary["counts_partial"], false);
    assert_eq!(summary["truncated"], false);
    assert!(summary["sessions"]
        .as_array()
        .unwrap()
        .iter()
        .all(|item| item["source_id"] == "test-source"));
    assert!(!summary.to_string().contains("event-test"));
    let filtered = json!({"jsonrpc":"2.0","id":999,"method":"tools/call","params":{"name":"recall_session_summary","arguments":{"collection":"test","source_id":"alternate-source"}}});
    let (_, response, _) = request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), filtered);
    assert_eq!(
        response["result"]["structuredContent"]["sessions"][0]["session_id"],
        "alternate-session"
    );
    let date_filtered = json!({"jsonrpc":"2.0","id":1000,"method":"tools/call","params":{"name":"recall_session_summary","arguments":{"collection":"test","after":"2026-12-01T00:00:00Z"}}});
    let (_, response, _) = request(
        &server,
        Some(TOKEN),
        Some(ORIGIN),
        Some(&session),
        date_filtered,
    );
    assert_eq!(response["result"]["structuredContent"]["session_count"], 0);
    let invalid_bound = json!({"jsonrpc":"2.0","id":1001,"method":"tools/call","params":{"name":"recall_session_summary","arguments":{"collection":"test","after":"yesterday"}}});
    let (_, response, _) = request(
        &server,
        Some(TOKEN),
        Some(ORIGIN),
        Some(&session),
        invalid_bound,
    );
    assert!(response.get("error").is_some());
    let reversed = json!({"jsonrpc":"2.0","id":1002,"method":"tools/call","params":{"name":"recall_session_summary","arguments":{"collection":"test","after":"2026-12-02T00:00:00Z","before":"2026-12-01T00:00:00Z"}}});
    let (_, response, _) = request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), reversed);
    assert_eq!(response["error"]["code"], -32602);
    let forbidden = json!({"jsonrpc":"2.0","id":998,"method":"tools/call","params":{"name":"recall_session_summary","arguments":{"collection":"other"}}});
    let (_, response, _) = request(
        &server,
        Some(TOKEN),
        Some(ORIGIN),
        Some(&session),
        forbidden,
    );
    assert!(response.get("error").is_some());
}

#[test]
fn http_event_search_filters_source_and_inclusive_dates() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let input = sandbox.home.path().join("events.jsonl.input");
    let mut event: Value =
        serde_json::from_slice(include_bytes!("fixtures/http-event.jsonl")).unwrap();
    event["times"]["occurred_at"] = json!("2026-12-02T10:00:00Z");
    let mut other = event.clone();
    other["source_id"] = json!("other-source");
    other["event_id"] = json!("event-other");
    other["times"]["occurred_at"] = json!("2026-12-03T10:00:00Z");
    std::fs::write(&input, format!("{}\n", event)).unwrap();
    sandbox
        .cmd()
        .args([
            "ingest",
            "--source-id",
            "test-source",
            "--namespace",
            "test-ns",
            "--collection",
            "test",
        ])
        .arg(&input)
        .assert()
        .success();
    std::fs::write(&input, format!("{}\n", other)).unwrap();
    sandbox
        .cmd()
        .args([
            "ingest",
            "--source-id",
            "other-source",
            "--namespace",
            "test-ns",
            "--collection",
            "test",
        ])
        .arg(&input)
        .assert()
        .success();
    let creds = sandbox.home.path().join("credentials.json");
    credentials(
        &creds,
        json!([principal("allowed", TOKEN, ORIGIN, &["search"], &["test"])]),
    );
    let server = HttpServer::spawn(&sandbox, &creds);
    let session = initialize(&server, TOKEN, Some(ORIGIN), 184);
    let call = |id, filters: Value| {
        let mut arguments =
            json!({"collection":"test","query":"secret fixture evidence","limit":5});
        arguments
            .as_object_mut()
            .unwrap()
            .extend(filters.as_object().unwrap().clone());
        request(
            &server,
            Some(TOKEN),
            Some(ORIGIN),
            Some(&session),
            json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"recall_event_search","arguments":arguments}}),
        )
    };
    let (status, body, _) = call(
        185,
        json!({"source_id":"test-source","after":"2026-12-02T10:00:00Z","before":"2026-12-02T10:00:00Z"}),
    );
    assert_eq!(status, 200);
    assert_eq!(body["result"]["structuredContent"]["result_count"], 1);
    assert_eq!(
        body["result"]["structuredContent"]["events"][0]["event_id"],
        "event-allowed"
    );
    let (_, body, _) = call(186, json!({"source_id":"no-such-source"}));
    assert_eq!(body["result"]["structuredContent"]["result_count"], 0);
    let (_, body, _) = call(187, json!({"after":"not-a-date"}));
    assert_eq!(
        body["error"]["message"],
        "invalid event search query or filters"
    );
}

#[test]
fn http_event_context_respects_collection_and_suppression() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let input = sandbox.home.path().join("context.jsonl");
    let mut anchor: Value =
        serde_json::from_slice(include_bytes!("fixtures/http-event.jsonl")).unwrap();
    anchor["session_id"] = json!("context-session");
    let mut neighbor = anchor.clone();
    neighbor["event_id"] = json!("context-neighbor");
    neighbor["content"]["value"] = json!("neighbor evidence");
    let mut second = neighbor.clone();
    second["event_id"] = json!("context-second");
    std::fs::write(&input, format!("{anchor}\n{neighbor}\n{second}\n")).unwrap();
    sandbox
        .cmd()
        .args([
            "ingest",
            "--source-id",
            "test-source",
            "--namespace",
            "test-ns",
            "--collection",
            "test",
        ])
        .arg(&input)
        .assert()
        .success();
    let creds = sandbox.home.path().join("credentials.json");
    credentials(
        &creds,
        json!([principal("reader", TOKEN, ORIGIN, &["search"], &["test"])]),
    );
    let server = HttpServer::spawn(&sandbox, &creds);
    let session = initialize(&server, TOKEN, Some(ORIGIN), 2100);
    let call = |collection: &str, max_events: u64, max_bytes: u64| {
        request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), json!({"jsonrpc":"2.0","id":2101,"method":"tools/call","params":{"name":"recall_event_context","arguments":{"collection":collection,"namespace":"test-ns","source_id":"test-source","event_id":"event-allowed","revision":1,"max_events":max_events,"max_bytes":max_bytes}}})).1
    };
    let context = call("test", 2, 65536);
    assert_eq!(
        context["result"]["structuredContent"]["anchor"]["event_id"],
        "event-allowed"
    );
    assert_eq!(
        context["result"]["structuredContent"]["neighbors"][0]["event_id"],
        "context-neighbor"
    );
    let cursor = context["result"]["structuredContent"]["next_cursor"]
        .as_str()
        .unwrap();
    let next = json!({"jsonrpc":"2.0","id":2102,"method":"tools/call","params":{"name":"recall_event_context","arguments":{"collection":"test","namespace":"test-ns","source_id":"test-source","event_id":"event-allowed","revision":1,"max_events":2,"cursor":cursor}}});
    let (_, next, _) = request(&server, Some(TOKEN), Some(ORIGIN), Some(&session), next);
    assert_eq!(
        next["result"]["structuredContent"]["neighbors"][0]["event_id"],
        "context-second"
    );
    assert!(next["result"]["structuredContent"]["next_cursor"].is_null());
    assert!(call("other", 2, 65536).get("error").is_some());
    assert!(call("test", 2, 1).get("error").is_some());
    assert!(call("test", 1, 65536).get("error").is_some());
    let archive =
        recall::archive::EventArchive::open(sandbox.db_path().with_file_name("events.jsonl"))
            .unwrap();
    archive
        .erase_event("test-ns", "test-source", "event-allowed")
        .unwrap();
    assert!(call("test", 2, 65536).get("error").is_some());
}

#[test]
fn http_remote_capture_delivers_large_event_and_acknowledges_duplicate() {
    let server_sandbox = RecallSandbox::new();
    let dir = tempdir().unwrap();
    let _vault = indexed_sandbox(&server_sandbox);
    let credentials_path = dir.path().join("credentials.json");
    let mut configured = principal("capture", TOKEN, ORIGIN, &["ingest"], &["test"]);
    configured["ingest_grants"] = json!([{"namespace":"test-ns","source_id":"test-source"}]);
    credentials(&credentials_path, json!([configured]));
    let server = HttpServer::spawn(&server_sandbox, &credentials_path);
    let client = RecallSandbox::new();
    let event_path = dir.path().join("large.jsonl");
    let policy_path = dir.path().join("policy.json");
    let token_path = dir.path().join("token");
    let spool_path = dir.path().join("large.spool");
    let mut event: Value =
        serde_json::from_slice(include_bytes!("fixtures/http-event.jsonl")).unwrap();
    event["content"]["value"] = json!("x".repeat(900_000));
    std::fs::write(&event_path, format!("{event}\n")).unwrap();
    std::fs::write(
        &policy_path,
        r#"{"allowed_sources":["test"],"allowed_tools":["http-import"]}"#,
    )
    .unwrap();
    std::fs::write(&token_path, TOKEN).unwrap();
    std::fs::set_permissions(&token_path, std::fs::Permissions::from_mode(0o600)).unwrap();
    for expected in ["accepted", "duplicate"] {
        let output = client
            .cmd()
            .args([
                "capture",
                "--source-id",
                "test-source",
                "--namespace",
                "test-ns",
                "--collection",
                "test",
                "--tool",
                "http-import",
                "--policy",
            ])
            .arg(&policy_path)
            .arg("--spool")
            .arg(&spool_path)
            .arg("--remote-url")
            .arg(server.url().strip_suffix("/mcp").unwrap())
            .arg("--token-file")
            .arg(&token_path)
            .arg(&event_path)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(report[expected], 1);
        assert_eq!(report["pending"], 0);
        assert!(report["delivery"][0]["receipt"]["payload_hash"].is_string());
    }
}

#[tokio::test]
async fn rmcp_sdk_http_client_searches_fixture_with_bearer_auth() {
    use rmcp::{
        model::{CallToolRequestParams, ClientConfig},
        transport::{
            streamable_http_client::StreamableHttpClientTransportConfig,
            StreamableHttpClientTransport,
        },
        ServiceExt,
    };

    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let dir = tempdir().unwrap();
    let auth_file = dir.path().join("credentials.json");
    credentials(
        &auth_file,
        json!([principal(
            "sdk-client",
            TOKEN,
            ORIGIN,
            &["search"],
            &["test"]
        )]),
    );
    let server = HttpServer::spawn(&sandbox, &auth_file);
    let transport = StreamableHttpClientTransport::from_config(
        StreamableHttpClientTransportConfig::with_uri(server.url()).auth_header(TOKEN),
    );
    let client = tokio::time::timeout(
        Duration::from_secs(20),
        ClientConfig::default().serve(transport),
    )
    .await
    .expect("SDK HTTP initialization timed out")
    .expect("initialize SDK HTTP client");
    let result =
        tokio::time::timeout(
            Duration::from_secs(20),
            client.call_tool(CallToolRequestParams::new("recall_search").with_arguments(
                serde_json::from_value(json!({"query":"quick brown fox"})).unwrap(),
            )),
        )
        .await
        .expect("SDK HTTP search timed out")
        .expect("call recall_search over authenticated SDK HTTP");
    let payload = result.structured_content.expect("structured search result");
    assert!(payload.to_string().contains("quick brown fox"), "{payload}");
    client.cancel().await.expect("close SDK HTTP client");
}
