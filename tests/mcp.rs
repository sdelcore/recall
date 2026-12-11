//! MCP (stdio JSON-RPC) integration tests.
//!
//! Spawns `recall serve`, drives the protocol over its stdin/stdout,
//! and asserts on response shape. No network, no LLM — the sandbox has no
//! embeddings, so search falls back to BM25, and nothing here passes
//! `rerank`, which is the only thing that costs an LLM call.

mod common;

use common::{write_fixture_vault, RecallSandbox};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Stdio};
use std::time::{Duration, Instant};
use tempfile::{tempdir, TempDir};

struct McpClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl McpClient {
    fn spawn(sandbox: &RecallSandbox) -> Self {
        let mut child = sandbox
            .raw_cmd()
            .arg("serve")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn recall serve");
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Self {
            child,
            stdin,
            stdout,
        }
    }

    fn request(&mut self, method: &str, id: i64, params: Value) -> Value {
        let params = if method == "initialize" {
            json!({"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"recall-test","version":"1"}})
        } else {
            params
        };
        let req = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        let mut line = serde_json::to_string(&req).unwrap();
        line.push('\n');
        self.stdin.write_all(line.as_bytes()).expect("write");
        self.stdin.flush().expect("flush");

        let deadline = Instant::now() + Duration::from_secs(10);
        let mut buf = String::new();
        loop {
            buf.clear();
            self.stdout.read_line(&mut buf).expect("read_line");
            if buf.is_empty() {
                panic!("MCP server closed stdout before responding");
            }
            let v: Value = serde_json::from_str(buf.trim())
                .unwrap_or_else(|e| panic!("non-JSON line {buf:?}: {e}"));
            // Skip notifications; match by id.
            if v.get("id").and_then(|x| x.as_i64()) == Some(id) {
                if method == "initialize" {
                    self.stdin
                        .write_all(
                            b"{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
                        )
                        .unwrap();
                    self.stdin.flush().unwrap();
                }
                return v;
            }
            if Instant::now() > deadline {
                panic!("timed out waiting for response to {method}");
            }
        }
    }

    fn call_tool(&mut self, id: i64, name: &str, arguments: Value) -> Value {
        self.request(
            "tools/call",
            id,
            json!({"name": name, "arguments": arguments}),
        )
    }
}

impl Drop for McpClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Register the fixture vault as a collection and index it. Returns the
/// tempdir so the caller keeps the vault alive for the test's duration.
fn indexed_sandbox(sandbox: &RecallSandbox) -> TempDir {
    let vault = tempdir().unwrap();
    write_fixture_vault(vault.path());
    // A filename-dated note, so the `before` / `after` bounds have something
    // unambiguous to bite on (the fixture files fall back to mtime = today).
    std::fs::write(
        vault.path().join("2020-01-02.md"),
        "# Old note\n\nA quokka sighting on Rottnest Island.\n",
    )
    .unwrap();

    add_and_index(sandbox, vault.path(), "test");
    vault
}

fn add_and_index(sandbox: &RecallSandbox, vault: &Path, name: &str) {
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault)
        .args(["--name", name])
        .assert()
        .success();
    sandbox
        .cmd()
        .args(["index", "--collection", name])
        .assert()
        .success();
}

fn search_tool(client: &mut McpClient, id: i64) -> Value {
    let resp = client.request("tools/list", id, json!({}));
    resp["result"]["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .find(|t| t["name"] == "recall_search")
        .cloned()
        .expect("recall_search tool")
}

#[test]
fn mcp_initialize_handshake() {
    let sandbox = RecallSandbox::new();
    let mut client = McpClient::spawn(&sandbox);

    let resp = client.request("initialize", 1, json!({}));
    assert_eq!(resp["jsonrpc"], "2.0");
    assert_eq!(resp["result"]["serverInfo"]["name"], "recall");
    assert!(resp["result"]["protocolVersion"].is_string());
}

#[test]
fn mcp_initialize_returns_instructions_with_the_retrieval_contract() {
    let sandbox = RecallSandbox::new();
    let mut client = McpClient::spawn(&sandbox);

    let resp = client.request("initialize", 1, json!({}));
    let instructions = resp["result"]["instructions"]
        .as_str()
        .expect("instructions string");

    assert!(
        instructions.contains("dates and metadata are evidence")
            && instructions.contains("report the conflict or uncertainty"),
        "instructions must scope evidence and preserve unresolved conflicts: {instructions}"
    );
    assert!(
        instructions.contains("verified live"),
        "instructions must warn about volatile facts: {instructions}"
    );
    assert!(instructions.contains("recall_note_get"));
    assert!(instructions.contains("view"));
    // Empty sandbox: the gap it must announce is "nothing indexed".
    assert!(
        instructions.contains("index is empty"),
        "empty index must be announced: {instructions}"
    );
}

#[test]
fn mcp_initialize_instructions_announce_the_bm25_only_gap() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let mut client = McpClient::spawn(&sandbox);

    let resp = client.request("initialize", 1, json!({}));
    let instructions = resp["result"]["instructions"]
        .as_str()
        .expect("instructions string");

    assert!(
        instructions.contains("No vector embeddings; BM25-only"),
        "an unembedded index must announce its degraded mode: {instructions}"
    );
    assert!(
        instructions.contains("recall embed"),
        "the gap must come with its remedy: {instructions}"
    );
    assert!(
        instructions.contains("Collections (scope with the `collection` parameter): test"),
        "collection names must be listed: {instructions}"
    );
}

#[test]
fn mcp_tools_list_returns_registered_tools() {
    let sandbox = RecallSandbox::new();
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));
    let resp = client.request("tools/list", 2, json!({}));

    let tools = resp["result"]["tools"].as_array().expect("tools array");
    let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    for name in [
        "recall_search",
        "recall_index",
        "recall_status",
        "recall_memory_history",
        "recall_event_context",
        "recall_withdraw",
    ] {
        assert!(names.contains(&name), "missing {name}: {names:?}");
    }
}

#[test]
fn mcp_memory_history_matches_bounded_http_semantics() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    add_and_index(&sandbox, vault.path(), "test");
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));
    let created = client.call_tool(2, "recall_remember", json!({"collection":"test","id":"memory-1","content":"first","namespace":"project","idempotency_key":"create-1"}));
    let revision = created["result"]["structuredContent"]["revision"]
        .as_str()
        .unwrap()
        .to_owned();
    let updated_revision = client.call_tool(3, "recall_remember", json!({"collection":"test","id":"memory-1","content":"second","namespace":"project","idempotency_key":"update-1","expected_revision":revision}))["result"]["structuredContent"]["revision"].as_str().unwrap().to_owned();
    let withdrawn = client.call_tool(11, "recall_withdraw", json!({"collection":"test","id":"memory-1","expected_revision":updated_revision,"reason":"obsolete","idempotency_key":"withdraw-1"}));
    assert_eq!(
        withdrawn["result"]["structuredContent"]["lifecycle"],
        "withdrawn"
    );
    let withdrawn_revision = withdrawn["result"]["structuredContent"]["revision"]
        .as_str()
        .unwrap();
    assert_ne!(withdrawn_revision, updated_revision);
    let search_after_withdraw = client.call_tool(
        13,
        "recall_memory_search",
        json!({"collection":"test","query":"second"}),
    );
    assert_eq!(
        search_after_withdraw["result"]["structuredContent"]["result_count"],
        0
    );
    let historical = client.call_tool(
        14,
        "recall_memory_search",
        json!({"collection":"test","query":"first","view":"history"}),
    );
    let historical = &historical["result"]["structuredContent"]["results"];
    assert_eq!(historical.as_array().unwrap().len(), 1);
    assert_eq!(historical[0]["revision"], revision);
    assert_eq!(historical[0]["historical"], true);
    assert_eq!(historical[0]["superseded_by_revision"], updated_revision);

    let history = client.call_tool(
        4,
        "recall_memory_history",
        json!({"collection":"test","id":"memory-1","limit":1}),
    );
    let value = &history["result"]["structuredContent"];
    assert_eq!(value["result_count"], 1);
    assert_eq!(value["total_revisions"], 2);
    assert_eq!(value["truncated"], true);
    assert_eq!(value["revisions"].as_array().unwrap().len(), 1);
    let text: Value =
        serde_json::from_str(history["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(text, *value);
    assert!(!history
        .to_string()
        .contains(sandbox.home.path().to_str().unwrap()));

    for (id, args) in [
        (5, json!({"collection":"test","id":"unknown"})),
        (6, json!({"collection":"missing","id":"memory-1"})),
        (7, json!({"collection":"test","id":"memory-1","limit":0})),
        (8, json!({"collection":"test","id":"memory-1","limit":101})),
    ] {
        let response = client.call_tool(id, "recall_memory_history", args);
        assert_eq!(response["result"]["isError"], true, "response={response}");
    }

    let forgotten = client.call_tool(
        9,
        "recall_forget_memory",
        json!({"collection":"test","id":"memory-1"}),
    );
    assert_eq!(forgotten["result"]["structuredContent"]["erased"], true);
    let response = client.call_tool(
        10,
        "recall_memory_history",
        json!({"collection":"test","id":"memory-1"}),
    );
    assert_eq!(response["result"]["isError"], true);
    let all = client.call_tool(
        15,
        "recall_memory_search",
        json!({"collection":"test","query":"first","view":"all"}),
    );
    assert_eq!(all["result"]["structuredContent"]["result_count"], 0);
}
#[test]
fn mcp_memory_search_and_context_use_registered_collection_manifest_identity() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    add_and_index(&sandbox, vault.path(), "test");
    let manifest = recall::manifest::Manifest::load(recall::manifest::Manifest::path_for_database(
        sandbox.db_path(),
    ))
    .unwrap();
    let id = &manifest
        .collections
        .iter()
        .find(|c| c.name == "test")
        .unwrap()
        .id;
    let root = sandbox.home.path().join("managed").join(id);
    recall::memory::MemoryStore::new(root)
        .create(
            "welcome",
            "local principal memory about kestrels",
            vec![],
            recall::memory::RecallNamespace {
                namespace: "test".into(),
                attributes: Default::default(),
            },
            "request-1",
        )
        .unwrap();
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));
    let search = client.call_tool(
        2,
        "recall_memory_search",
        json!({"collection":"test","query":"kestrels"}),
    );
    let search_value = &search["result"]["structuredContent"];
    assert_eq!(search_value["result_count"], 1);
    assert_eq!(
        search_value["results"][0]["content"],
        "local principal memory about kestrels"
    );
    assert_eq!(search_value["results"][0]["freshness"], "needs_review");
    assert!(search["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("kestrels"));
    let context = client.call_tool(
        3,
        "recall_context",
        json!({"collection":"test","limit":1,"max_bytes":4096}),
    );
    let context_value = &context["result"]["structuredContent"];
    assert_eq!(context_value["result_count"], 1);
    assert_eq!(context_value["results"][0]["freshness"], "needs_review");
    assert_eq!(context_value["omissions"]["scan_bounds_exceeded"], false);
    assert_eq!(context_value["truncated"], false);
    let limited = client.call_tool(
        4,
        "recall_context",
        json!({"collection":"test","max_bytes":1}),
    );
    let limited = &limited["result"]["structuredContent"];
    assert_eq!(limited["result_count"], 0);
    assert_eq!(limited["truncated"], true);

    for (id, content, project) in [
        ("sqlite", "SQLite storage", "work"),
        ("postgres", "PostgreSQL storage", "work"),
        ("mysql", "MySQL storage", "other"),
    ] {
        let created = client.call_tool(40, "recall_remember", json!({"collection":"test","id":id,"content":content,"namespace":"test","project":project,"claim_key":"storage-engine","idempotency_key":id}));
        assert_eq!(created["result"]["structuredContent"]["id"], id);
    }
    let conflict = client.call_tool(
        41,
        "recall_memory_search",
        json!({"collection":"test","query":"SQLite","limit":1}),
    );
    assert_eq!(
        conflict["result"]["structuredContent"]["results"][0]["possible_claim_conflict"],
        true
    );
    let separate = client.call_tool(
        42,
        "recall_memory_search",
        json!({"collection":"test","query":"MySQL"}),
    );
    let hit = &separate["result"]["structuredContent"]["results"][0];
    assert_eq!(hit["id"], "mysql");
    assert!(hit.get("possible_claim_conflict").is_none());
    let scoped = client.call_tool(43, "recall_search", json!({"collection":"test","query":"storage","source_kind":"memory","project":"other","limit":1}));
    assert_eq!(
        scoped["result"]["structuredContent"]["results"][0]["id"],
        "mysql"
    );
    assert_eq!(scoped["result"]["structuredContent"]["truncated"], false);
    let scoped = client.call_tool(
        44,
        "recall_context",
        json!({"collection":"test","project":"other","limit":1}),
    );
    assert_eq!(
        scoped["result"]["structuredContent"]["results"][0]["id"],
        "mysql"
    );
    assert_eq!(scoped["result"]["structuredContent"]["truncated"], false);

    // Discovery must reject an incomplete scan, not present it as an empty collection.
    let records: serde_json::Map<String, serde_json::Value> = (0..=1024)
        .map(|i| {
            (
                format!("memory-{i}"),
                json!({"revision":"unused","forgotten":false}),
            )
        })
        .collect();
    std::fs::write(
        sandbox
            .home
            .path()
            .join("managed")
            .join(id)
            .join("state.json"),
        serde_json::to_vec(&json!({"memories":records,"requests":{}})).unwrap(),
    )
    .unwrap();
    let bounded = client.call_tool(5, "recall_context", json!({"collection":"test"}));
    assert_eq!(bounded["result"]["isError"], true);
    assert_eq!(
        bounded["result"]["structuredContent"]["omissions"]["scan_bounds_exceeded"],
        true
    );
    assert!(bounded["result"]["structuredContent"]
        .get("results")
        .is_none());
}

#[test]
fn mcp_memory_tools_reject_unknown_collection() {
    let sandbox = RecallSandbox::new();
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));
    for (id, tool, args) in [
        (
            2,
            "recall_memory_search",
            json!({"collection":"missing","query":"anything"}),
        ),
        (3, "recall_context", json!({"collection":"missing"})),
    ] {
        let response = client.call_tool(id, tool, args);
        assert_eq!(response["result"]["isError"], true, "response={response}");
    }
}
#[test]
fn mcp_managed_memory_create_read_update_forget() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    add_and_index(&sandbox, vault.path(), "test");
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));
    let created = client.call_tool(2, "recall_remember", json!({"collection":"test","id":"memory-1","content":"first","namespace":"project","idempotency_key":"create-1","sources":[{"source":"doc-1","locator":"line 3"}],"validity":{"until":"1901-01-01T00:00:00Z"}}));
    let value = &created["result"]["structuredContent"];
    assert_eq!(value["content"], "first");
    assert_eq!(value["freshness"], "needs_review");
    assert_eq!(value["sources"][0]["source"], "doc-1");
    let revision = value["revision"].as_str().unwrap().to_owned();
    let read = client.call_tool(
        3,
        "recall_memory_get",
        json!({"collection":"test","id":"memory-1"}),
    );
    assert_eq!(read["result"]["structuredContent"]["revision"], revision);
    let search = client.call_tool(
        30,
        "recall_memory_search",
        json!({"collection":"test","query":"first"}),
    );
    assert_eq!(search["result"]["structuredContent"]["results"], json!([]));
    let updated = client.call_tool(4, "recall_remember", json!({"collection":"test","id":"memory-1","content":"second","namespace":"project","idempotency_key":"update-1","expected_revision":revision}));
    assert_eq!(updated["result"]["structuredContent"]["content"], "second");
    let search = client.call_tool(
        31,
        "recall_memory_search",
        json!({"collection":"test","query":"second"}),
    );
    assert_eq!(search["result"]["structuredContent"]["results"], json!([]));
    let cleared = client.call_tool(32, "recall_remember", json!({"collection":"test","id":"memory-1","content":"second","namespace":"project","idempotency_key":"clear-1","expected_revision":updated["result"]["structuredContent"]["revision"],"validity":{}}));
    assert_ne!(
        cleared["result"]["structuredContent"]["revision"],
        updated["result"]["structuredContent"]["revision"]
    );
    let search = client.call_tool(
        33,
        "recall_memory_search",
        json!({"collection":"test","query":"second"}),
    );
    assert_eq!(
        search["result"]["structuredContent"]["results"][0]["id"],
        "memory-1"
    );
    assert_eq!(
        updated["result"]["structuredContent"]["sources"][0]["source"],
        "doc-1"
    );
    let forgotten = client.call_tool(
        5,
        "recall_forget_memory",
        json!({"collection":"test","id":"memory-1"}),
    );
    assert_eq!(forgotten["result"]["structuredContent"]["erased"], true);
    assert_eq!(
        forgotten["result"]["structuredContent"]["exported_copies_and_derivatives"],
        "not erased"
    );
    let missing = client.call_tool(
        6,
        "recall_memory_get",
        json!({"collection":"test","id":"memory-1"}),
    );
    assert_eq!(missing["result"]["isError"], true);
}

#[test]
fn mcp_remember_typed_event_source_retries_revision_checks_and_erases_derivatives() {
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
    let manifest = recall::manifest::Manifest::load(recall::manifest::Manifest::path_for_database(
        sandbox.db_path(),
    ))
    .unwrap();
    let collection_id = manifest
        .collections
        .iter()
        .find(|collection| collection.name == "test")
        .unwrap()
        .id
        .clone();
    let managed_root = sandbox.home.path().join("managed").join(&collection_id);
    let historical_file = managed_root.join("history").join("derived");

    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));
    let source = json!({"source":"session","event":{"namespace":"test-ns","source_id":"test-source","event_id":"event-allowed","revision":1}});
    let args = json!({"collection":"test","id":"derived","content":"derived content","namespace":"project","idempotency_key":"typed-create","sources":[source]});
    let created = client.call_tool(2, "recall_remember", args.clone());
    assert_eq!(
        created["result"]["structuredContent"]["sources"][0]["event"]["event_id"],
        "event-allowed"
    );
    let revision = created["result"]["structuredContent"]["revision"]
        .as_str()
        .unwrap()
        .to_owned();
    let retry = client.call_tool(3, "recall_remember", args);
    assert_eq!(retry["result"]["structuredContent"]["revision"], revision);
    let wrong_revision = client.call_tool(4, "recall_remember", json!({"collection":"test","id":"derived","content":"changed","namespace":"project","idempotency_key":"bad-update","expected_revision":"wrong"}));
    assert_eq!(wrong_revision["result"]["isError"], true);

    let update = client.call_tool(5, "recall_remember", json!({"collection":"test","id":"derived","content":"derived revision two","namespace":"project","idempotency_key":"typed-update","expected_revision":revision}));
    assert_eq!(
        update["result"]["structuredContent"]["content"],
        "derived revision two"
    );
    let history = client.call_tool(
        6,
        "recall_memory_history",
        json!({"collection":"test","id":"derived"}),
    );
    assert_eq!(
        history["result"]["structuredContent"]["revisions"],
        json!([revision])
    );
    assert!(historical_file.join(format!("{revision}.md")).is_file());
    assert!(managed_root.join("derived.md").is_file());

    let erased = client.call_tool(7, "recall_forget_event", json!({"collection":"test","namespace":"test-ns","source_id":"test-source","event_id":"event-allowed"}));
    assert_eq!(erased["result"]["structuredContent"]["erased"], true);
    assert!(!historical_file.exists());
    assert!(!managed_root.join("derived.md").exists());
    let missing = client.call_tool(
        8,
        "recall_memory_get",
        json!({"collection":"test","id":"derived"}),
    );
    assert_eq!(missing["result"]["isError"], true);
    let missing_history = client.call_tool(
        9,
        "recall_memory_history",
        json!({"collection":"test","id":"derived"}),
    );
    assert_eq!(missing_history["result"]["isError"], true);
}

#[test]
fn mcp_remember_rejects_unsupported_typed_event_source() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    add_and_index(&sandbox, vault.path(), "test");
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));
    let result = client.call_tool(2, "recall_remember", json!({"collection":"test","id":"typed","content":"derived","namespace":"project","idempotency_key":"typed","sources":[{"source":"session","event":{"namespace":"n","source_id":"s","event_id":"e","revision":1}}]}));
    assert!(
        result.get("error").is_some() || result["result"]["isError"] == true,
        "{result}"
    );
    let read = client.call_tool(
        3,
        "recall_memory_get",
        json!({"collection":"test","id":"typed"}),
    );
    assert_eq!(read["result"]["isError"], true);
}

#[test]
fn mcp_managed_memory_tools_reject_unknown_collection() {
    let sandbox = RecallSandbox::new();
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));
    for (id, tool, args) in [
        (
            2,
            "recall_memory_get",
            json!({"collection":"missing","id":"x"}),
        ),
        (
            3,
            "recall_remember",
            json!({"collection":"missing","id":"x","content":"x","namespace":"n","idempotency_key":"k"}),
        ),
        (
            4,
            "recall_forget_memory",
            json!({"collection":"missing","id":"x"}),
        ),
    ] {
        let response = client.call_tool(id, tool, args);
        assert_eq!(response["result"]["isError"], true, "response={response}");
    }
}

#[test]
fn mcp_event_tools_discover_and_read_imported_collection_events() {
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
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));
    let search = client.call_tool(
        2,
        "recall_event_search",
        json!({"collection":"test","query":"secret fixture evidence"}),
    );
    assert_eq!(search["result"]["structuredContent"]["result_count"], 1);
    assert_eq!(
        search["result"]["structuredContent"]["events"][0]["event_id"],
        "event-allowed"
    );
    assert_eq!(search["result"]["structuredContent"]["historical"], true);
    let sessions = client.call_tool(
        3,
        "recall_sessions",
        json!({"collection":"test","namespace":"test-ns","source_id":"test-source"}),
    );
    assert_eq!(sessions["result"]["structuredContent"]["result_count"], 1);
    let event = client.call_tool(4, "recall_get", json!({"collection":"test","namespace":"test-ns","source_id":"test-source","event_id":"event-allowed","revision":1}));
    assert_eq!(
        event["result"]["structuredContent"]["content"]["value"],
        "secret fixture evidence payload"
    );
}

#[test]
fn mcp_session_summary_counts_authorized_historical_sessions_and_omits_suppressed_events() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let input = sandbox.home.path().join("events.jsonl.input");
    let mut first: Value =
        serde_json::from_slice(include_bytes!("fixtures/http-event.jsonl")).unwrap();
    first["event_id"] = json!("summary-a");
    first["session_id"] = json!("session-a");
    first["lineage"]["root_event_id"] = json!("summary-a");
    let mut second = first.clone();
    second["event_id"] = json!("summary-b");
    second["session_id"] = json!("session-b");
    second["lineage"]["root_event_id"] = json!("summary-b");
    let lines = [first, second]
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    std::fs::write(&input, lines).unwrap();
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
    let mut third: Value =
        serde_json::from_slice(include_bytes!("fixtures/http-event.jsonl")).unwrap();
    third["event_id"] = json!("summary-c");
    third["session_id"] = json!("session-c");
    third["lineage"]["root_event_id"] = json!("summary-c");
    third["source_id"] = json!("other-source");
    let other_input = sandbox.home.path().join("other-events.jsonl.input");
    std::fs::write(&other_input, third.to_string() + "\n").unwrap();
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
        .arg(&other_input)
        .assert()
        .success();
    recall::archive::EventArchive::open(sandbox.db_path().with_file_name("events.jsonl"))
        .unwrap()
        .erase_event("test-ns", "test-source", "summary-a")
        .unwrap();
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));
    let result = client.call_tool(
        2,
        "recall_session_summary",
        json!({"collection":"test","namespace":"test-ns","source_id":"test-source"}),
    )["result"]["structuredContent"]
        .clone();
    assert_eq!(result["historical"], true);
    assert_eq!(result["counts_partial"], false);
    assert_eq!(result["session_count"], 1);
    assert_eq!(result["sessions"][0]["session_id"], "session-b");
    assert_eq!(result["sessions"][0]["event_count"], 1);
    let date_filtered = client.call_tool(
        3,
        "recall_session_summary",
        json!({"collection":"test","after":"2026-12-01T00:00:00Z"}),
    )["result"]["structuredContent"]
        .clone();
    assert_eq!(date_filtered["session_count"], 0);
    let invalid_bound = client.call_tool(
        4,
        "recall_session_summary",
        json!({"collection":"test","after":"yesterday"}),
    );
    assert_eq!(invalid_bound["result"]["isError"], true);
    let reversed = client.call_tool(
        5,
        "recall_session_summary",
        json!({"collection":"test","after":"2026-12-02T00:00:00Z","before":"2026-12-01T00:00:00Z"}),
    );
    assert_eq!(reversed["result"]["isError"], true);
}

#[test]
fn mcp_session_summary_rejects_unknown_collection_with_filters() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));
    let result = client.call_tool(
        2,
        "recall_session_summary",
        json!({"collection":"missing","namespace":"test-ns","source_id":"test-source"}),
    );
    assert_eq!(result["result"]["isError"], true);
}

#[test]
fn mcp_event_search_applies_source_and_inclusive_date_filters() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let input = sandbox.home.path().join("events.jsonl.input");
    let mut event: Value =
        serde_json::from_slice(include_bytes!("fixtures/http-event.jsonl")).unwrap();
    event["times"]["occurred_at"] = json!("2025-06-01T00:00:00Z");
    std::fs::write(&input, format!("{event}\n")).unwrap();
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
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));

    let included = client.call_tool(2, "recall_event_search", json!({"collection":"test","query":"secret fixture evidence","source_id":"test-source","after":"2025-01-01T00:00:00Z","before":"2025-12-31T23:59:59Z"}));
    assert_eq!(included["result"]["structuredContent"]["result_count"], 1);
    assert_eq!(
        included["result"]["structuredContent"]["events"][0]["event_id"],
        "event-allowed"
    );

    let wrong_source = client.call_tool(
        3,
        "recall_event_search",
        json!({"collection":"test","query":"secret fixture evidence","source_id":"other-source"}),
    );
    assert_eq!(
        wrong_source["result"]["structuredContent"]["result_count"],
        0
    );
    let outside_range = client.call_tool(4, "recall_event_search", json!({"collection":"test","query":"secret fixture evidence","after":"2030-01-01T00:00:00Z"}));
    assert_eq!(
        outside_range["result"]["structuredContent"]["result_count"],
        0
    );

    let malformed = client.call_tool(
        5,
        "recall_event_search",
        json!({"collection":"test","query":"secret fixture evidence","after":"not-a-date"}),
    );
    assert_eq!(malformed["result"]["isError"], true, "response={malformed}");
}

#[test]
fn mcp_event_context_returns_authorized_historical_anchor_and_neighbors() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let input = sandbox.home.path().join("events.jsonl.input");
    let mut event: Value =
        serde_json::from_slice(include_bytes!("fixtures/http-event.jsonl")).unwrap();
    event["session_id"] = json!("session-1");
    event["event_id"] = json!("event-anchor");
    let mut neighbor = event.clone();
    neighbor["event_id"] = json!("event-neighbor");
    neighbor["content"]["value"] = json!("authorized neighboring evidence");
    std::fs::write(&input, format!("{}\n{}\n", event, neighbor)).unwrap();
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
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));
    let response = client.call_tool(2, "recall_event_context", json!({"collection":"test","namespace":"test-ns","source_id":"test-source","event_id":"event-anchor","revision":1}));
    let context = &response["result"]["structuredContent"];
    assert_eq!(context["historical"], true);
    assert_eq!(context["anchor"]["event_id"], "event-anchor");
    assert_eq!(context["neighbors"][0]["event_id"], "event-neighbor");
    assert_eq!(
        context["neighbors"][0]["content"]["value"],
        "authorized neighboring evidence"
    );
}
#[test]
fn mcp_event_context_bounds_neighbors_by_timestamp_bytes_and_collection() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let input = sandbox.home.path().join("events.jsonl.input");
    let mut anchor: Value =
        serde_json::from_slice(include_bytes!("fixtures/http-event.jsonl")).unwrap();
    anchor["session_id"] = json!("session-bounded");
    anchor["event_id"] = json!("event-anchor");
    anchor["times"]["occurred_at"] = json!("2026-12-02T10:00:00Z");
    anchor["content"]["value"] = json!("anchor payload");
    let mut before = anchor.clone();
    before["event_id"] = json!("event-before");
    before["times"]["occurred_at"] = json!("2026-12-02T09:59:00Z");
    before["content"]["value"] = json!("timestamped before");
    let mut after = anchor.clone();
    after["event_id"] = json!("event-after");
    after["times"]["occurred_at"] = json!("2026-12-02T10:01:00Z");
    after["content"]["value"] = json!("timestamped after");
    let mut unknown = anchor.clone();
    unknown["event_id"] = json!("event-unknown");
    unknown["times"]["occurred_at"] = Value::Null;
    unknown["content"]["value"] = json!("unknown timestamp");
    let mut suppressed = anchor.clone();
    suppressed["event_id"] = json!("event-suppressed");
    suppressed["times"]["occurred_at"] = json!("2026-12-02T10:00:30Z");
    suppressed["content"]["value"] = json!("must not appear");
    let mut missing = anchor.clone();
    missing["event_id"] = json!("event-missing");
    missing["times"]["occurred_at"] = json!("2026-12-02T10:00:15Z");
    missing["content"]["value"] = json!("must not appear");
    std::fs::write(
        &input,
        format!(
            "{}\n{}\n{}\n{}\n{}\n{}\n",
            anchor, before, after, unknown, suppressed, missing
        ),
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
    let foreign_vault = tempdir().unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(foreign_vault.path())
        .args(["--name", "unregistered"])
        .assert()
        .success();
    let mut foreign = anchor.clone();
    foreign["event_id"] = json!("event-foreign");
    foreign["source_id"] = json!("foreign-source");
    foreign["scope"]["id"] = json!("unregistered");
    foreign["content"]["value"] = json!("unregistered collection leak");
    let foreign_input = sandbox.home.path().join("foreign-events.jsonl.input");
    std::fs::write(&foreign_input, format!("{foreign}\n")).unwrap();
    sandbox
        .cmd()
        .args([
            "ingest",
            "--source-id",
            "foreign-source",
            "--namespace",
            "test-ns",
            "--collection",
            "unregistered",
        ])
        .arg(&foreign_input)
        .assert()
        .success();
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));
    client.call_tool(2, "recall_forget_event", json!({"collection":"test","namespace":"test-ns","source_id":"test-source","event_id":"event-suppressed"}));
    client.call_tool(20, "recall_forget_event", json!({"collection":"test","namespace":"test-ns","source_id":"test-source","event_id":"event-missing"}));

    let response = client.call_tool(3, "recall_event_context", json!({"collection":"test","namespace":"test-ns","source_id":"test-source","event_id":"event-anchor","revision":1,"max_events":4,"max_bytes":65536}));
    let context = &response["result"]["structuredContent"];
    assert_eq!(context["anchor"]["event_id"], "event-anchor");
    let neighbors = context["neighbors"].as_array().unwrap();
    assert_eq!(
        neighbors
            .iter()
            .map(|event| event["event_id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["event-before", "event-after", "event-unknown"]
    );
    assert!(!response.to_string().contains("must not appear"));
    assert!(!response
        .to_string()
        .contains("unregistered collection leak"));

    let anchor_bytes = serde_json::to_vec(&context["anchor"]).unwrap().len();
    let before_bytes = serde_json::to_vec(&context["neighbors"][0]).unwrap().len();
    let bounded = client.call_tool(4, "recall_event_context", json!({"collection":"test","namespace":"test-ns","source_id":"test-source","event_id":"event-anchor","revision":1,"max_bytes":anchor_bytes+before_bytes+1024}));
    let bounded_context = &bounded["result"]["structuredContent"];
    assert_eq!(bounded_context["neighbors"].as_array().unwrap().len(), 1);
    assert_eq!(bounded_context["neighbors"][0]["event_id"], "event-before");
    let args = json!({"collection":"test","namespace":"test-ns","source_id":"test-source","event_id":"event-anchor","revision":1,"max_events":2});
    let first = client.call_tool(30, "recall_event_context", args.clone());
    let first = &first["result"]["structuredContent"];
    let exact = serde_json::to_vec(first).unwrap().len();
    let exact_page = client.call_tool(32, "recall_event_context", json!({"collection":"test","namespace":"test-ns","source_id":"test-source","event_id":"event-anchor","revision":1,"max_events":2,"max_bytes":exact}));
    assert_eq!(
        serde_json::to_vec(&exact_page["result"]["structuredContent"])
            .unwrap()
            .len(),
        exact
    );
    let mut next = args.clone();
    next["cursor"] = first["next_cursor"].clone();
    let second = client.call_tool(31, "recall_event_context", next);
    let second = &second["result"]["structuredContent"];
    assert_ne!(
        first["neighbors"][0]["event_id"],
        second["neighbors"][0]["event_id"]
    );
    assert!(second["next_cursor"].is_string());
}

#[test]
fn mcp_event_context_rejects_missing_or_suppressed_anchor_and_invalid_bounds() {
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
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));
    let args = json!({"collection":"test","namespace":"test-ns","source_id":"test-source","event_id":"event-allowed","revision":1});
    let missing = client.call_tool(2, "recall_event_context", json!({"collection":"test","namespace":"test-ns","source_id":"test-source","event_id":"missing","revision":1}));
    assert_eq!(missing["result"]["isError"], true);
    for (id, bounds) in [
        (3, json!({"max_events":0})),
        (4, json!({"max_events":51})),
        (5, json!({"max_bytes":0})),
        (6, json!({"max_bytes":262145})),
    ] {
        let mut invalid = args.clone();
        for (key, value) in bounds.as_object().unwrap() {
            invalid[key] = value.clone();
        }
        let response = client.call_tool(id, "recall_event_context", invalid);
        assert_eq!(response["result"]["isError"], true, "response={response}");
    }
    let erased = client.call_tool(7, "recall_forget_event", json!({"collection":"test","namespace":"test-ns","source_id":"test-source","event_id":"event-allowed"}));
    assert_eq!(erased["result"]["structuredContent"]["erased"], true);
    let suppressed = client.call_tool(8, "recall_event_context", args);
    assert_eq!(suppressed["result"]["isError"], true);
}

#[test]
fn mcp_event_tools_reject_unknown_collection() {
    let sandbox = RecallSandbox::new();
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));
    for (id, tool, args) in [
        (
            2,
            "recall_event_search",
            json!({"collection":"missing","query":"x"}),
        ),
        (
            3,
            "recall_get",
            json!({"collection":"missing","namespace":"n","source_id":"s","event_id":"e","revision":1}),
        ),
        (4, "recall_sessions", json!({"collection":"missing"})),
    ] {
        let response = client.call_tool(id, tool, args);
        assert_eq!(response["result"]["isError"], true, "response={response}");
    }
}

#[test]
fn mcp_forget_event_erases_archive_and_suppresses_replay() {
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
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));
    let args = |revisions: Value| json!({"collection":"test","namespace":"test-ns","source_id":"test-source","event_id":"event-allowed","expected_revisions":revisions});
    let stale = client.call_tool(20, "recall_forget_event", args(json!([2])));
    assert_eq!(stale["result"]["isError"], true);
    let erased = client.call_tool(2, "recall_forget_event", args(json!([1])));
    let result = &erased["result"]["structuredContent"];
    assert_eq!(result["erased"], true);
    assert_eq!(result["replay_suppressed"], true);
    assert_eq!(result["tracked_cleanup_complete"], true);
    assert_eq!(result["external_copies"], "not erased");
    let missing = client.call_tool(3, "recall_get", json!({"collection":"test","namespace":"test-ns","source_id":"test-source","event_id":"event-allowed","revision":1}));
    assert_eq!(missing["result"]["isError"], true);
    let replay = sandbox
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
    let _ = replay;
    let read_after_replay = client.call_tool(4, "recall_get", json!({"collection":"test","namespace":"test-ns","source_id":"test-source","event_id":"event-allowed","revision":1}));
    assert_eq!(read_after_replay["result"]["isError"], true);
}

#[test]
fn mcp_forget_event_rejects_unknown_collection() {
    let sandbox = RecallSandbox::new();
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));
    let response = client.call_tool(
        2,
        "recall_forget_event",
        json!({"collection":"missing","namespace":"n","source_id":"s","event_id":"e"}),
    );
    assert_eq!(response["result"]["isError"], true, "response={response}");
}

#[test]
fn mcp_search_schema_drops_hybrid_and_adds_before() {
    let sandbox = RecallSandbox::new();
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));

    let tool = search_tool(&mut client, 2);
    let props = tool["inputSchema"]["properties"]
        .as_object()
        .expect("properties");

    for expected in ["query", "limit", "rerank", "after", "before", "collection"] {
        assert!(props.contains_key(expected), "missing param {expected}");
    }
    // Retrieval strategy is config, not a tool parameter.
    for banned in ["hybrid", "file_pattern"] {
        assert!(!props.contains_key(banned), "param {banned} must not exist");
    }
    assert!(props["after"]["description"]
        .as_str()
        .unwrap()
        .contains("YYYY-MM-DD"));
    assert!(props["before"]["description"]
        .as_str()
        .unwrap()
        .contains("YYYY-MM-DD"));
}

#[test]
fn mcp_search_declares_annotations_and_output_schema() {
    let sandbox = RecallSandbox::new();
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));

    let tool = search_tool(&mut client, 2);
    assert_eq!(tool["annotations"]["readOnlyHint"], true);
    assert_eq!(tool["annotations"]["openWorldHint"], false);

    let item_props = &tool["outputSchema"]["properties"]["results"]["items"]["properties"];
    for field in [
        "path",
        "line",
        "date",
        "date_source",
        "status",
        "collection",
        "score",
    ] {
        assert!(!item_props[field].is_null(), "outputSchema lacks {field}");
    }
    assert_eq!(item_props["line"]["type"], "integer");

    // The description is the tool's prompt surface; keep it substantial.
    let description = tool["description"].as_str().unwrap();
    assert!(
        description.len() > 800,
        "description is {} chars",
        description.len()
    );
    assert!(description.contains("recall_note_get"));
    assert_eq!(
        tool["inputSchema"]["properties"]["max_bytes"]["maximum"],
        262144
    );
    assert_eq!(
        tool["outputSchema"]["properties"]["truncated"]["type"],
        "boolean"
    );
    let schema = &tool["outputSchema"];
    assert_eq!(
        schema["properties"]["next_cursor"]["type"],
        json!(["integer", "null"])
    );
    assert!(!schema["required"]
        .as_array()
        .unwrap()
        .contains(&json!("next_cursor")));
}

#[test]
fn mcp_search_budget_bounds_both_channels() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));
    let full = client.call_tool(2, "recall_search", json!({"query":"Paxos"}));
    let expected = &full["result"]["structuredContent"];
    assert_eq!(expected["result_count"], 1);
    assert_eq!(expected["truncated"], false);
    let exact = expected.to_string().len();
    for (id, budget, count, truncated) in [(3, exact, 1, false), (4, exact - 2, 0, true)] {
        let response = client.call_tool(
            id,
            "recall_search",
            json!({"query":"Paxos","max_bytes":budget}),
        );
        let result = &response["result"];
        let structured = &result["structuredContent"];
        let text = result["content"][0]["text"].as_str().unwrap();
        assert!(text.len() <= budget);
        assert!(structured.to_string().len() <= budget);
        assert_eq!(serde_json::from_str::<Value>(text).unwrap(), *structured);
        assert_eq!(structured["result_count"], count);
        assert_eq!(structured["truncated"], truncated);
    }
    for (id, budget) in [(5, 0), (6, 1), (7, 262145)] {
        let response = client.call_tool(
            id,
            "recall_search",
            json!({"query":"Paxos","max_bytes":budget}),
        );
        assert_eq!(response["result"]["isError"], true, "{response}");
    }
}

#[test]
fn mcp_status_declares_annotations() {
    let sandbox = RecallSandbox::new();
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));

    let resp = client.request("tools/list", 2, json!({}));
    let tool = resp["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "recall_status")
        .cloned()
        .unwrap();
    assert_eq!(tool["annotations"]["readOnlyHint"], true);
    assert_eq!(tool["annotations"]["openWorldHint"], false);
}

#[test]
fn mcp_search_emits_both_channels_with_the_full_payload() {
    let sandbox = RecallSandbox::new();
    let vault = indexed_sandbox(&sandbox);
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));

    let resp = client.call_tool(2, "recall_search", json!({"query": "Paxos"}));
    let result = &resp["result"];

    // Channel 1: text, for clients that forward only content[].text. It is
    // the same payload pretty-printed, so it must parse and carry the same
    // facts — not a second, hand-written rendering that can drift.
    let text = result["content"][0]["text"].as_str().expect("text channel");
    let from_text: Value = serde_json::from_str(text)
        .unwrap_or_else(|e| panic!("text channel is not JSON: {e}\n{text}"));
    assert_eq!(from_text, result["structuredContent"], "channels disagree");
    assert!(text.contains("gamma.md"), "text channel: {text}");

    // Channel 2: structuredContent, for the Claude Code CLI.
    let results = result["structuredContent"]["results"]
        .as_array()
        .expect("structuredContent.results");
    assert_eq!(results.len(), 1, "expected one Paxos hit: {results:?}");
    let hit = &results[0];

    assert!(hit["path"].as_str().unwrap().ends_with("gamma.md"));
    // `line` must be a number the agent can compute with, not "12-40".
    assert!(hit["line"].is_i64(), "line must be an integer: {hit}");
    assert!(hit["line"].as_i64().unwrap() >= 1);
    assert_eq!(hit["date_source"], "mtime");
    assert_eq!(hit["collection"], "test");
    assert!(hit["score"].is_number());
    assert!(hit["content"].as_str().unwrap().contains("Paxos"));
    // Unknowns are explicit nulls, never omitted or synthesized.
    assert!(hit["status"].is_null(), "status should be null: {hit}");
    assert!(hit["id"].is_string());
    assert!(hit["revision"].is_string());
    let args = json!({"collection":"test","document_id":hit["id"],"revision":hit["revision"]});
    let exact = client.call_tool(3, "recall_note_get", args.clone());
    assert_eq!(
        exact["result"]["structuredContent"]["content"],
        std::fs::read_to_string(vault.path().join("gamma.md")).unwrap()
    );
    let output = sandbox
        .cmd()
        .args([
            "note-get",
            "--collection",
            "test",
            "--document-id",
            hit["id"].as_str().unwrap(),
            "--revision",
            hit["revision"].as_str().unwrap(),
        ])
        .assert()
        .success();
    let cli: Value = serde_json::from_slice(&output.get_output().stdout).unwrap();
    assert_eq!(cli, exact["result"]["structuredContent"]);
    let citation = json!({"source":"Paxos note", "document":{"document_id":hit["id"],"revision":hit["revision"]}});
    let memory = json!({"collection":"test","id":"paxos-claim","content":"Paxos claim","namespace":"project","idempotency_key":"paxos-create","sources":[citation]});
    let written = client.call_tool(5, "recall_remember", memory.clone());
    assert_eq!(
        written["result"]["structuredContent"]["sources"][0]["document"],
        json!({"document_id":hit["id"],"revision":hit["revision"]})
    );
    let context = || json!({"collection":"test"});
    let before = client.call_tool(6, "recall_context", context());
    assert_eq!(
        before["result"]["structuredContent"]["results"][0]["source_revision_changed"],
        false
    );
    std::fs::write(vault.path().join("gamma.md"), "Different contents").unwrap();
    let stale = client.call_tool(4, "recall_note_get", args);
    assert_eq!(stale["result"]["isError"], true);
    let after = client.call_tool(7, "recall_context", context());
    let claim = &after["result"]["structuredContent"]["results"][0];
    assert_eq!(claim["source_revision_changed"], true);
    assert_eq!(claim["freshness"], "needs_review");
    let replay = client.call_tool(10, "recall_remember", memory.clone());
    assert_eq!(
        replay["result"]["structuredContent"],
        written["result"]["structuredContent"]
    );
    let mut invalid = memory;
    invalid["id"] = json!("stale-claim");
    invalid["idempotency_key"] = json!("stale-create");
    assert_eq!(
        client.call_tool(8, "recall_remember", invalid)["result"]["isError"],
        true
    );
    std::fs::remove_file(vault.path().join("gamma.md")).unwrap();
    let missing = client.call_tool(9, "recall_context", context());
    assert_eq!(
        missing["result"]["structuredContent"]["results"][0]["source_unavailable"],
        true
    );
}

#[test]
fn mcp_search_no_results_still_answers_on_both_channels() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));

    let resp = client.call_tool(2, "recall_search", json!({"query": "zzzznotaword"}));
    assert!(resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("No results"));
    assert_eq!(resp["result"]["structuredContent"]["result_count"], 0);
    let expected = &resp["result"]["structuredContent"];
    let exact = expected.to_string().len();
    let bounded = client.call_tool(
        3,
        "recall_search",
        json!({"query":"zzzznotaword","max_bytes":exact}),
    );
    let text = bounded["result"]["content"][0]["text"].as_str().unwrap();
    assert!(text.len() <= exact);
    assert_eq!(serde_json::from_str::<Value>(text).unwrap(), *expected);
}

#[test]
fn mcp_search_honors_before_and_after_bounds() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));

    let unbounded = client.call_tool(2, "recall_search", json!({"query": "quokka"}));
    assert_eq!(unbounded["result"]["structuredContent"]["result_count"], 1);
    assert_eq!(
        unbounded["result"]["structuredContent"]["results"][0]["date"],
        "2020-01-02"
    );
    assert_eq!(
        unbounded["result"]["structuredContent"]["results"][0]["date_source"],
        "filename"
    );

    // `before` excludes it: the note is dated after the bound.
    let bounded = client.call_tool(
        3,
        "recall_search",
        json!({"query": "quokka", "before": "2019-12-31"}),
    );
    assert_eq!(bounded["result"]["structuredContent"]["result_count"], 0);

    // A window that contains it keeps it.
    let windowed = client.call_tool(
        4,
        "recall_search",
        json!({"query": "quokka", "after": "2020-01-01", "before": "2020-12-31"}),
    );
    assert_eq!(windowed["result"]["structuredContent"]["result_count"], 1);
    let invalid = client.call_tool(
        5,
        "recall_search",
        json!({"query": "quokka", "before": "2020-1-2"}),
    );
    assert_eq!(invalid["result"]["isError"], true);
}

#[test]
fn mcp_status_emits_both_channels() {
    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let mut client = McpClient::spawn(&sandbox);
    let _ = client.request("initialize", 1, json!({}));

    let resp = client.call_tool(2, "recall_status", json!({}));
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    assert!(text.contains("recall index:"), "text channel: {text}");

    let structured = &resp["result"]["structuredContent"];
    assert_eq!(structured["vector_search_available"], false);
    assert!(structured["files"].as_i64().unwrap() >= 4);
    assert_eq!(structured["collections"][0]["name"], "test");
}

#[tokio::test]
async fn rmcp_sdk_stdio_client_searches_fixture() {
    use rmcp::{
        model::{CallToolRequestParams, ClientConfig},
        ServiceExt,
    };

    let sandbox = RecallSandbox::new();
    let _vault = indexed_sandbox(&sandbox);
    let mut command = tokio::process::Command::from(sandbox.raw_cmd());
    let mut child = command
        .arg("serve")
        .kill_on_drop(true)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn SDK stdio server");
    let transport = (child.stdout.take().unwrap(), child.stdin.take().unwrap());
    let client = tokio::time::timeout(
        Duration::from_secs(20),
        ClientConfig::default().serve(transport),
    )
    .await
    .expect("SDK stdio initialization timed out")
    .expect("initialize SDK stdio client");
    let result =
        tokio::time::timeout(
            Duration::from_secs(20),
            client.call_tool(CallToolRequestParams::new("recall_search").with_arguments(
                serde_json::from_value(json!({"query":"quick brown fox"})).unwrap(),
            )),
        )
        .await
        .expect("SDK stdio search timed out")
        .expect("call recall_search over SDK stdio");
    let payload = result.structured_content.expect("structured search result");
    assert!(payload.to_string().contains("quick brown fox"), "{payload}");
}

#[test]
fn mcp_unknown_method_returns_error() {
    let sandbox = RecallSandbox::new();
    let mut client = McpClient::spawn(&sandbox);

    let _ = client.request("initialize", 2, json!({}));
    let resp = client.request("definitely/not/a/method", 1, json!({}));
    assert_eq!(resp["error"]["code"], -32601);
}
