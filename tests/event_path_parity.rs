mod common;

use common::RecallSandbox;
use recall::{
    archive::EventArchive,
    capture::{CaptureDecision, CapturePolicy},
    contracts::EventV1,
    harness_import::{import_path, SourceFormat},
    ingest::{import_jsonl_with_capture, ImportPolicy, RecordOutcome},
    manifest::Manifest,
};
use serde_json::Value;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Stdio};
use std::time::{Duration, Instant};
use tempfile::tempdir;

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
            .unwrap();
        Self {
            stdin: child.stdin.take().unwrap(),
            stdout: BufReader::new(child.stdout.take().unwrap()),
            child,
        }
    }

    fn request(&mut self, method: &str, id: i64, params: Value) -> Value {
        let params = if method == "initialize" {
            serde_json::json!({"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"event-parity","version":"1"}})
        } else {
            params
        };
        writeln!(
            self.stdin,
            "{}",
            serde_json::json!({"jsonrpc":"2.0","id":id,"method":method,"params":params})
        )
        .unwrap();
        self.stdin.flush().unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut line = String::new();
        loop {
            line.clear();
            self.stdout.read_line(&mut line).unwrap();
            assert!(
                !line.is_empty(),
                "stdio MCP server closed before responding"
            );
            let value: Value = serde_json::from_str(line.trim()).unwrap();
            if value["id"].as_i64() == Some(id) {
                if method == "initialize" {
                    writeln!(
                        self.stdin,
                        "{{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}}"
                    )
                    .unwrap();
                    self.stdin.flush().unwrap();
                }
                return value;
            }
            assert!(Instant::now() < deadline, "timed out waiting for {method}");
        }
    }

    fn call_tool(&mut self, id: i64, name: &str, arguments: Value) -> Value {
        self.request(
            "tools/call",
            id,
            serde_json::json!({"name":name,"arguments":arguments}),
        )
    }
}

impl Drop for McpClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct TestServer(Child);
impl Drop for TestServer {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn ingest_then_capture_same_normalized_event_is_duplicate_in_collection_scope() {
    let sandbox = RecallSandbox::new();
    let vault_dir = tempdir().unwrap();
    let vault = vault_dir.path().join("vault");
    fs::create_dir(&vault).unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(&vault)
        .args(["--name", "notes"])
        .assert()
        .success();

    let manifest_path = Manifest::path_for_database(sandbox.db_path());
    let manifest = Manifest::load(&manifest_path).unwrap();
    let collection_id = manifest
        .collections
        .iter()
        .find(|collection| collection.name == "notes")
        .unwrap()
        .id
        .clone();

    let mut event: EventV1 =
        serde_json::from_str(include_str!("../schemas/event-v1.example.json")).unwrap();
    event.namespace = "org.example".into();
    event.source_id = "allowed".into();
    event.event_id = "evt-path-parity".into();
    event.revision = 1;
    event.content_hash = "hash".into();
    event.retained_payload_hash = "payload-hash".into();
    event
        .scope
        .extensions
        .insert("id".into(), collection_id.clone().into());

    let policy = ImportPolicy {
        namespace: "org.example".into(),
        source_id: "allowed".into(),
        collection_id: collection_id.clone(),
        collection_name: Some("notes".into()),
    };
    let capture_policy: CapturePolicy = serde_json::from_str(
        r#"{"allowed_sources":["meeting-notes"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    let captured = match capture_policy.apply(&event, "terminal") {
        CaptureDecision::Captured(event) => event,
        other => panic!("event should pass capture policy: {other:?}"),
    };

    let archive_path = sandbox.home.path().join("events.jsonl");
    let archive = EventArchive::open(&archive_path).unwrap();
    let input = sandbox.home.path().join("normalized.jsonl");
    fs::write(
        &input,
        format!("{}\n", serde_json::to_string(&event).unwrap()),
    )
    .unwrap();
    let ingested = import_jsonl_with_capture(
        fs::File::open(&input).unwrap(),
        &archive,
        &policy,
        &capture_policy,
        "terminal",
    )
    .unwrap();
    assert_eq!(ingested.len(), 1);
    assert_eq!(ingested[0].outcome, RecordOutcome::Accepted);

    assert_eq!(captured, event);
    let captured_line = sandbox.home.path().join("captured.jsonl");
    fs::write(
        &captured_line,
        format!("{}\n", serde_json::to_string(&captured).unwrap()),
    )
    .unwrap();
    let captured_outcome = import_jsonl_with_capture(
        fs::File::open(&captured_line).unwrap(),
        &archive,
        &policy,
        &capture_policy,
        "terminal",
    )
    .unwrap();
    assert_eq!(captured_outcome.len(), 1);
    assert_eq!(captured_outcome[0].outcome, RecordOutcome::Duplicate);

    let contents = fs::read_to_string(&archive_path).unwrap();
    assert_eq!(contents.matches("\"record\":\"event\"").count(), 1);
    let record: serde_json::Value = serde_json::from_str(
        contents
            .lines()
            .find(|line| line.contains("\"record\":\"event\""))
            .unwrap(),
    )
    .unwrap();
    assert_eq!(record["event"]["scope"]["id"], collection_id);
    assert_eq!(record["event"]["content"]["value"], event.content.value);
}
#[test]
fn stdio_and_authenticated_http_event_context_have_parity() {
    let sandbox = RecallSandbox::new();
    let vault_dir = tempdir().unwrap();
    let vault = vault_dir.path().join("vault");
    fs::create_dir(&vault).unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(&vault)
        .args(["--name", "notes"])
        .assert()
        .success();

    let input = sandbox.home.path().join("context.jsonl");
    let mut anchor: serde_json::Value =
        serde_json::from_slice(include_bytes!("fixtures/http-event.jsonl")).unwrap();
    anchor["session_id"] = serde_json::json!("parity-session");
    anchor["scope"]["id"] = serde_json::json!("notes");
    let mut neighbor = anchor.clone();
    neighbor["event_id"] = serde_json::json!("parity-neighbor");
    neighbor["content"]["value"] = serde_json::json!("neighbor evidence");
    fs::write(&input, format!("{anchor}\n{neighbor}\n")).unwrap();
    sandbox
        .cmd()
        .args([
            "ingest",
            "--source-id",
            "test-source",
            "--namespace",
            "test-ns",
            "--collection",
            "notes",
        ])
        .arg(&input)
        .assert()
        .success();

    let stdio = |args| {
        let mut client = McpClient::spawn(&sandbox);
        let _ = client.request("initialize", 1, serde_json::json!({}));
        client.call_tool(2, "recall_event_context", args)
    };
    let base = serde_json::json!({"collection":"notes","namespace":"test-ns","source_id":"test-source","event_id":"event-allowed","revision":1});
    let bounded_args = |max_events, max_bytes| {
        let mut args = base.clone();
        args["max_events"] = serde_json::json!(max_events);
        args["max_bytes"] = serde_json::json!(max_bytes);
        args
    };
    let stdio_bounded = stdio(bounded_args(1, 65536));
    assert_eq!(stdio_bounded["result"]["isError"], true);

    let date_event = sandbox.home.path().join("dated-session.jsonl");
    let mut dated: serde_json::Value =
        serde_json::from_slice(include_bytes!("fixtures/http-event.jsonl")).unwrap();
    dated["namespace"] = serde_json::json!("test-ns");
    dated["source_id"] = serde_json::json!("date-source");
    dated["scope"]["id"] = serde_json::json!("notes");
    dated["scope"]["project"] = serde_json::json!("storage");
    dated["session_id"] = serde_json::json!("dated-session");
    dated["times"]["occurred_at"] = serde_json::json!("2026-12-02T10:00:00Z");
    dated["lineage"]["root_event_id"] = serde_json::json!("dated-event");
    dated["event_id"] = serde_json::json!("dated-event");
    dated["metadata"]["outcome"] = serde_json::json!("failure");
    std::fs::write(&date_event, dated.to_string() + "\n").unwrap();
    sandbox
        .cmd()
        .args([
            "ingest",
            "--source-id",
            "date-source",
            "--namespace",
            "test-ns",
            "--collection",
            "notes",
        ])
        .arg(&date_event)
        .assert()
        .success();
    let undated_event = sandbox.home.path().join("undated-session.jsonl");
    let mut undated = dated.clone();
    undated["scope"]["id"] = serde_json::json!("notes");
    undated["scope"]["project"] = serde_json::json!("another-project");
    undated["session_id"] = serde_json::json!("undated-session");
    undated["event_id"] = serde_json::json!("undated-event");
    undated["lineage"]["root_event_id"] = serde_json::json!("undated-event");
    undated["times"]["occurred_at"] = serde_json::Value::Null;
    undated["metadata"]
        .as_object_mut()
        .unwrap()
        .remove("outcome");
    std::fs::write(&undated_event, undated.to_string() + "\n").unwrap();
    sandbox
        .cmd()
        .args([
            "ingest",
            "--source-id",
            "date-source",
            "--namespace",
            "test-ns",
            "--collection",
            "notes",
        ])
        .arg(&undated_event)
        .assert()
        .success();
    let credentials = sandbox.home.path().join("credentials.json");
    fs::write(&credentials, serde_json::to_vec(&serde_json::json!({"principals":[{
        "principal":"reader","token":"event-parity-token","capabilities":["search","forget"],"collections":["notes"],"origins":["https://client.example"]
    }]})).unwrap()).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&credentials, fs::Permissions::from_mode(0o600)).unwrap();
    }
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap().to_string();
    drop(listener);
    let _server = TestServer(
        sandbox
            .raw_cmd()
            .args(["serve", "--http", &address, "--credentials"])
            .arg(&credentials)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap(),
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    while std::net::TcpStream::connect(&address).is_err() {
        assert!(Instant::now() < deadline, "HTTP server failed to start");
        std::thread::sleep(Duration::from_millis(20));
    }
    let endpoint = format!("http://{address}/mcp");
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .build()
        .unwrap();
    let send = |_id, session: Option<&str>, body| {
        let mut request = client
            .post(&endpoint)
            .bearer_auth("event-parity-token")
            .header("Origin", "https://client.example")
            .header("Accept", "application/json, text/event-stream")
            .header("MCP-Protocol-Version", "2025-03-26")
            .json(&body);
        if let Some(session) = session {
            request = request.header("Mcp-Session-Id", session);
        }
        let response = request.send().unwrap();
        let status = response.status();
        let session = response
            .headers()
            .get("Mcp-Session-Id")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let text = response.text().unwrap();
        let body: serde_json::Value = if text.is_empty() {
            serde_json::Value::Null
        } else if text.contains("data: ") {
            serde_json::from_str(
                text.lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .next_back()
                    .unwrap(),
            )
            .unwrap()
        } else {
            serde_json::from_str(&text).unwrap()
        };
        (status, body, session)
    };
    let (status, _, session) = send(
        1,
        None,
        serde_json::json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"parity","version":"1"}}}),
    );
    assert_eq!(status, 200);
    let session = session.unwrap();
    assert_eq!(
        send(
            2,
            Some(&session),
            serde_json::json!({"jsonrpc":"2.0","method":"notifications/initialized"})
        )
        .0,
        202
    );
    let mut stdio_client = McpClient::spawn(&sandbox);
    stdio_client.request("initialize", 1, serde_json::json!({}));
    let blocked = stdio_client.call_tool(
        21,
        "recall_forget_event",
        serde_json::json!({"collection":"notes","namespace":"test-ns","source_id":"test-source","event_id":"event-allowed"}),
    );
    assert_eq!(blocked["result"]["isError"], true);
    assert!(blocked["result"]["content"][0]["text"]
        .as_str()
        .is_some_and(|text| text.contains("Hosted Recall owns this data root")));
    let stdio_summary = stdio_client.call_tool(
        2,
        "recall_session_summary",
        serde_json::json!({"collection":"notes","source_id":"test-source"}),
    );
    let http_summary = send(10, Some(&session), serde_json::json!({"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"recall_session_summary","arguments":{"collection":"notes","source_id":"test-source"}}})).1;
    assert_eq!(
        http_summary["result"]["structuredContent"],
        stdio_summary["result"]["structuredContent"]
    );
    let output = sandbox
        .cmd()
        .args([
            "events",
            "--collection",
            "notes",
            "sessions",
            "--source-id",
            "test-source",
        ])
        .assert()
        .success();
    let cli: Value = serde_json::from_slice(&output.get_output().stdout).unwrap();
    assert_eq!(cli, stdio_summary["result"]["structuredContent"]);
    assert_eq!(
        stdio_summary["result"]["structuredContent"]["session_count"],
        1
    );
    for (id, args, expected) in [
        (
            11,
            serde_json::json!({"collection":"notes","namespace":"test-ns","source_id":"test-source"}),
            1,
        ),
        (
            12,
            serde_json::json!({"collection":"notes","namespace":"test-ns","source_id":"other-source"}),
            0,
        ),
        (
            13,
            serde_json::json!({"collection":"notes","source_id":"date-source","after":"2026-12-02T10:00:00Z","before":"2026-12-03T00:00:00Z"}),
            1,
        ),
        (
            14,
            serde_json::json!({"collection":"notes","outcome":"failure","source_id":"date-source"}),
            1,
        ),
        (
            15,
            serde_json::json!({"collection":"notes","outcome":"success","source_id":"date-source"}),
            0,
        ),
        (
            16,
            serde_json::json!({"collection":"notes","source_id":"date-source","project":"storage","harness":dated["provenance"]["source"]}),
            1,
        ),
        (
            17,
            serde_json::json!({"collection":"notes","source_id":"date-source","project":"storage","harness":"not-this-harness"}),
            0,
        ),
    ] {
        let local = stdio_client.call_tool(id, "recall_session_summary", args.clone());
        let remote = send(id, Some(&session), serde_json::json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"recall_session_summary","arguments":args}})).1;
        assert_eq!(
            local["result"]["structuredContent"],
            remote["result"]["structuredContent"]
        );
        assert_eq!(
            local["result"]["structuredContent"]["session_count"],
            expected
        );
    }
    let harness = dated["provenance"]["source"].as_str().unwrap();
    let summary = sandbox
        .cmd()
        .args([
            "events",
            "--collection",
            "notes",
            "sessions",
            "--project",
            "storage",
            "--harness",
            harness,
        ])
        .assert()
        .success();
    let summary: Value = serde_json::from_slice(&summary.get_output().stdout).unwrap();
    let mcp_summary = stdio_client.call_tool(
        19,
        "recall_session_summary",
        serde_json::json!({"collection":"notes","project":"storage","harness":harness}),
    );
    assert_eq!(summary["sessions"][0]["session_id"], "dated-session");
    assert_eq!(summary, mcp_summary["result"]["structuredContent"]);
    let args = serde_json::json!({"collection":"notes","query":"fixture evidence","project":"storage","harness":harness});
    let local = stdio_client.call_tool(18, "recall_event_search", args.clone());
    let remote = send(18, Some(&session), serde_json::json!({"jsonrpc":"2.0","id":18,"method":"tools/call","params":{"name":"recall_event_search","arguments":args}})).1;
    let cli = sandbox
        .cmd()
        .args([
            "events",
            "--collection",
            "notes",
            "search",
            "fixture evidence",
            "--project",
            "storage",
            "--harness",
            harness,
        ])
        .assert()
        .success();
    let cli: Value = serde_json::from_slice(&cli.get_output().stdout).unwrap();
    assert_eq!(cli["result_count"], 1);
    assert_eq!(cli["events"][0]["event_id"], "dated-event");
    assert_eq!(cli, local["result"]["structuredContent"]);
    assert_eq!(cli, remote["result"]["structuredContent"]);
    let call = |id, arguments| {
        send(id, Some(&session), serde_json::json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"recall_event_context","arguments":arguments}})).1
    };
    let http_bounded = call(3, bounded_args(1, 65536));
    assert_eq!(http_bounded["error"]["code"], -32602);
    let missing_args = {
        let mut args = base.clone();
        args["event_id"] = serde_json::json!("not-present");
        args
    };
    let stdio_missing = stdio(missing_args.clone());
    let http_missing = call(5, missing_args);
    assert_eq!(stdio_missing["result"]["isError"], true);
    assert_eq!(http_missing["error"]["code"], -32004);
    assert!(stdio(serde_json::json!({"collection":"other","namespace":"test-ns","source_id":"test-source","event_id":"event-allowed","revision":1}))["result"]["isError"].as_bool().unwrap());
    let denied = call(
        7,
        serde_json::json!({"collection":"other","namespace":"test-ns","source_id":"test-source","event_id":"event-allowed","revision":1}),
    );
    assert_eq!(denied["error"]["code"], -32004);

    let forgotten = send(20, Some(&session), serde_json::json!({"jsonrpc":"2.0","id":20,"method":"tools/call","params":{"name":"recall_forget_event","arguments":{"collection":"notes","namespace":"test-ns","source_id":"test-source","event_id":"event-allowed"}}})).1;
    assert!(
        forgotten["result"]["structuredContent"].is_object(),
        "{forgotten}"
    );
    assert_eq!(stdio(base.clone())["result"]["isError"], true);
    assert_eq!(call(9, base)["error"]["code"], -32004);
}
#[test]
fn retained_capture_search_and_exact_read_have_stdio_http_parity() {
    let sandbox = RecallSandbox::new();
    let vault_dir = tempdir().unwrap();
    let vault = vault_dir.path().join("vault");
    fs::create_dir(&vault).unwrap();
    for (name, date, status) in [
        ("proposal", "2026-09-01", "superseded"),
        ("decision", "2026-10-01", "current"),
        ("speculation", "2026-11-01", "draft"),
    ] {
        fs::write(vault.join(format!("{name}.md")), format!("---\ndate: {date}\nstatus: {status}\n---\n\n# Storage\n\nStorage decision: {name}\n")).unwrap();
    }
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(&vault)
        .args(["--name", "notes"])
        .assert()
        .success();
    sandbox
        .cmd()
        .args(["index", "--collection", "notes"])
        .assert()
        .success();

    let input = sandbox.home.path().join("parity-omp.jsonl");
    fs::write(&input, include_bytes!("fixtures/omp-branch.jsonl")).unwrap();
    sandbox
        .cmd()
        .args([
            "ingest",
            "--format",
            "omp",
            "--source-id",
            "omp-parity",
            "--namespace",
            "test-ns",
            "--collection",
            "notes",
        ])
        .arg(&input)
        .assert()
        .success();
    sandbox
        .cmd()
        .args([
            "memory",
            "--collection",
            "notes",
            "create",
            "parity-memory",
            "--namespace",
            "project",
            "--content",
            "verifiedfixture evidence",
            "--idempotency-key",
            "parity-create",
        ])
        .assert()
        .success();
    let credentials = sandbox.home.path().join("capture-credentials.json");
    fs::write(&credentials, serde_json::to_vec(&serde_json::json!({"principals":[{
        "principal":"reader","token":"capture-parity-token","capabilities":["search"],"collections":["notes"],"origins":["https://client.example"]
    }]})).unwrap()).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&credentials, fs::Permissions::from_mode(0o600)).unwrap();
    }
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap().to_string();
    drop(listener);
    let _server = TestServer(
        sandbox
            .raw_cmd()
            .args(["serve", "--http", &address, "--credentials"])
            .arg(&credentials)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    while std::net::TcpStream::connect(&address).is_err() {
        assert!(Instant::now() < deadline, "HTTP server failed to start");
        std::thread::sleep(Duration::from_millis(20));
    }
    let endpoint = format!("http://{address}/mcp");
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .build()
        .unwrap();
    let send = |session: Option<&str>, body| {
        let mut request = client
            .post(&endpoint)
            .bearer_auth("capture-parity-token")
            .header("Origin", "https://client.example")
            .header("Accept", "application/json, text/event-stream")
            .header("MCP-Protocol-Version", "2025-03-26")
            .json(&body);
        if let Some(session) = session {
            request = request.header("Mcp-Session-Id", session);
        }
        let response = request.send().unwrap();
        let status = response.status();
        let session = response
            .headers()
            .get("Mcp-Session-Id")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let text = response.text().unwrap();
        let body: Value = if text.is_empty() {
            Value::Null
        } else if text.contains("data: ") {
            serde_json::from_str(
                text.lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .next_back()
                    .unwrap(),
            )
            .unwrap()
        } else {
            serde_json::from_str(&text).unwrap()
        };
        (status, body, session)
    };
    let (status, _, session) = send(
        None,
        serde_json::json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"parity","version":"1"}}}),
    );
    assert_eq!(status, 200);
    let session = session.unwrap();
    assert_eq!(
        send(
            Some(&session),
            serde_json::json!({"jsonrpc":"2.0","method":"notifications/initialized"})
        )
        .0,
        202
    );

    let archive = EventArchive::open(sandbox.home.path().join("events.jsonl")).unwrap();
    let manifest = Manifest::load(Manifest::path_for_database(sandbox.db_path())).unwrap();
    let collection_id = &manifest
        .collections
        .iter()
        .find(|entry| entry.name == "notes")
        .unwrap()
        .id;
    let page = archive
        .discover(
            collection_id,
            Some("test-ns"),
            Some("omp-parity"),
            None,
            None,
        )
        .unwrap();
    let retained = page
        .events
        .iter()
        .find(|event| event.content.value.to_string().contains("fixture"))
        .unwrap_or(&page.events[0]);
    let query = retained
        .content
        .value
        .as_str()
        .and_then(|text| text.split_whitespace().next())
        .unwrap_or("fixture");
    let base = serde_json::json!({"collection":"notes","namespace":retained.namespace,"source_id":retained.source_id,"event_id":retained.event_id,"revision":retained.revision});
    let mut stdio = McpClient::spawn(&sandbox);
    stdio.request("initialize", 1, serde_json::json!({}));
    let search_args =
        serde_json::json!({"collection":"notes","query":query,"source_id":retained.source_id});
    let local_search = stdio.call_tool(2, "recall_event_search", search_args.clone());
    let remote = |id, name: &str, args: Value| {
        send(Some(&session), serde_json::json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":name,"arguments":args}})).1
    };
    let args = serde_json::json!({"query":query,"collection":"notes","source_kind":"event","source_id":retained.source_id});
    let local = stdio.call_tool(50, "recall_search", args.clone());
    let hosted = remote(51, "recall_search", args.clone());
    let cli = sandbox
        .cmd()
        .args([
            "search",
            "--source-kind",
            "event",
            "--collection",
            "notes",
            "--source-id",
            "omp-parity",
            "--",
            query,
        ])
        .assert()
        .success();
    let expected: Value = serde_json::from_slice(&cli.get_output().stdout).unwrap();
    assert_eq!(expected["results"][0]["event_id"], retained.event_id);
    assert_eq!(expected["results"][0]["historical"], true);
    assert_eq!(expected["results"][0]["source_kind"], "event");
    assert_eq!(expected, local["result"]["structuredContent"]);
    assert_eq!(expected, hosted["result"]["structuredContent"]);
    let mut current = args.clone();
    current["view"] = serde_json::json!("current");
    let local = stdio.call_tool(56, "recall_search", current.clone());
    let hosted = remote(57, "recall_search", current);
    let cli = sandbox
        .cmd()
        .args([
            "search",
            "--source-kind",
            "event",
            "--collection",
            "notes",
            "--view",
            "current",
            "--",
            query,
        ])
        .assert()
        .success();
    let empty: Value = serde_json::from_slice(&cli.get_output().stdout).unwrap();
    assert_eq!(empty["results"], serde_json::json!([]));
    assert_eq!(empty, local["result"]["structuredContent"]);
    assert_eq!(empty, hosted["result"]["structuredContent"]);
    let mut invalid = args.clone();
    invalid["view"] = serde_json::json!("current");
    invalid["after"] = serde_json::json!("not-a-date");
    assert_eq!(
        stdio.call_tool(58, "recall_search", invalid.clone())["result"]["isError"],
        true
    );
    assert!(remote(59, "recall_search", invalid).get("error").is_some());
    sandbox
        .cmd()
        .args([
            "search",
            "--source-kind",
            "event",
            "--collection",
            "notes",
            "--view",
            "current",
            "--after",
            "not-a-date",
            "--",
            query,
        ])
        .assert()
        .failure()
        .stderr(predicates::str::contains("RFC3339"));
    let mut denied = args;
    denied["collection"] = serde_json::json!("other");
    let denied = remote(52, "recall_search", denied);
    assert!(denied.get("error").is_some(), "{denied}");
    let memory = serde_json::json!({"query":"verifiedfixture","collection":"notes","source_kind":"memory","view":"current"});
    let local_memory = stdio.call_tool(53, "recall_search", memory.clone());
    let hosted_memory = remote(54, "recall_search", memory.clone());
    let cli_memory = sandbox
        .cmd()
        .args([
            "search",
            "verifiedfixture",
            "--source-kind",
            "memory",
            "--collection",
            "notes",
            "--view",
            "current",
        ])
        .assert()
        .success();
    let expected: Value = serde_json::from_slice(&cli_memory.get_output().stdout).unwrap();
    assert_eq!(expected["results"][0]["id"], "parity-memory");
    assert_eq!(expected["results"][0]["freshness"], "needs_review");
    assert_eq!(expected, hosted_memory["result"]["structuredContent"]);
    assert_eq!(expected, local_memory["result"]["structuredContent"]);
    let updated_at = expected["results"][0]["updated_at"].as_str().unwrap();
    chrono::DateTime::parse_from_rfc3339(updated_at).unwrap();
    for (index, (after, count)) in [(updated_at, 1), ("9999-01-01T00:00:00Z", 0)]
        .into_iter()
        .enumerate()
    {
        let mut dated = memory.clone();
        dated["after"] = serde_json::json!(after);
        let local = stdio.call_tool(70 + index as i64, "recall_search", dated.clone());
        let hosted = remote(70 + index as u64, "recall_search", dated);
        let cli = sandbox
            .cmd()
            .args([
                "search",
                "verifiedfixture",
                "--source-kind",
                "memory",
                "--collection",
                "notes",
                "--view",
                "current",
                "--after",
                after,
            ])
            .assert()
            .success();
        let output: Value = serde_json::from_slice(&cli.get_output().stdout).unwrap();
        assert_eq!(output["result_count"], count);
        assert_eq!(output, local["result"]["structuredContent"]);
        assert_eq!(output, hosted["result"]["structuredContent"]);
    }
    let mut bounded = memory;
    bounded["max_bytes"] = serde_json::json!(100);
    let response = remote(55, "recall_search", bounded);
    let result = &response["result"]["structuredContent"];
    assert_eq!(result["truncated"], true);
    assert_eq!(result["results"], serde_json::json!([]));
    assert!(result.to_string().len() <= 100);
    for (offset, (view, expected)) in [("all", 3), ("current", 1), ("history", 2)]
        .into_iter()
        .enumerate()
    {
        let args = serde_json::json!({"collection":"notes","query":"storage decision","view":view});
        let local = stdio.call_tool(40 + offset as i64, "recall_search", args.clone());
        let hosted = remote(43 + offset as u64, "recall_search", args);
        for response in [local, hosted] {
            assert_eq!(
                response["result"]["structuredContent"]["result_count"],
                expected
            );
        }
        let output = sandbox
            .cmd()
            .args([
                "search",
                "storage decision",
                "--collection",
                "notes",
                "--view",
                view,
                "--format",
                "json",
            ])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone();
        let cli: Value = serde_json::from_slice(&output).unwrap();
        assert_eq!(cli["results"].as_array().unwrap().len(), expected);
    }
    let all = stdio.call_tool(
        60,
        "recall_search",
        serde_json::json!({"collection":"notes","query":"storage decision"}),
    );
    let mut cursor = 0;
    for expected in all["result"]["structuredContent"]["results"]
        .as_array()
        .unwrap()
    {
        let args = serde_json::json!({"collection":"notes","query":"storage decision","limit":1,"cursor":cursor});
        let local = stdio.call_tool(61, "recall_search", args.clone());
        let hosted = remote(62, "recall_search", args);
        let page = &local["result"]["structuredContent"];
        assert_eq!(page["results"][0]["id"], expected["id"]);
        assert_eq!(*page, hosted["result"]["structuredContent"]);
        let output = sandbox
            .cmd()
            .args([
                "search",
                "storage decision",
                "--collection",
                "notes",
                "--limit",
                "1",
                "--cursor",
                &cursor.to_string(),
            ])
            .assert()
            .success();
        assert_eq!(
            serde_json::from_slice::<Value>(&output.get_output().stdout).unwrap(),
            *page
        );
        cursor += 1;
        if cursor < 3 {
            assert_eq!(page["next_cursor"], cursor);
        } else {
            assert!(page["next_cursor"].is_null());
        }
    }
    let remote_search = remote(3, "recall_event_search", search_args);
    assert_eq!(
        local_search["result"]["structuredContent"],
        remote_search["result"]["structuredContent"]
    );
    let output = sandbox
        .cmd()
        .args([
            "events",
            "--collection",
            "notes",
            "search",
            "--source-id",
            &retained.source_id,
            "--",
            query,
        ])
        .assert()
        .success();
    let cli: Value = serde_json::from_slice(&output.get_output().stdout).unwrap();
    assert_eq!(cli, local_search["result"]["structuredContent"]);
    let scoped_args = serde_json::json!({"collection":"notes","query":query,"source_id":retained.source_id,"session_id":retained.session_id.as_ref().and_then(Option::as_ref).unwrap()});
    let scoped_local = stdio.call_tool(26, "recall_event_search", scoped_args.clone());
    let scoped_remote = remote(27, "recall_event_search", scoped_args);
    assert_eq!(
        scoped_local["result"]["structuredContent"],
        scoped_remote["result"]["structuredContent"]
    );
    assert!(
        scoped_local["result"]["structuredContent"]["result_count"]
            .as_u64()
            .unwrap()
            > 0
    );
    let missing_args =
        serde_json::json!({"collection":"notes","query":query,"session_id":"not-a-session"});
    assert_eq!(
        stdio.call_tool(28, "recall_event_search", missing_args.clone())["result"]
            ["structuredContent"]["result_count"],
        0
    );
    assert_eq!(
        remote(29, "recall_event_search", missing_args)["result"]["structuredContent"]
            ["result_count"],
        0
    );
    let session_args =
        serde_json::json!({"collection":"notes","namespace":"test-ns","source_id":"omp-parity"});
    let local_sessions = stdio.call_tool(20, "recall_sessions", session_args.clone());
    let remote_sessions = remote(21, "recall_sessions", session_args);
    assert_eq!(
        local_sessions["result"]["structuredContent"],
        remote_sessions["result"]["structuredContent"]
    );
    let entries = local_sessions["result"]["structuredContent"]["events"]
        .as_array()
        .unwrap();
    assert_eq!(
        entries
            .iter()
            .find(|event| event["name"] == "omp.compaction")
            .unwrap()["fidelity"]["level"],
        "summarized"
    );
    let branch = entries
        .iter()
        .find(|event| event["event_id"] == "omp:fixture-omp-branch:00000005")
        .unwrap();
    assert_eq!(
        branch["lineage"]["parent_event_id"],
        "omp:fixture-omp-branch:00000003"
    );
    let branch_args = serde_json::json!({"collection":"notes","namespace":"test-ns","source_id":"omp-parity","event_id":branch["event_id"],"revision":branch["revision"],"max_events":50,"max_bytes":262144});
    let local_context = stdio.call_tool(22, "recall_event_context", branch_args.clone());
    let remote_context = remote(23, "recall_event_context", branch_args);
    assert_eq!(
        local_context["result"]["structuredContent"],
        remote_context["result"]["structuredContent"]
    );
    let revision = branch["revision"].as_u64().unwrap().to_string();
    let output = sandbox
        .cmd()
        .args([
            "events",
            "--collection",
            "notes",
            "context",
            "--namespace",
            "test-ns",
            "--source-id",
            "omp-parity",
            "--event-id",
            branch["event_id"].as_str().unwrap(),
            "--revision",
            &revision,
            "--max-events",
            "50",
            "--max-bytes",
            "262144",
        ])
        .assert()
        .success();
    let cli: Value = serde_json::from_slice(&output.get_output().stdout).unwrap();
    assert_eq!(cli, local_context["result"]["structuredContent"]);
    assert_eq!(
        local_context["result"]["structuredContent"]["branch_ambiguous"],
        false
    );
    let neighbors = local_context["result"]["structuredContent"]["neighbors"]
        .as_array()
        .unwrap_or_else(|| panic!("context response: {local_context}"));
    assert!(neighbors
        .iter()
        .any(|event| event["event_id"] == "omp:fixture-omp-branch:00000003"));
    assert!(neighbors
        .iter()
        .any(|event| event["event_id"] == "omp:fixture-omp-branch:00000006"));
    assert!(!neighbors
        .iter()
        .any(|event| event["event_id"] == "omp:fixture-omp-branch:00000004"));
    for id in [
        "omp:fixture-omp-branch:00000001",
        "omp:fixture-omp-branch:00000003",
    ] {
        let anchor = entries
            .iter()
            .find(|event| event["event_id"] == id)
            .unwrap();
        let args = serde_json::json!({"collection":"notes","namespace":"test-ns","source_id":"omp-parity","event_id":id,"revision":anchor["revision"],"max_events":50,"max_bytes":262144});
        let local = stdio.call_tool(24, "recall_event_context", args.clone());
        let http = remote(25, "recall_event_context", args);
        assert_eq!(
            local["result"]["structuredContent"],
            http["result"]["structuredContent"]
        );
        assert_eq!(
            local["result"]["structuredContent"]["branch_ambiguous"],
            true
        );
        let neighbors = local["result"]["structuredContent"]["neighbors"]
            .as_array()
            .unwrap();
        assert!(!neighbors.iter().any(|event| event["event_id"]
            == "omp:fixture-omp-branch:00000004"
            || event["event_id"] == "omp:fixture-omp-branch:00000005"));
        assert!(neighbors
            .iter()
            .any(|event| event["event_id"] == "omp:fixture-omp-branch:00000002"));
    }
    let hits = &local_search["result"]["structuredContent"]["events"];
    assert_eq!(hits[0]["event_id"], retained.event_id);
    let local_read = stdio.call_tool(4, "recall_get", base.clone());
    let remote_read = remote(5, "recall_get", base);
    assert_eq!(
        local_read["result"]["structuredContent"],
        remote_read["result"]["structuredContent"]
    );
    let output = sandbox
        .cmd()
        .args([
            "events",
            "--collection",
            "notes",
            "get",
            "--namespace",
            &retained.namespace,
            "--source-id",
            &retained.source_id,
            "--event-id",
            &retained.event_id,
            "--revision",
            &retained.revision.to_string(),
        ])
        .assert()
        .success();
    let cli: Value = serde_json::from_slice(&output.get_output().stdout).unwrap();
    assert_eq!(cli, local_read["result"]["structuredContent"]);
    let mut page_args = serde_json::json!({"collection":"notes","namespace":retained.namespace,"source_id":retained.source_id,"event_id":retained.event_id,"revision":retained.revision,"cursor":0});
    let local_page = stdio.call_tool(40, "recall_get", page_args.clone());
    let remote_page = remote(41, "recall_get", page_args.clone());
    let page = &local_page["result"]["structuredContent"];
    assert_eq!(*page, remote_page["result"]["structuredContent"]);
    let content = page["content"].as_str().expect("exact evidence page");
    assert_eq!(serde_json::from_str::<Value>(content).unwrap(), cli);
    assert!(page["next_cursor"].is_null());
    let output = sandbox
        .cmd()
        .args([
            "events",
            "--collection",
            "notes",
            "get",
            "--namespace",
            &retained.namespace,
            "--source-id",
            &retained.source_id,
            "--event-id",
            &retained.event_id,
            "--revision",
            &retained.revision.to_string(),
            "--cursor",
            "0",
        ])
        .assert()
        .success();
    assert_eq!(
        serde_json::from_slice::<Value>(&output.get_output().stdout).unwrap(),
        *page
    );
    page_args["cursor"] = serde_json::json!(u64::MAX);
    assert_eq!(remote(42, "recall_get", page_args)["error"]["code"], -32602);
    assert_eq!(
        local_read["result"]["structuredContent"]["event_id"],
        retained.event_id
    );
    assert_eq!(
        local_read["result"]["structuredContent"]["provenance"]["source"],
        retained.provenance.source
    );
    let denied = remote(
        6,
        "recall_get",
        serde_json::json!({"collection":"other","namespace":retained.namespace,"source_id":retained.source_id,"event_id":retained.event_id,"revision":retained.revision}),
    );
    assert_eq!(denied["error"]["code"], -32004);
}

#[test]
fn imported_claude_harness_event_is_retrievable_via_mcp() {
    let sandbox = RecallSandbox::new();
    let vault_dir = tempdir().unwrap();
    let vault = vault_dir.path().join("vault");
    fs::create_dir(&vault).unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(&vault)
        .args(["--name", "notes"])
        .assert()
        .success();
    let manifest = recall::manifest::Manifest::load(recall::manifest::Manifest::path_for_database(
        sandbox.db_path(),
    ))
    .unwrap();
    let collection_id = manifest
        .collections
        .iter()
        .find(|item| item.name == "notes")
        .unwrap()
        .id
        .clone();

    let archive = EventArchive::open(sandbox.home.path().join("events.jsonl")).unwrap();
    let input = sandbox.home.path().join("claude.jsonl");
    fs::write(&input, include_bytes!("fixtures/claude-subagent.jsonl")).unwrap();
    let policy = ImportPolicy {
        namespace: "cross-harness".into(),
        source_id: "claude-host".into(),
        collection_id,
        collection_name: Some("notes".into()),
    };
    let imported = import_path(
        &input,
        SourceFormat::Claude,
        &archive,
        &policy,
        "2026-12-03T10:10:00Z",
    )
    .unwrap();
    assert!(!imported.is_empty());
    assert!(imported.iter().all(|outcome| outcome.outcome == "accepted"));

    let mut mcp = McpClient::spawn(&sandbox);
    mcp.request("initialize", 1, serde_json::json!({}));
    let result = mcp.call_tool(
        2,
        "recall_event_search",
        serde_json::json!({
            "collection":"notes",
            "namespace":"cross-harness",
            "source_id":"claude-host",
            "query":"subagent completed"
        }),
    );
    let content = &result["result"]["structuredContent"];
    assert!(content["result_count"].as_u64().unwrap() > 0, "{result}");
    assert_eq!(content["historical"].as_bool(), Some(true));
    assert!(
        content["events"].as_array().unwrap().iter().any(|event| {
            event["source_id"] == "claude-host"
                && event["event_id"]
                    .as_str()
                    .is_some_and(|id| id.starts_with("claude:"))
                && event["historical"].as_bool() == Some(true)
        }),
        "{result}"
    );
}
