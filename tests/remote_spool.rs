use recall::{
    archive::{payload_hash, Receipt},
    capture::CapturePolicy,
    collector::{Ack, CollectorSpool, SpoolTarget},
    contracts::EventV1,
    ingest::ImportPolicy,
};
use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    thread,
    time::Duration,
};
use tempfile::tempdir;

const NAMESPACE: &str = "org.example.notes";
const SOURCE: &str = "remote-test";
const COLLECTION: &str = "collection-123";
const OPERATION: &str = "[\"org.example.notes\",\"remote-test\",\"evt-remote\",1]";

fn event() -> EventV1 {
    let mut event: EventV1 =
        serde_json::from_str(include_str!("../schemas/event-v1.example.json")).unwrap();
    event.namespace = NAMESPACE.into();
    event.source_id = SOURCE.into();
    event.event_id = "evt-remote".into();
    event
        .scope
        .extensions
        .insert("id".into(), COLLECTION.into());
    event
}

fn policy() -> ImportPolicy {
    ImportPolicy {
        namespace: NAMESPACE.into(),
        source_id: SOURCE.into(),
        collection_id: COLLECTION.into(),
        collection_name: Some("notes".into()),
    }
}

fn capture_policy() -> CapturePolicy {
    serde_json::from_str(r#"{"allowed_sources":["meeting-notes"],"allowed_tools":["terminal"]}"#)
        .unwrap()
}

fn endpoint() -> (TcpListener, String) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}/", listener.local_addr().unwrap());
    (listener, endpoint)
}

fn read_request(stream: &mut TcpStream) -> serde_json::Value {
    let mut request = Vec::new();
    let mut buffer = [0; 4096];
    let header_end = loop {
        let count = stream.read(&mut buffer).unwrap();
        assert_ne!(count, 0, "client closed before sending HTTP headers");
        request.extend_from_slice(&buffer[..count]);
        if let Some(index) = request.windows(4).position(|window| window == b"\r\n\r\n") {
            break index + 4;
        }
    };
    let headers = String::from_utf8_lossy(&request[..header_end]);
    let content_length: usize = headers
        .lines()
        .find_map(|line| {
            let (key, value) = line.split_once(':')?;
            key.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse().unwrap())
        })
        .expect("request has Content-Length");
    while request.len() - header_end < content_length {
        let count = stream.read(&mut buffer).unwrap();
        assert_ne!(count, 0, "client closed before sending HTTP body");
        request.extend_from_slice(&buffer[..count]);
    }
    serde_json::from_slice(&request[header_end..header_end + content_length]).unwrap()
}

fn serve_once(listener: &TcpListener, response: &str) -> thread::JoinHandle<serde_json::Value> {
    let listener = listener.try_clone().unwrap();
    let response = response.to_owned();
    thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let request = read_request(&mut stream);
        write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", response.len(), response).unwrap();
        request
    })
}

fn receipt_for(stored_event: &EventV1) -> serde_json::Value {
    serde_json::to_value(Receipt {
        identity: (
            NAMESPACE.into(),
            SOURCE.into(),
            stored_event.event_id.clone(),
            stored_event.revision,
        ),
        payload_hash: payload_hash(stored_event).unwrap(),
    })
    .unwrap()
}

fn outcome_with_hash(receipt: serde_json::Value, input_payload_hash: Option<String>) -> String {
    let stored_event = event();
    let mut row = serde_json::json!({"line": 1, "outcome": "Accepted", "receipt": receipt, "stored_event": stored_event});
    if let Some(hash) = input_payload_hash {
        row["input_payload_hash"] = hash.into();
    }
    serde_json::json!({"outcomes": [row]}).to_string()
}

fn outcome(receipt: serde_json::Value) -> String {
    outcome_with_hash(receipt, Some(payload_hash(&event()).unwrap()))
}

fn successful_outcome() -> String {
    outcome(receipt_for(&event()))
}

#[test]
fn wrong_receipt_payload_hash_retains_pending_event_across_restart() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("remote.spool");
    let (listener, endpoint) = endpoint();
    let spool = queued_spool(&path, &endpoint);
    let mut wrong_receipt = receipt_for(&event());
    wrong_receipt["payload_hash"] = "different-hash".into();
    let server = serve_once(&listener, &outcome(wrong_receipt));
    let result = deliver(&spool, &endpoint);
    assert!(
        matches!(&result[..], [(id, Ack::Rejected(message))] if id == OPERATION && message.contains("receipt payload hash mismatch")),
        "unexpected result: {result:?}"
    );
    server.join().unwrap();
    assert_eq!(spool.pending().unwrap()[0].operation_id, OPERATION);
    drop(spool);
    assert_pending_after_restart(&path);
}

#[test]
fn matching_canonical_stored_event_acknowledges_across_restart() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("remote.spool");
    let (listener, endpoint) = endpoint();
    let spool = queued_spool(&path, &endpoint);
    let server = serve_once(&listener, &successful_outcome());
    let result = deliver(&spool, &endpoint);
    assert!(
        matches!(&result[..], [(id, Ack::Accepted)] if id == OPERATION),
        "unexpected result: {result:?}"
    );
    server.join().unwrap();
    assert!(spool.pending().unwrap().is_empty());
    drop(spool);
    assert!(CollectorSpool::open(&path, 4)
        .unwrap()
        .pending()
        .unwrap()
        .is_empty());
}

#[test]
fn suppressed_ack_requires_matching_input_hash_before_removal() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("remote.spool");
    let (listener, endpoint) = endpoint();
    let spool = queued_spool(&path, &endpoint);
    let invalid = serde_json::json!({"outcomes":[{"line":1,"outcome":"Suppressed","input_payload_hash":"wrong"}]}).to_string();
    let server = serve_once(&listener, &invalid);
    assert!(matches!(
        &deliver(&spool, &endpoint)[..],
        [(_, Ack::Rejected(_))]
    ));
    server.join().unwrap();
    assert_eq!(spool.pending().unwrap().len(), 1);
    let valid = serde_json::json!({"outcomes":[{"line":1,"outcome":"Suppressed","input_payload_hash":payload_hash(&event()).unwrap()}]}).to_string();
    let server = serve_once(&listener, &valid);
    assert!(matches!(
        &deliver(&spool, &endpoint)[..],
        [(_, Ack::Suppressed)]
    ));
    server.join().unwrap();
    drop(spool);
    assert!(CollectorSpool::open(&path, 4)
        .unwrap()
        .pending()
        .unwrap()
        .is_empty());
}

#[test]
fn mismatched_or_missing_input_payload_hash_retains_pending_event_across_restart() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("remote.spool");
    let (listener, endpoint) = endpoint();
    drop(queued_spool(&path, &endpoint));

    for hash in [Some("wrong-hash".to_owned()), None] {
        let spool = CollectorSpool::open(&path, 4).unwrap();
        let server = serve_once(&listener, &outcome_with_hash(receipt_for(&event()), hash));
        let result = deliver(&spool, &endpoint);
        assert!(
            matches!(&result[..], [(id, Ack::Rejected(message))] if id == OPERATION && message.contains("input payload hash")),
            "unexpected result: {result:?}"
        );
        server.join().unwrap();
        assert_eq!(spool.pending().unwrap()[0].operation_id, OPERATION);
        drop(spool);
        assert_pending_after_restart(&path);
    }
}

#[test]
fn matching_input_payload_hash_acknowledges_event_across_restart() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("remote.spool");
    let (listener, endpoint) = endpoint();
    let spool = queued_spool(&path, &endpoint);
    let server = serve_once(&listener, &successful_outcome());
    let result = deliver(&spool, &endpoint);
    assert!(
        matches!(&result[..], [(id, Ack::Accepted)] if id == OPERATION),
        "unexpected result: {result:?}"
    );
    server.join().unwrap();
    assert!(spool.pending().unwrap().is_empty());
    drop(spool);
    assert!(CollectorSpool::open(&path, 4)
        .unwrap()
        .pending()
        .unwrap()
        .is_empty());
}

fn queued_spool(path: &std::path::Path, endpoint: &str) -> CollectorSpool {
    let spool = CollectorSpool::open(path, 4).unwrap();
    spool
        .bind_target(&SpoolTarget {
            endpoint: format!("{}/api/v1/ingest", endpoint.trim_end_matches('/')),
            collection: COLLECTION.into(),
            namespace: NAMESPACE.into(),
            source_id: SOURCE.into(),
        })
        .unwrap();
    spool
        .enqueue_event(OPERATION, &event(), "terminal", &capture_policy())
        .unwrap()
        .unwrap();
    spool
}

fn deliver(spool: &CollectorSpool, endpoint: &str) -> Vec<(String, Ack)> {
    spool
        .deliver_remote(
            endpoint,
            "test-token",
            &policy(),
            Duration::from_secs(2),
            &capture_policy(),
            "terminal",
        )
        .unwrap()
        .into_iter()
        .map(|(id, ack, _)| (id, ack))
        .collect()
}

fn assert_pending_after_restart(path: &std::path::Path) {
    let reopened = CollectorSpool::open(path, 4).unwrap();
    assert_eq!(reopened.pending().unwrap()[0].operation_id, OPERATION);
}

#[test]
fn malformed_success_acknowledgments_retain_pending_event_across_restart() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("remote.spool");
    let (listener, endpoint) = endpoint();
    drop(queued_spool(&path, &endpoint));

    for (response, reason) in [
        ("not-json", "invalid remote acknowledgment"),
        (r#"{"unexpected":true}"#, "has no outcomes"),
        (
            r#"{"outcomes":[{"line":1,"outcome":"Accepted"}]}"#,
            "input payload hash mismatch",
        ),
    ] {
        let spool = CollectorSpool::open(&path, 4).unwrap();
        let server = serve_once(&listener, response);
        let result = deliver(&spool, &endpoint);
        assert!(
            matches!(&result[..], [(id, Ack::Rejected(message))] if id == OPERATION && message.contains(reason)),
            "unexpected result: {result:?}"
        );
        let request = server.join().unwrap();
        let sent: EventV1 =
            serde_json::from_str(request["records"].as_str().unwrap().lines().next().unwrap())
                .unwrap();
        assert_eq!(sent.event_id, "evt-remote");
        assert_eq!(spool.pending().unwrap()[0].operation_id, OPERATION);
        drop(spool);
        assert_pending_after_restart(&path);
        if reason == "invalid remote acknowledgment" || reason == "has no outcomes" {
            let contents = std::fs::read_to_string(&path).unwrap();
            let records = contents
                .lines()
                .map(|line| {
                    let mut record: serde_json::Value = serde_json::from_str(line).unwrap();
                    if record["record"] == "retry" {
                        record["retry_at"] = serde_json::Value::Null;
                    }
                    record.to_string()
                })
                .collect::<Vec<_>>()
                .join("\n")
                + "\n";
            std::fs::write(&path, records).unwrap();
        }
    }
}

#[test]
fn mismatched_receipt_identity_retains_pending_event_across_restart() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("remote.spool");
    let (listener, endpoint) = endpoint();
    let spool = queued_spool(&path, &endpoint);
    let mut wrong_receipt = receipt_for(&event());
    wrong_receipt["identity"][2] = "different-event".into();
    let server = serve_once(&listener, &outcome(wrong_receipt));
    let result = deliver(&spool, &endpoint);
    assert!(
        matches!(&result[..], [(id, Ack::Rejected(message))] if id == OPERATION && message.contains("receipt identity mismatch")),
        "unexpected result: {result:?}"
    );
    let request = server.join().unwrap();
    assert_eq!(request["records"].as_str().unwrap().lines().count(), 1);
    assert_eq!(spool.pending().unwrap()[0].operation_id, OPERATION);
    drop(spool);
    assert_pending_after_restart(&path);
}
