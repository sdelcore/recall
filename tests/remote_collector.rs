use recall::{
    archive::Receipt,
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

fn serve_once(
    listener: &TcpListener,
    response: Option<String>,
) -> thread::JoinHandle<serde_json::Value> {
    let listener = listener.try_clone().unwrap();
    thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let request = read_request(&mut stream);
        if let Some(response) = response {
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", response.len(), response).unwrap();
        }
        request
    })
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

fn receipt() -> serde_json::Value {
    serde_json::to_value(Receipt {
        identity: (NAMESPACE.into(), SOURCE.into(), "evt-remote".into(), 1),
        payload_hash: recall::archive::payload_hash(&event()).unwrap(),
    })
    .unwrap()
}

fn outcome(line: u64, outcome: serde_json::Value, receipt: Option<serde_json::Value>) -> String {
    let mut row = serde_json::json!({"line": line, "outcome": outcome});
    row["input_payload_hash"] = recall::archive::payload_hash(&event()).unwrap().into();
    row["stored_event"] = serde_json::to_value(event()).unwrap();
    if let Some(receipt) = receipt {
        row["receipt"] = receipt;
    }
    serde_json::json!({"outcomes": [row]}).to_string()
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

fn expire_remote_backoff(path: &std::path::Path) {
    let contents = std::fs::read_to_string(path).unwrap();
    let mut records: Vec<serde_json::Value> = contents
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let retries: Vec<_> = records
        .iter_mut()
        .filter(|record| record["record"] == "retry")
        .collect();
    assert!(!retries.is_empty());
    for retry in retries {
        retry["retry_at"] = serde_json::Value::Null;
    }
    std::fs::write(
        path,
        records
            .iter()
            .map(serde_json::Value::to_string)
            .collect::<Vec<_>>()
            .join("\n")
            + "\n",
    )
    .unwrap();
}

#[test]
fn lost_response_keeps_pending_event_and_retries_same_identity() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("remote.spool");
    let (listener, endpoint) = endpoint();
    let spool = queued_spool(&path, &endpoint);
    let first_server = serve_once(&listener, None);
    let first = deliver(&spool, &endpoint);
    assert!(
        matches!(&first[..], [(id, Ack::Rejected(reason))] if id == OPERATION && reason.contains("retained for retry"))
    );
    let first_request = first_server.join().unwrap();
    assert_eq!(
        first_request["records"].as_str().unwrap().lines().count(),
        1
    );
    let sent: EventV1 = serde_json::from_str(
        first_request["records"]
            .as_str()
            .unwrap()
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(sent.event_id, "evt-remote");
    assert_eq!(spool.pending().unwrap().len(), 1);
    drop(spool);
    expire_remote_backoff(&path);

    let spool = CollectorSpool::open(&path, 4).unwrap();
    assert_eq!(spool.pending().unwrap()[0].operation_id, OPERATION);
    let retry_server = serve_once(
        &listener,
        Some(outcome(1, "Accepted".into(), Some(receipt()))),
    );
    assert_eq!(
        deliver(&spool, &endpoint),
        vec![(OPERATION.into(), Ack::Accepted)]
    );
    let retry_request = retry_server.join().unwrap();
    let retried: EventV1 = serde_json::from_str(
        retry_request["records"]
            .as_str()
            .unwrap()
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        (
            retried.namespace.as_str(),
            retried.source_id.as_str(),
            retried.event_id.as_str(),
            retried.revision
        ),
        (NAMESPACE, SOURCE, "evt-remote", 1)
    );
    assert!(spool.pending().unwrap().is_empty());
}

#[test]
fn malformed_and_wrong_receipts_survive_reopen_until_valid_ack() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("remote.spool");
    let (listener, endpoint) = endpoint();
    drop(queued_spool(&path, &endpoint));
    let cases = [
        ("not-json".to_owned(), "invalid remote acknowledgment"),
        (
            outcome(2, "Accepted".into(), Some(receipt())),
            "does not identify exactly this record",
        ),
        (
            {
                let mut wrong = receipt();
                wrong["identity"][2] = "different-event".into();
                outcome(1, "Accepted".into(), Some(wrong))
            },
            "receipt identity mismatch",
        ),
        (
            outcome(
                1,
                "Accepted".into(),
                Some(serde_json::json!({"identity": [], "payload_hash": "x"})),
            ),
            "lacks a valid receipt",
        ),
    ];
    for (response, expected_reason) in cases {
        let spool = CollectorSpool::open(&path, 4).unwrap();
        let response_server = serve_once(&listener, Some(response));
        let result = deliver(&spool, &endpoint);
        assert!(
            matches!(&result[..], [(id, Ack::Rejected(reason))] if id == OPERATION && reason.contains(expected_reason)),
            "unexpected response: {result:?}"
        );
        let request = response_server.join().unwrap();
        let sent: EventV1 =
            serde_json::from_str(request["records"].as_str().unwrap().lines().next().unwrap())
                .unwrap();
        assert_eq!(
            (
                sent.namespace.as_str(),
                sent.source_id.as_str(),
                sent.event_id.as_str()
            ),
            (NAMESPACE, SOURCE, "evt-remote")
        );
        assert_eq!(spool.pending().unwrap()[0].operation_id, OPERATION);
        drop(spool);
        let reopened = CollectorSpool::open(&path, 4).unwrap();
        assert_eq!(
            reopened.pending().unwrap()[0].operation_id,
            OPERATION,
            "{expected_reason}"
        );
        drop(reopened);
        expire_remote_backoff(&path);
    }

    let spool = CollectorSpool::open(&path, 4).unwrap();
    let valid_server = serve_once(
        &listener,
        Some(outcome(1, "Accepted".into(), Some(receipt()))),
    );
    assert_eq!(
        deliver(&spool, &endpoint),
        vec![(OPERATION.into(), Ack::Accepted)]
    );
    let request = valid_server.join().unwrap();
    let sent: EventV1 =
        serde_json::from_str(request["records"].as_str().unwrap().lines().next().unwrap()).unwrap();
    assert_eq!(
        (
            sent.namespace.as_str(),
            sent.source_id.as_str(),
            sent.event_id.as_str(),
            sent.revision
        ),
        (NAMESPACE, SOURCE, "evt-remote", 1)
    );
    assert!(spool.pending().unwrap().is_empty());
}

#[test]
fn malformed_acknowledgment_is_backed_off_and_retained_across_restart() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("remote.spool");
    let (listener, endpoint) = endpoint();
    let spool = queued_spool(&path, &endpoint);
    let bad_server = serve_once(&listener, Some("not-json".into()));
    assert!(
        matches!(deliver(&spool, &endpoint).as_slice(), [(id, Ack::Rejected(reason))] if id == OPERATION && reason.contains("invalid remote acknowledgment") && reason.contains("retained for retry"))
    );
    bad_server.join().unwrap();
    assert_eq!(spool.pending().unwrap()[0].operation_id, OPERATION);
    drop(spool);

    let reopened = CollectorSpool::open(&path, 4).unwrap();
    assert_eq!(reopened.pending().unwrap()[0].operation_id, OPERATION);
    let no_request = listener.try_clone().unwrap();
    no_request.set_nonblocking(true).unwrap();
    assert!(
        matches!(deliver(&reopened, &endpoint).as_slice(), [(id, Ack::Rejected(reason))] if id == OPERATION && reason.contains("deferred"))
    );
    assert_eq!(
        no_request.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
    no_request.set_nonblocking(false).unwrap();
    drop(reopened);

    expire_remote_backoff(&path);
    let reopened = CollectorSpool::open(&path, 4).unwrap();
    let valid_server = serve_once(
        &listener,
        Some(outcome(1, "Accepted".into(), Some(receipt()))),
    );
    assert_eq!(
        deliver(&reopened, &endpoint),
        vec![(OPERATION.into(), Ack::Accepted)]
    );
    valid_server.join().unwrap();
    assert!(reopened.pending().unwrap().is_empty());
}

#[test]
fn transient_http_failure_backoff_survives_restart_and_auth_failure_does_not_backoff() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("remote.spool");
    let (listener, endpoint) = endpoint();
    let spool = queued_spool(&path, &endpoint);
    let server = serve_once_status(&listener, 503);
    assert!(
        matches!(deliver(&spool, &endpoint).as_slice(), [(id, Ack::Rejected(reason))] if id == OPERATION && reason.contains("503"))
    );
    server.join().unwrap();
    drop(spool);

    let spool = CollectorSpool::open(&path, 4).unwrap();
    let no_request = listener.try_clone().unwrap();
    no_request.set_nonblocking(true).unwrap();
    assert!(
        matches!(deliver(&spool, &endpoint).as_slice(), [(id, Ack::Rejected(reason))] if id == OPERATION && reason.contains("deferred"))
    );
    assert_eq!(
        no_request.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
    no_request.set_nonblocking(false).unwrap();
    assert_eq!(spool.pending().unwrap()[0].operation_id, OPERATION);
    drop(spool);
    let status = CollectorSpool::inspect_read_only(&path).unwrap().unwrap();
    assert_eq!(status.0, 1);
    expire_remote_backoff(&path);
    let spool = CollectorSpool::open(&path, 4).unwrap();
    let auth_server = serve_once_status(&listener, 401);
    assert!(
        matches!(deliver(&spool, &endpoint).as_slice(), [(id, Ack::Rejected(reason))] if id == OPERATION && reason.contains("permanent HTTP status 401"))
    );
    auth_server.join().unwrap();
    drop(spool);
    let spool = CollectorSpool::open(&path, 4).unwrap();
    let valid_server = serve_once(
        &listener,
        Some(outcome(1, "Accepted".into(), Some(receipt()))),
    );
    assert_eq!(
        deliver(&spool, &endpoint),
        vec![(OPERATION.into(), Ack::Accepted)]
    );
    valid_server.join().unwrap();
    assert!(spool.pending().unwrap().is_empty());
}

fn serve_once_status(listener: &TcpListener, status: u16) -> thread::JoinHandle<serde_json::Value> {
    let listener = listener.try_clone().unwrap();
    thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let request = read_request(&mut stream);
        write!(
            stream,
            "HTTP/1.1 {status} Failure\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        )
        .unwrap();
        request
    })
}
