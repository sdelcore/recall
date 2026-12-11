//! Capture status reports checkpoint freshness and retryable spool state.
mod common;

use common::RecallSandbox;
use std::path::Path;
use tempfile::tempdir;

fn add_collection(sandbox: &RecallSandbox, vault: &Path) {
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault)
        .args(["--name", "notes"])
        .assert()
        .success();
}

fn event(id: &str, source_id: &str) -> serde_json::Value {
    serde_json::json!({
        "schema_version": 1, "namespace": "org.example", "source_id": source_id,
        "event_id": id, "revision": 1, "content_hash": "hash", "retained_payload_hash": "hash",
        "kind": "message", "role": "user", "lineage": {"root_event_id": id},
        "times": {"ingested_at": "2026-01-01T00:00:00Z"},
        "scope": {"kind": "collection", "id": "notes"},
        "content": {"type": "text", "value": id, "media_type": "text/plain"},
        "provenance": {"source": "test", "source_id": source_id, "ingestor": "test", "actor": "user", "transformations": []},
        "fidelity": {"level": "normalized", "confidence": 1.0, "losses": [], "redactions": [], "truncations": [], "unavailable_fields": [], "unavailable_artifacts": []}
    })
}

fn capture_args(
    policy: &Path,
    spool: &Path,
    input: &Path,
    checkpoint: &Path,
) -> Vec<std::ffi::OsString> {
    let mut args: Vec<std::ffi::OsString> = [
        "capture",
        "--source-id",
        "capture",
        "--namespace",
        "org.example",
        "--collection",
        "notes",
        "--tool",
        "terminal",
        "--policy",
    ]
    .into_iter()
    .map(Into::into)
    .collect();
    args.push(policy.as_os_str().to_owned());
    args.extend([
        "--spool".into(),
        spool.as_os_str().to_owned(),
        input.as_os_str().to_owned(),
    ]);
    args.splice(
        1..1,
        ["--checkpoint".into(), checkpoint.as_os_str().to_owned()],
    );
    args
}

fn status(sandbox: &RecallSandbox, checkpoint: &Path, spool: &Path) -> serde_json::Value {
    let output = sandbox
        .cmd()
        .args(["capture-status", "--checkpoint"])
        .arg(checkpoint)
        .args([
            "--namespace",
            "org.example",
            "--source-id",
            "capture",
            "--collection",
            "notes",
            "--spool",
        ])
        .arg(spool)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn status_keeps_checkpoint_freshness_and_reports_pending_spool_after_denial() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);

    let input = root.path().join("events.jsonl");
    let policy = root.path().join("policy.json");
    let spool = root.path().join("capture.spool");
    let checkpoint = root.path().join("source.json");
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["test"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    std::fs::write(&input, format!("{}\n", event("initial", "capture"))).unwrap();
    let args = capture_args(&policy, &spool, &input, &checkpoint);
    let captured = sandbox.cmd().args(&args).output().unwrap();
    assert!(
        captured.status.success(),
        "{}",
        String::from_utf8_lossy(&captured.stderr)
    );
    let before = status(&sandbox, &checkpoint, &spool);
    assert_eq!(before["generation"], 1);
    assert_eq!(before["record_count"], 1);
    assert!(before["last_success_at"].is_string());
    assert_eq!(before["spool"]["pending"], 0);

    let mut pending_event: recall::contracts::EventV1 =
        serde_json::from_value(event("retry", "capture")).unwrap();
    let manifest = recall::manifest::Manifest::load(recall::manifest::Manifest::path_for_database(
        sandbox.db_path(),
    ))
    .unwrap();
    let collection_id = manifest
        .collections
        .iter()
        .find(|collection| collection.name == "notes")
        .unwrap()
        .id
        .clone();
    pending_event
        .scope
        .extensions
        .insert("id".into(), collection_id.into());
    let enqueue_policy: recall::capture::CapturePolicy =
        serde_json::from_str(r#"{"allowed_sources":["test"],"allowed_tools":["terminal"]}"#)
            .unwrap();
    let spool_handle = recall::collector::CollectorSpool::open(&spool, 10).unwrap();
    spool_handle
        .enqueue_event(
            "[\"org.example\",\"capture\",\"retry\",1]",
            &pending_event,
            "terminal",
            &enqueue_policy,
        )
        .unwrap()
        .unwrap();
    drop(spool_handle);

    std::fs::write(&input, format!("{}\n", event("retry", "capture"))).unwrap();
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["other"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    let denied = sandbox.cmd().args(&args).output().unwrap();
    assert!(!denied.status.success());

    let after = status(&sandbox, &checkpoint, &spool);
    assert_eq!(after["generation"], before["generation"]);
    assert_eq!(after["record_count"], before["record_count"]);
    assert_eq!(after["last_success_at"], before["last_success_at"]);
    assert_eq!(after["spool"]["pending"], 1);
    assert!(after["spool"]["oldest_pending_at"].is_string());
    assert!(after["spool"]["bytes"].as_u64().unwrap() > 0);
    assert!(after["spool"]["oldest_pending_age_seconds"].is_u64());
    assert!(after["last_success_age_seconds"].is_u64());
    assert_eq!(after["last_failure_reason"], "policy_denied");

    let mut unsupported = event("retry", "capture");
    unsupported["schema_version"] = 2.into();
    std::fs::write(&input, format!("{unsupported}\n")).unwrap();
    sandbox.cmd().args(&args).assert().failure();
    let unsupported_status = status(&sandbox, &checkpoint, &spool);
    assert_eq!(
        unsupported_status["last_failure_reason"],
        "unsupported_source_format"
    );
    assert_eq!(unsupported_status["generation"], before["generation"]);
    assert_eq!(unsupported_status["spool"]["pending"], 1);
}
