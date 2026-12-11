//! Capture spool recovery end-to-end tests.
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

fn event() -> serde_json::Value {
    serde_json::json!({
        "schema_version": 1, "namespace": "org.example", "source_id": "capture",
        "event_id": "evt-recovery", "revision": 1, "content_hash": "hash", "retained_payload_hash": "hash",
        "kind": "message", "role": "user", "lineage": {"root_event_id": "evt-recovery"},
        "times": {"ingested_at": "2026-01-01T00:00:00Z"},
        "scope": {"kind": "collection", "id": "notes"},
        "content": {"type": "text", "value": "recovery evidence", "media_type": "text/plain"},
        "provenance": {"source": "test", "source_id": "allowed", "ingestor": "test", "actor": "user", "transformations": []},
        "fidelity": {"level": "normalized", "confidence": 1.0, "losses": [], "redactions": [], "truncations": [], "unavailable_fields": [], "unavailable_artifacts": []}
    })
}

fn remote_args(
    policy: &Path,
    spool: &Path,
    token: &Path,
    url: &str,
    input: &Path,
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
    args.extend([
        policy.as_os_str().to_owned(),
        "--spool".into(),
        spool.as_os_str().to_owned(),
        "--remote-url".into(),
        url.into(),
        "--token-file".into(),
        token.as_os_str().to_owned(),
        input.as_os_str().to_owned(),
    ]);
    args
}

fn local_args(policy: &Path, spool: &Path, input: &Path) -> Vec<std::ffi::OsString> {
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
    args.extend([
        policy.as_os_str().to_owned(),
        "--spool".into(),
        spool.as_os_str().to_owned(),
        input.as_os_str().to_owned(),
    ]);
    args
}

#[test]
fn remote_bound_spool_rejects_local_or_other_remote_after_reopen_while_pending() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);
    let input = root.path().join("events.jsonl");
    let policy = root.path().join("policy.json");
    let token = root.path().join("token");
    let spool = root.path().join("capture.spool");
    std::fs::write(&input, format!("{}\n", event())).unwrap();
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["test"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    std::fs::write(&token, "token\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&token, std::fs::Permissions::from_mode(0o600)).unwrap();
    }

    // A loopback endpoint with no server leaves the captured item pending.
    let first = sandbox
        .cmd()
        .args(remote_args(
            &policy,
            &spool,
            &token,
            "http://127.0.0.1:1",
            &input,
        ))
        .output()
        .unwrap();
    assert!(!first.status.success());
    assert_eq!(
        recall::collector::CollectorSpool::open(&spool, 10)
            .unwrap()
            .pending()
            .unwrap()
            .len(),
        1
    );

    let local = sandbox
        .cmd()
        .args(local_args(&policy, &spool, &input))
        .output()
        .unwrap();
    assert!(!local.status.success());
    assert!(String::from_utf8_lossy(&local.stderr).contains("different delivery target"));
    let other = sandbox
        .cmd()
        .args(remote_args(
            &policy,
            &spool,
            &token,
            "http://127.0.0.1:2",
            &input,
        ))
        .output()
        .unwrap();
    assert!(!other.status.success());
    assert!(String::from_utf8_lossy(&other.stderr).contains("different delivery target"));
    assert_eq!(
        recall::collector::CollectorSpool::open(&spool, 10)
            .unwrap()
            .pending()
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn local_unbound_legacy_spool_is_preserved_for_operator_recovery() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);
    let policy = root.path().join("policy.json");
    let spool_path = root.path().join("capture.spool");
    let checkpoint = root.path().join("checkpoint.json");
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["test"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    let manifest = recall::manifest::Manifest::load(recall::manifest::Manifest::path_for_database(
        sandbox.db_path(),
    ))
    .unwrap();
    let id = manifest
        .collections
        .iter()
        .find(|collection| collection.name == "notes")
        .unwrap()
        .id
        .clone();
    let mut queued: recall::contracts::EventV1 = serde_json::from_value(event()).unwrap();
    queued.scope.extensions.insert("id".into(), id.into());
    let spool = recall::collector::CollectorSpool::open(&spool_path, 10).unwrap();
    spool
        .enqueue("legacy-local", serde_json::to_value(queued).unwrap())
        .unwrap();
    drop(spool);
    let missing_input = root.path().join("missing.jsonl");
    let failed = sandbox
        .cmd()
        .args(local_args(&policy, &spool_path, &missing_input))
        .arg("--checkpoint")
        .arg(&checkpoint)
        .output()
        .unwrap();
    assert!(!failed.status.success());
    assert!(String::from_utf8_lossy(&failed.stderr).contains("unbound nonempty"));
    assert_eq!(
        recall::collector::CollectorSpool::open(&spool_path, 10)
            .unwrap()
            .pending()
            .unwrap()
            .len(),
        1
    );
    let archive =
        recall::archive::EventArchive::open(sandbox.home.path().join("events.jsonl")).unwrap();
    assert!(archive
        .get("org.example", "capture", "evt-recovery", 1)
        .unwrap()
        .is_none());
}

#[test]
fn capture_spool_recovery_keeps_denied_event_and_checkpoint_until_retry() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);

    let input = root.path().join("events.jsonl");
    let policy = root.path().join("policy.json");
    let spool = root.path().join("capture.spool");
    let checkpoint = root.path().join("source.json");
    std::fs::write(&input, format!("{}\n", event())).unwrap();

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
    let spool_handle = recall::collector::CollectorSpool::open(&spool, 10).unwrap();
    let mut queued_event: recall::contracts::EventV1 = serde_json::from_value(event()).unwrap();
    let manifest = recall::manifest::Manifest::load(recall::manifest::Manifest::path_for_database(
        sandbox.db_path(),
    ))
    .unwrap();
    let id = manifest
        .collections
        .iter()
        .find(|collection| collection.name == "notes")
        .unwrap()
        .id
        .clone();
    let archive_path = sandbox.home.path().join("events.jsonl");
    let archive = recall::archive::EventArchive::open(&archive_path).unwrap();
    spool_handle
        .bind_target(&recall::collector::SpoolTarget {
            endpoint: archive
                .path()
                .canonicalize()
                .unwrap()
                .to_string_lossy()
                .into_owned(),
            collection: id.clone(),
            namespace: "org.example".into(),
            source_id: "capture".into(),
        })
        .unwrap();
    queued_event.scope.extensions.insert("id".into(), id.into());
    let enqueue_policy: recall::capture::CapturePolicy =
        serde_json::from_str(r#"{"allowed_sources":["test"],"allowed_tools":["terminal"]}"#)
            .unwrap();
    spool_handle
        .enqueue_event(
            "[\"org.example\",\"capture\",\"evt-recovery\",1]",
            &queued_event,
            "terminal",
            &enqueue_policy,
        )
        .unwrap()
        .unwrap();
    drop(spool_handle);

    std::fs::write(
        &policy,
        r#"{"allowed_sources":["other"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    assert!(
        !sandbox.cmd().args(&args).output().unwrap().status.success(),
        "denied policy should leave the recovered item pending"
    );
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["test"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    let status = sandbox
        .cmd()
        .args(["capture-status", "--checkpoint"])
        .arg(&checkpoint)
        .args([
            "--namespace",
            "org.example",
            "--source-id",
            "capture",
            "--collection",
            "notes",
            "--spool",
        ])
        .arg(&spool)
        .output()
        .unwrap();
    assert!(status.status.success());
    let status: serde_json::Value = serde_json::from_slice(&status.stdout).unwrap();
    assert_eq!(status["spool"]["pending"], 1);
    assert_eq!(status["generation"], 0);
    assert_eq!(status["last_failure_reason"], "policy_denied");
    let retried = sandbox.cmd().args(&args).output().unwrap();
    assert!(
        retried.status.success(),
        "{}",
        String::from_utf8_lossy(&retried.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&retried.stdout).unwrap();
    assert_eq!(report["accepted"], 1);
    assert_eq!(report["duplicate"], 1);
    assert_eq!(report["pending"], 0);
    let archive_path = sandbox.home.path().join("events.jsonl");
    assert_eq!(
        std::fs::read_to_string(&archive_path)
            .unwrap()
            .matches("evt-recovery")
            .count(),
        2
    );
    assert!(checkpoint.exists());

    let repeated = sandbox.cmd().args(&args).output().unwrap();
    assert!(
        repeated.status.success(),
        "{}",
        String::from_utf8_lossy(&repeated.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&repeated.stdout).unwrap();
    assert_eq!(report["duplicate"], 1);
    assert_eq!(
        std::fs::read_to_string(archive_path)
            .unwrap()
            .matches("evt-recovery")
            .count(),
        2
    );
}

#[test]
fn staged_ingest_incomplete_input_never_publishes_prefix() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);
    let policy = root.path().join("policy.json");
    let spool = root.path().join("spool");
    let input = root.path().join("events.jsonl");
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["test"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    std::fs::write(&input, format!("{}\n{{partial", event())).unwrap();
    let run = || {
        sandbox
            .cmd()
            .args([
                "ingest",
                "--source-id",
                "capture",
                "--namespace",
                "org.example",
                "--collection",
                "notes",
                "--capture-policy",
            ])
            .arg(&policy)
            .args(["--tool", "terminal", "--spool"])
            .arg(&spool)
            .arg(&input)
            .output()
            .unwrap()
    };
    let partial = run();
    assert!(!partial.status.success());
    assert!(!spool.exists());
    let archive =
        recall::archive::EventArchive::open(sandbox.home.path().join("events.jsonl")).unwrap();
    assert!(archive
        .get("org.example", "capture", "evt-recovery", 1)
        .unwrap()
        .is_none());
    std::fs::write(&input, format!("{}\n", event())).unwrap();
    let recovered = run();
    assert!(
        recovered.status.success(),
        "{}",
        String::from_utf8_lossy(&recovered.stderr)
    );
    assert!(archive
        .get("org.example", "capture", "evt-recovery", 1)
        .unwrap()
        .is_some());
}

#[test]
fn staged_ingest_retains_conflicting_event_for_explicit_resolution() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);
    let policy = root.path().join("policy.json");
    let spool = root.path().join("spool");
    let input = root.path().join("events.jsonl");
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["test"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    let run = || {
        sandbox
            .cmd()
            .args([
                "ingest",
                "--source-id",
                "capture",
                "--namespace",
                "org.example",
                "--collection",
                "notes",
                "--capture-policy",
            ])
            .arg(&policy)
            .args(["--tool", "terminal", "--spool"])
            .arg(&spool)
            .arg(&input)
            .output()
            .unwrap()
    };
    std::fs::write(&input, format!("{}\n", event())).unwrap();
    assert!(run().status.success());
    let mut conflicting = event();
    conflicting["content"]["value"] = "conflicting evidence".into();
    std::fs::write(&input, format!("{conflicting}\n")).unwrap();
    let failure = run();
    assert!(!failure.status.success());
    let report: serde_json::Value = serde_json::from_slice(&failure.stdout).unwrap();
    assert_eq!(report["pending"], 1);
    assert_eq!(report["delivery"][0]["outcome"], "conflict");
    assert_eq!(report["input_outcomes"][0]["outcome"], "conflict");
    assert_eq!(report["input_outcomes"][0]["line"], 1);
    assert!(report["input_outcomes"][0]["receipt"].is_null());
    assert!(report["delivery"][0]["receipt"].is_null());
    let pending = recall::collector::CollectorSpool::open(&spool, 10).unwrap();
    assert_eq!(pending.pending().unwrap().len(), 1);
    let archive =
        recall::archive::EventArchive::open(sandbox.home.path().join("events.jsonl")).unwrap();
    assert_eq!(
        archive
            .get("org.example", "capture", "evt-recovery", 1)
            .unwrap()
            .unwrap()
            .content
            .value,
        "recovery evidence"
    );
}

#[test]
fn staged_ingest_suppression_clears_retry_without_receipt() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);
    let policy = root.path().join("policy.json");
    let spool = root.path().join("spool");
    let input = root.path().join("events.jsonl");
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["test"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    std::fs::write(&input, format!("{}\n", event())).unwrap();
    let run = || {
        sandbox
            .cmd()
            .args([
                "ingest",
                "--source-id",
                "capture",
                "--namespace",
                "org.example",
                "--collection",
                "notes",
                "--capture-policy",
            ])
            .arg(&policy)
            .args(["--tool", "terminal", "--spool"])
            .arg(&spool)
            .arg(&input)
            .output()
            .unwrap()
    };
    assert!(run().status.success());
    let archive =
        recall::archive::EventArchive::open(sandbox.home.path().join("events.jsonl")).unwrap();
    archive
        .erase_event("org.example", "capture", "evt-recovery")
        .unwrap();
    let retry = run();
    assert!(
        retry.status.success(),
        "{}",
        String::from_utf8_lossy(&retry.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&retry.stdout).unwrap();
    assert_eq!(report["input_outcomes"][0]["outcome"], "suppressed");
    assert!(report["input_outcomes"][0]["receipt"].is_null());
    assert_eq!(report["pending"], 0);
    assert!(archive
        .get("org.example", "capture", "evt-recovery", 1)
        .unwrap()
        .is_none());
}

#[test]
fn staged_ingest_reports_repeated_input_records() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);
    let policy = root.path().join("policy.json");
    let spool = root.path().join("spool");
    let input = root.path().join("events.jsonl");
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["test"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    std::fs::write(&input, format!("{0}\n{0}\n", event())).unwrap();
    let output = sandbox
        .cmd()
        .args([
            "ingest",
            "--source-id",
            "capture",
            "--namespace",
            "org.example",
            "--collection",
            "notes",
            "--capture-policy",
        ])
        .arg(&policy)
        .args(["--tool", "terminal", "--spool"])
        .arg(&spool)
        .arg(&input)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["input_outcomes"].as_array().unwrap().len(), 2);
    assert_eq!(
        report["input_outcomes"][0]["receipt"],
        report["input_outcomes"][1]["receipt"]
    );
    assert!(report["input_outcomes"][0]["receipt"]["payload_hash"].is_string());
}

#[test]
fn staged_ingest_redacts_delivers_and_retries_idempotently() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);
    let policy = root.path().join("policy.json");
    let spool = root.path().join("spool");
    let input = root.path().join("events.jsonl");
    std::fs::write(&policy, r#"{"allowed_sources":["test"],"allowed_tools":["terminal"],"redacted_fields":["password"]}"#).unwrap();
    let mut first = event();
    first["content"]["value"] = serde_json::json!({"password":"secret"});
    let mut second = first.clone();
    second["event_id"] = "second".into();
    std::fs::write(&input, format!("{first}\n{second}\n")).unwrap();
    let run = || {
        sandbox
            .cmd()
            .args([
                "ingest",
                "--source-id",
                "capture",
                "--namespace",
                "org.example",
                "--collection",
                "notes",
                "--capture-policy",
            ])
            .arg(&policy)
            .args(["--tool", "terminal", "--spool"])
            .arg(&spool)
            .arg(&input)
            .output()
            .unwrap()
    };
    for (count, expected) in [("accepted", 2), ("duplicate", 2)] {
        let output = run();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(report[count], expected);
        assert_eq!(report["pending"], 0);
        assert!(report["delivery"]
            .as_array()
            .unwrap()
            .iter()
            .all(|row| row["receipt"]["payload_hash"].is_string()));
        assert_eq!(report["input_outcomes"][0]["record"], 1);
        assert_eq!(report["input_outcomes"][1]["record"], 2);
        assert_eq!(report["input_outcomes"][0]["line"], 1);
        assert_eq!(report["input_outcomes"][1]["line"], 2);
        assert_eq!(
            report["input_outcomes"][0]["receipt"]["identity"][2],
            "evt-recovery"
        );
        assert_eq!(
            report["input_outcomes"][1]["receipt"]["identity"][2],
            "second"
        );
        assert!(report["input_outcomes"]
            .as_array()
            .unwrap()
            .iter()
            .all(|row| row["receipt"]["payload_hash"].is_string()));
    }
    let archive =
        recall::archive::EventArchive::open(sandbox.home.path().join("events.jsonl")).unwrap();
    for id in ["evt-recovery", "second"] {
        assert_eq!(
            archive
                .get("org.example", "capture", id, 1)
                .unwrap()
                .unwrap()
                .content
                .value["password"],
            "[REDACTED]"
        );
    }
}

#[test]
fn ingest_spool_replays_published_batch_without_source() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);
    let policy_path = root.path().join("policy.json");
    std::fs::write(&policy_path, r#"{"allowed_sources":["test"],"allowed_tools":["terminal"],"redacted_fields":["password"]}"#).unwrap();
    let manifest = recall::manifest::Manifest::load(recall::manifest::Manifest::path_for_database(
        sandbox.db_path(),
    ))
    .unwrap();
    let collection = manifest
        .collections
        .iter()
        .find(|c| c.name == "notes")
        .unwrap()
        .id
        .clone();
    let mut first: recall::contracts::EventV1 = serde_json::from_value(event()).unwrap();
    first
        .scope
        .extensions
        .insert("id".into(), collection.clone().into());
    first.content.value = serde_json::json!({"password":"secret"});
    let mut second = first.clone();
    second.event_id = "second".into();
    let archive =
        recall::archive::EventArchive::open(sandbox.home.path().join("events.jsonl")).unwrap();
    let spool_path = root.path().join("spool");
    let spool = recall::collector::CollectorSpool::open(&spool_path, 10).unwrap();
    spool
        .bind_target(&recall::collector::SpoolTarget {
            endpoint: archive
                .path()
                .canonicalize()
                .unwrap()
                .to_string_lossy()
                .into_owned(),
            collection,
            namespace: "org.example".into(),
            source_id: "capture".into(),
        })
        .unwrap();
    let policy: recall::capture::CapturePolicy =
        serde_json::from_slice(&std::fs::read(&policy_path).unwrap()).unwrap();
    spool
        .enqueue_events_atomically(&[first, second], "terminal", &policy)
        .unwrap();
    drop(spool);
    let output = sandbox
        .cmd()
        .args([
            "ingest",
            "--source-id",
            "capture",
            "--namespace",
            "org.example",
            "--collection",
            "notes",
            "--capture-policy",
        ])
        .arg(&policy_path)
        .args(["--tool", "terminal", "--spool"])
        .arg(&spool_path)
        .arg(root.path().join("missing.jsonl"))
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(recall::collector::CollectorSpool::open(&spool_path, 10)
        .unwrap()
        .pending()
        .unwrap()
        .is_empty());
    for id in ["evt-recovery", "second"] {
        let stored = archive
            .get("org.example", "capture", id, 1)
            .unwrap()
            .unwrap();
        assert_eq!(stored.content.value["password"], "[REDACTED]");
    }
}

#[test]
fn missing_source_does_not_block_pending_spool_delivery() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);
    let policy = root.path().join("policy.json");
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["test"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    let spool_path = root.path().join("capture.spool");
    let checkpoint = root.path().join("checkpoint.json");
    let manifest = recall::manifest::Manifest::load(recall::manifest::Manifest::path_for_database(
        sandbox.db_path(),
    ))
    .unwrap();
    let id = manifest
        .collections
        .iter()
        .find(|collection| collection.name == "notes")
        .unwrap()
        .id
        .clone();
    let mut queued: recall::contracts::EventV1 = serde_json::from_value(event()).unwrap();
    queued.scope.extensions.insert("id".into(), id.into());
    let spool = recall::collector::CollectorSpool::open(&spool_path, 10).unwrap();
    let archive =
        recall::archive::EventArchive::open(sandbox.home.path().join("events.jsonl")).unwrap();
    spool
        .bind_target(&recall::collector::SpoolTarget {
            endpoint: archive
                .path()
                .canonicalize()
                .unwrap()
                .to_string_lossy()
                .into_owned(),
            collection: queued.scope.extensions["id"].as_str().unwrap().into(),
            namespace: "org.example".into(),
            source_id: "capture".into(),
        })
        .unwrap();
    let capture_policy: recall::capture::CapturePolicy =
        serde_json::from_str(r#"{"allowed_sources":["test"],"allowed_tools":["terminal"]}"#)
            .unwrap();
    let mut second = queued.clone();
    second.event_id = "evt-recovery-2".into();
    spool
        .enqueue_events_atomically(&[queued, second], "terminal", &capture_policy)
        .unwrap();
    drop(spool);
    let output = sandbox
        .cmd()
        .args([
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
        ])
        .arg(&policy)
        .arg("--spool")
        .arg(&spool_path)
        .arg("--checkpoint")
        .arg(&checkpoint)
        .arg(root.path().join("missing.jsonl"))
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(recall::collector::CollectorSpool::open(&spool_path, 10)
        .unwrap()
        .pending()
        .unwrap()
        .is_empty());
    let archive =
        recall::archive::EventArchive::open(sandbox.home.path().join("events.jsonl")).unwrap();
    assert!(archive
        .get("org.example", "capture", "evt-recovery", 1)
        .unwrap()
        .is_some());
    assert!(archive
        .get("org.example", "capture", "evt-recovery-2", 1)
        .unwrap()
        .is_some());
}
#[test]
fn pi_capture_is_rejected_without_importing_as_omp() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);
    let policy = root.path().join("policy.json");
    let spool = root.path().join("capture.spool");
    let input = root.path().join("session.jsonl");
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["omp"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    std::fs::write(&input, include_bytes!("fixtures/omp-branch.jsonl")).unwrap();
    let output = sandbox
        .cmd()
        .args(local_args(&policy, &spool, &input))
        .args(["--format", "pi"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("invalid value 'pi'"));
    assert!(!spool.exists());
}

#[test]
fn incomplete_claude_transcript_recovers_without_duplicate_events() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);

    let input = root.path().join("session.jsonl");
    let policy = root.path().join("policy.json");
    let spool = root.path().join("capture.spool");
    let checkpoint = root.path().join("source.json");
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["claude"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    let session = r#"{"type":"user","uuid":"record-1","parentUuid":null,"timestamp":"2026-12-02T10:01:00.000Z","sessionId":"session-1","message":{"role":"user","content":"first"}}"#;
    let partial = r#"{"type":"assistant","uuid":"record-2","parentUuid":"record-1","timestamp":"2026-12-02T10:01:01.000Z","sessionId":"session-1","message":{"role":"assistant","content":"second"}}"#;
    std::fs::write(&input, format!("{session}\n{partial}")).unwrap();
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
    args.extend([
        policy.as_os_str().to_owned(),
        "--spool".into(),
        spool.as_os_str().to_owned(),
        "--checkpoint".into(),
        checkpoint.as_os_str().to_owned(),
        "--format".into(),
        "claude".into(),
        input.as_os_str().to_owned(),
    ]);

    let incomplete = sandbox.cmd().args(&args).output().unwrap();
    assert!(!incomplete.status.success());
    assert!(String::from_utf8_lossy(&incomplete.stderr).contains("incomplete"));
    assert!(!spool.exists());

    std::fs::write(&input, format!("{session}\n{partial}\n")).unwrap();
    let recovered = sandbox.cmd().args(&args).output().unwrap();
    assert!(
        recovered.status.success(),
        "{}",
        String::from_utf8_lossy(&recovered.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&recovered.stdout).unwrap();
    assert_eq!(report["accepted"], 2);
    assert_eq!(report["duplicate"], 0);
    assert_eq!(report["pending"], 0);
    let archive_path = sandbox.home.path().join("events.jsonl");
    let archive = recall::archive::EventArchive::open(&archive_path).unwrap();
    let manifest = recall::manifest::Manifest::load(recall::manifest::Manifest::path_for_database(
        sandbox.db_path(),
    ))
    .unwrap();
    let collection_id = &manifest
        .collections
        .iter()
        .find(|item| item.name == "notes")
        .unwrap()
        .id;
    let page = archive
        .discover(
            collection_id,
            Some("org.example"),
            Some("capture"),
            None,
            None,
        )
        .unwrap();
    let mut ids: Vec<_> = page
        .events
        .iter()
        .map(|event| event.event_id.as_str())
        .collect();
    ids.sort_unstable();
    assert_eq!(
        ids,
        ["claude:session-1:record-1", "claude:session-1:record-2"]
    );

    let repeated = sandbox.cmd().args(&args).output().unwrap();
    assert!(
        repeated.status.success(),
        "{}",
        String::from_utf8_lossy(&repeated.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&repeated.stdout).unwrap();
    assert_eq!(report["accepted"], 0);
    assert_eq!(report["duplicate"], 2);
    assert_eq!(report["pending"], 0);
    let replayed = archive
        .discover(
            collection_id,
            Some("org.example"),
            Some("capture"),
            None,
            None,
        )
        .unwrap();
    assert_eq!(replayed.events.len(), 2);
}

#[test]
fn incomplete_claude_source_preserves_checkpoint_and_archive_until_recovery() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);

    let input = root.path().join("session.jsonl");
    let policy = root.path().join("policy.json");
    let spool = root.path().join("capture.spool");
    let checkpoint = root.path().join("source.json");
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["claude"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    let session = r#"{"type":"user","uuid":"record-1","parentUuid":null,"timestamp":"2026-12-02T10:01:00.000Z","sessionId":"session-1","message":{"role":"user","content":"first"}}"#;
    let partial = r#"{"type":"assistant","uuid":"record-2","parentUuid":"record-1","timestamp":"2026-12-02T10:01:01.000Z","sessionId":"session-1","message":{"role":"assistant","content":"second"}}"#;
    let complete = r#"{"type":"user","uuid":"record-3","parentUuid":"record-2","timestamp":"2026-12-02T10:01:02.000Z","sessionId":"session-1","message":{"role":"user","content":"third"}}"#;
    std::fs::write(&input, format!("{session}\n{partial}\n{complete}\n")).unwrap();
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
    args.extend([
        policy.as_os_str().to_owned(),
        "--spool".into(),
        spool.as_os_str().to_owned(),
        "--checkpoint".into(),
        checkpoint.as_os_str().to_owned(),
        "--format".into(),
        "claude".into(),
        input.as_os_str().to_owned(),
    ]);

    let initial = sandbox.cmd().args(&args).output().unwrap();
    assert!(
        initial.status.success(),
        "{}",
        String::from_utf8_lossy(&initial.stderr)
    );
    let initial_report: serde_json::Value = serde_json::from_slice(&initial.stdout).unwrap();
    assert_eq!(initial_report["accepted"], 3);
    let checkpoint_before: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();
    let archive_path = sandbox.home.path().join("events.jsonl");
    let archive_before = std::fs::read(&archive_path).unwrap();

    std::fs::write(&input, format!("{session}\n{partial}")).unwrap();
    let incomplete = sandbox.cmd().args(&args).output().unwrap();
    assert!(!incomplete.status.success());
    assert!(String::from_utf8_lossy(&incomplete.stderr).contains("incomplete"));
    let failed_checkpoint: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();
    assert_eq!(
        failed_checkpoint["generation"],
        checkpoint_before["generation"]
    );
    assert_eq!(failed_checkpoint["records"], checkpoint_before["records"]);
    assert_eq!(
        failed_checkpoint["last_failure"]["reason"],
        "incomplete_source"
    );
    assert_eq!(std::fs::read(&archive_path).unwrap(), archive_before);

    std::fs::write(&input, format!("{session}\n{partial}\n{complete}\n")).unwrap();
    let recovered = sandbox.cmd().args(&args).output().unwrap();
    assert!(
        recovered.status.success(),
        "{}",
        String::from_utf8_lossy(&recovered.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&recovered.stdout).unwrap();
    assert_eq!(report["accepted"], 0);
    assert_eq!(report["duplicate"], 3);
    assert_eq!(report["pending"], 0);
    let recovered_checkpoint: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();
    assert_eq!(
        recovered_checkpoint["records"],
        checkpoint_before["records"]
    );
    assert!(recovered_checkpoint.get("last_failure").is_none());
    assert_eq!(std::fs::read(&archive_path).unwrap(), archive_before);
}

#[cfg(unix)]
#[test]
fn claude_checkpoint_detects_same_mtime_content_revision_and_retry_is_duplicate() {
    use std::fs::FileTimes;

    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);

    let input = root.path().join("session.jsonl");
    let policy = root.path().join("policy.json");
    let spool = root.path().join("capture.spool");
    let checkpoint = root.path().join("source.json");
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["claude"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    let session = r#"{"type":"user","uuid":"record-1","parentUuid":null,"timestamp":"2026-12-02T10:01:00.000Z","sessionId":"session-1","message":{"role":"user","content":"first"}}"#;
    let original = format!("{session}\n");
    std::fs::write(&input, &original).unwrap();
    let timestamp = std::fs::metadata(&input).unwrap().modified().unwrap();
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
    args.extend([
        policy.as_os_str().to_owned(),
        "--spool".into(),
        spool.as_os_str().to_owned(),
        "--checkpoint".into(),
        checkpoint.as_os_str().to_owned(),
        "--format".into(),
        "claude".into(),
        input.as_os_str().to_owned(),
    ]);

    let first = sandbox.cmd().args(&args).output().unwrap();
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&first.stdout).unwrap();
    assert_eq!(report["accepted"], 1);

    let revised = session.replace("first", "revised");
    std::fs::write(&input, format!("{revised}\n")).unwrap();
    std::fs::File::options()
        .write(true)
        .open(&input)
        .unwrap()
        .set_times(FileTimes::new().set_modified(timestamp))
        .unwrap();
    assert_eq!(
        std::fs::metadata(&input).unwrap().modified().unwrap(),
        timestamp
    );

    let second = sandbox.cmd().args(&args).output().unwrap();
    assert!(
        second.status.success(),
        "{}",
        String::from_utf8_lossy(&second.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&second.stdout).unwrap();
    assert_eq!(report["accepted"], 1);
    assert_eq!(report["duplicate"], 0);
    assert_eq!(report["checkpoint"]["changed"].as_array().unwrap().len(), 1);

    let archive =
        recall::archive::EventArchive::open(sandbox.home.path().join("events.jsonl")).unwrap();
    let manifest = recall::manifest::Manifest::load(recall::manifest::Manifest::path_for_database(
        sandbox.db_path(),
    ))
    .unwrap();
    let collection_id = &manifest
        .collections
        .iter()
        .find(|item| item.name == "notes")
        .unwrap()
        .id;
    let page = archive
        .discover(
            collection_id,
            Some("org.example"),
            Some("capture"),
            None,
            None,
        )
        .unwrap();
    assert_eq!(page.events.len(), 2);
    let mut contents: Vec<_> = page
        .events
        .iter()
        .map(|event| event.content.value.to_string())
        .collect();
    contents.sort();
    assert!(contents.iter().any(|content| content.contains("first")));
    assert!(contents.iter().any(|content| content.contains("revised")));

    let retry = sandbox.cmd().args(&args).output().unwrap();
    assert!(
        retry.status.success(),
        "{}",
        String::from_utf8_lossy(&retry.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&retry.stdout).unwrap();
    assert_eq!(report["accepted"], 0);
    assert_eq!(report["duplicate"], 1);
    assert!(report["checkpoint"]["changed"]
        .as_array()
        .unwrap()
        .is_empty());
    let retried = archive
        .discover(
            collection_id,
            Some("org.example"),
            Some("capture"),
            None,
            None,
        )
        .unwrap();
    assert_eq!(retried.events.len(), 2);
}

#[test]
fn omp_branch_rewrite_retry_preserves_prior_evidence_and_content() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);

    let input = root.path().join("session.jsonl");
    let policy = root.path().join("policy.json");
    let spool = root.path().join("capture.spool");
    let checkpoint = root.path().join("source.json");
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["omp"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    let fixture = include_str!("fixtures/omp-branch.jsonl");
    std::fs::write(&input, fixture).unwrap();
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
    args.extend([
        policy.as_os_str().to_owned(),
        "--spool".into(),
        spool.as_os_str().to_owned(),
        "--checkpoint".into(),
        checkpoint.as_os_str().to_owned(),
        "--format".into(),
        "omp".into(),
        input.as_os_str().to_owned(),
    ]);

    let initial = sandbox.cmd().args(&args).output().unwrap();
    assert!(
        initial.status.success(),
        "{}",
        String::from_utf8_lossy(&initial.stderr)
    );
    let initial_report: serde_json::Value = serde_json::from_slice(&initial.stdout).unwrap();
    assert!(initial_report["accepted"].as_u64().unwrap() > 0);
    let archive_path = sandbox.home.path().join("events.jsonl");
    let archive_before = std::fs::read(&archive_path).unwrap();
    let checkpoint_before: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();

    let rewritten = fixture
        .replace(
            "A compact summary is: one function.",
            "A revised summary is: two functions.",
        )
        .replace(
            "Inspect a sample module; it contains one function.",
            "Inspect a revised sample module; it contains two functions.",
        );
    std::fs::write(
        &input,
        format!("{rewritten}{{\\\"type\\\":\\\"message\\\",\\\"id\\\":\\\"broken\\\""),
    )
    .unwrap();
    let failed = sandbox.cmd().args(&args).output().unwrap();
    assert!(!failed.status.success());
    assert!(String::from_utf8_lossy(&failed.stderr).contains("incomplete"));
    assert_eq!(std::fs::read(&archive_path).unwrap(), archive_before);
    let failed_checkpoint: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();
    assert_eq!(failed_checkpoint["records"], checkpoint_before["records"]);
    assert_eq!(
        failed_checkpoint["last_failure"]["reason"],
        "incomplete_source"
    );

    std::fs::write(&input, rewritten).unwrap();
    let recovered = sandbox.cmd().args(&args).output().unwrap();
    assert!(
        recovered.status.success(),
        "{}",
        String::from_utf8_lossy(&recovered.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&recovered.stdout).unwrap();
    assert!(report["accepted"].as_u64().unwrap() > 0);
    let final_archive = std::fs::read(&archive_path).unwrap();
    assert!(final_archive.starts_with(&archive_before));
    let retry = sandbox.cmd().args(&args).output().unwrap();
    assert!(
        retry.status.success(),
        "{}",
        String::from_utf8_lossy(&retry.stderr)
    );
    let retry_report: serde_json::Value = serde_json::from_slice(&retry.stdout).unwrap();
    assert_eq!(retry_report["accepted"], 0);
    assert!(retry_report["duplicate"].as_u64().unwrap() > 0);
    assert_eq!(std::fs::read(&archive_path).unwrap(), final_archive);
    let archive = recall::archive::EventArchive::open(&archive_path).unwrap();
    let manifest = recall::manifest::Manifest::load(recall::manifest::Manifest::path_for_database(
        sandbox.db_path(),
    ))
    .unwrap();
    let collection_id = &manifest
        .collections
        .iter()
        .find(|item| item.name == "notes")
        .unwrap()
        .id;
    let events = archive
        .discover(
            collection_id,
            Some("org.example"),
            Some("capture"),
            None,
            None,
        )
        .unwrap();
    assert!(events.events.iter().any(|event| event
        .content
        .value
        .to_string()
        .contains("two functions")));
}
#[test]
fn hermes_generation_rewrite_retry_preserves_prior_evidence_without_duplicates() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);

    let input = root.path().join("hermes.db");
    let policy = root.path().join("policy.json");
    let spool = root.path().join("capture.spool");
    let checkpoint = root.path().join("source.json");
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["hermes"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    let conn = rusqlite::Connection::open(&input).unwrap();
    conn.execute_batch("CREATE TABLE sessions (id TEXT, source TEXT, title TEXT, parent_session_id TEXT, started_at TEXT); CREATE TABLE messages (id INTEGER, session_id TEXT, role TEXT, content TEXT, timestamp REAL, active INTEGER, compacted INTEGER);").unwrap();
    conn.execute("INSERT INTO sessions VALUES ('generation-session','hermes','fixture',NULL,'2026-12-02T10:02:00Z')", []).unwrap();
    conn.execute("INSERT INTO messages VALUES (1,'generation-session','user','Original compacted request',1796205721,0,1)", []).unwrap();
    drop(conn);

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
    args.extend([
        policy.as_os_str().to_owned(),
        "--spool".into(),
        spool.as_os_str().to_owned(),
        "--checkpoint".into(),
        checkpoint.as_os_str().to_owned(),
        "--format".into(),
        "hermes".into(),
        input.as_os_str().to_owned(),
    ]);

    let initial = sandbox.cmd().args(&args).output().unwrap();
    assert!(
        initial.status.success(),
        "{}",
        String::from_utf8_lossy(&initial.stderr)
    );
    let initial_report: serde_json::Value = serde_json::from_slice(&initial.stdout).unwrap();
    assert_eq!(initial_report["accepted"], 1);
    let archive_path = sandbox.home.path().join("events.jsonl");
    let archive_before = std::fs::read(&archive_path).unwrap();
    let checkpoint_before: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();

    let conn = rusqlite::Connection::open(&input).unwrap();
    conn.execute("UPDATE messages SET active=0, compacted=1 WHERE id=1", [])
        .unwrap();
    conn.execute("INSERT INTO messages VALUES (2,'generation-session','assistant','Revised answer after compaction',1796205722,1,0)", []).unwrap();
    drop(conn);

    let rewritten = sandbox.cmd().args(&args).output().unwrap();
    assert!(
        rewritten.status.success(),
        "{}",
        String::from_utf8_lossy(&rewritten.stderr)
    );
    let rewritten_report: serde_json::Value = serde_json::from_slice(&rewritten.stdout).unwrap();
    assert_eq!(rewritten_report["accepted"], 1);
    let final_archive = std::fs::read(&archive_path).unwrap();
    assert!(final_archive.starts_with(&archive_before));
    let checkpoint_after: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();
    assert_ne!(checkpoint_after["records"], checkpoint_before["records"]);

    let retry = sandbox.cmd().args(&args).output().unwrap();
    assert!(
        retry.status.success(),
        "{}",
        String::from_utf8_lossy(&retry.stderr)
    );
    let retry_report: serde_json::Value = serde_json::from_slice(&retry.stdout).unwrap();
    assert_eq!(retry_report["accepted"], 0);
    assert_eq!(retry_report["duplicate"], 2);
    assert_eq!(std::fs::read(&archive_path).unwrap(), final_archive);

    let archive = recall::archive::EventArchive::open(&archive_path).unwrap();
    let manifest = recall::manifest::Manifest::load(recall::manifest::Manifest::path_for_database(
        sandbox.db_path(),
    ))
    .unwrap();
    let collection_id = &manifest
        .collections
        .iter()
        .find(|item| item.name == "notes")
        .unwrap()
        .id;
    let events = archive
        .discover(
            collection_id,
            Some("org.example"),
            Some("capture"),
            None,
            None,
        )
        .unwrap();
    assert_eq!(events.events.len(), 2);
    assert!(events.events.iter().any(|event| event
        .content
        .value
        .to_string()
        .contains("Original compacted request")));
    assert!(events.events.iter().any(|event| event
        .content
        .value
        .to_string()
        .contains("Revised answer after compaction")));
}
#[test]
fn hermes_snapshot_reconciliation_counts_changes_and_retains_missing_history() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);

    let input = root.path().join("hermes.db");
    let policy = root.path().join("policy.json");
    let spool = root.path().join("capture.spool");
    let checkpoint = root.path().join("source.json");
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["hermes"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    let conn = rusqlite::Connection::open(&input).unwrap();
    conn.execute_batch("CREATE TABLE sessions (id TEXT, source TEXT, title TEXT, parent_session_id TEXT, started_at TEXT); CREATE TABLE messages (id INTEGER, session_id TEXT, role TEXT, content TEXT, timestamp REAL, active INTEGER, compacted INTEGER);")
        .unwrap();
    conn.execute(
        "INSERT INTO sessions VALUES ('session','hermes','fixture',NULL,'2026-12-02T10:02:00Z')",
        [],
    )
    .unwrap();
    conn.execute(
        "INSERT INTO messages VALUES (1,'session','user','Original event',1796205721,1,0)",
        [],
    )
    .unwrap();
    conn.execute(
        "INSERT INTO messages VALUES (2,'session','assistant','Event to remove',1796205722,1,0)",
        [],
    )
    .unwrap();
    drop(conn);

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
    args.extend([
        policy.as_os_str().to_owned(),
        "--spool".into(),
        spool.as_os_str().to_owned(),
        "--checkpoint".into(),
        checkpoint.as_os_str().to_owned(),
        "--format".into(),
        "hermes".into(),
        input.as_os_str().to_owned(),
    ]);

    let capture = |args: &[std::ffi::OsString]| {
        let output = sandbox.cmd().args(args).output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap()
    };
    let first = capture(&args);
    assert_eq!(first["checkpoint"]["added"].as_array().unwrap().len(), 2);
    assert!(first["checkpoint"]["changed"]
        .as_array()
        .unwrap()
        .is_empty());
    assert!(first["checkpoint"]["missing"]
        .as_array()
        .unwrap()
        .is_empty());

    let conn = rusqlite::Connection::open(&input).unwrap();
    conn.execute("UPDATE messages SET content='Revised event' WHERE id=1", [])
        .unwrap();
    conn.execute("DELETE FROM messages WHERE id=2", []).unwrap();
    conn.execute(
        "INSERT INTO messages VALUES (3,'session','assistant','New event',1796205723,1,0)",
        [],
    )
    .unwrap();
    drop(conn);

    let second = capture(&args);
    assert_eq!(second["checkpoint"]["added"].as_array().unwrap().len(), 1);
    assert_eq!(second["checkpoint"]["changed"].as_array().unwrap().len(), 1);
    assert_eq!(second["checkpoint"]["missing"].as_array().unwrap().len(), 1);
    let retry = capture(&args);
    assert!(retry["checkpoint"]["added"].as_array().unwrap().is_empty());
    assert!(retry["checkpoint"]["changed"]
        .as_array()
        .unwrap()
        .is_empty());
    assert_eq!(retry["checkpoint"]["missing"].as_array().unwrap().len(), 1);

    let archive =
        recall::archive::EventArchive::open(sandbox.home.path().join("events.jsonl")).unwrap();
    let manifest = recall::manifest::Manifest::load(recall::manifest::Manifest::path_for_database(
        sandbox.db_path(),
    ))
    .unwrap();
    let collection_id = &manifest
        .collections
        .iter()
        .find(|item| item.name == "notes")
        .unwrap()
        .id;
    let events = archive
        .discover(
            collection_id,
            Some("org.example"),
            Some("capture"),
            None,
            None,
        )
        .unwrap();
    assert_eq!(events.events.len(), 4);
    assert!(events.events.iter().any(|event| event
        .content
        .value
        .to_string()
        .contains("Event to remove")));
    assert!(events.events.iter().any(|event| event
        .content
        .value
        .to_string()
        .contains("Revised event")));
    assert!(events.events.iter().any(|event| event
        .content
        .value
        .to_string()
        .contains("New event")));
}

#[test]
fn directory_capture_fails_before_creating_spool() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);
    let policy = root.path().join("policy.json");
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["test"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    for format in ["normalized", "claude", "omp"] {
        let spool = root.path().join(format!("{format}.spool"));
        let output = sandbox
            .cmd()
            .args([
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
            ])
            .arg(&policy)
            .arg("--spool")
            .arg(&spool)
            .args(["--format", format])
            .arg(&vault)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("regular file"));
        assert!(!spool.exists());
    }
}

#[test]
fn failed_capture_records_private_failure_health_and_success_clears_it() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);

    let input = root.path().join("events.jsonl");
    let policy = root.path().join("policy.json");
    let spool = root.path().join("capture.spool");
    let checkpoint = root.path().join("source.json");
    std::fs::write(&input, "not valid event data\n").unwrap();
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["test"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    let mut args = local_args(&policy, &spool, &input);
    args.splice(
        1..1,
        ["--checkpoint".into(), checkpoint.as_os_str().to_owned()],
    );

    let failed = sandbox.cmd().args(&args).output().unwrap();
    assert!(!failed.status.success());
    assert!(String::from_utf8_lossy(&failed.stderr).contains("parsing EventV1"));
    let status_args = ["capture-status", "--checkpoint"];
    let status = sandbox
        .cmd()
        .args(status_args)
        .arg(&checkpoint)
        .args([
            "--namespace",
            "org.example",
            "--source-id",
            "capture",
            "--collection",
            "notes",
        ])
        .output()
        .unwrap();
    assert!(status.status.success());
    let status: serde_json::Value = serde_json::from_slice(&status.stdout).unwrap();
    assert_eq!(status["last_failure_reason"], "invalid_source_record");
    assert!(status["last_failure_at"].as_str().is_some());

    std::fs::write(&input, concat!(
        "{\"type\":\"user\",\"sessionId\":\"fixture\",\"uuid\":\"valid\",\"message\":{\"role\":\"user\",\"content\":\"valid prefix\"}}\n",
        "{\"type\":\"future-record\",\"sessionId\":\"fixture\",\"content\":\"private unsupported payload\"}\n",
    )).unwrap();
    let mut claude_args = args.clone();
    claude_args.splice(1..1, ["--format".into(), "claude".into()]);
    sandbox.cmd().args(&claude_args).assert().failure();
    assert!(!spool.exists());
    let identity = serde_json::to_string(&("org.example", "capture", "notes")).unwrap();
    let status = recall::source_checkpoint::SourceCheckpoint::open(&checkpoint, identity)
        .unwrap()
        .status()
        .unwrap();
    assert_eq!(
        status.last_failure_reason.as_deref(),
        Some("unsupported_source_format")
    );
    assert_eq!(status.generation, 0);
    assert!(!std::fs::read_to_string(&checkpoint)
        .unwrap()
        .contains("private unsupported payload"));

    std::fs::write(&input, format!("{}\n", event())).unwrap();
    let recovered = sandbox.cmd().args(&args).output().unwrap();
    assert!(
        recovered.status.success(),
        "{}",
        String::from_utf8_lossy(&recovered.stderr)
    );
    let status = sandbox
        .cmd()
        .args(status_args)
        .arg(&checkpoint)
        .args([
            "--namespace",
            "org.example",
            "--source-id",
            "capture",
            "--collection",
            "notes",
        ])
        .output()
        .unwrap();
    let status: serde_json::Value = serde_json::from_slice(&status.stdout).unwrap();
    assert!(status["last_failure_at"].is_null());
    assert!(status["last_failure_reason"].is_null());
}
#[test]
fn capture_status_reports_persisted_remote_retry_after_http_503() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        thread,
    };

    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);
    let input = root.path().join("events.jsonl");
    let policy = root.path().join("policy.json");
    let token = root.path().join("token");
    let spool = root.path().join("capture.spool");
    let checkpoint = root.path().join("source.json");
    std::fs::write(&input, format!("{}\n", event())).unwrap();
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["test"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    std::fs::write(&token, "token\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&token, std::fs::Permissions::from_mode(0o600)).unwrap();
    }

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}/", listener.local_addr().unwrap());
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request = Vec::new();
        let mut buffer = [0; 4096];
        let header_end = loop {
            let count = stream.read(&mut buffer).unwrap();
            assert_ne!(count, 0, "client closed before HTTP headers");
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
            assert_ne!(count, 0, "client closed before HTTP body");
            request.extend_from_slice(&buffer[..count]);
        }
        write!(
            stream,
            "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        )
        .unwrap();
    });

    let mut args = remote_args(&policy, &spool, &token, &endpoint, &input);
    args.splice(
        1..1,
        ["--checkpoint".into(), checkpoint.as_os_str().to_owned()],
    );
    let failed = sandbox.cmd().args(&args).output().unwrap();
    assert!(!failed.status.success());
    server.join().unwrap();

    let status = sandbox
        .cmd()
        .args(["capture-status", "--checkpoint"])
        .arg(&checkpoint)
        .args([
            "--namespace",
            "org.example",
            "--source-id",
            "capture",
            "--collection",
            "notes",
            "--spool",
        ])
        .arg(&spool)
        .output()
        .unwrap();
    assert!(
        status.status.success(),
        "{}",
        String::from_utf8_lossy(&status.stderr)
    );
    let status: serde_json::Value = serde_json::from_slice(&status.stdout).unwrap();
    assert_eq!(status["spool"]["pending"], 1);
    assert!(status["spool"]["earliest_retry_at"].as_str().is_some());
    assert_eq!(status["spool"]["max_attempts"], 1);
    let reopened = recall::collector::CollectorSpool::open(&spool, 10).unwrap();
    assert_eq!(reopened.pending().unwrap().len(), 1);
}

#[cfg(unix)]
#[test]
fn capture_and_ingest_reject_fifo_and_oversized_policies() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);
    let input = root.path().join("events.jsonl");
    std::fs::write(&input, format!("{}\n", event())).unwrap();
    let fifo = root.path().join("policy.fifo");
    rustix::fs::mknodat(
        rustix::fs::CWD,
        &fifo,
        rustix::fs::FileType::Fifo,
        rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
        0,
    )
    .unwrap();
    let oversized = root.path().join("large.json");
    std::fs::write(&oversized, vec![b' '; 1024 * 1024 + 1]).unwrap();
    for policy in [&fifo, &oversized] {
        for command in ["capture", "ingest"] {
            let mut cmd = sandbox.raw_cmd();
            cmd.args([
                command,
                "--source-id",
                "capture",
                "--namespace",
                "org.example",
                "--collection",
                "notes",
                "--tool",
                "terminal",
            ]);
            if command == "capture" {
                cmd.arg("--policy")
                    .arg(policy)
                    .arg("--spool")
                    .arg(root.path().join("spool"));
            } else {
                cmd.arg("--capture-policy").arg(policy);
            }
            let mut child = cmd.arg(&input).spawn().unwrap();
            let start = std::time::Instant::now();
            let status = loop {
                if let Some(status) = child.try_wait().unwrap() {
                    break status;
                }
                if start.elapsed() > std::time::Duration::from_secs(5) {
                    child.kill().unwrap();
                    panic!("{command} blocked reading policy");
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            };
            assert!(!status.success());
        }
    }
    assert!(!root.path().join("spool").exists());
}

#[cfg(unix)]
#[test]
fn fifo_capture_is_rejected_without_waiting_for_writer() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);
    let policy = root.path().join("policy.json");
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["test"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    let fifo = root.path().join("source.fifo");
    rustix::fs::mknodat(
        rustix::fs::CWD,
        &fifo,
        rustix::fs::FileType::Fifo,
        rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
        0,
    )
    .unwrap();
    let spool = root.path().join("spool");
    for format in ["normalized", "claude", "omp"] {
        let mut child = sandbox
            .raw_cmd()
            .args([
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
            ])
            .arg(&policy)
            .arg("--spool")
            .arg(&spool)
            .args(["--format", format])
            .arg(&fifo)
            .spawn()
            .unwrap();
        let start = std::time::Instant::now();
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break status;
            }
            if start.elapsed() > std::time::Duration::from_secs(5) {
                child.kill().unwrap();
                panic!("capture blocked on FIFO");
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        assert!(!status.success());
        assert!(!spool.exists());
    }
}
#[cfg(unix)]
#[test]
fn claude_subagent_hook_capture_uses_separate_stable_transcript_and_retries_flush() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);
    let transcript_root = root.path().join("transcripts");
    std::fs::create_dir(&transcript_root).unwrap();
    let transcript = transcript_root.join("agent.jsonl");
    let hook = root.path().join("hook.json");
    let policy = root.path().join("policy.json");
    let spool = root.path().join("capture.spool");
    let checkpoint = root.path().join("source.json");
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["claude"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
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
    args.extend([
        policy.as_os_str().to_owned(),
        "--spool".into(),
        spool.as_os_str().to_owned(),
        "--checkpoint".into(),
        checkpoint.as_os_str().to_owned(),
        "--format".into(),
        "claude-hook".into(),
        "--transcript-root".into(),
        transcript_root.as_os_str().to_owned(),
        hook.as_os_str().to_owned(),
    ]);
    let outside = root.path().join("outside.jsonl");
    let valid = b"{\"type\":\"assistant\",\"uuid\":\"other-record\",\"sessionId\":\"parent\",\"agentId\":\"agent-1\",\"message\":{\"role\":\"assistant\",\"content\":\"outside the configured root\"}}\n";
    std::fs::write(&outside, valid).unwrap();
    for path in [
        outside,
        transcript_root.join("../outside.jsonl"),
        transcript_root.join("link/outside.jsonl"),
    ] {
        if path.ends_with("link/outside.jsonl") {
            std::os::unix::fs::symlink(root.path(), transcript_root.join("link")).unwrap();
        }
        std::fs::write(&hook, serde_json::json!({"hook_event_name":"SubagentStop","session_id":"parent","agent_id":"agent-1","agent_transcript_path":path}).to_string()).unwrap();
        sandbox
            .cmd()
            .args(&args)
            .assert()
            .failure()
            .stderr(predicates::str::contains("transcript root"));
        assert!(!spool.exists());
    }
    std::fs::write(&hook, serde_json::json!({"hook_event_name":"SubagentStop","session_id":"parent","agent_id":"agent-1","agent_transcript_path":transcript}).to_string()).unwrap();
    std::fs::write(&transcript, b"{\"type\":\"assistant\",\"uuid\":\"wrong-session\",\"sessionId\":\"other\",\"agentId\":\"agent-1\",\"message\":{\"role\":\"assistant\",\"content\":\"wrong session\"}}\n").unwrap();
    let mismatch = sandbox.cmd().args(&args).output().unwrap();
    assert!(!mismatch.status.success());
    assert!(String::from_utf8_lossy(&mismatch.stderr).contains("session identity does not match"));
    assert!(!spool.exists());
    std::fs::write(&transcript, b"{\"type\":\"assistant\",\"uuid\":\"wrong\",\"sessionId\":\"parent\",\"agentId\":\"another-agent\",\"message\":{\"role\":\"assistant\",\"content\":\"wrong agent\"}}\n").unwrap();
    let mismatch = sandbox.cmd().args(&args).output().unwrap();
    assert!(!mismatch.status.success());
    assert!(String::from_utf8_lossy(&mismatch.stderr).contains("agent identity does not match"));
    assert!(!spool.exists());
    std::fs::write(&transcript, b"{\"type\":\"assistant\",\"uuid\":\"agent-record\",\"parentUuid\":null,\"timestamp\":\"2026-12-04T10:00:00Z\",\"sessionId\":\"parent\",\"agentId\":\"agent-1\",\"message\":{\"role\":\"assistant\",\"content\":\"subagent result\"}}\n{\"type\":\"assistant\"").unwrap();
    let failed = sandbox.cmd().args(&args).output().unwrap();
    assert!(!failed.status.success());
    assert!(String::from_utf8_lossy(&failed.stderr).contains("incomplete"));
    assert!(!spool.exists());
    std::fs::write(&transcript, b"{\"type\":\"assistant\",\"uuid\":\"agent-record\",\"parentUuid\":null,\"timestamp\":\"2026-12-04T10:00:00Z\",\"sessionId\":\"parent\",\"agentId\":\"agent-1\",\"message\":{\"role\":\"assistant\",\"content\":\"subagent result\"}}\n").unwrap();
    let captured = sandbox.cmd().args(&args).output().unwrap();
    assert!(
        captured.status.success(),
        "{}",
        String::from_utf8_lossy(&captured.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&captured.stdout).unwrap();
    assert_eq!(report["accepted"], 1);
    let archive =
        recall::archive::EventArchive::open(sandbox.home.path().join("events.jsonl")).unwrap();
    let manifest = recall::manifest::Manifest::load(recall::manifest::Manifest::path_for_database(
        sandbox.db_path(),
    ))
    .unwrap();
    let collection_id = &manifest
        .collections
        .iter()
        .find(|item| item.name == "notes")
        .unwrap()
        .id;
    let page = archive
        .discover(
            collection_id,
            Some("org.example"),
            Some("capture"),
            None,
            None,
        )
        .unwrap();
    assert_eq!(page.events.len(), 1);
    assert_eq!(
        page.events[0].event_id,
        "claude:parent:agent:agent-1:agent-record"
    );
    assert_eq!(
        page.events[0].content.value["message"]["content"],
        "subagent result"
    );
}

#[cfg(unix)]
#[test]
fn directory_capture_reconciles_rotation_without_importing_partial_or_linked_files() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let source = root.path().join("transcripts");
    let vault = root.path().join("vault");
    std::fs::create_dir(&source).unwrap();
    std::fs::create_dir(&vault).unwrap();
    add_collection(&sandbox, &vault);
    let policy = root.path().join("policy.json");
    let spool = root.path().join("spool");
    let checkpoint = root.path().join("checkpoint");
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["claude"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    let mut args = local_args(&policy, &spool, &source);
    args.extend([
        "--directory".into(),
        "--format".into(),
        "claude".into(),
        "--checkpoint".into(),
        checkpoint.into_os_string(),
    ]);
    let run = || sandbox.cmd().args(&args).output().unwrap();
    let report = || {
        let out = run();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice::<serde_json::Value>(&out.stdout).unwrap()
    };
    let record = |id: &str| {
        serde_json::json!({"type":"assistant","uuid":id,"sessionId":id,"message":{"role":"assistant","content":id}}).to_string()
    };
    let first = source.join("first.jsonl");
    let rotated = source.join("rotated.jsonl");
    let second = source.join("second.jsonl");
    std::fs::write(&first, format!("{}\n", record("first"))).unwrap();
    assert_eq!(report()["accepted"], 1);
    std::fs::rename(&first, &rotated).unwrap();
    std::fs::write(&second, record("second")).unwrap();
    let partial = run();
    assert!(!partial.status.success());
    assert!(String::from_utf8_lossy(&partial.stderr).contains("final source record lacks newline"));
    std::fs::write(&second, format!("{}\n", record("second"))).unwrap();
    let linked = source.join("linked.jsonl");
    let outside = root.path().join("outside.jsonl");
    std::fs::write(&outside, format!("{}\n", record("outside"))).unwrap();
    std::os::unix::fs::symlink(&outside, &linked).unwrap();
    assert!(!run().status.success());
    std::fs::remove_file(&linked).unwrap();
    let after = report();
    assert_eq!(after["checkpoint"]["generation"], 2);
    assert_eq!(after["checkpoint"]["missing"], serde_json::json!([]));
    assert_eq!(after["accepted"], 1);
    std::fs::remove_file(&rotated).unwrap();
    std::fs::remove_file(&second).unwrap();
    let empty = report();
    assert_eq!(empty["checkpoint"]["missing"].as_array().unwrap().len(), 2);
    assert_eq!(empty["accepted"], 0);
}

#[cfg(unix)]
#[test]
fn omp_directory_capture_keeps_event_identity_across_rename() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    let source = root.path().join("transcripts");
    std::fs::create_dir(&vault).unwrap();
    std::fs::create_dir(&source).unwrap();
    add_collection(&sandbox, &vault);
    let policy = root.path().join("policy.json");
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["omp"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    let mut args = local_args(&policy, &root.path().join("spool"), &source);
    args.extend([
        "--directory".into(),
        "--format".into(),
        "omp".into(),
        "--checkpoint".into(),
        root.path().join("checkpoint").into_os_string(),
    ]);
    let report = || {
        let out = sandbox.cmd().args(&args).assert().success();
        serde_json::from_slice::<serde_json::Value>(&out.get_output().stdout).unwrap()
    };
    let path = source.join("original.jsonl");
    std::fs::write(&path, include_bytes!("fixtures/omp-branch.jsonl")).unwrap();
    let first = report();
    let accepted = first["accepted"].as_u64().unwrap();
    assert!(accepted > 1);
    std::fs::rename(path, source.join("renamed.jsonl")).unwrap();
    let second = report();
    assert_eq!(second["accepted"], 0);
    assert_eq!(second["duplicate"], accepted);
    for field in ["added", "changed", "missing"] {
        assert_eq!(second["checkpoint"][field], serde_json::json!([]));
    }
}
