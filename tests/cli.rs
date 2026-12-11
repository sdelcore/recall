//! End-to-end CLI tests. Exercises `recall index`, `recall search`,
//! and `recall status` against a tempdir vault using BM25 only — no model
//! weights or LLM reranker required, so this runs unchanged on CI.
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

mod common;

use common::{write_fixture_vault, RecallSandbox};
use predicates::prelude::*;
use recall::manifest::Manifest;
use tempfile::tempdir;

fn memory_cmd(root: &std::path::Path, args: &[&str]) -> assert_cmd::assert::Assert {
    let mut cmd = assert_cmd::Command::cargo_bin("recall").unwrap();
    cmd.env("RECALL_DB_PATH", root.join("unused.sqlite"));
    cmd.args(args).assert()
}

#[test]
fn memory_cli_create_retry_read_update_and_forget() {
    let temp = tempdir().unwrap();
    let root = temp.path().join("managed");
    let root_arg = root.to_str().unwrap();
    let first = memory_cmd(
        &root,
        &[
            "memory",
            "create",
            "note-1",
            "--root",
            root_arg,
            "--namespace",
            "project",
            "--content",
            "original",
            "--idempotency-key",
            "create-1",
        ],
    )
    .success();
    let value: serde_json::Value = serde_json::from_slice(&first.get_output().stdout).unwrap();
    let revision = value["revision"].as_str().unwrap().to_owned();
    let retry = memory_cmd(
        &root,
        &[
            "memory",
            "create",
            "note-1",
            "--root",
            root_arg,
            "--namespace",
            "project",
            "--content",
            "original",
            "--idempotency-key",
            "create-1",
        ],
    )
    .success();
    let retried: serde_json::Value = serde_json::from_slice(&retry.get_output().stdout).unwrap();
    assert_eq!(retried, value);

    let read = memory_cmd(&root, &["memory", "read", "note-1", "--root", root_arg]).success();
    let read_value: serde_json::Value = serde_json::from_slice(&read.get_output().stdout).unwrap();
    assert_eq!(read_value, value);

    memory_cmd(
        &root,
        &[
            "memory",
            "update",
            "note-1",
            "--root",
            root_arg,
            "--namespace",
            "project",
            "--content",
            "updated",
            "--expected-revision",
            "stale",
            "--idempotency-key",
            "update-1",
        ],
    )
    .failure();
    let withdrawn = memory_cmd(
        &root,
        &[
            "memory",
            "withdraw",
            "note-1",
            "--root",
            root_arg,
            "--expected-revision",
            &revision,
            "--reason",
            "obsolete",
            "--idempotency-key",
            "withdraw-1",
        ],
    )
    .success();
    let withdrawn_value: serde_json::Value =
        serde_json::from_slice(&withdrawn.get_output().stdout).unwrap();
    assert_eq!(withdrawn_value["lifecycle"], "withdrawn");
    assert_eq!(withdrawn_value["withdrawal_reason"], "obsolete");
    let withdrawn_revision = withdrawn_value["revision"].as_str().unwrap().to_owned();
    assert_ne!(withdrawn_revision, revision);
    let current: Vec<serde_json::Value> = serde_json::from_slice(
        &memory_cmd(&root, &["memory", "list-current", "--root", root_arg])
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert!(current.is_empty());
    let history: Vec<String> = serde_json::from_slice(
        &memory_cmd(&root, &["memory", "history", "note-1", "--root", root_arg])
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert!(history.contains(&revision));
    let current_memory: serde_json::Value = serde_json::from_slice(
        &memory_cmd(&root, &["memory", "read", "note-1", "--root", root_arg])
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(current_memory["revision"], withdrawn_revision);
    let exact: serde_json::Value = serde_json::from_slice(
        &memory_cmd(
            &root,
            &[
                "memory",
                "read-history",
                "note-1",
                &withdrawn_revision,
                "--root",
                root_arg,
            ],
        )
        .success()
        .get_output()
        .stdout,
    )
    .unwrap();
    assert_eq!(exact, current_memory);
    memory_cmd(&root, &["memory", "forget", "note-1", "--root", root_arg])
        .success()
        .stdout(predicate::str::contains("derived copies are unchanged"));
    memory_cmd(&root, &["memory", "read", "note-1", "--root", root_arg]).failure();
    assert!(!root.join("note-1.md").exists());
    assert!(!revision.is_empty());
}

#[test]
fn memory_cli_lists_and_reads_exact_history_revision() {
    let temp = tempdir().unwrap();
    let root = temp.path().join("managed");
    let root_arg = root.to_str().unwrap();
    let created = memory_cmd(
        &root,
        &[
            "memory",
            "create",
            "note-1",
            "--root",
            root_arg,
            "--namespace",
            "project",
            "--content",
            "original",
            "--idempotency-key",
            "create-1",
        ],
    )
    .success();
    let first: serde_json::Value = serde_json::from_slice(&created.get_output().stdout).unwrap();
    let first_revision = first["revision"].as_str().unwrap().to_owned();
    memory_cmd(
        &root,
        &[
            "memory",
            "update",
            "note-1",
            "--root",
            root_arg,
            "--namespace",
            "project",
            "--content",
            "updated",
            "--expected-revision",
            &first_revision,
            "--idempotency-key",
            "update-1",
        ],
    )
    .success();

    let history = memory_cmd(&root, &["memory", "history", "note-1", "--root", root_arg]).success();
    let revisions: Vec<String> = serde_json::from_slice(&history.get_output().stdout).unwrap();
    assert_eq!(revisions, vec![first_revision.clone()]);
    let read = memory_cmd(
        &root,
        &[
            "memory",
            "read-history",
            "note-1",
            &first_revision,
            "--root",
            root_arg,
        ],
    )
    .success();
    let historical: serde_json::Value = serde_json::from_slice(&read.get_output().stdout).unwrap();
    assert_eq!(historical, first);

    memory_cmd(&root, &["memory", "forget", "note-1", "--root", root_arg]).success();
    memory_cmd(&root, &["memory", "history", "note-1", "--root", root_arg]).failure();
    memory_cmd(
        &root,
        &[
            "memory",
            "read-history",
            "note-1",
            &first_revision,
            "--root",
            root_arg,
        ],
    )
    .failure();
}
#[test]
fn memory_cli_source_references_round_trip_through_history() {
    let temp = tempdir().unwrap();
    let root = temp.path().join("managed");
    let root_arg = root.to_str().unwrap();
    let created = memory_cmd(
        &root,
        &[
            "memory",
            "create",
            "note-1",
            "--root",
            root_arg,
            "--namespace",
            "project",
            "--content",
            "original",
            "--source",
            "notes.md|#origin",
            "--source",
            "ticket.txt",
            "--idempotency-key",
            "create-1",
        ],
    )
    .success();
    let first: serde_json::Value = serde_json::from_slice(&created.get_output().stdout).unwrap();
    assert_eq!(
        first["sources"][0],
        serde_json::json!({"source":"notes.md","locator":"#origin"})
    );
    assert_eq!(
        first["sources"][1],
        serde_json::json!({"source":"ticket.txt","locator":null})
    );
    let first_revision = first["revision"].as_str().unwrap().to_owned();
    let updated = memory_cmd(
        &root,
        &[
            "memory",
            "update",
            "note-1",
            "--root",
            root_arg,
            "--namespace",
            "project",
            "--content",
            "updated",
            "--source",
            "decision.md|#approved",
            "--expected-revision",
            &first_revision,
            "--idempotency-key",
            "update-1",
        ],
    )
    .success();
    let current: serde_json::Value = serde_json::from_slice(&updated.get_output().stdout).unwrap();
    assert_eq!(
        current["sources"][0],
        serde_json::json!({"source":"decision.md","locator":"#approved"})
    );
    let read = memory_cmd(&root, &["memory", "read", "note-1", "--root", root_arg]).success();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&read.get_output().stdout).unwrap(),
        current
    );
    let history = memory_cmd(
        &root,
        &[
            "memory",
            "read-history",
            "note-1",
            &first_revision,
            "--root",
            root_arg,
        ],
    )
    .success();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&history.get_output().stdout).unwrap(),
        first
    );
}

#[test]
fn memory_cli_search_and_list_current_exclude_forgotten_and_include_provenance() {
    let temp = tempdir().unwrap();
    let root = temp.path().join("managed");
    let root_arg = root.to_str().unwrap();
    for (id, content, source, key) in [
        (
            "note-1",
            "alpha project decision",
            "notes.md|#decision",
            "create-1",
        ),
        (
            "note-2",
            "alpha project followup",
            "followup.md",
            "create-2",
        ),
    ] {
        memory_cmd(
            &root,
            &[
                "memory",
                "create",
                id,
                "--root",
                root_arg,
                "--namespace",
                "project",
                "--content",
                content,
                "--source",
                source,
                "--idempotency-key",
                key,
            ],
        )
        .success();
    }
    let search = memory_cmd(
        &root,
        &[
            "memory", "search", "--root", root_arg, "alpha", "--limit", "1",
        ],
    )
    .success();
    let found: Vec<serde_json::Value> =
        serde_json::from_slice(&search.get_output().stdout).unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0]["id"], "note-1");
    assert!(!found[0]["revision"].as_str().unwrap().is_empty());
    assert_eq!(
        found[0]["sources"][0],
        serde_json::json!({"source":"notes.md","locator":"#decision"})
    );
    memory_cmd(&root, &["memory", "forget", "note-1", "--root", root_arg]).success();
    let listed = memory_cmd(&root, &["memory", "list-current", "--root", root_arg]).success();
    let current: Vec<serde_json::Value> =
        serde_json::from_slice(&listed.get_output().stdout).unwrap();
    assert_eq!(current.len(), 1);
    assert_eq!(current[0]["id"], "note-2");
    let search = memory_cmd(&root, &["memory", "search", "--root", root_arg, "decision"]).success();
    let found: Vec<serde_json::Value> =
        serde_json::from_slice(&search.get_output().stdout).unwrap();
    assert!(found.is_empty());
}

#[test]
fn memory_cli_context_is_bounded_json_and_excludes_forgotten() {
    let temp = tempdir().unwrap();
    let root = temp.path().join("managed");
    let root_arg = root.to_str().unwrap();
    let empty = memory_cmd(&root, &["memory", "context", "--root", root_arg]).success();
    let values: Vec<serde_json::Value> =
        serde_json::from_slice(&empty.get_output().stdout).unwrap();
    assert!(values.is_empty());

    for (id, content, key) in [
        ("note-1", "first maintained fact", "create-1"),
        ("note-2", "second maintained fact", "create-2"),
    ] {
        memory_cmd(
            &root,
            &[
                "memory",
                "create",
                id,
                "--root",
                root_arg,
                "--namespace",
                "project",
                "--project",
                key,
                "--content",
                content,
                "--idempotency-key",
                key,
            ],
        )
        .success();
    }
    let scoped = memory_cmd(
        &root,
        &[
            "memory",
            "context",
            "--root",
            root_arg,
            "--project",
            "create-2",
            "--limit",
            "1",
        ],
    )
    .success();
    let scoped: Vec<serde_json::Value> =
        serde_json::from_slice(&scoped.get_output().stdout).unwrap();
    assert_eq!(scoped[0]["id"], "note-2");
    memory_cmd(
        &root,
        &["memory", "context", "--root", root_arg, "--max-bytes", "2"],
    )
    .success()
    .stdout("[]\n");
    memory_cmd(&root, &["memory", "forget", "note-1", "--root", root_arg]).success();
    let listed = memory_cmd(
        &root,
        &["memory", "context", "--root", root_arg, "--limit", "1"],
    )
    .success();
    let values: Vec<serde_json::Value> =
        serde_json::from_slice(&listed.get_output().stdout).unwrap();
    assert_eq!(values.len(), 1);
    assert_eq!(values[0]["id"], "note-2");
    assert_eq!(values[0]["freshness"], "needs_review");
    assert_eq!(values[0]["content"], "second maintained fact");
}

#[test]
fn archive_cli_export_restore_round_trip_and_refuses_collision() {
    let sandbox = RecallSandbox::new();
    let archive_path = sandbox.db_path().with_file_name("events.jsonl");
    drop(recall::archive::EventArchive::open(&archive_path).unwrap());
    let export_path = sandbox.home.path().join("snapshot.json");
    sandbox
        .cmd()
        .args(["archive", "export"])
        .arg(&export_path)
        .assert()
        .success();

    let restored = sandbox.home.path().join("restored");
    sandbox
        .cmd()
        .args(["archive", "restore"])
        .arg(&export_path)
        .arg(&restored)
        .assert()
        .success();
    assert!(restored.join("events.jsonl").is_file());

    sandbox
        .cmd()
        .args(["archive", "restore"])
        .arg(&export_path)
        .arg(&restored)
        .assert()
        .failure();
}

#[test]
fn archive_cli_accepts_relative_backup_paths() {
    let sandbox = RecallSandbox::new();
    drop(
        recall::archive::EventArchive::open(sandbox.db_path().with_file_name("events.jsonl"))
            .unwrap(),
    );
    assert!(sandbox
        .raw_cmd()
        .current_dir(sandbox.home.path())
        .args(["archive", "export", "backup.json"])
        .status()
        .unwrap()
        .success());
    assert!(sandbox
        .raw_cmd()
        .current_dir(sandbox.home.path())
        .args(["archive", "restore", "backup.json", "restored"])
        .status()
        .unwrap()
        .success());
    assert!(sandbox.home.path().join("restored/events.jsonl").is_file());
}

/// Register a collection and seed it with the fixture vault.
fn add_and_index(sandbox: &RecallSandbox, vault: &std::path::Path, name: &str) {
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

/// Register a collection for ingest/archive commands.
fn add_empty_collection(sandbox: &RecallSandbox, name: &str) {
    let vault = tempdir().unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", name])
        .assert()
        .success();
}

#[test]
fn index_then_bm25_search_returns_expected_hit() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    write_fixture_vault(vault.path());
    add_and_index(&sandbox, vault.path(), "test");

    // Term unique to gamma.md
    sandbox
        .cmd()
        .args(["search", "Paxos", "--format", "json"])
        .assert()
        .success()
        .stdout(predicate::str::contains("gamma.md"));

    // Term unique to alpha.md
    sandbox
        .cmd()
        .args(["search", "fox", "--format", "json"])
        .assert()
        .success()
        .stdout(predicate::str::contains("alpha.md"));
}

#[test]
fn json_search_byte_budget_keeps_ranked_prefix_and_bounds_stdout() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    write_fixture_vault(vault.path());
    add_and_index(&sandbox, vault.path(), "test");
    let run = |budget: &str| {
        sandbox
            .cmd()
            .args(["search", "Paxos", "--trace", "--max-bytes", budget])
            .assert()
    };
    let full = run("4096").success();
    let expected: serde_json::Value = serde_json::from_slice(&full.get_output().stdout).unwrap();
    assert_eq!(expected["results"].as_array().unwrap().len(), 1);
    assert_eq!(expected["truncated"], false);
    let exact = expected.to_string().len() + 1;
    let fitted = run(&exact.to_string()).success();
    assert!(fitted.get_output().stdout.len() <= exact);
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&fitted.get_output().stdout).unwrap(),
        expected
    );
    let clipped = run(&(exact - 1).to_string()).success();
    assert!(clipped.get_output().stdout.len() < exact);
    let clipped: serde_json::Value = serde_json::from_slice(&clipped.get_output().stdout).unwrap();
    assert_eq!(clipped["results"], serde_json::json!([]));
    assert_eq!(clipped["truncated"], true);
    run("1").failure().stdout(predicate::str::is_empty());
    run("262145").failure();
    sandbox
        .cmd()
        .args(["search", "Paxos", "--max-bytes", "128"])
        .assert()
        .failure();
}

/// Status reports the counts *and* whether they can be trusted — the
/// integrity check and orphan counts that used to be `maintenance check`.
///
/// `collection_roots` is the answer to "what does this index cover". It used
/// to be `index_paths` / `watch_paths` read out of the config file, which
/// reported `~/Obsidian` no matter where the collections actually pointed.
#[test]
fn status_json_reports_indexed_counts_and_health() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    write_fixture_vault(vault.path());
    add_and_index(&sandbox, vault.path(), "test");
    // `collection add` stores the canonical root, so compare against the
    // canonical path. On macOS `tempdir()` hands back `/var/folders/...`,
    // which resolves to `/private/var/folders/...`; on Linux the two are
    // identical, which is why comparing the raw path passed there and failed
    // only on macOS.
    let root = vault
        .path()
        .canonicalize()
        .unwrap()
        .to_string_lossy()
        .to_string();

    sandbox
        .cmd()
        .args(["status", "--json"])
        .assert()
        .success()
        .stdout(predicate::function(move |out: &str| {
            let v: serde_json::Value = serde_json::from_str(out).unwrap();
            v["collection_roots"] == serde_json::json!([root])
                && v.get("config_path").is_none()
                && v["file_count"].as_i64().unwrap() >= 3
                && v["chunk_count"].as_i64().unwrap() >= 3
                && v["integrity"] == "ok"
                && v["orphans"]["chunks"].as_i64() == Some(0)
                && v["orphans"]["files"].as_i64() == Some(0)
                && v["orphans"]["embeddings"].as_i64() == Some(0)
                && v["healthy"].as_bool() == Some(true)
        }));
}

#[test]
fn search_with_no_index_returns_empty_results() {
    let sandbox = RecallSandbox::new();

    sandbox
        .cmd()
        .args(["search", "anything", "--format", "json"])
        .assert()
        .success()
        .stdout(predicate::str::contains("\"results\""));
}

#[test]
fn search_with_trace_emits_trace_object() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    write_fixture_vault(vault.path());
    add_and_index(&sandbox, vault.path(), "test");

    sandbox
        .cmd()
        .args(["search", "Paxos", "--trace"])
        .assert()
        .success()
        .stdout(predicate::function(|out: &str| {
            let v: serde_json::Value = serde_json::from_str(out).unwrap();
            let r = &v["results"][0];
            // gamma.md has the only Paxos hit
            r["file"].as_str().unwrap().contains("gamma.md")
                // BM25-only path: bm25_rank=0, vec_rank=null, rrf_score>0, rerank_score=null
                && r["trace"]["bm25_rank"].as_i64() == Some(0)
                && r["trace"]["vec_rank"].is_null()
                && r["trace"]["rrf_score"].as_f64().unwrap() > 0.0
                && r["trace"]["rerank_score"].is_null()
        }));
}

#[cfg(unix)]
#[test]
fn ingest_rejects_fifo_without_waiting_for_writer() {
    let sandbox = RecallSandbox::new();
    add_empty_collection(&sandbox, "notes");
    let input = tempdir().unwrap();
    let fifo = input.path().join("events.fifo");
    rustix::fs::mknodat(
        rustix::fs::CWD,
        &fifo,
        rustix::fs::FileType::Fifo,
        rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
        0,
    )
    .unwrap();
    for format in ["normalized", "omp", "claude"] {
        let mut child = sandbox
            .raw_cmd()
            .args([
                "ingest",
                "--source-id",
                "allowed",
                "--namespace",
                "org.example",
                "--collection",
                "notes",
                "--format",
                format,
            ])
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
                panic!("{format} ingest blocked on FIFO");
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        assert!(!status.success());
    }
}

#[test]
fn ingest_persists_events_and_reports_json_outcomes() {
    let sandbox = RecallSandbox::new();
    add_empty_collection(&sandbox, "notes");
    let input = tempdir().unwrap();
    let event = serde_json::json!({
        "schema_version": 1,
        "namespace": "org.example",
        "source_id": "allowed",
        "event_id": "evt-1",
        "revision": 1,
        "content_hash": "hash",
        "retained_payload_hash": "hash",
        "kind": "message",
        "role": "user",
        "lineage": {"root_event_id": "evt-1"},
        "times": {"ingested_at": "2026-01-01T00:00:00Z"},
        "scope": {"kind": "collection", "id": "notes"},
        "content": {"type": "text", "value": "hello", "media_type": "text/plain"},
        "provenance": {"source": "test", "source_id": "allowed", "ingestor": "test", "actor": "user", "transformations": []},
        "fidelity": {"level": "normalized", "confidence": 1.0, "losses": [], "redactions": [], "truncations": [], "unavailable_fields": [], "unavailable_artifacts": []}
    });
    let path = input.path().join("events.jsonl");
    std::fs::write(&path, format!("{}\n", event)).unwrap();

    let run = || {
        sandbox
            .cmd()
            .args([
                "ingest",
                "--source-id",
                "allowed",
                "--namespace",
                "org.example",
                "--collection",
                "notes",
            ])
            .arg(&path)
            .output()
            .unwrap()
    };
    let first = run();
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let output: serde_json::Value = serde_json::from_slice(&first.stdout).unwrap();
    assert_eq!(output["archive"], "durable");
    assert_eq!(
        output["event_search"],
        serde_json::json!({
            "storage": "archive", "scan": "bounded", "separate_index": false, "watermark": false
        })
    );
    assert_eq!(output["outcomes"][0]["outcome"], "accepted");
    assert!(sandbox.home.path().join("events.jsonl").exists());

    let second = run();
    assert!(second.status.success());
    let output: serde_json::Value = serde_json::from_slice(&second.stdout).unwrap();
    assert_eq!(output["outcomes"][0]["outcome"], "duplicate");
}

#[test]
fn ingest_reports_durable_receipt_before_incomplete_tail_and_retry() {
    let sandbox = RecallSandbox::new();
    add_empty_collection(&sandbox, "notes");
    let input = tempdir().unwrap();
    let path = input.path().join("events.jsonl");
    let event = capture_fixture();
    std::fs::write(&path, format!("{}\n{{", event)).unwrap();
    let run = || {
        sandbox
            .cmd()
            .args([
                "ingest",
                "--source-id",
                "allowed",
                "--namespace",
                "org.example",
                "--collection",
                "notes",
            ])
            .arg(&path)
            .output()
            .unwrap()
    };
    let partial = run();
    assert!(!partial.status.success());
    let report: serde_json::Value = serde_json::from_slice(&partial.stdout).unwrap();
    assert_eq!(report["complete"], false);
    assert_eq!(report["outcomes"][0]["outcome"], "accepted");
    assert_eq!(
        report["outcomes"][0]["receipt"]["identity"][2],
        "evt-capture"
    );
    std::fs::write(&path, format!("{}\n", event)).unwrap();
    let retry = run();
    assert!(retry.status.success());
    let report: serde_json::Value = serde_json::from_slice(&retry.stdout).unwrap();
    assert_eq!(report["complete"], true);
    assert_eq!(report["outcomes"][0]["outcome"], "duplicate");
}

#[test]
fn ingest_rejects_mismatched_authorized_source_with_outcome() {
    let sandbox = RecallSandbox::new();
    add_empty_collection(&sandbox, "notes");
    let input = tempdir().unwrap();
    let path = input.path().join("events.jsonl");
    std::fs::write(&path, "{}\n").unwrap();
    let output = sandbox
        .cmd()
        .args([
            "ingest",
            "--source-id",
            "allowed",
            "--namespace",
            "org.example",
            "--collection",
            "notes",
        ])
        .arg(&path)
        .output()
        .unwrap();
    assert!(!output.status.success());
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["outcomes"][0]["outcome"], "rejected");
    assert_eq!(report["complete"], true);
    assert!(report["error"].is_null());
}

#[test]
fn ingest_rejects_oversize_and_incomplete_input() {
    let sandbox = RecallSandbox::new();
    add_empty_collection(&sandbox, "notes");
    let input = tempdir().unwrap();
    let path = input.path().join("events.jsonl");
    let args = [
        "ingest",
        "--source-id",
        "allowed",
        "--namespace",
        "org.example",
        "--collection",
        "notes",
    ];

    std::fs::write(&path, vec![b'x'; recall::ingest::MAX_LINE_BYTES + 1]).unwrap();
    let oversized = sandbox.cmd().args(args).arg(&path).output().unwrap();
    assert!(!oversized.status.success());
    assert!(String::from_utf8_lossy(&oversized.stderr).contains("line exceeds"));

    std::fs::write(&path, b"{}\n{}").unwrap();
    let incomplete = sandbox.cmd().args(args).arg(&path).output().unwrap();
    assert!(!incomplete.status.success());
    assert!(String::from_utf8_lossy(&incomplete.stderr).contains("incomplete"));
}

fn capture_args<'a>(
    policy: &'a std::path::Path,
    spool: &'a std::path::Path,
    input: &'a std::path::Path,
) -> Vec<std::ffi::OsString> {
    let mut args = vec![
        "capture".into(),
        "--source-id".into(),
        "allowed".into(),
        "--namespace".into(),
        "org.example".into(),
        "--collection".into(),
        "notes".into(),
        "--tool".into(),
        "terminal".into(),
        "--policy".into(),
    ];
    args.push(policy.as_os_str().to_owned());
    args.push("--spool".into());
    args.push(spool.as_os_str().to_owned());
    args.push(input.as_os_str().to_owned());
    args
}

fn capture_fixture() -> serde_json::Value {
    serde_json::json!({
        "schema_version": 1, "namespace": "org.example", "source_id": "allowed",
        "event_id": "evt-capture", "revision": 1, "content_hash": "hash", "retained_payload_hash": "hash",
        "kind": "message", "role": "user", "lineage": {"root_event_id": "evt-capture"},
        "times": {"ingested_at": "2026-01-01T00:00:00Z"},
        "scope": {"kind": "collection", "id": "notes"},
        "content": {"type": "text", "value": {"text": "keep", "secret": "must-not-spool"}, "media_type": "application/json"},
        "provenance": {"source": "test", "source_id": "allowed", "ingestor": "test", "actor": "user", "transformations": []},
        "fidelity": {"level": "normalized", "confidence": 1.0, "losses": [], "redactions": [], "truncations": [], "unavailable_fields": [], "unavailable_artifacts": []}
    })
}

fn with_checkpoint(
    mut args: Vec<std::ffi::OsString>,
    checkpoint: &std::path::Path,
) -> Vec<std::ffi::OsString> {
    args.splice(
        1..1,
        ["--checkpoint".into(), checkpoint.as_os_str().to_owned()],
    );
    args
}

#[test]
fn capture_status_reports_existing_spool_read_only_and_rejects_bad_state() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let checkpoint = root.path().join("checkpoint.json");
    let spool = root.path().join("capture.spool");
    let run = || {
        sandbox
            .cmd()
            .args(["capture-status", "--checkpoint"])
            .arg(&checkpoint)
            .args([
                "--namespace",
                "org.example",
                "--source-id",
                "allowed",
                "--collection",
                "notes",
                "--spool",
            ])
            .arg(&spool)
            .output()
            .unwrap()
    };
    let missing = run();
    assert!(
        missing.status.success(),
        "{}",
        String::from_utf8_lossy(&missing.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&missing.stdout).unwrap();
    assert_eq!(report["spool"]["pending"], serde_json::Value::Null);
    assert!(!spool.exists());
    let opened = recall::collector::CollectorSpool::open(&spool, 10).unwrap();
    opened
        .enqueue("queued", serde_json::json!({"secret": "payload"}))
        .unwrap();
    drop(opened);
    let before = std::fs::read(&spool).unwrap();
    #[cfg(unix)]
    {
        let lock = std::path::PathBuf::from(format!("{}.lock", spool.display()));
        let lock_before = std::fs::read(&lock).unwrap();
        let mut permissions = std::fs::metadata(&lock).unwrap().permissions();
        permissions.set_mode(0o400);
        std::fs::set_permissions(&lock, permissions).unwrap();

        let queued = run();
        assert!(
            queued.status.success(),
            "{}",
            String::from_utf8_lossy(&queued.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&queued.stdout).unwrap();
        assert_eq!(report["spool"]["pending"], 1);
        assert_eq!(report["spool"]["bytes"], before.len());
        assert!(!String::from_utf8_lossy(&queued.stdout).contains("payload"));
        assert_eq!(std::fs::read(&spool).unwrap(), before);
        assert_eq!(std::fs::read(&lock).unwrap(), lock_before);

        let mut permissions = std::fs::metadata(&lock).unwrap().permissions();
        permissions.set_mode(0o600);
        std::fs::set_permissions(&lock, permissions).unwrap();
    }
    #[cfg(not(unix))]
    {
        let queued = run();
        assert!(
            queued.status.success(),
            "{}",
            String::from_utf8_lossy(&queued.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&queued.stdout).unwrap();
        assert_eq!(report["spool"]["pending"], 1);
        assert_eq!(report["spool"]["bytes"], before.len());
        assert!(!String::from_utf8_lossy(&queued.stdout).contains("payload"));
        assert_eq!(std::fs::read(&spool).unwrap(), before);
    }
    let locked = recall::collector::CollectorSpool::open(&spool, 10).unwrap();
    let busy = run();
    assert!(!busy.status.success());
    drop(locked);
    std::fs::write(&spool, b"{\"record\":").unwrap();
    let torn = run();
    assert!(!torn.status.success());
    assert!(String::from_utf8_lossy(&torn.stderr).contains("incomplete trailing spool record"));
    assert_eq!(std::fs::read(&spool).unwrap(), b"{\"record\":");
}
#[test]
fn capture_checkpoint_reconciles_complete_snapshots_and_keeps_incomplete_checkpoint() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_and_index(&sandbox, &vault, "notes");
    let input = root.path().join("events.jsonl");
    let policy = root.path().join("policy.json");
    let spool = root.path().join("capture.spool");
    let checkpoint = root.path().join("source.json");
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["test"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    let first = capture_fixture();
    std::fs::write(&input, format!("{first}\n")).unwrap();
    let run = || {
        sandbox
            .cmd()
            .args(with_checkpoint(
                capture_args(&policy, &spool, &input),
                &checkpoint,
            ))
            .output()
            .unwrap()
    };
    let output = run();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["checkpoint"]["added"].as_array().unwrap().len(), 1);
    let output = run();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap()["checkpoint"]["added"],
        serde_json::json!([])
    );
    let mut changed = first.clone();
    changed["revision"] = 2.into();
    changed["content_hash"] = "new-hash".into();
    changed["retained_payload_hash"] = "retained-new".into();
    std::fs::write(&input, format!("{changed}\n")).unwrap();
    let output = run();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["checkpoint"]["changed"].as_array().unwrap().len(), 1);
    std::fs::write(&input, b"incomplete").unwrap();
    let before: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();
    assert!(!run().status.success());
    let after: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();
    assert_eq!(after["records"], before["records"]);
    assert_eq!(after["generation"], before["generation"]);
    assert_eq!(after["last_failure"]["reason"], "incomplete_source");
    std::fs::write(&input, "").unwrap();
    // Empty snapshots are rejected, so missing archive events are never erased.
    assert!(!run().status.success());
    let after: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();
    assert_eq!(after["records"], before["records"]);
    assert_eq!(after["generation"], before["generation"]);
}

#[test]
fn capture_status_reports_checkpoint_and_rejects_identity_mismatch() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_and_index(&sandbox, &vault, "notes");
    let input = root.path().join("events.jsonl");
    let policy = root.path().join("policy.json");
    let spool = root.path().join("capture.spool");
    let checkpoint = root.path().join("source.json");
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["test"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    std::fs::write(&input, format!("{}\n", capture_fixture())).unwrap();
    let output = sandbox
        .cmd()
        .args(with_checkpoint(
            capture_args(&policy, &spool, &input),
            &checkpoint,
        ))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let status = |source_id: &str| {
        sandbox
            .cmd()
            .args([
                "capture-status",
                "--checkpoint",
                checkpoint.to_str().unwrap(),
                "--namespace",
                "org.example",
                "--source-id",
                source_id,
                "--collection",
                "notes",
            ])
            .output()
            .unwrap()
    };
    let output = status("allowed");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["generation"], 1);
    assert_eq!(report["record_count"], 1);
    assert!(report["last_success_at"].as_str().is_some());
    assert_eq!(report["last_attempt_at"], report["last_success_at"]);
    assert_eq!(report["last_attempt_succeeded"], true);
    assert!(!String::from_utf8_lossy(&output.stdout).contains("must-not-spool"));

    let output = status("different-source");
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("identity mismatch"));
}

#[test]
fn capture_rejects_wrong_schema_and_collection_before_spooling() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_and_index(&sandbox, &vault, "notes");
    let input = root.path().join("events.jsonl");
    let policy = root.path().join("policy.json");
    let spool = root.path().join("capture.spool");
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["test"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    for field in ["schema", "collection"] {
        let mut event = capture_fixture();
        if field == "schema" {
            event["schema_version"] = 2.into();
        } else {
            event["scope"]["id"] = "other".into();
        }
        std::fs::write(&input, format!("{event}\n")).unwrap();
        let output = sandbox
            .cmd()
            .args(capture_args(&policy, &spool, &input))
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(!spool.exists());
    }
}

#[test]
fn capture_rejects_normalized_redaction_expansion_before_spooling() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_and_index(&sandbox, &vault, "notes");
    let input = root.path().join("events.jsonl");
    let policy = root.path().join("policy.json");
    let spool = root.path().join("capture.spool");
    let mut event = capture_fixture();
    event["content"]["value"] =
        serde_json::json!({"entries": vec![serde_json::json!({"secret":null}); 20_000]});
    let line = format!("{event}\n");
    assert!(line.len() < recall::ingest::MAX_LINE_BYTES);
    std::fs::write(&input, line).unwrap();
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["test"],"allowed_tools":["terminal"],"redacted_fields":["secret"]}"#,
    )
    .unwrap();
    let output = sandbox
        .cmd()
        .args(capture_args(&policy, &spool, &input))
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("redacted event record"));
    assert!(!spool.exists());
}

#[test]
fn capture_checkpoint_handles_many_revisions() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_and_index(&sandbox, &vault, "notes");
    let input = root.path().join("events.jsonl");
    let policy = root.path().join("policy.json");
    let spool = root.path().join("capture.spool");
    let checkpoint = root.path().join("checkpoint.json");
    let records = (1..=12)
        .map(|revision| {
            let mut event = capture_fixture();
            event["revision"] = revision.into();
            event["content_hash"] = format!("sha256:{}", "a".repeat(64)).into();
            event["retained_payload_hash"] = format!("sha256:{}", "b".repeat(64)).into();
            format!("{event}\n")
        })
        .collect::<String>();
    std::fs::write(&input, records).unwrap();
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["test"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    let output = sandbox
        .cmd()
        .args(with_checkpoint(
            capture_args(&policy, &spool, &input),
            &checkpoint,
        ))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["accepted"], 12);
    assert_eq!(report["checkpoint"]["generation"], 1);
}

#[test]
fn capture_queues_distinct_revisions_of_same_event() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_and_index(&sandbox, &vault, "notes");
    let input = root.path().join("events.jsonl");
    let policy = root.path().join("policy.json");
    let spool = root.path().join("capture.spool");
    let checkpoint = root.path().join("checkpoint.json");
    let first = capture_fixture();
    let mut second = first.clone();
    second["revision"] = 2.into();
    second["content"]["value"]["text"] = "second revision".into();
    std::fs::write(&input, format!("{first}\n{second}\n")).unwrap();
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["test"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    let run = || {
        sandbox
            .cmd()
            .args(with_checkpoint(
                capture_args(&policy, &spool, &input),
                &checkpoint,
            ))
            .output()
            .unwrap()
    };
    let output = run();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["accepted"], 2);
    assert_eq!(report["checkpoint"]["generation"], 1);
    let archive = std::fs::read_to_string(sandbox.home.path().join("events.jsonl")).unwrap();
    assert!(archive.contains("second revision"));
    sandbox
        .cmd()
        .args([
            "erase-event",
            "--collection",
            "notes",
            "--namespace",
            "org.example",
            "--source-id",
            "allowed",
            "--event-id",
            "evt-capture",
        ])
        .assert()
        .success();
    let retry = run();
    assert!(
        retry.status.success(),
        "{}",
        String::from_utf8_lossy(&retry.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&retry.stdout).unwrap();
    assert_eq!(report["checkpoint"]["generation"], 2);
    assert!(report["delivery"]
        .as_array()
        .unwrap()
        .iter()
        .all(|item| item["outcome"] == "suppressed"));
    let archive = std::fs::read_to_string(sandbox.home.path().join("events.jsonl")).unwrap();
    assert!(!archive.contains("second revision"));
}

#[test]
fn capture_refuses_pending_spool_bound_to_another_archive() {
    let first = RecallSandbox::new();
    let second = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault1 = root.path().join("one");
    let vault2 = root.path().join("two");
    std::fs::create_dir(&vault1).unwrap();
    std::fs::create_dir(&vault2).unwrap();
    add_and_index(&first, &vault1, "notes");
    add_and_index(&second, &vault2, "notes");
    let input = root.path().join("events.jsonl");
    let policy = root.path().join("policy.json");
    let spool = root.path().join("capture.spool");
    std::fs::write(&input, format!("{}\n", capture_fixture())).unwrap();
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["test"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    let output = first
        .cmd()
        .args(capture_args(&policy, &spool, &input))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let pending = recall::collector::CollectorSpool::open(&spool, 100_000).unwrap();
    pending.enqueue("pending", capture_fixture()).unwrap();
    drop(pending);
    let output = second
        .cmd()
        .args(capture_args(&policy, &spool, &input))
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("different delivery target"));
    assert_eq!(
        recall::collector::CollectorSpool::open(&spool, 100_000)
            .unwrap()
            .pending()
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn capture_redacts_before_spooling_and_delivers_local_archive() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_and_index(&sandbox, &vault, "notes");
    let input = root.path().join("events.jsonl");
    let policy = root.path().join("policy.json");
    let spool = root.path().join("capture.spool");
    std::fs::write(&input, format!("{}\n", capture_fixture())).unwrap();
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["test"],"allowed_tools":["terminal"],"redacted_fields":["secret"]}"#,
    )
    .unwrap();
    let output = sandbox
        .cmd()
        .args(capture_args(&policy, &spool, &input))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["queued"], 1);
    assert_eq!(report["archive"], "durable");
    assert_eq!(
        report["event_search"],
        serde_json::json!({
            "storage": "archive", "scan": "bounded", "separate_index": false, "watermark": false
        })
    );
    assert_eq!(report["accepted"], 1);
    let archive = std::fs::read_to_string(sandbox.home.path().join("events.jsonl")).unwrap();
    assert!(!archive.contains("must-not-spool"));
    assert!(archive.contains("capture_policy:content.value.secret"));
}

#[test]
fn capture_rejects_event_expanded_by_redaction_before_spooling() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_and_index(&sandbox, &vault, "notes");
    let input = root.path().join("events.jsonl");
    let policy = root.path().join("policy.json");
    let spool = root.path().join("capture.spool");
    let content = "x".repeat(600_000);
    let input_line = format!("{{\"type\":\"session\",\"version\":3,\"id\":\"s\"}}\n{{\"type\":\"message\",\"id\":\"m\",\"message\":{{\"role\":\"user\",\"content\":\"{content}\"}}}}\n");
    assert!(input_line.len() < recall::ingest::MAX_LINE_BYTES);
    std::fs::write(&input, input_line).unwrap();
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["omp"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    let mut args = capture_args(&policy, &spool, &input);
    args.extend(["--format".into(), "omp".into()]);

    let output = sandbox.cmd().args(args).output().unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("redacted event record 1"), "{stderr}");
    assert!(!spool.exists());
}
#[test]
fn capture_rejects_oversize_and_incomplete_normalized_input_before_queueing() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_and_index(&sandbox, &vault, "notes");
    let input = root.path().join("events.jsonl");
    let policy = root.path().join("policy.json");
    let spool = root.path().join("capture.spool");
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["test"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    let mut oversized = capture_fixture().to_string();
    oversized.push_str(&" ".repeat(recall::ingest::MAX_LINE_BYTES));
    std::fs::write(&input, format!("{oversized}\n")).unwrap();
    let rejected = sandbox
        .cmd()
        .args(capture_args(&policy, &spool, &input))
        .output()
        .unwrap();
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("maximum size"));
    assert!(!spool.exists());

    std::fs::write(&input, format!("{}\n", capture_fixture())).unwrap();
    let mut partial_args = capture_args(&policy, &spool, &input);
    partial_args.extend(["--format".into(), "normalized".into()]);
    let mut partial = std::fs::read(&input).unwrap();
    partial.pop();
    std::fs::write(&input, &partial).unwrap();
    let partial_output = sandbox.cmd().args(partial_args).output().unwrap();
    assert!(!partial_output.status.success());
    assert!(String::from_utf8_lossy(&partial_output.stderr).contains("incomplete"));
}

#[test]
fn capture_denial_fails_and_leaves_event_for_policy_retry() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_and_index(&sandbox, &vault, "notes");
    let input = root.path().join("events.jsonl");
    let policy = root.path().join("policy.json");
    let spool = root.path().join("capture.spool");
    std::fs::write(&input, format!("{}\n", capture_fixture())).unwrap();
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["other"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    let denied = sandbox
        .cmd()
        .args(capture_args(&policy, &spool, &input))
        .output()
        .unwrap();
    assert!(!denied.status.success());
    assert!(
        !std::fs::read_to_string(sandbox.home.path().join("events.jsonl"))
            .unwrap_or_default()
            .contains("evt-capture")
    );
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["test"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();
    let retried = sandbox
        .cmd()
        .args(capture_args(&policy, &spool, &input))
        .output()
        .unwrap();
    assert!(
        retried.status.success(),
        "{}",
        String::from_utf8_lossy(&retried.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&retried.stdout).unwrap();
    assert_eq!(report["accepted"], 1);
}
#[test]
fn capture_omp_normalizes_redacts_and_retries_policy_denial() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_and_index(&sandbox, &vault, "notes");
    let input = root.path().join("session.jsonl");
    let policy = root.path().join("policy.json");
    let spool = root.path().join("capture.spool");
    std::fs::write(&input, "{\"type\":\"session\",\"version\":3,\"id\":\"session-1\"}\n{\"type\":\"message\",\"id\":\"message-1\",\"message\":{\"role\":\"user\",\"content\":{\"text\":\"keep\",\"secret\":\"native-secret\"}}}\n").unwrap();
    let mut args = capture_args(&policy, &spool, &input);
    args.extend(["--format".into(), "omp".into()]);
    let input_before = std::fs::read(&input).unwrap();
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["omp"],"allowed_tools":["other"],"redacted_fields":["secret"]}"#,
    )
    .unwrap();
    let denied = sandbox.cmd().args(&args).output().unwrap();
    assert!(!denied.status.success());
    assert!(
        !std::fs::read_to_string(sandbox.home.path().join("events.jsonl"))
            .unwrap_or_default()
            .contains("session-1")
    );
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["omp"],"allowed_tools":["terminal"],"redacted_fields":["secret"]}"#,
    )
    .unwrap();
    let accepted = sandbox.cmd().args(&args).output().unwrap();
    assert!(
        accepted.status.success(),
        "{}",
        String::from_utf8_lossy(&accepted.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&accepted.stdout).unwrap();
    assert_eq!(report["accepted"], 1);
    let archive = std::fs::read_to_string(sandbox.home.path().join("events.jsonl")).unwrap();
    assert!(!archive.contains("native-secret"));
    assert!(archive
        .contains("capture_policy:lineage.native.payload.source_record.message.content.secret"));
    assert_eq!(std::fs::read(&input).unwrap(), input_before);
}

#[test]
fn capture_hermes_accepts_without_mutating_input_and_retries_as_duplicate() {
    let sandbox = RecallSandbox::new();
    let root = tempdir().unwrap();
    let vault = root.path().join("vault");
    std::fs::create_dir(&vault).unwrap();
    add_and_index(&sandbox, &vault, "notes");
    let profile = root.path().join("hermes-profile");
    std::fs::create_dir(&profile).unwrap();
    let input = profile.join("state.db");
    let policy = root.path().join("policy.json");
    let spool = root.path().join("capture.spool");
    let conn = rusqlite::Connection::open(&input).unwrap();
    conn.execute_batch("CREATE TABLE sessions (id TEXT, source TEXT, title TEXT, parent_session_id TEXT, started_at TEXT); CREATE TABLE messages (id INTEGER, session_id TEXT, role TEXT, content TEXT, timestamp REAL);").unwrap();
    conn.execute(
        "INSERT INTO sessions VALUES ('s1','hermes','fixture',NULL,'2026-01-01T00:00:00Z')",
        [],
    )
    .unwrap();
    conn.execute(
        "INSERT INTO messages VALUES (1,'s1','user','hello from hermes',1764633600.0)",
        [],
    )
    .unwrap();
    drop(conn);
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["hermes"],"allowed_tools":["terminal"]}"#,
    )
    .unwrap();

    let mut args: Vec<std::ffi::OsString> = [
        "capture",
        "--source-id",
        "allowed",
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
        profile.as_os_str().to_owned(),
        "--format".into(),
        "hermes".into(),
    ]);
    let input_before = std::fs::read(&input).unwrap();
    let run = || sandbox.cmd().args(&args).output().unwrap();
    let accepted = run();
    assert!(
        accepted.status.success(),
        "{}",
        String::from_utf8_lossy(&accepted.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&accepted.stdout).unwrap();
    assert_eq!(report["accepted"], 1);
    assert_eq!(std::fs::read(&input).unwrap(), input_before);
    let archive = std::fs::read_to_string(sandbox.home.path().join("events.jsonl")).unwrap();
    assert!(archive.contains("hello from hermes"));

    let retried = run();
    assert!(
        retried.status.success(),
        "{}",
        String::from_utf8_lossy(&retried.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&retried.stdout).unwrap();
    assert_eq!(report["queued"], 1);
    assert_eq!(report["accepted"], 0);
    assert_eq!(report["duplicate"], 1);
    assert_eq!(std::fs::read(&input).unwrap(), input_before);
}

#[test]
fn ingest_imports_selected_omp_snapshot_into_authorized_archive() {
    let sandbox = RecallSandbox::new();
    add_empty_collection(&sandbox, "notes");
    let input = tempdir().unwrap();
    let path = input.path().join("session.jsonl");
    let source = "{\"type\":\"session\",\"version\":3,\"id\":\"session-1\"}\n{\"type\":\"message\",\"id\":\"message-1\",\"message\":{\"role\":\"user\",\"content\":\"hello from omp\"}}\n";
    std::fs::write(&path, source).unwrap();
    let run = || {
        sandbox
            .cmd()
            .args([
                "ingest",
                "--format",
                "omp",
                "--source-id",
                "allowed",
                "--namespace",
                "org.example",
                "--collection",
                "notes",
            ])
            .arg(&path)
            .output()
            .unwrap()
    };
    let original = std::fs::read(&path).unwrap();
    let accepted = run();
    assert!(
        accepted.status.success(),
        "{}",
        String::from_utf8_lossy(&accepted.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&accepted.stdout).unwrap();
    let receipt = report["outcomes"][0]["receipt"].clone();
    assert_eq!(report["outcomes"][0]["outcome"], "accepted");
    assert_eq!(receipt["identity"][0], "org.example");
    assert_eq!(receipt["identity"][1], "allowed");
    assert_eq!(receipt["identity"][2], "omp:session-1:message-1");
    assert!(receipt["identity"][3].as_u64().is_some());
    assert!(receipt["payload_hash"]
        .as_str()
        .is_some_and(|hash| !hash.is_empty()));
    assert!(sandbox.home.path().join("events.jsonl").exists());
    assert_eq!(std::fs::read(&path).unwrap(), original);

    let duplicate = run();
    assert!(
        duplicate.status.success(),
        "{}",
        String::from_utf8_lossy(&duplicate.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&duplicate.stdout).unwrap();
    assert_eq!(report["outcomes"][0]["outcome"], "duplicate");
    assert_eq!(report["outcomes"][0]["receipt"], receipt);
    assert_eq!(std::fs::read(&path).unwrap(), original);
}

fn ingest_policy_args(policy: &std::path::Path, tool: &str) -> Vec<std::ffi::OsString> {
    let mut args: Vec<std::ffi::OsString> = [
        "ingest",
        "--source-id",
        "allowed",
        "--namespace",
        "org.example",
        "--collection",
        "notes",
        "--capture-policy",
    ]
    .into_iter()
    .map(Into::into)
    .collect();
    args.push(policy.as_os_str().to_owned());
    args.extend(["--tool".into(), tool.into()]);
    args
}

fn assert_import_denied_and_redacted(
    sandbox: &RecallSandbox,
    input_path: &std::path::Path,
    format: Option<&str>,
) {
    let root = tempdir().unwrap();
    let policy = root.path().join("policy.json");
    std::fs::write(&policy, r#"{"allowed_sources":["omp","test"],"allowed_tools":["approved"],"redacted_fields":["secret"]}"#).unwrap();
    let mut args = ingest_policy_args(&policy, "denied");
    if let Some(format) = format {
        args.extend(["--format".into(), format.into()]);
    }
    args.push(input_path.as_os_str().to_owned());
    let denied = sandbox.cmd().args(&args).output().unwrap();
    assert!(!denied.status.success());
    assert!(String::from_utf8_lossy(&denied.stdout).contains("rejected"));

    if let Some(arg) = args.iter_mut().find(|arg| arg.to_str() == Some("denied")) {
        *arg = "approved".into();
    }
    let accepted = sandbox.cmd().args(&args).output().unwrap();
    assert!(
        accepted.status.success(),
        "{}",
        String::from_utf8_lossy(&accepted.stderr)
    );
    let archive = std::fs::read_to_string(sandbox.home.path().join("events.jsonl")).unwrap();
    assert!(!archive.contains("must-not-archive"));
    assert!(archive.contains("capture_policy:content.value"));
}

#[test]
fn ingest_capture_policy_denies_tool_and_recursively_redacts_normalized_events() {
    let sandbox = RecallSandbox::new();
    add_empty_collection(&sandbox, "notes");
    let root = tempdir().unwrap();
    let input = root.path().join("events.jsonl");
    let mut event = capture_fixture();
    event["content"]["value"] = serde_json::json!({"nested": {"secret": "must-not-archive"}});
    event["provenance"]["source"] = "test".into();
    std::fs::write(&input, format!("{}\n", event)).unwrap();
    let policy = root.path().join("policy.json");
    std::fs::write(
        &policy,
        r#"{"allowed_sources":["test"],"allowed_tools":["other"],"redacted_fields":["secret"]}"#,
    )
    .unwrap();
    let args = ingest_policy_args(&policy, "terminal");
    let denied = sandbox.cmd().args(&args).arg(&input).output().unwrap();
    assert!(!denied.status.success());
    let denied_report: serde_json::Value = serde_json::from_slice(&denied.stdout).unwrap();
    assert!(denied_report["outcomes"][0]["receipt"].is_null());
    assert_import_denied_and_redacted(&sandbox, &input, None);
}

#[test]
fn ingest_capture_policy_denies_tool_and_recursively_redacts_omp_events() {
    let sandbox = RecallSandbox::new();
    add_empty_collection(&sandbox, "notes");
    let root = tempdir().unwrap();
    let input = root.path().join("session.jsonl");
    std::fs::write(&input, "{\"type\":\"session\",\"version\":3,\"id\":\"session-1\"}\n{\"type\":\"message\",\"id\":\"message-1\",\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"safe\",\"secret\":\"must-not-archive\"}]}}\n").unwrap();
    assert_import_denied_and_redacted(&sandbox, &input, Some("omp"));
}

#[test]
fn erase_event_removes_local_event_and_suppresses_reimport() {
    let sandbox = RecallSandbox::new();
    add_empty_collection(&sandbox, "notes");
    let input = tempdir().unwrap();
    let path = input.path().join("events.jsonl");
    let event = |revision: u64, value: &str| {
        serde_json::json!({
            "schema_version": 1,
            "namespace": "org.example",
            "source_id": "allowed",
            "event_id": "evt-erase",
            "revision": revision,
            "content_hash": format!("hash-{revision}"),
            "retained_payload_hash": format!("hash-{revision}"),
            "kind": "message",
            "role": "user",
            "lineage": {"root_event_id": "evt-erase"},
            "times": {"ingested_at": "2026-01-01T00:00:00Z"},
            "scope": {"kind": "collection", "id": "notes"},
            "content": {"type": "text", "value": value, "media_type": "text/plain"},
            "provenance": {"source": "test", "source_id": "allowed", "ingestor": "test", "actor": "user", "transformations": []},
            "fidelity": {"level": "normalized", "confidence": 1.0, "losses": [], "redactions": [], "truncations": [], "unavailable_fields": [], "unavailable_artifacts": []}
        })
    };
    let ingest = || {
        sandbox
            .cmd()
            .args([
                "ingest",
                "--source-id",
                "allowed",
                "--namespace",
                "org.example",
                "--collection",
                "notes",
            ])
            .arg(&path)
            .output()
            .unwrap()
    };
    std::fs::write(
        &path,
        format!(
            "{}\n{}\n",
            event(1, "first revision"),
            event(2, "second revision")
        ),
    )
    .unwrap();
    assert!(ingest().status.success());
    let manifest = Manifest::load(Manifest::path_for_database(sandbox.db_path())).unwrap();
    let collection_id = manifest.collections[0].id.clone();
    let reference = serde_json::json!({"source":"session","event":{
        "namespace":"org.example","source_id":"allowed","event_id":"evt-erase","revision":2
    }});
    for (id, content) in [
        ("derived", "derived from erased event"),
        ("unrelated", "keep"),
    ] {
        let mut cmd = sandbox.cmd();
        cmd.args([
            "memory",
            "create",
            id,
            "--collection",
            "notes",
            "--namespace",
            "project",
            "--content",
            content,
            "--idempotency-key",
            id,
        ]);
        if id == "derived" {
            cmd.args(["--source-json", &reference.to_string()]);
        }
        cmd.assert().success();
    }
    sandbox
        .cmd()
        .args([
            "erase-event",
            "--collection",
            "notes",
            "--namespace",
            "org.example",
            "--source-id",
            "allowed",
            "--event-id",
            "evt-erase",
            "--expected-revision",
            "1",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("event revision changed"));
    sandbox
        .cmd()
        .args(["memory", "read", "derived", "--collection", "notes"])
        .assert()
        .success();

    let erased = sandbox
        .cmd()
        .args([
            "erase-event",
            "--collection",
            "notes",
            "--namespace",
            "org.example",
            "--source-id",
            "allowed",
            "--event-id",
            "evt-erase",
            "--expected-revision",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        erased.status.success(),
        "{}",
        String::from_utf8_lossy(&erased.stderr)
    );
    assert!(String::from_utf8_lossy(&erased.stdout).contains("tracked managed derivatives"));
    let memory_root = sandbox.home.path().join("managed").join(&collection_id);
    let memory = recall::memory::MemoryStore::new(&memory_root);
    assert!(memory.read("derived").is_err());
    memory_cmd(
        &memory_root,
        &[
            "memory",
            "history",
            "derived",
            "--root",
            memory_root.to_str().unwrap(),
        ],
    )
    .failure();
    assert!(!memory_root.join("history").join("derived").exists());
    assert!(!memory_root.join("derived.md").exists());
    let current: Vec<serde_json::Value> = serde_json::from_slice(
        &memory_cmd(
            &memory_root,
            &[
                "memory",
                "list-current",
                "--root",
                memory_root.to_str().unwrap(),
            ],
        )
        .success()
        .get_output()
        .stdout,
    )
    .unwrap();
    assert_eq!(current.len(), 1);
    assert_eq!(current[0]["id"], "unrelated");
    assert_eq!(memory.read("unrelated").unwrap().content, "keep");

    let retry = ingest();
    assert!(
        retry.status.success(),
        "{}",
        String::from_utf8_lossy(&retry.stderr)
    );
    let outcomes: serde_json::Value = serde_json::from_slice(&retry.stdout).unwrap();
    assert_eq!(outcomes["outcomes"][0]["outcome"], "suppressed");
}

#[test]
fn collection_memory_cli_tracks_document_revision_and_preserves_sources() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    let note = vault.path().join("decision.md");
    std::fs::write(&note, "SQLite decision evidence").unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();
    sandbox.cmd().arg("index").assert().success();
    let search = sandbox
        .cmd()
        .args(["search", "SQLite", "--format", "json"])
        .assert()
        .success();
    let results: serde_json::Value = serde_json::from_slice(&search.get_output().stdout).unwrap();
    let hit = &results["results"][0];
    assert!(
        hit["id"].is_string() && hit["revision"].is_string(),
        "{results}"
    );
    let source = serde_json::json!({"source":"decision","document":{"document_id":hit["id"],"revision":hit["revision"]}});
    let create = sandbox
        .cmd()
        .args([
            "memory",
            "create",
            "decision",
            "--collection",
            "notes",
            "--namespace",
            "project",
            "--content",
            "Use SQLite",
            "--idempotency-key",
            "create",
            "--source-json",
            &source.to_string(),
        ])
        .assert()
        .success();
    let created: serde_json::Value = serde_json::from_slice(&create.get_output().stdout).unwrap();
    assert_eq!(created["sources"][0]["document"], source["document"]);
    std::fs::write(&note, "Decision replaced").unwrap();
    let update = sandbox
        .cmd()
        .args([
            "memory",
            "--collection",
            "notes",
            "update",
            "decision",
            "--namespace",
            "project",
            "--content",
            "Review SQLite",
            "--idempotency-key",
            "update",
            "--expected-revision",
            created["revision"].as_str().unwrap(),
        ])
        .assert()
        .success();
    let updated: serde_json::Value = serde_json::from_slice(&update.get_output().stdout).unwrap();
    assert_eq!(updated["sources"], created["sources"]);
    let context = sandbox
        .cmd()
        .args(["memory", "context", "--collection", "notes"])
        .assert()
        .success();
    let current: serde_json::Value = serde_json::from_slice(&context.get_output().stdout).unwrap();
    assert_eq!(current[0]["source_revision_changed"], true);
    sandbox
        .cmd()
        .args([
            "memory",
            "read",
            "decision",
            "--collection",
            "notes",
            "--root",
        ])
        .arg(vault.path())
        .assert()
        .failure()
        .stderr(predicate::str::contains("exactly one"));
}
