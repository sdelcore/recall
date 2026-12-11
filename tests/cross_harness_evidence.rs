mod common;

use common::RecallSandbox;
use recall::{
    archive::EventArchive,
    auth::{Capability, Principal},
    event_search::{search_events, search_events_filtered, EventSearchFilters},
    harness_import::{import_path, SourceFormat},
    ingest::ImportPolicy,
};
use rusqlite::Connection;
use serde_json::Value;
use std::{fs, path::Path};

const INGESTED_AT: &str = "2026-12-03T10:10:00Z";

fn policy(source_id: &str) -> ImportPolicy {
    ImportPolicy {
        namespace: "cross-harness".into(),
        source_id: source_id.into(),
        collection_id: "project-notes".into(),
        collection_name: Some("project-notes".into()),
    }
}

fn import_fixture(
    archive: &EventArchive,
    format: SourceFormat,
    path: &Path,
    source_id: &str,
) -> Vec<recall::harness_import::SourceOutcome> {
    import_path(path, format, archive, &policy(source_id), INGESTED_AT).unwrap()
}

#[test]
fn imported_omp_claude_and_hermes_evidence_is_searchable_with_provenance() {
    let sandbox = RecallSandbox::new();
    let archive = EventArchive::open(sandbox.home.path().join("events.jsonl")).unwrap();

    let omp_path = sandbox.home.path().join("omp.jsonl");
    fs::write(&omp_path, include_bytes!("fixtures/omp-branch.jsonl")).unwrap();
    let omp_outcomes = import_fixture(&archive, SourceFormat::Omp, &omp_path, "omp-host");
    assert!(omp_outcomes
        .iter()
        .all(|outcome| outcome.outcome == "accepted"));

    let claude_path = sandbox.home.path().join("claude.jsonl");
    fs::write(
        &claude_path,
        include_bytes!("fixtures/claude-subagent.jsonl"),
    )
    .unwrap();
    let claude_outcomes =
        import_fixture(&archive, SourceFormat::Claude, &claude_path, "claude-host");
    assert!(claude_outcomes
        .iter()
        .all(|outcome| outcome.outcome == "accepted"));

    // Build the source's actual SQLite schema and import it through the public Hermes reader.
    let hermes_path = sandbox.home.path().join("hermes.db");
    let db = Connection::open(&hermes_path).unwrap();
    db.execute_batch(
        "CREATE TABLE sessions(id TEXT PRIMARY KEY, source TEXT NOT NULL, title TEXT, parent_session_id TEXT, started_at REAL NOT NULL);
         CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT, timestamp REAL, active INTEGER, compacted INTEGER);
         INSERT INTO sessions VALUES('hermes-cross-session','cli','fixture session',NULL,1796205600);
         INSERT INTO messages VALUES(1,'hermes-cross-session','user','Cross-harness retrieval evidence: a release was approved after the reliability review.',1796205601,1,0);",
    ).unwrap();
    drop(db);
    let hermes_outcomes =
        import_fixture(&archive, SourceFormat::Hermes, &hermes_path, "hermes-host");
    assert_eq!(hermes_outcomes.len(), 1);
    assert_eq!(hermes_outcomes[0].outcome, "accepted");
    let results = recall::session_discovery::discover_sessions(
        &archive,
        "project-notes",
        recall::session_discovery::SessionFilters {
            outcome: Some("success"),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        results
            .sessions
            .iter()
            .map(|s| (s.source_id.as_str(), s.event_count))
            .collect::<Vec<_>>(),
        [("claude-host", 1), ("omp-host", 1)]
    );

    let principal = Principal::new(
        "integration-test",
        [Capability::Search],
        ["project-notes".to_owned()],
    );
    let result = search_events(
        &archive,
        &principal,
        "project-notes",
        "project-notes",
        "release approved reliability review",
        10,
    )
    .unwrap();
    let consumer_output = serde_json::to_value(result).unwrap();
    assert_eq!(consumer_output["historical"], true);
    assert_eq!(
        consumer_output["label"],
        "Archived historical evidence; not live state"
    );
    assert_eq!(consumer_output["result_count"], 1);
    let hit = &consumer_output["events"][0];
    assert_eq!(hit["source_id"], "hermes-host");
    assert_eq!(hit["session_id"], "hermes-cross-session");
    assert_eq!(
        hit["content"]["value"],
        "Cross-harness retrieval evidence: a release was approved after the reliability review."
    );
    assert!(hit["times"]["occurred_at"].is_string());
    assert_eq!(hit["times"]["source_time_status"], "known");
    assert_eq!(hit["historical"], true);
    assert_eq!(hit["label"], "Archived historical evidence; not live state");
    assert_eq!(hit["kind"], "user");
    let summary = search_events(
        &archive,
        &principal,
        "project-notes",
        "project-notes",
        "Inspect a sample module; it contains one function.",
        10,
    )
    .unwrap();
    let summary = serde_json::to_value(summary).unwrap();
    let actual_fork = search_events(
        &archive,
        &principal,
        "project-notes",
        "project-notes",
        "A compact summary is: one function.",
        10,
    )
    .unwrap();
    let actual_fork = serde_json::to_value(actual_fork).unwrap();
    let forked_record = actual_fork["events"]
        .as_array()
        .unwrap()
        .iter()
        .find(|event| event["event_id"] == "omp:fixture-omp-branch:00000005")
        .expect("actual fork text must find the forked response");
    assert_eq!(
        forked_record["lineage"]["parent_event_id"],
        "omp:fixture-omp-branch:00000003"
    );
    assert_eq!(
        forked_record["lineage"]["root_event_id"],
        "omp:fixture-omp-branch:00000001"
    );
    let omp_summary = summary["events"]
        .as_array()
        .unwrap()
        .iter()
        .find(|event| event["name"] == "omp.compaction")
        .expect("compaction must be searchable");
    assert_eq!(omp_summary["fidelity"]["level"], "summarized");
    assert_eq!(
        omp_summary["lineage"]["parent_event_id"],
        "omp:fixture-omp-branch:00000005"
    );
    // Ensure the other harness imports are also searchable and keep source provenance distinct.
    for (query, source_id, provenance_source) in [
        ("tiny example module", "omp-host", "omp"),
        ("subagent completed", "claude-host", "claude"),
    ] {
        let output: Value = serde_json::to_value(
            search_events(
                &archive,
                &principal,
                "project-notes",
                "project-notes",
                query,
                10,
            )
            .unwrap(),
        )
        .unwrap();
        let found = output["events"]
            .as_array()
            .unwrap()
            .iter()
            .find(|event| event["source_id"] == source_id)
            .unwrap_or_else(|| panic!("no {source_id} event in consumer output: {output}"));
        assert_eq!(found["historical"], true);
        assert_eq!(
            found["label"],
            "Archived historical evidence; not live state"
        );
        assert_eq!(found["source_id"], source_id);
        assert_eq!(found["provenance"]["source"], provenance_source);
        let exact = archive
            .get(
                "cross-harness",
                source_id,
                found["event_id"].as_str().unwrap(),
                found["revision"].as_u64().unwrap(),
            )
            .unwrap()
            .unwrap();
        assert_eq!(exact.provenance.source, provenance_source);
    }
}
#[test]
fn source_and_inclusive_date_filters_are_applied_to_historical_evidence() {
    let sandbox = RecallSandbox::new();
    let archive = EventArchive::open(sandbox.home.path().join("filtered-events.jsonl")).unwrap();
    let event = |id: &str, source: &str, occurred_at: Option<&str>| {
        let value: recall::contracts::EventV1 = serde_json::from_value(serde_json::json!({
            "schema_version": 1, "namespace": "date-test", "source_id": source, "session_id": id,
            "event_id": id, "revision": 1, "content_hash": "c", "retained_payload_hash": "r", "name": null,
            "kind": "message", "role": "user", "lineage": {"root_event_id": id},
            "times": {"occurred_at": occurred_at, "ingested_at": INGESTED_AT},
            "scope": {"kind":"collection", "id":"project-notes"},
            "content": {"type":"text", "value":"bounded evidence"},
            "provenance": {"source":"test", "ingestor":"test"}, "fidelity": {"level":"verbatim"},
        })).unwrap();
        value
    };
    for (id, source, date) in [
        ("start", "wanted", Some("2026-09-01T00:00:00Z")),
        ("middle", "wanted", Some("2026-10-01T14:00:00+02:00")),
        ("end", "wanted", Some("2026-11-01T00:00:00Z")),
        ("wrong-source", "other", Some("2026-10-01T00:00:00Z")),
        ("undated", "wanted", None),
    ] {
        archive.append(event(id, source, date)).unwrap();
    }
    let result = search_events_filtered(
        &archive,
        &Principal::new("reader", [Capability::Search], ["project-notes".to_owned()]),
        "project-notes",
        "project-notes",
        "bounded evidence",
        10,
        EventSearchFilters {
            source_id: Some("wanted"),
            after: Some("2026-09-01T00:00:00Z"),
            before: Some("2026-11-01T00:00:00Z"),
            ..Default::default()
        },
    )
    .unwrap();
    let mut ids = result
        .events
        .iter()
        .map(|hit| hit.event_id.as_str())
        .collect::<Vec<_>>();
    ids.sort_unstable();
    assert_eq!(ids, ["end", "middle", "start"]);
    let principal = Principal::new("reader", [Capability::Search], ["project-notes".to_owned()]);
    let exact = search_events_filtered(
        &archive,
        &principal,
        "project-notes",
        "project-notes",
        "bounded evidence",
        10,
        EventSearchFilters {
            source_id: Some("wanted"),
            after: Some("2026-10-01T12:00:00Z"),
            before: Some("2026-10-01T12:00:00Z"),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        exact
            .events
            .iter()
            .map(|hit| hit.event_id.as_str())
            .collect::<Vec<_>>(),
        ["middle"]
    );
    let reversed = search_events_filtered(
        &archive,
        &principal,
        "project-notes",
        "project-notes",
        "bounded evidence",
        10,
        EventSearchFilters {
            source_id: None,
            after: Some("2026-11-01T00:00:00Z"),
            before: Some("2026-09-01T00:00:00Z"),
            ..Default::default()
        },
    );
    assert!(matches!(
        reversed,
        Err(recall::event_search::EventSearchError::Invalid(_))
    ));
}

#[test]
fn replaying_harness_imports_returns_stable_receipts_without_duplicate_evidence() {
    let sandbox = RecallSandbox::new();
    let archive_path = sandbox.home.path().join("events.jsonl");
    let archive = EventArchive::open(&archive_path).unwrap();

    let omp_path = sandbox.home.path().join("omp.jsonl");
    fs::write(&omp_path, include_bytes!("fixtures/omp-branch.jsonl")).unwrap();
    let claude_path = sandbox.home.path().join("claude.jsonl");
    fs::write(
        &claude_path,
        include_bytes!("fixtures/claude-subagent.jsonl"),
    )
    .unwrap();
    let hermes_path = sandbox.home.path().join("hermes.db");
    let db = Connection::open(&hermes_path).unwrap();
    db.execute_batch(
        "CREATE TABLE sessions(id TEXT PRIMARY KEY, source TEXT NOT NULL, title TEXT, parent_session_id TEXT, started_at REAL NOT NULL);
         CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT, timestamp REAL, active INTEGER, compacted INTEGER);
         INSERT INTO sessions VALUES('hermes-replay-session','cli','fixture session',NULL,1796205600);
         INSERT INTO messages VALUES(1,'hermes-replay-session','user','Replay-only evidence for a stable Hermes receipt.',1796205601,1,0);",
    ).unwrap();
    drop(db);

    let sources = [
        (SourceFormat::Omp, omp_path, "omp-replay"),
        (SourceFormat::Claude, claude_path, "claude-replay"),
        (SourceFormat::Hermes, hermes_path, "hermes-replay"),
    ];
    let mut original_receipts = Vec::new();
    for (format, path, source_id) in &sources {
        let first = import_fixture(&archive, *format, path, source_id);
        assert!(!first.is_empty());
        assert!(
            first.iter().all(|item| item.outcome == "accepted"),
            "{source_id}: {first:?}"
        );
        original_receipts.push(
            first
                .iter()
                .map(|item| item.receipt.clone().unwrap())
                .collect::<Vec<_>>(),
        );
    }

    for ((format, path, source_id), expected) in sources.iter().zip(&original_receipts) {
        let replay = import_fixture(&archive, *format, path, source_id);
        assert_eq!(replay.len(), expected.len());
        assert!(
            replay.iter().all(|item| item.outcome == "duplicate"),
            "{source_id}: {replay:?}"
        );
        assert_eq!(
            replay
                .iter()
                .map(|item| item.receipt.clone().unwrap())
                .collect::<Vec<_>>(),
            *expected
        );
    }

    drop(archive);
    let reopened = EventArchive::open(&archive_path).unwrap();
    let principal = Principal::new(
        "integration-test",
        [Capability::Search],
        ["project-notes".to_owned()],
    );
    let output: Value = serde_json::to_value(
        search_events(
            &reopened,
            &principal,
            "project-notes",
            "project-notes",
            "Replay-only evidence stable Hermes receipt",
            20,
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(output["result_count"], 1);
    assert_eq!(output["events"][0]["source_id"], "hermes-replay");
    assert_eq!(output["events"][0]["session_id"], "hermes-replay-session");
}
