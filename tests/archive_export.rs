mod common;

use recall::archive::EventArchive;
use recall::archive_export;
use recall::contracts::EventV1;
use serde_json::json;
use tempfile::TempDir;

fn event(id: &str) -> EventV1 {
    serde_json::from_value(json!({
        "schema_version": 1,
        "namespace": "test",
        "source_id": "source",
        "session_id": "session",
        "event_id": id,
        "revision": 1,
        "content_hash": "fixture-content-hash",
        "retained_payload_hash": "fixture-retained-hash",
        "kind": "message",
        "role": "user",
        "lineage": { "root_event_id": id },
        "times": { "occurred_at": null, "ingested_at": "2026-01-01T00:00:00Z" },
        "scope": { "kind": "collection", "id": "notes" },
        "content": { "type": "text", "value": "kept evidence" },
        "provenance": { "source": "fixture", "ingestor": "test" },
        "fidelity": { "level": "verbatim" }
    }))
    .unwrap()
}

#[test]
fn jsonl_export_preserves_visible_revisions_and_excludes_suppressed_payloads() {
    let sandbox = common::RecallSandbox::new();
    let archive = EventArchive::open(sandbox.db_path().with_file_name("events.jsonl")).unwrap();
    let first = event("visible");
    let mut second = first.clone();
    second.revision = 2;
    second.content.value = json!("updated");
    archive.append(first.clone()).unwrap();
    archive.append(second.clone()).unwrap();
    archive.append(event("hidden")).unwrap();
    archive.suppress("test", "source", "hidden").unwrap();
    let path = sandbox.home.path().join("export.jsonl");
    let export = || {
        sandbox
            .cmd()
            .args(["archive", "export", "--jsonl"])
            .arg(&path)
            .assert()
    };
    export().success();
    let output = std::fs::read_to_string(&path).unwrap();
    let mut events: Vec<EventV1> = output
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    events.sort_by_key(|event| event.revision);
    assert_eq!(events, [first, second]);
    export().failure();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), output);
}

#[test]
fn export_restore_preserves_revisions_receipts_bindings_and_controls_without_index() {
    use recall::archive::Outcome;

    let dir = TempDir::new().unwrap();
    let original = EventArchive::open(dir.path().join("original.jsonl")).unwrap();
    let revision_one = event("versioned");
    let mut revision_two = revision_one.clone();
    revision_two.revision = 2;
    revision_two.content_hash = "revision-two-content-hash".into();
    revision_two.content.value = json!("updated evidence");
    assert!(matches!(
        original.append(revision_one.clone()).unwrap(),
        Outcome::Appended
    ));
    let (_, receipt) = original.append_with_receipt(revision_two.clone()).unwrap();
    let receipt = receipt.unwrap();
    let suppressed = event("suppressed");
    let (_, suppressed_receipt) = original.append_with_receipt(suppressed.clone()).unwrap();
    let suppressed_receipt = suppressed_receipt.unwrap();
    assert_eq!(
        original.event_for_receipt(&suppressed_receipt).unwrap(),
        Some(suppressed.clone())
    );
    original.suppress("test", "source", "suppressed").unwrap();
    assert_eq!(
        original.event_for_receipt(&suppressed_receipt).unwrap(),
        None
    );
    let backup = dir.path().join("backup.json");
    archive_export::export(&original, &backup).unwrap();

    let restored_path = dir.path().join("restored/events.jsonl");
    let restored = archive_export::restore(&backup, dir.path().join("restored")).unwrap();
    drop(restored);
    let restored = EventArchive::open(&restored_path).unwrap();
    assert_eq!(
        restored.get("test", "source", "versioned", 1).unwrap(),
        Some(revision_one.clone())
    );
    assert_eq!(
        restored.get("test", "source", "versioned", 2).unwrap(),
        Some(revision_two.clone())
    );
    let (outcome, duplicate_receipt) = restored.append_with_receipt(revision_two).unwrap();
    assert_eq!(outcome, Outcome::Duplicate);
    assert_eq!(duplicate_receipt, Some(receipt));

    let mut wrong_collection = revision_one.clone();
    wrong_collection
        .scope
        .extensions
        .insert("id".into(), json!("other-collection"));
    assert!(restored.append(wrong_collection).is_err());
    assert_eq!(
        restored.append(suppressed.clone()).unwrap(),
        Outcome::Suppressed
    );
    assert_eq!(
        restored.get("test", "source", "suppressed", 1).unwrap(),
        None
    );
    assert!(!restored.suppress("test", "source", "suppressed").unwrap());
}
#[test]
fn export_restore_preserves_events_and_suppression_metadata() {
    let dir = TempDir::new().unwrap();
    let original = EventArchive::open(dir.path().join("original.jsonl")).unwrap();
    original.append(event("retained")).unwrap();
    original.append(event("suppressed")).unwrap();
    original.suppress("test", "source", "suppressed").unwrap();
    let backup = dir.path().join("backup.json");
    archive_export::export(&original, &backup).unwrap();

    let restored_dir = dir.path().join("restored");
    let restored = archive_export::restore(&backup, &restored_dir).unwrap();
    assert_eq!(
        restored.get("test", "source", "retained", 1).unwrap(),
        Some(event("retained"))
    );
    assert_eq!(
        restored.get("test", "source", "suppressed", 1).unwrap(),
        None
    );
    assert!(!restored.suppress("test", "source", "suppressed").unwrap());
}

#[test]
fn restore_applies_newer_controls_without_importing_newer_events() {
    let dir = TempDir::new().unwrap();
    let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
    let mut erased = event("erased");
    erased.content.value = json!("private content from the old backup");
    archive.append(erased.clone()).unwrap();
    archive.append(event("retained")).unwrap();
    let old = dir.path().join("old.json");
    archive_export::export(&archive, &old).unwrap();
    archive.erase_event("test", "source", "erased").unwrap();
    archive.append(event("newer-only")).unwrap();
    let current = dir.path().join("current.json");
    archive_export::export(&archive, &current).unwrap();

    let dest = dir.path().join("restored");
    common::RecallSandbox::new()
        .cmd()
        .args(["archive", "restore"])
        .arg(&old)
        .arg(&dest)
        .arg("--current-controls")
        .arg(&current)
        .assert()
        .success();

    let path = dest.join("events.jsonl");
    assert!(!std::fs::read_to_string(&path)
        .unwrap()
        .contains("private content from the old backup"));
    let restored = EventArchive::open(&path).unwrap();
    assert_eq!(restored.get("test", "source", "erased", 1).unwrap(), None);
    assert_eq!(
        restored.get("test", "source", "newer-only", 1).unwrap(),
        None
    );
    assert_eq!(
        restored.get("test", "source", "retained", 1).unwrap(),
        Some(event("retained"))
    );
    assert_eq!(
        restored.append(erased).unwrap(),
        recall::archive::Outcome::Suppressed
    );
}

#[test]
fn restore_rejects_conflicting_current_controls_before_publication() {
    let dir = TempDir::new().unwrap();
    let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
    archive.append(event("retained")).unwrap();
    let old = dir.path().join("old.json");
    archive_export::export(&archive, &old).unwrap();

    let other = EventArchive::open(dir.path().join("other.jsonl")).unwrap();
    let mut record = event("other");
    record
        .scope
        .extensions
        .insert("id".into(), json!("other-collection"));
    other.append(record).unwrap();
    let current = dir.path().join("current.json");
    archive_export::export(&other, &current).unwrap();

    let dest = dir.path().join("restored");
    common::RecallSandbox::new()
        .cmd()
        .args(["archive", "restore"])
        .arg(&old)
        .arg(&dest)
        .arg("--current-controls")
        .arg(&current)
        .assert()
        .failure()
        .stderr(predicates::str::contains(
            "conflicting source collection bindings",
        ));
    assert!(!dest.exists());
}

#[test]
fn failed_restore_never_publishes_a_partial_destination() {
    let dir = TempDir::new().unwrap();
    let original = EventArchive::open(dir.path().join("original.jsonl")).unwrap();
    original.append(event("retained")).unwrap();
    let backup = dir.path().join("backup.json");
    archive_export::export(&original, &backup).unwrap();

    let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(&backup).unwrap()).unwrap();
    let corrupt = serde_json::to_vec(&json!({
        "format": 1,
        "records": [raw["records"][0], {"record":"event", "version":99}],
        "ledger": raw["ledger"]
    }))
    .unwrap();
    let bad_backup = dir.path().join("bad.json");
    std::fs::write(&bad_backup, corrupt).unwrap();
    let destination = dir.path().join("broken");
    assert!(archive_export::restore(&bad_backup, &destination).is_err());
    assert!(!destination.exists());
}
#[test]
fn malformed_control_ledger_never_publishes_or_replaces_destination() {
    let dir = TempDir::new().unwrap();
    let original = EventArchive::open(dir.path().join("original.jsonl")).unwrap();
    original.append(event("retained")).unwrap();
    original.suppress("test", "source", "retained").unwrap();
    let backup = dir.path().join("backup.json");
    archive_export::export(&original, &backup).unwrap();

    let mut bundle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&backup).unwrap()).unwrap();
    let ledger = bundle["ledger"].as_array_mut().unwrap();
    assert!(!ledger.is_empty());
    ledger[0] = json!({"record": "control", "version": 99});
    let bad_backup = dir.path().join("bad-ledger.json");
    std::fs::write(&bad_backup, serde_json::to_vec(&bundle).unwrap()).unwrap();
    let new_destination = dir.path().join("new-restore");
    assert!(archive_export::restore(&bad_backup, &new_destination).is_err());
    assert!(
        !new_destination.exists(),
        "invalid control data must not publish a restore"
    );

    let destination = dir.path().join("existing");
    std::fs::create_dir(&destination).unwrap();
    let sentinel = destination.join("preserve.txt");
    std::fs::write(&sentinel, "preexisting destination").unwrap();
    assert!(archive_export::restore(&bad_backup, &destination).is_err());
    assert_eq!(
        std::fs::read_to_string(&sentinel).unwrap(),
        "preexisting destination"
    );
    assert_eq!(std::fs::read_dir(&destination).unwrap().count(), 1);
}

#[test]
fn restore_rejects_trailing_and_partial_bundle_data_without_publishing() {
    let dir = TempDir::new().unwrap();
    let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
    archive.append(event("kept")).unwrap();
    let backup = dir.path().join("backup.json");
    archive_export::export(&archive, &backup).unwrap();
    let valid = std::fs::read(&backup).unwrap();

    for (name, bytes) in [
        ("trailing", [valid.clone(), b" junk".to_vec()].concat()),
        ("partial", valid[..valid.len() - 1].to_vec()),
    ] {
        let bad = dir.path().join(format!("{name}.json"));
        std::fs::write(&bad, bytes).unwrap();
        let destination = dir.path().join(format!("restored-{name}"));
        assert!(archive_export::restore(&bad, &destination).is_err());
        assert!(!destination.exists());
    }
}

#[test]
fn restore_enforces_input_byte_limit_even_when_file_grows_after_open() {
    let dir = TempDir::new().unwrap();
    let oversized = dir.path().join("oversized.json");
    let file = std::fs::File::create(&oversized).unwrap();
    file.set_len(1_073_741_825).unwrap();
    let destination = dir.path().join("restored");
    assert!(archive_export::restore(&oversized, &destination).is_err());
    assert!(!destination.exists());
}

#[test]
fn concurrent_export_and_erase_produce_a_consistent_snapshot() {
    use std::sync::{Arc, Barrier};
    use std::thread;

    let dir = TempDir::new().unwrap();
    let archive = Arc::new(EventArchive::open(dir.path().join("events.jsonl")).unwrap());
    for id in ["erase", "retain"] {
        archive.append(event(id)).unwrap();
    }
    let barrier = Arc::new(Barrier::new(2));
    let writer_archive = Arc::clone(&archive);
    let writer_barrier = Arc::clone(&barrier);
    let writer = thread::spawn(move || {
        writer_barrier.wait();
        writer_archive.erase_event("test", "source", "erase")
    });
    barrier.wait();

    let backup = dir.path().join("snapshot.json");
    archive_export::export(&archive, &backup).unwrap();
    writer.join().unwrap().unwrap();
    let restored = archive_export::restore(&backup, dir.path().join("restored")).unwrap();
    let erased = restored.get("test", "source", "erase", 1).unwrap();
    if erased.is_none() {
        assert!(matches!(
            restored.append(event("erase")).unwrap(),
            recall::archive::Outcome::Suppressed
        ));
    } else {
        assert_eq!(erased, Some(event("erase")));
        assert!(matches!(
            restored.append(event("erase")).unwrap(),
            recall::archive::Outcome::Duplicate
        ));
    }
    assert_eq!(
        restored.get("test", "source", "retain", 1).unwrap(),
        Some(event("retain"))
    );
}
#[test]
fn export_and_restore_refuse_existing_targets() {
    let dir = TempDir::new().unwrap();
    let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
    let backup = dir.path().join("backup.json");
    archive_export::export(&archive, &backup).unwrap();
    assert!(archive_export::restore(&backup, dir.path().join("events.jsonl")).is_err());
    let existing = dir.path().join("already-exists");
    std::fs::create_dir(&existing).unwrap();
    assert!(archive_export::restore(&backup, &existing).is_err());
}
#[test]
fn archive_and_canonical_files_restore_independently_and_keep_forgetting() {
    use recall::memory::{
        erase_event_and_derivatives, EventReference, MemoryStore, RecallNamespace, SourceReference,
    };
    use std::collections::HashMap;

    let dir = TempDir::new().unwrap();
    let archive_path = dir.path().join("events.jsonl");
    let archive = EventArchive::open(&archive_path).unwrap();
    let mut source_event = event("source-event");
    source_event
        .scope
        .extensions
        .insert("id".into(), json!("collection-1"));
    archive.append(source_event.clone()).unwrap();
    let managed_root = dir.path().join("managed/collection-1");
    let citation = SourceReference {
        source: "source.md".into(),
        locator: None,
        event: Some(EventReference {
            namespace: "test".into(),
            source_id: "source".into(),
            event_id: "source-event".into(),
            revision: 1,
        }),
        document: None,
    };
    MemoryStore::with_event_archive(&archive, "collection-1", |store| {
        store.create(
            "derived",
            "managed evidence from source event",
            vec![citation],
            RecallNamespace {
                namespace: "test".into(),
                attributes: HashMap::new(),
            },
            "create-derived",
        )?;
        store.create(
            "independent",
            "independent managed evidence",
            vec![],
            RecallNamespace {
                namespace: "test".into(),
                attributes: HashMap::new(),
            },
            "create-independent",
        )?;
        Ok(())
    })
    .unwrap();
    assert!(erase_event_and_derivatives(
        &archive,
        "collection-1",
        "test",
        "source",
        "source-event"
    )
    .unwrap());
    let vault = TempDir::new().unwrap();
    common::write_fixture_vault(vault.path());

    let db = dir.path().join("memory.sqlite");
    let manifest_path = recall::manifest::Manifest::path_for_database(&db);
    let manifest = recall::manifest::Manifest::new(vec![recall::manifest::Collection {
        id: "collection-1".into(),
        name: "notes".into(),
        root: vault.path().canonicalize().unwrap(),
        description: Some("fixture collection".into()),
        half_life_days: None,
    }])
    .unwrap();
    manifest.save(&manifest_path).unwrap();

    let canonical_backup = dir.path().join("canonical-backup");
    std::fs::create_dir_all(canonical_backup.join("managed")).unwrap();
    std::fs::copy(&manifest_path, canonical_backup.join("manifest.json")).unwrap();
    std::fs::rename(&managed_root, canonical_backup.join("managed/collection-1")).unwrap();
    let event_backup = dir.path().join("archive-backup.json");
    archive_export::export(&archive, &event_backup).unwrap();

    let restored_archive_dir = dir.path().join("restored-events");
    let restored_archive = archive_export::restore(&event_backup, &restored_archive_dir).unwrap();
    let restored_managed = restored_archive_dir.join("managed");
    std::fs::rename(canonical_backup.join("managed"), &restored_managed).unwrap();
    let rebuild_sandbox = common::RecallSandbox::new();
    let restored_manifest_path =
        recall::manifest::Manifest::path_for_database(rebuild_sandbox.db_path());
    std::fs::copy(
        canonical_backup.join("manifest.json"),
        &restored_manifest_path,
    )
    .unwrap();
    let restored_manifest = recall::manifest::Manifest::load(&restored_manifest_path).unwrap();
    assert_eq!(restored_manifest.collections[0].id, "collection-1");
    assert_eq!(restored_manifest.collections[0].name, "notes");
    assert_eq!(
        restored_manifest.collections[0].description.as_deref(),
        Some("fixture collection")
    );
    let managed = MemoryStore::new(restored_managed.join("collection-1"));
    assert_eq!(
        managed.read("independent").unwrap().content,
        "independent managed evidence"
    );
    rebuild_sandbox
        .cmd()
        .args(["index", "--collection", "notes"])
        .assert()
        .success();
    rebuild_sandbox
        .cmd()
        .args(["search", "distributed consensus", "--format", "json"])
        .assert()
        .success()
        .stdout(predicates::str::contains("gamma.md"));

    assert!(rebuild_sandbox.db_path().exists());

    assert!(matches!(
        restored_archive.append(source_event).unwrap(),
        recall::archive::Outcome::Suppressed
    ));
    assert!(matches!(
        managed.read("derived"),
        Err(recall::memory::MemoryError::Forgotten)
    ));
    assert_eq!(
        managed.read("independent").unwrap().content,
        "independent managed evidence"
    );
    assert_eq!(
        restored_archive
            .get("test", "source", "source-event", 1)
            .unwrap(),
        None
    );
}

#[test]
fn reviewed_erase_rejects_a_late_older_revision() {
    let sandbox = common::RecallSandbox::new();
    let vault = TempDir::new().unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();
    let manifest = recall::manifest::Manifest::load(recall::manifest::Manifest::path_for_database(
        sandbox.db_path(),
    ))
    .unwrap();
    let id = &manifest.collections[0].id;
    let archive = EventArchive::open(sandbox.db_path().with_file_name("events.jsonl")).unwrap();
    let mut latest = event("reviewed");
    latest.scope.extensions.insert("id".into(), json!(id));
    latest.revision = 2;
    archive.append(latest.clone()).unwrap();
    let preview = sandbox
        .cmd()
        .args([
            "archive",
            "collection-erasure-preview",
            "--collection",
            "notes",
        ])
        .assert()
        .success();
    let preview: serde_json::Value = serde_json::from_slice(&preview.get_output().stdout).unwrap();
    let reviewed = preview["candidates"][0]["revisions"]
        .as_array()
        .unwrap()
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let mut older = latest;
    older.revision = 1;
    archive.append(older).unwrap();
    let erase = |revisions: &str| {
        sandbox
            .cmd()
            .args([
                "erase-event",
                "--collection",
                "notes",
                "--namespace",
                "test",
                "--source-id",
                "source",
                "--event-id",
                "reviewed",
                "--expected-revisions",
                revisions,
            ])
            .assert()
    };
    erase(&reviewed)
        .failure()
        .stderr(predicates::str::contains("event revisions changed"));
    for revision in [1, 2] {
        assert!(archive
            .get_scoped(id, "test", "source", "reviewed", revision)
            .unwrap()
            .is_some());
    }
    erase("1,2").success();
    erase("1,2").success();
    for revision in [1, 2] {
        assert!(archive
            .get_scoped(id, "test", "source", "reviewed", revision)
            .unwrap()
            .is_none());
    }
}

#[test]
fn retention_preview_is_scoped_and_preserves_identities_with_newer_revisions() {
    let sandbox = common::RecallSandbox::new();
    let vault = TempDir::new().unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();
    let manifest = recall::manifest::Manifest::load(recall::manifest::Manifest::path_for_database(
        sandbox.db_path(),
    ))
    .unwrap();
    let id = &manifest.collections[0].id;
    let archive = EventArchive::open(sandbox.db_path().with_file_name("events.jsonl")).unwrap();
    for (name, revision, timestamp) in [
        ("old", 1, "2025-01-01T00:00:00Z"),
        ("mixed", 1, "2025-01-01T00:00:00Z"),
        ("mixed", 2, "2026-01-01T00:00:00Z"),
        ("unknown", 1, "unknown"),
    ] {
        let mut value = event(name);
        value.revision = revision;
        value.times.ingested_at = timestamp.into();
        if name == "unknown" || (name == "mixed" && revision == 2) {
            value.session_id = Some(Some("other-session".into()));
        }
        value.scope.extensions.insert("id".into(), json!(id));
        archive.append(value).unwrap();
    }
    let mut foreign = event("foreign");
    foreign.source_id = "other-source".into();
    foreign.scope.extensions.insert("id".into(), json!("other"));
    foreign.times.ingested_at = "2025-01-01T00:00:00Z".into();
    archive.append(foreign).unwrap();
    let output = sandbox
        .cmd()
        .args([
            "archive",
            "retention-preview",
            "--collection",
            "notes",
            "--before",
            "2026-01-01T00:00:00Z",
        ])
        .assert()
        .success();
    let preview: serde_json::Value = serde_json::from_slice(&output.get_output().stdout).unwrap();
    assert_eq!(
        preview["candidates"],
        json!([{"namespace":"test","source_id":"source","event_id":"old","revision":1,"revisions":[1]}])
    );
    assert!(archive
        .get_scoped(id, "test", "source", "old", 1)
        .unwrap()
        .is_some());
    let session = sandbox
        .cmd()
        .args([
            "archive",
            "session-erasure-preview",
            "--collection",
            "notes",
            "--namespace",
            "test",
            "--source-id",
            "source",
            "--session-id",
            "session",
        ])
        .assert()
        .success();
    let session: serde_json::Value = serde_json::from_slice(&session.get_output().stdout).unwrap();
    assert_eq!(session["candidates"], preview["candidates"]);
    let managed = recall::memory::MemoryStore::new(sandbox.home.path().join("managed").join(id));
    let scope = recall::memory::RecallNamespace {
        namespace: "fixture".into(),
        attributes: Default::default(),
    };
    let live = managed
        .create(
            "standalone",
            "private inventory text",
            vec![],
            scope.clone(),
            "create-live",
        )
        .unwrap();
    managed
        .create(
            "deleted",
            "deleted inventory text",
            vec![],
            scope,
            "create-deleted",
        )
        .unwrap();
    managed.forget("deleted").unwrap();
    let all = sandbox
        .cmd()
        .args([
            "archive",
            "collection-erasure-preview",
            "--collection",
            "notes",
        ])
        .assert()
        .success();
    let stdout = &all.get_output().stdout;
    assert!(!String::from_utf8_lossy(stdout).contains("inventory text"));
    let all: serde_json::Value = serde_json::from_slice(&all.get_output().stdout).unwrap();
    assert_eq!(
        all["memories"],
        json!([{"id":"standalone", "revision":live.revision}])
    );
    assert_eq!(managed.read("standalone").unwrap(), live);
    assert_eq!(
        all["candidates"],
        json!([
            {"namespace":"test","source_id":"source","event_id":"mixed","revision":2,"revisions":[1,2]},
            {"namespace":"test","source_id":"source","event_id":"old","revision":1,"revisions":[1]},
            {"namespace":"test","source_id":"source","event_id":"unknown","revision":1,"revisions":[1]}
        ])
    );
    // A tombstoned record can still have files waiting for physical cleanup.
    let state_path = sandbox
        .home
        .path()
        .join("managed")
        .join(id)
        .join("state.json");
    let original_state = std::fs::read(&state_path).unwrap();
    let mut pending: serde_json::Value = serde_json::from_slice(&original_state).unwrap();
    pending["pending_erasure"] = json!(["deleted"]);
    std::fs::write(&state_path, serde_json::to_vec(&pending).unwrap()).unwrap();
    sandbox
        .cmd()
        .args([
            "archive",
            "collection-erasure-preview",
            "--collection",
            "notes",
        ])
        .assert()
        .failure()
        .stdout(predicates::str::is_empty())
        .stderr(predicates::str::contains(
            "managed erasure pending recovery",
        ));
    std::fs::write(state_path, original_state).unwrap();
    archive.suppress("test", "source", "old").unwrap();
    let error = archive.collection_erasure_candidates(id).unwrap_err();
    assert!(error
        .to_string()
        .contains("suppressed event payloads still retained"));
    // Opening the archive completes its physical cleanup before listing.
    let recovered = sandbox
        .cmd()
        .args([
            "archive",
            "collection-erasure-preview",
            "--collection",
            "notes",
        ])
        .assert()
        .success();
    let recovered: serde_json::Value =
        serde_json::from_slice(&recovered.get_output().stdout).unwrap();
    assert_eq!(
        recovered["candidates"],
        json!([
            {"namespace":"test","source_id":"source","event_id":"mixed","revision":2,"revisions":[1,2]},
            {"namespace":"test","source_id":"source","event_id":"unknown","revision":1,"revisions":[1]}
        ])
    );
    let candidate = &preview["candidates"][0];
    sandbox
        .cmd()
        .args([
            "erase-event",
            "--collection",
            "notes",
            "--namespace",
            candidate["namespace"].as_str().unwrap(),
            "--source-id",
            candidate["source_id"].as_str().unwrap(),
            "--event-id",
            candidate["event_id"].as_str().unwrap(),
        ])
        .assert()
        .success();
    let reopened = EventArchive::open(archive.path()).unwrap();
    let mut replay = event("old");
    replay.scope.extensions.insert("id".into(), json!(id));
    assert!(matches!(
        reopened.append(replay).unwrap(),
        recall::archive::Outcome::Suppressed
    ));
    assert!(reopened
        .get_scoped(id, "test", "source", "old", 1)
        .unwrap()
        .is_none());
    assert!(reopened
        .get_scoped(id, "test", "source", "mixed", 1)
        .unwrap()
        .is_some());
    assert!(reopened
        .get_scoped(id, "test", "source", "mixed", 2)
        .unwrap()
        .is_some());
    assert!(reopened
        .get("test", "other-source", "foreign", 1)
        .unwrap()
        .is_some());
}
