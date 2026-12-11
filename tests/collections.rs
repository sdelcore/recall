//! Collection lifecycle e2e tests: add, list, remove, multi-collection
//! filtering, and the "schema upgrade required" guard against pre-PR-4 DBs.

use recall::manifest::{Collection, Manifest};
use std::io;
use std::path::PathBuf;

use std::thread;
mod common;
use common::{write_fixture_vault, RecallSandbox};
use predicates::prelude::*;
use tempfile::tempdir;

fn manifest_collection(id: &str, name: &str) -> Collection {
    Collection {
        id: id.to_owned(),
        name: name.to_owned(),
        root: PathBuf::from(format!("/{name}")),
        description: Some("description with full detail".to_owned()),
        half_life_days: Some(12.75),
    }
}

#[test]
fn legacy_sqlite_collections_are_imported_into_manifest() {
    let sandbox = RecallSandbox::new();
    let db_path = sandbox.db_path();
    let conn = rusqlite::Connection::open(&db_path).unwrap();
    conn.execute_batch(
        "CREATE TABLE collections (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL UNIQUE,
            root_path TEXT NOT NULL,
            description TEXT,
            half_life_days REAL,
            created_at INTEGER NOT NULL
        );",
    )
    .unwrap();
    conn.execute(
        "INSERT INTO collections (name, root_path, description, half_life_days, created_at)
         VALUES (?1, ?2, ?3, ?4, 0)",
        (
            "legacy",
            "/legacy/vault",
            Some("from SQLite"),
            Some(14.5_f64),
        ),
    )
    .unwrap();
    drop(conn);

    let output = sandbox
        .cmd()
        .args(["collection", "list", "--json"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "list failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let collections: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let legacy = collections
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "legacy")
        .unwrap();
    assert_eq!(legacy["root_path"], "/legacy/vault");
    assert_eq!(legacy["description"], "from SQLite");
    assert_eq!(legacy["half_life_days"].as_f64(), Some(14.5));

    let manifest = Manifest::load(Manifest::path_for_database(db_path)).unwrap();
    assert_eq!(manifest.collections.len(), 1);
    assert_eq!(manifest.collections[0].name, "legacy");
}
#[test]
fn concurrent_collection_mutations_survive_a_new_process() {
    let sandbox = RecallSandbox::new();
    let vaults: Vec<_> = (0..6).map(|_| tempdir().unwrap()).collect();
    for vault in &vaults {
        write_fixture_vault(vault.path());
    }

    thread::scope(|scope| {
        for (index, vault) in vaults.iter().enumerate() {
            let sandbox = &sandbox;
            scope.spawn(move || {
                let name = format!("notes-{index}");
                sandbox
                    .cmd()
                    .args(["collection", "add"])
                    .arg(vault.path())
                    .args(["--name", &name])
                    .assert()
                    .success();
                sandbox
                    .cmd()
                    .args(["collection", "describe", &name])
                    .arg(format!("description-{index}"))
                    .assert()
                    .success();
                sandbox
                    .cmd()
                    .args(["collection", "half-life", &name])
                    .arg(format!("{}", index + 1))
                    .assert()
                    .success();
            });
        }
    });

    let output = sandbox
        .cmd()
        .args(["collection", "list", "--json"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let collections: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let collections = collections.as_array().unwrap();
    assert_eq!(collections.len(), 6);
    for index in 0..6 {
        let note = collections
            .iter()
            .find(|c| c["name"] == format!("notes-{index}"))
            .unwrap();
        assert_eq!(note["description"], format!("description-{index}"));
        assert_eq!(note["half_life_days"].as_f64(), Some((index + 1) as f64));
    }
}

#[test]
fn manifest_round_trip_preserves_description_fractional_half_life_and_id() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("collections.json");
    let id = Manifest::id_for("notes", std::path::Path::new("/notes"));
    assert!(!id.contains("/notes"));
    let original = Manifest::new(vec![manifest_collection(&id, "notes")]).unwrap();
    original.save(&path).unwrap();
    let loaded = Manifest::load(&path).unwrap();
    assert_eq!(loaded.collections[0].id, id);
    assert_eq!(
        loaded.collections[0].description.as_deref(),
        Some("description with full detail")
    );
    assert_eq!(loaded.collections[0].half_life_days, Some(12.75));
}

#[test]
fn manifest_only_treats_missing_file_as_empty() {
    let dir = tempdir().unwrap();
    let missing = dir.path().join("missing.json");
    assert!(Manifest::load_or_empty(&missing)
        .unwrap()
        .collections
        .is_empty());
    let corrupt = dir.path().join("corrupt.json");
    std::fs::write(&corrupt, b"not json").unwrap();
    assert_eq!(
        Manifest::load_or_empty(&corrupt).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
}

#[test]
fn manifest_lock_excludes_another_thread_until_drop() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("collections.json");
    let lock = Manifest::lock(&path).unwrap();
    let other_path = path.clone();
    let (sent, received) = std::sync::mpsc::channel();
    let thread = thread::spawn(move || {
        let _lock = Manifest::lock(&other_path).unwrap();
        sent.send(()).unwrap();
    });
    assert!(received
        .recv_timeout(std::time::Duration::from_millis(50))
        .is_err());
    drop(lock);
    received
        .recv_timeout(std::time::Duration::from_secs(2))
        .unwrap();
    thread.join().unwrap();
}

#[test]
fn invalid_manifest_cannot_replace_existing_file() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("collections.json");
    let good = Manifest::new(vec![manifest_collection("stable", "notes")]).unwrap();
    good.save(&path).unwrap();
    let before = std::fs::read(&path).unwrap();
    let invalid = Manifest::new(vec![manifest_collection("bad", "other")]).unwrap();
    let mut invalid = invalid;
    invalid.collections[0].half_life_days = Some(f64::NAN);
    assert_eq!(
        invalid.save(&path).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

/// A misspelled root is rejected at `collection add`, not stored.
///
/// `recall collection add ~/Obsidan` used to succeed: the path failed to
/// canonicalize and was kept verbatim. Nothing on disk ever matched it, so
/// `recall index` found no files and the watcher watched a directory that does
/// not exist — both silently, forever.
#[test]
fn a_root_that_does_not_exist_is_rejected() {
    let sandbox = RecallSandbox::new();
    let parent = tempdir().unwrap();

    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(parent.path().join("Obsidan"))
        .args(["--name", "typo"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("Collection root does not exist"));

    sandbox
        .cmd()
        .args(["collection", "list"])
        .assert()
        .success()
        .stdout(predicate::str::contains("No collections"));
}

#[test]
fn collection_add_list_remove_lifecycle() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    write_fixture_vault(vault.path());

    // list empty
    sandbox
        .cmd()
        .args(["collection", "list"])
        .assert()
        .success()
        .stdout(predicate::str::contains("No collections"));

    // add
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success()
        .stdout(predicate::str::contains("notes"));

    // list shows it
    sandbox
        .cmd()
        .args(["collection", "list", "--json"])
        .assert()
        .success()
        .stdout(predicate::function(|out: &str| {
            let v: serde_json::Value = serde_json::from_str(out).unwrap();
            v.as_array().unwrap().len() == 1 && v[0]["name"] == "notes"
        }));

    // remove
    sandbox
        .cmd()
        .args(["collection", "remove", "notes"])
        .assert()
        .success();

    // list empty again
    sandbox
        .cmd()
        .args(["collection", "list"])
        .assert()
        .success()
        .stdout(predicate::str::contains("No collections"));
}

#[test]
fn search_filters_by_collection() {
    let sandbox = RecallSandbox::new();

    let vault_a = tempdir().unwrap();
    std::fs::write(
        vault_a.path().join("a.md"),
        "# A\n\nUniqueAlpha token here.\n",
    )
    .unwrap();

    let vault_b = tempdir().unwrap();
    std::fs::write(
        vault_b.path().join("b.md"),
        "# B\n\nUniqueBeta token here.\n",
    )
    .unwrap();

    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault_a.path())
        .args(["--name", "alpha"])
        .assert()
        .success();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault_b.path())
        .args(["--name", "beta"])
        .assert()
        .success();
    sandbox.cmd().args(["index"]).assert().success();

    // Filtered to alpha: hits UniqueAlpha
    sandbox
        .cmd()
        .args([
            "search",
            "UniqueAlpha",
            "--collection",
            "alpha",
            "--format",
            "json",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("a.md"));

    // Filtered to beta: should not see UniqueAlpha
    sandbox
        .cmd()
        .args([
            "search",
            "UniqueAlpha",
            "--collection",
            "beta",
            "--format",
            "json",
        ])
        .assert()
        .success()
        .stdout(predicate::function(|out: &str| {
            let v: serde_json::Value = serde_json::from_str(out).unwrap();
            v["results"].as_array().unwrap().is_empty()
        }));
}

#[test]
fn index_without_any_collections_fails() {
    let sandbox = RecallSandbox::new();
    sandbox
        .cmd()
        .args(["index"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("No collections registered"));
}

#[test]
fn collection_description_appears_in_search_results() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    write_fixture_vault(vault.path());

    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();

    sandbox
        .cmd()
        .args([
            "collection",
            "describe",
            "notes",
            "Personal notes and stray ideas",
        ])
        .assert()
        .success();

    sandbox
        .cmd()
        .args(["index", "--collection", "notes"])
        .assert()
        .success();

    sandbox
        .cmd()
        .args(["search", "Paxos", "--format", "json"])
        .assert()
        .success()
        .stdout(predicate::function(|out: &str| {
            let v: serde_json::Value = serde_json::from_str(out).unwrap();
            let r = &v["results"][0];
            r["collection"]["name"] == "notes"
                && r["collection"]["description"] == "Personal notes and stray ideas"
        }));
}
/// Indexing with an empty vault must retain collection metadata in the manifest.
#[test]
fn collection_metadata_survives_index_after_all_files_are_removed() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    write_fixture_vault(vault.path());

    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();
    sandbox
        .cmd()
        .args(["collection", "describe", "notes", "Long-lived collection"])
        .assert()
        .success();
    sandbox
        .cmd()
        .args(["collection", "half-life", "notes", "12.75"])
        .assert()
        .success();
    sandbox.cmd().args(["index"]).assert().success();

    for entry in std::fs::read_dir(vault.path()).unwrap() {
        std::fs::remove_file(entry.unwrap().path()).unwrap();
    }
    sandbox.cmd().args(["index"]).assert().success();

    sandbox
        .cmd()
        .args(["collection", "list", "--json"])
        .assert()
        .success()
        .stdout(predicate::function(|out: &str| {
            let v: serde_json::Value = serde_json::from_str(out).unwrap();
            v.as_array().unwrap().len() == 1
                && v[0]["name"] == "notes"
                && v[0]["description"] == "Long-lived collection"
                && v[0]["half_life_days"] == 12.75
        }));
}
/// Recreating a lost database restores collection identity and metadata from its manifest.
#[test]
fn database_loss_recovers_collection_identity_and_metadata_from_manifest() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    write_fixture_vault(vault.path());

    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();
    sandbox
        .cmd()
        .args(["collection", "describe", "notes", "Durable description"])
        .assert()
        .success();
    sandbox
        .cmd()
        .args(["collection", "half-life", "notes", "12.75"])
        .assert()
        .success();

    let db_path = sandbox.db_path();
    let manifest_path = Manifest::path_for_database(&db_path);
    let before = Manifest::load(&manifest_path).unwrap();
    let original = before
        .collections
        .iter()
        .find(|c| c.name == "notes")
        .unwrap();
    let original_id = original.id.clone();
    assert_eq!(original.root, std::fs::canonicalize(vault.path()).unwrap());

    for path in [&db_path, &manifest_path] {
        assert!(
            path.starts_with(sandbox.home.path()),
            "outside sandbox: {path:?}"
        );
    }
    let restored_identity = Manifest::load(&manifest_path)
        .unwrap()
        .collections
        .into_iter()
        .find(|c| c.name == "notes")
        .unwrap()
        .id;
    assert_eq!(restored_identity, original_id);
    std::fs::remove_file(&db_path).unwrap();

    let output = sandbox
        .cmd()
        .args(["collection", "list", "--json"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "list failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let collections: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let notes = collections
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "notes")
        .unwrap();
    assert_eq!(notes["id"].as_u64(), Some(1));
    assert_eq!(
        notes["root_path"],
        std::fs::canonicalize(vault.path())
            .unwrap()
            .to_string_lossy()
            .as_ref()
    );
    assert_eq!(notes["description"], "Durable description");
    assert_eq!(notes["half_life_days"].as_f64(), Some(12.75));

    let after = Manifest::load(&manifest_path).unwrap();
    assert_eq!(after.collections, before.collections);
}

/// `collection describe <name>` with no text clears the column, mirroring
/// `collection half-life <name>` with no days.
#[test]
fn describe_without_text_clears_the_description() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    write_fixture_vault(vault.path());

    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();

    sandbox
        .cmd()
        .args(["collection", "describe", "notes", "first description"])
        .assert()
        .success();

    sandbox
        .cmd()
        .args(["collection", "describe", "notes"])
        .assert()
        .success();

    sandbox
        .cmd()
        .args(["collection", "list", "--json"])
        .assert()
        .success()
        .stdout(predicate::function(|out: &str| {
            let v: serde_json::Value = serde_json::from_str(out).unwrap();
            v[0]["description"].is_null()
        }));
}

#[test]
fn describe_on_unknown_collection_fails() {
    let sandbox = RecallSandbox::new();
    sandbox
        .cmd()
        .args(["collection", "describe", "missing", "text"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("not found"));
}

#[test]
fn search_with_unknown_collection_fails() {
    let sandbox = RecallSandbox::new();
    sandbox
        .cmd()
        .args(["search", "anything", "--collection", "missing"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("not found"));
}
