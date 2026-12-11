//! Indexing metadata e2e tests: the frontmatter → filename → mtime date
//! cascade as it lands in search results, and the exclusion list that the
//! indexer and the linter both obey.

mod common;

use common::RecallSandbox;
use predicates::prelude::*;
use tempfile::tempdir;

fn first_result(out: &str) -> serde_json::Value {
    let v: serde_json::Value = serde_json::from_str(out).expect("json");
    v["results"][0].clone()
}

#[test]
fn frontmatter_metadata_reaches_search_results() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    std::fs::write(
        vault.path().join("2020-01-01.md"),
        "---\ndate: 2026-03-04\nstatus: active\n---\n\n# Note\n\nUniqueZeta token.\n",
    )
    .unwrap();

    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();
    sandbox.cmd().args(["index"]).assert().success();

    sandbox
        .cmd()
        .args(["search", "UniqueZeta", "--format", "json"])
        .assert()
        .success()
        .stdout(predicate::function(|out: &str| {
            let r = first_result(out);
            // Frontmatter beats the YYYY-MM-DD filename.
            r["date"] == "2026-03-04"
                && r["date_source"] == "frontmatter"
                && r["status"] == "active"
        }));
}
/// Metadata-only edits must refresh fields exposed by search even when text stays identical.
#[test]
fn metadata_only_changes_reach_search_results() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    let note = vault.path().join("metadata.md");
    std::fs::write(
        &note,
        "---\ndate: 2025-01-02\nstatus: draft\n---\n\n# Metadata\n\nUniqueMetadata token.\n",
    )
    .unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();
    sandbox.cmd().args(["index"]).assert().success();

    std::fs::write(
        &note,
        "---\ndate: 2026-03-04\nstatus: active\n---\n\n# Metadata\n\nUniqueMetadata token.\n",
    )
    .unwrap();
    sandbox.cmd().args(["index"]).assert().success();

    sandbox
        .cmd()
        .args(["search", "UniqueMetadata", "--format", "json"])
        .assert()
        .success()
        .stdout(predicate::function(|out: &str| {
            let r = first_result(out);
            r["date"] == "2026-03-04"
                && r["date_source"] == "frontmatter"
                && r["status"] == "active"
        }));
}

#[test]
fn undated_files_fall_back_to_mtime() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    std::fs::write(
        vault.path().join("plain.md"),
        "# Plain\n\nUniqueEta token.\n",
    )
    .unwrap();

    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();
    sandbox.cmd().args(["index"]).assert().success();

    sandbox
        .cmd()
        .args(["search", "UniqueEta", "--format", "json"])
        .assert()
        .success()
        .stdout(predicate::function(|out: &str| {
            let r = first_result(out);
            r["date_source"] == "mtime" && r["date"].as_str().unwrap().len() == 10
        }));
}

/// `recall index` reconciles, it does not only add. Deleting a note used to
/// leave its chunks searchable forever for anyone going through the MCP tool
/// or the watcher, because only the CLI's "full" mode dropped rows first.
#[test]
fn re_indexing_forgets_a_deleted_file() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    std::fs::write(
        vault.path().join("keep.md"),
        "# Keep\n\nUniqueKappa token.\n",
    )
    .unwrap();
    let doomed = vault.path().join("doomed.md");
    std::fs::write(&doomed, "# Doomed\n\nUniqueLambda token.\n").unwrap();

    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();
    sandbox.cmd().args(["index"]).assert().success();

    let hits = |token: &str| -> usize {
        let out = sandbox
            .cmd()
            .args(["search", token, "--format", "json"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone();
        let v: serde_json::Value = serde_json::from_slice(&out).expect("json");
        v["results"].as_array().expect("results").len()
    };
    assert_eq!(hits("UniqueLambda"), 1, "the doomed note must index first");

    std::fs::remove_file(&doomed).unwrap();
    sandbox.cmd().args(["index"]).assert().success();

    assert_eq!(hits("UniqueLambda"), 0, "deleted note is still searchable");
    assert_eq!(hits("UniqueKappa"), 1, "the surviving note was collateral");
    sandbox
        .cmd()
        .args(["status", "--json"])
        .assert()
        .success()
        .stdout(predicate::function(|out: &str| {
            let v: serde_json::Value = serde_json::from_str(out).unwrap();
            v["file_count"] == 1 && v["orphans"]["chunks"] == 0 && v["healthy"] == true
        }));
}

#[test]
fn content_changes_reindex_with_equal_and_older_mtimes() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    let note = vault.path().join("mtime.md");
    std::fs::write(&note, "# Original\n\nUniqueMtimeOld token.\n").unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();
    sandbox.cmd().args(["index"]).assert().success();

    let indexed_mtime = std::fs::metadata(&note).unwrap().modified().unwrap();
    for (token, timestamp) in [
        ("UniqueMtimeEqual", indexed_mtime),
        ("UniqueMtimeOlder", std::time::UNIX_EPOCH),
    ] {
        std::fs::write(&note, format!("# Changed\n\n{token} token.\n")).unwrap();
        std::fs::File::options()
            .write(true)
            .open(&note)
            .unwrap()
            .set_times(std::fs::FileTimes::new().set_modified(timestamp))
            .unwrap();
        sandbox.cmd().args(["index"]).assert().success();
        sandbox
            .cmd()
            .args(["search", token, "--format", "json"])
            .assert()
            .success()
            .stdout(predicate::function(|out: &str| {
                first_result(out)["snippet"]
                    .as_str()
                    .is_some_and(|s| s.contains(token))
            }));
    }
}
#[test]
fn renaming_a_file_removes_old_path_and_indexes_new_path() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    let old_path = vault.path().join("before.md");
    std::fs::write(&old_path, "# Rename target\n\nUniqueRenameToken.\n").unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();
    sandbox.cmd().args(["index"]).assert().success();

    std::fs::rename(&old_path, vault.path().join("after.md")).unwrap();
    sandbox.cmd().args(["index"]).assert().success();

    let output = sandbox
        .cmd()
        .args(["search", "UniqueRenameToken", "--format", "json"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let results: serde_json::Value = serde_json::from_slice(&output).unwrap();
    assert_eq!(results["results"].as_array().unwrap().len(), 1);
    assert!(results["results"][0]["file"]
        .as_str()
        .unwrap()
        .ends_with("after.md"));
    sandbox
        .cmd()
        .args(["status", "--json"])
        .assert()
        .success()
        .stdout(predicate::function(|out: &str| {
            let v: serde_json::Value = serde_json::from_str(out).unwrap();
            v["file_count"] == 1 && v["healthy"] == true
        }));
}
/// Search JSON currently has no document identity fields. This contract test
/// makes the required interface explicit: each result needs a stable `id` and
/// content `revision` that survive reindexing and unambiguous renames.
#[test]
fn search_results_expose_stable_document_id_and_revision() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    let note = vault.path().join("identity.md");
    std::fs::write(&note, "# Identity\n\nUniqueIdentityToken alpha.\n").unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();
    sandbox.cmd().args(["index"]).assert().success();

    let first = sandbox
        .cmd()
        .args(["search", "UniqueIdentityToken", "--format", "json"])
        .assert()
        .success();
    let first = first_result(std::str::from_utf8(&first.get_output().stdout).unwrap());
    let id = first["id"].as_str().expect("result id field").to_owned();
    let revision = first["revision"]
        .as_str()
        .expect("result revision field")
        .to_owned();

    sandbox.cmd().args(["index"]).assert().success();
    let rebuilt = sandbox
        .cmd()
        .args(["search", "UniqueIdentityToken", "--format", "json"])
        .assert()
        .success();
    let rebuilt = first_result(std::str::from_utf8(&rebuilt.get_output().stdout).unwrap());
    assert_eq!(rebuilt["id"].as_str(), Some(id.as_str()));
    assert_eq!(rebuilt["revision"].as_str(), Some(revision.as_str()));

    std::fs::rename(&note, vault.path().join("renamed.md")).unwrap();
    sandbox.cmd().args(["index"]).assert().success();
    let renamed = sandbox
        .cmd()
        .args(["search", "UniqueIdentityToken", "--format", "json"])
        .assert()
        .success();
    let renamed = first_result(std::str::from_utf8(&renamed.get_output().stdout).unwrap());
    assert!(renamed["file"].as_str().unwrap().ends_with("/renamed.md"));
    assert_eq!(renamed["id"].as_str(), Some(id.as_str()));
    assert_eq!(renamed["revision"].as_str(), Some(revision.as_str()));
}
/// The identity manifest is separate from SQLite and must survive a cold
/// database rebuild; only the temporary SQLite file is removed here.
#[test]
fn cold_database_rebuild_preserves_identity_through_rename() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    let note = vault.path().join("identity.md");
    std::fs::write(&note, "# Identity\n\nUniqueColdIdentityToken alpha.\n").unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();
    sandbox.cmd().args(["index"]).assert().success();

    let result = |sandbox: &RecallSandbox| {
        let output = sandbox
            .cmd()
            .args(["search", "UniqueColdIdentityToken", "--format", "json"])
            .assert()
            .success();
        first_result(std::str::from_utf8(&output.get_output().stdout).unwrap())
    };
    let first = result(&sandbox);
    let id = first["id"].as_str().expect("document id").to_owned();
    let revision = first["revision"].as_str().expect("revision").to_owned();

    std::fs::remove_file(sandbox.db_path()).unwrap();
    sandbox.cmd().args(["index"]).assert().success();
    let rebuilt = result(&sandbox);
    assert_eq!(rebuilt["id"].as_str(), Some(id.as_str()));
    assert_eq!(rebuilt["revision"].as_str(), Some(revision.as_str()));

    std::fs::rename(&note, vault.path().join("renamed.md")).unwrap();
    sandbox.cmd().args(["index"]).assert().success();
    let renamed = result(&sandbox);
    assert!(renamed["file"].as_str().unwrap().ends_with("/renamed.md"));
    assert_eq!(renamed["id"].as_str(), Some(id.as_str()));
    assert_eq!(renamed["revision"].as_str(), Some(revision.as_str()));
}

/// Identical content at two paths is not sufficient evidence to attribute a
/// rename to either file; indexing must leave both identities unclaimed.
#[test]
fn duplicate_paths_do_not_claim_a_unique_rename_identity() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    let original = vault.path().join("original.md");
    let duplicate = vault.path().join("duplicate.md");
    let content = "# Duplicate\n\nUniqueDuplicateIdentityToken shared.\n";
    std::fs::write(&original, content).unwrap();
    std::fs::write(&duplicate, content).unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();
    sandbox.cmd().args(["index"]).assert().success();

    let before = sandbox
        .cmd()
        .args(["search", "UniqueDuplicateIdentityToken", "--format", "json"])
        .assert()
        .success();
    let before: serde_json::Value =
        serde_json::from_slice(&before.get_output().stdout).expect("json");
    let mut ids_before: Vec<String> = before["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|result| result["id"].as_str().expect("result id").to_owned())
        .collect();
    ids_before.sort();
    assert_ne!(ids_before[0], ids_before[1]);

    std::fs::remove_file(&original).unwrap();
    std::fs::write(vault.path().join("renamed.md"), content).unwrap();
    sandbox.cmd().args(["index"]).assert().success();
    let after = sandbox
        .cmd()
        .args(["search", "UniqueDuplicateIdentityToken", "--format", "json"])
        .assert()
        .success();
    let after: serde_json::Value =
        serde_json::from_slice(&after.get_output().stdout).expect("json");
    assert_eq!(after["results"].as_array().unwrap().len(), 2);
    let mut ids_after: Vec<String> = after["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|result| result["id"].as_str().expect("result id").to_owned())
        .collect();
    ids_after.sort();
    assert_ne!(ids_after[0], ids_after[1]);
    assert_eq!(ids_after, ids_before);
}

#[test]
fn indexing_unchanged_content_preserves_file_state() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    let note = vault.path().join("stable.md");
    std::fs::write(&note, "# Stable\n\nUniqueStableToken.\n").unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();
    sandbox.cmd().args(["index"]).assert().success();
    rusqlite::Connection::open(sandbox.db_path())
        .unwrap()
        .execute("UPDATE files SET indexed_at = 1", [])
        .unwrap();

    let before = sandbox
        .cmd()
        .args(["status", "--json"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let before: serde_json::Value = serde_json::from_slice(&before).unwrap();
    sandbox.cmd().args(["index"]).assert().success();
    let after = sandbox
        .cmd()
        .args(["status", "--json"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let after: serde_json::Value = serde_json::from_slice(&after).unwrap();
    assert_eq!(after["last_indexed"], before["last_indexed"]);
    assert_eq!(after["embedding_coverage"], before["embedding_coverage"]);
}
/// A multi-chunk note with unchanged content must not be recreated by index.
#[test]
fn indexing_unchanged_multi_chunk_note_avoids_reindex() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    let note = vault.path().join("stable.md");
    let content: String = (0..4)
        .map(|i| format!("# Section {i}\n\nUniqueStable{i} token.\n\n"))
        .collect();
    std::fs::write(&note, &content).unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();
    sandbox.cmd().args(["index"]).assert().success();
    rusqlite::Connection::open(sandbox.db_path())
        .unwrap()
        .execute("UPDATE files SET indexed_at = 1", [])
        .unwrap();

    let before = sandbox
        .cmd()
        .args(["status", "--json"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let before: serde_json::Value = serde_json::from_slice(&before).unwrap();
    sandbox.cmd().args(["index"]).assert().success();
    let after = sandbox
        .cmd()
        .args(["status", "--json"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let after: serde_json::Value = serde_json::from_slice(&after).unwrap();
    assert_eq!(after["last_indexed"], before["last_indexed"]);
    assert_eq!(after["file_count"], 1);
    assert_eq!(after["chunk_count"], 4);
}

/// Empty files have no chunks, but still need a file row so a later nonempty
/// write is discovered by content reconciliation.
#[test]
fn empty_file_is_indexed_then_updated() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    let note = vault.path().join("empty.md");
    std::fs::write(&note, "").unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();
    sandbox.cmd().args(["index"]).assert().success();
    sandbox
        .cmd()
        .args(["status", "--json"])
        .assert()
        .success()
        .stdout(predicate::function(|out: &str| {
            let v: serde_json::Value = serde_json::from_str(out).unwrap();
            v["file_count"] == 1 && v["chunk_count"] == 0
        }));

    std::fs::write(&note, "# Arrived\n\nUniqueEmptyUpdate token.\n").unwrap();
    sandbox.cmd().args(["index"]).assert().success();
    sandbox
        .cmd()
        .args(["search", "UniqueEmptyUpdate", "--format", "json"])
        .assert()
        .success()
        .stdout(predicate::function(|out: &str| {
            first_result(out)["snippet"]
                .as_str()
                .is_some_and(|snippet| snippet.contains("UniqueEmptyUpdate"))
        }));
    sandbox
        .cmd()
        .args(["status", "--json"])
        .assert()
        .success()
        .stdout(predicate::function(|out: &str| {
            let v: serde_json::Value = serde_json::from_str(out).unwrap();
            v["file_count"] == 1 && v["chunk_count"] == 1
        }));
}

#[test]
fn unavailable_collection_root_does_not_prune_other_available_collections() {
    let sandbox = RecallSandbox::new();
    let available = tempdir().unwrap();
    let unavailable = tempdir().unwrap();
    std::fs::write(
        available.path().join("keep.md"),
        "# Keep\n\nUniqueAvailableRoot.\n",
    )
    .unwrap();
    std::fs::write(
        unavailable.path().join("missing.md"),
        "# Missing\n\nUniqueUnavailableRoot.\n",
    )
    .unwrap();
    for (root, name) in [
        (available.path(), "available"),
        (unavailable.path(), "unavailable"),
    ] {
        sandbox
            .cmd()
            .args(["collection", "add"])
            .arg(root)
            .args(["--name", name])
            .assert()
            .success();
    }
    sandbox.cmd().args(["index"]).assert().success();
    std::fs::remove_file(unavailable.path().join("missing.md")).unwrap();
    std::fs::remove_dir(unavailable.path()).unwrap();
    sandbox.cmd().args(["index"]).assert().failure();
    for token in ["UniqueAvailableRoot", "UniqueUnavailableRoot"] {
        sandbox
            .cmd()
            .args(["search", token, "--format", "json"])
            .assert()
            .success()
            .stdout(predicate::function(|out: &str| {
                first_result(out)["snippet"]
                    .as_str()
                    .is_some_and(|s| s.contains(token))
            }));
    }
}

#[test]
fn unavailable_collection_root_does_not_prune_index() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    std::fs::write(
        vault.path().join("keep.md"),
        "# Keep\n\nUniqueRootGuard token.\n",
    )
    .unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();
    sandbox.cmd().args(["index"]).assert().success();
    std::fs::remove_file(vault.path().join("keep.md")).unwrap();
    std::fs::remove_dir(vault.path()).unwrap();
    sandbox.cmd().args(["index"]).assert().failure();
    sandbox
        .cmd()
        .args(["search", "UniqueRootGuard", "--format", "json"])
        .assert()
        .success()
        .stdout(predicate::function(|out: &str| {
            first_result(out)["snippet"]
                .as_str()
                .is_some_and(|s| s.contains("UniqueRootGuard"))
        }));
}

/// A query that names a year gets that year as an `after` bound. The wildcard
/// form is the regression: a `*` used to classify the query as "structural",
/// which was checked first and suppressed the bound the query obviously wants.
#[test]
fn a_year_in_the_query_bounds_the_results() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    std::fs::write(
        vault.path().join("2020-05-05.md"),
        "# Old\n\nUniqueNu rollout notes for 2026 planning.\n",
    )
    .unwrap();
    std::fs::write(
        vault.path().join("2026-05-05.md"),
        "# New\n\nUniqueNu rollout notes for 2026 planning.\n",
    )
    .unwrap();

    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();
    sandbox.cmd().args(["index"]).assert().success();

    let paths = |query: &str| -> Vec<String> {
        let out = sandbox
            .cmd()
            .args(["search", query, "--format", "json"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone();
        let v: serde_json::Value = serde_json::from_slice(&out).expect("json");
        v["results"]
            .as_array()
            .expect("results")
            .iter()
            .map(|r| r["file"].as_str().unwrap_or_default().to_string())
            .collect()
    };

    let both = paths("UniqueNu rollout");
    assert_eq!(both.len(), 2, "{both:?}");

    for query in ["UniqueNu 2026", "UniqueNu* 2026"] {
        let bounded = paths(query);
        assert_eq!(bounded.len(), 1, "{query:?} -> {bounded:?}");
        assert!(bounded[0].ends_with("2026-05-05.md"), "{bounded:?}");
    }
}

#[test]
fn collection_half_life_round_trips() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    std::fs::write(vault.path().join("a.md"), "# A\n\nBody.\n").unwrap();

    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();

    // A new collection has no half-life until one is set.
    sandbox
        .cmd()
        .args(["collection", "list", "--json"])
        .assert()
        .success()
        .stdout(predicate::function(|out: &str| {
            let v: serde_json::Value = serde_json::from_str(out).unwrap();
            v[0]["half_life_days"].is_null()
        }));

    sandbox
        .cmd()
        .args(["collection", "half-life", "notes", "180"])
        .assert()
        .success();
    sandbox
        .cmd()
        .args(["collection", "list", "--json"])
        .assert()
        .success()
        .stdout(predicate::function(|out: &str| {
            let v: serde_json::Value = serde_json::from_str(out).unwrap();
            v[0]["half_life_days"] == 180.0
        }));

    // No value clears it back to NULL.
    sandbox
        .cmd()
        .args(["collection", "half-life", "notes"])
        .assert()
        .success();
    sandbox
        .cmd()
        .args(["collection", "list", "--json"])
        .assert()
        .success()
        .stdout(predicate::function(|out: &str| {
            let v: serde_json::Value = serde_json::from_str(out).unwrap();
            v[0]["half_life_days"].is_null()
        }));
}

#[test]
fn half_life_on_unknown_collection_fails() {
    let sandbox = RecallSandbox::new();
    sandbox
        .cmd()
        .args(["collection", "half-life", "missing", "30"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("not found"));
}

/// `collection half-life` is the only writer of the column, so its validation
/// is the only thing standing between a typo and a division by zero in
/// `recency_factor`.
#[test]
fn a_non_positive_half_life_is_rejected() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    std::fs::write(vault.path().join("a.md"), "# A\n\nBody.\n").unwrap();

    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();

    sandbox
        .cmd()
        .args(["collection", "half-life", "notes", "0"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("must be positive"));
}

/// `--after` / `--before` are separate CLI flags that both land in
/// `SearchOptions`, adjacent to each other in `SearchRequest` and identically
/// typed. This pins each flag to its own edge.
#[test]
fn search_date_bound_flags_are_wired_to_the_right_edges() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    std::fs::write(
        vault.path().join("2020-01-02.md"),
        "# Old\n\nUniqueOmicron token.\n",
    )
    .unwrap();
    std::fs::write(
        vault.path().join("2026-01-02.md"),
        "# New\n\nUniqueOmicron token.\n",
    )
    .unwrap();

    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();
    sandbox.cmd().args(["index"]).assert().success();

    let paths = |args: &[&str]| -> Vec<String> {
        let out = sandbox
            .cmd()
            .args(args)
            .assert()
            .success()
            .get_output()
            .stdout
            .clone();
        let v: serde_json::Value = serde_json::from_slice(&out).expect("json");
        v["results"]
            .as_array()
            .expect("results")
            .iter()
            .map(|r| r["file"].as_str().unwrap_or_default().to_string())
            .collect()
    };

    let base = ["search", "UniqueOmicron", "--format", "json"];
    let all = paths(&base);
    assert_eq!(all.len(), 2, "both notes match before any bound: {all:?}");

    let recent = paths(&[&base[..], &["--after", "2025-01-01"]].concat());
    assert_eq!(recent.len(), 1);
    assert!(recent[0].ends_with("2026-01-02.md"), "{recent:?}");

    let old = paths(&[&base[..], &["--before", "2025-01-01"]].concat());
    assert_eq!(old.len(), 1);
    assert!(old[0].ends_with("2020-01-02.md"), "{old:?}");

    // Both bounds together describe a window that excludes everything.
    let none = paths(
        &[
            &base[..],
            &["--after", "2021-01-01", "--before", "2022-01-01"],
        ]
        .concat(),
    );
    assert!(none.is_empty(), "{none:?}");
    sandbox
        .cmd()
        .args(base)
        .args(["--after", "2025-02-29"])
        .assert()
        .failure()
        .stderr(predicates::str::contains(
            "after must be a valid YYYY-MM-DD date",
        ));
}

/// The indexer and the linter walk the same roots, so they must agree on what
/// a note is. They used to read two different lists — the indexer's globs were
/// hardcoded and the linter read `[index] exclude`, which the indexer ignored —
/// so an excluded note was unsearchable *and* reported as an orphan.
#[test]
fn the_indexer_and_the_linter_share_one_exclusion_list() {
    let sandbox = RecallSandbox::new();
    let vault = tempdir().unwrap();
    std::fs::create_dir_all(vault.path().join("Templates")).unwrap();
    std::fs::write(
        vault.path().join("Templates/daily.md"),
        "# Template\n\nUniqueKappa placeholder.\n",
    )
    .unwrap();
    std::fs::write(
        vault.path().join("real.md"),
        "# Real\n\nUniqueKappa content.\n",
    )
    .unwrap();
    std::fs::write(
        vault.path().join("note.sync-conflict-20260101-ABCDEF.md"),
        "# Conflict\n\nUniqueKappa duplicate.\n",
    )
    .unwrap();

    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();
    sandbox.cmd().args(["index"]).assert().success().stderr(
        predicate::str::contains("Skipping sync conflict copy").and(predicate::str::contains(
            "note.sync-conflict-20260101-ABCDEF.md",
        )),
    );

    // Only the real note is indexed.
    sandbox
        .cmd()
        .args(["search", "UniqueKappa", "--format", "json"])
        .assert()
        .success()
        .stdout(predicate::function(|out: &str| {
            let v: serde_json::Value = serde_json::from_str(out).unwrap();
            let files = v["results"].as_array().unwrap();
            files.len() == 1 && files[0]["file"].as_str().unwrap().ends_with("real.md")
        }));

    // And the linter scanned exactly the same one note.
    sandbox
        .cmd()
        .args(["lint", "--json"])
        .assert()
        .success()
        .stdout(predicate::function(|out: &str| {
            let v: serde_json::Value = serde_json::from_str(out).unwrap();
            v["notes_scanned"] == 1 && v["orphans"].as_array().unwrap().len() == 1
        }));
}
