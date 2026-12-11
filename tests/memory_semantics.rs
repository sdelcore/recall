use recall::memory::{MemoryError, MemoryStore, RecallNamespace};
use std::collections::HashMap;
use tempfile::tempdir;

fn namespace() -> RecallNamespace {
    RecallNamespace {
        namespace: "project".into(),
        attributes: HashMap::new(),
    }
}

#[test]
fn same_scope_claim_conflict_survives_query_filter_until_explicit_correction() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::new(dir.path());
    let mut scope = namespace();
    scope
        .attributes
        .insert("claim_key".into(), "storage-engine".into());
    let sqlite = store
        .create("decision", "SQLite", vec![], scope.clone(), "decision")
        .unwrap();
    let mut other = scope.clone();
    other.attributes.insert("project".into(), "other".into());
    store
        .create("other", "MySQL", vec![], other, "other")
        .unwrap();
    store
        .create("duplicate", "SQLite", vec![], scope.clone(), "duplicate")
        .unwrap();
    assert!(store
        .list_current(10, 4096)
        .unwrap()
        .iter()
        .all(|hit| !hit.possible_claim_conflict));
    let dissent = store
        .create("dissent", "PostgreSQL", vec![], scope, "dissent")
        .unwrap();
    let hits = store.search_current("SQLite", 1, 4096).unwrap();
    assert!(hits[0].possible_claim_conflict);
    assert!(store.search_current("PostgreSQL", 1, 4096).unwrap()[0].possible_claim_conflict);
    assert!(!store.search_current("MySQL", 1, 4096).unwrap()[0].possible_claim_conflict);
    store
        .withdraw_with_replacement(
            "dissent",
            &dissent.revision,
            "Resolved",
            "resolve",
            Some(&recall::memory::MemoryReference {
                id: sqlite.id,
                revision: sqlite.revision,
            }),
        )
        .unwrap();
    assert!(store
        .list_current(10, 4096)
        .unwrap()
        .iter()
        .all(|hit| !hit.possible_claim_conflict));
}

#[test]
fn update_preserves_each_revision_as_readable_history() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::new(dir.path());
    let first = store
        .create("decision", "First", vec![], namespace(), "create")
        .unwrap();
    let second = store
        .update(
            "decision",
            &first.revision,
            "Second",
            vec![],
            namespace(),
            "update-1",
        )
        .unwrap();
    let third = store
        .update(
            "decision",
            &second.revision,
            "Third",
            vec![],
            namespace(),
            "update-2",
        )
        .unwrap();

    assert_eq!(store.read("decision").unwrap(), third);
    assert_eq!(
        store.list_history("decision").unwrap(),
        vec![first.revision.clone(), second.revision.clone()]
    );
    assert_eq!(
        store.read_history("decision", &first.revision).unwrap(),
        first
    );
    assert_eq!(
        store.read_history("decision", &second.revision).unwrap(),
        second
    );
}

#[test]
fn reviewed_forget_rejects_a_revision_changed_since_preview() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::new(dir.path());
    let first = store
        .create("decision", "First", vec![], namespace(), "create")
        .unwrap();
    let current = store
        .update(
            "decision",
            &first.revision,
            "Corrected",
            vec![],
            namespace(),
            "correct",
        )
        .unwrap();
    assert!(matches!(
        store.forget_if_revision("decision", &first.revision),
        Err(MemoryError::Conflict { .. })
    ));
    assert_eq!(store.read("decision").unwrap(), current);
    assert_eq!(
        store.read_history("decision", &first.revision).unwrap(),
        first
    );
    store
        .forget_if_revision("decision", &current.revision)
        .unwrap();
    store
        .forget_if_revision("decision", &current.revision)
        .unwrap();
    assert!(matches!(
        store.read_history("decision", &first.revision),
        Err(MemoryError::Forgotten)
    ));
}

#[test]
fn search_separates_replaced_revisions_and_never_returns_forgotten_history() {
    use recall::memory::MemoryView;
    let dir = tempdir().unwrap();
    let store = MemoryStore::new(dir.path());
    let proposal = store
        .create(
            "storage",
            "storage: September PostgreSQL proposal",
            vec![],
            namespace(),
            "proposal",
        )
        .unwrap();
    let decision = store
        .update(
            "storage",
            &proposal.revision,
            "storage: October SQLite decision",
            vec![],
            namespace(),
            "decision",
        )
        .unwrap();
    for (view, expected) in [
        (MemoryView::Current, vec![(&decision.revision, false)]),
        (MemoryView::History, vec![(&proposal.revision, true)]),
        (
            MemoryView::All,
            vec![(&decision.revision, false), (&proposal.revision, true)],
        ),
    ] {
        let results = store.search("storage", 10, 4096, view).unwrap();
        assert_eq!(
            results
                .iter()
                .map(|r| (&r.revision, r.historical))
                .collect::<Vec<_>>(),
            expected
        );
    }
    let historical = store
        .search("PostgreSQL", 10, 4096, MemoryView::History)
        .unwrap();
    assert_eq!(
        historical[0].superseded_by_revision.as_deref(),
        Some(decision.revision.as_str())
    );
    store.forget("storage").unwrap();
    let reopened = MemoryStore::new(dir.path());
    assert!(reopened
        .search("storage", 10, 4096, MemoryView::All)
        .unwrap()
        .is_empty());
}

#[test]
fn supersession_checks_scope_and_both_revisions_and_preserves_history() {
    use recall::memory::{MemoryReference, MemoryView, Validity};
    let dir = tempdir().unwrap();
    let store = MemoryStore::new(dir.path());
    let old = store
        .create("old", "storage PostgreSQL", vec![], namespace(), "old")
        .unwrap();
    let mut other = namespace();
    other
        .attributes
        .insert("environment".into(), "production".into());
    let wrong = store
        .create("wrong", "storage other", vec![], other, "wrong")
        .unwrap();
    let replacement = store
        .create("new", "storage SQLite", vec![], namespace(), "new")
        .unwrap();
    let expired = store
        .create_with_validity(
            "expired",
            "storage expired",
            vec![],
            namespace(),
            Validity {
                from: None,
                until: Some("2000-01-01T00:00:00Z".parse().unwrap()),
            },
            "expired",
        )
        .unwrap();
    let future = store
        .create_with_validity(
            "future",
            "storage future",
            vec![],
            namespace(),
            Validity {
                from: Some("9999-01-01T00:00:00Z".parse().unwrap()),
                until: None,
            },
            "future",
        )
        .unwrap();
    let reference = |id: &str, revision: &str| MemoryReference {
        id: id.into(),
        revision: revision.into(),
    };
    for target in [
        reference("wrong", &wrong.revision),
        reference("new", &old.revision),
        reference("expired", &expired.revision),
        reference("future", &future.revision),
    ] {
        assert!(store
            .withdraw_with_replacement("old", &old.revision, "corrected", "replace", Some(&target))
            .is_err());
    }
    assert_eq!(store.read("old").unwrap(), old);
    assert!(store.list_history("old").unwrap().is_empty());
    let target = reference("new", &replacement.revision);
    let replace = || {
        store.withdraw_with_replacement("old", &old.revision, "corrected", "replace", Some(&target))
    };
    let changed = replace().unwrap();
    assert_eq!(changed.lifecycle, "superseded");
    assert_eq!(replace().unwrap(), changed);
    let store = MemoryStore::new(dir.path());
    assert!(store
        .search("PostgreSQL", 10, 4096, MemoryView::Current)
        .unwrap()
        .is_empty());
    assert_eq!(store.read_history("old", &old.revision).unwrap(), old);
    let history = store
        .search("PostgreSQL", 10, 4096, MemoryView::History)
        .unwrap();
    assert!(history
        .iter()
        .any(|hit| hit.replaced_by.as_ref() == Some(&target)));
    store.forget("new").unwrap();
    assert!(store
        .search("PostgreSQL", 10, 4096, MemoryView::Current)
        .unwrap()
        .is_empty());
}

#[test]
fn correction_cannot_change_or_drop_scope() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::new(dir.path());
    let mut scope = namespace();
    scope.attributes.insert("project".into(), "recall".into());
    scope.attributes.insert("environment".into(), "test".into());
    scope.attributes.insert("branch".into(), "main".into());
    let old = store
        .create("decision", "Original", vec![], scope.clone(), "create")
        .unwrap();
    for key in ["project", "environment", "branch"] {
        let mut changed = scope.clone();
        changed.attributes.remove(key);
        assert!(
            matches!(store.update("decision", &old.revision, "Correction", vec![], changed, "correct"), Err(MemoryError::Invalid(message)) if message.contains("scope"))
        );
    }
    assert_eq!(store.read("decision").unwrap(), old);
    assert!(store.list_history("decision").unwrap().is_empty());
    scope.attributes.insert("label".into(), "reviewed".into());
    let corrected = store
        .update(
            "decision",
            &old.revision,
            "Correction",
            vec![],
            scope,
            "correct",
        )
        .unwrap();
    assert_eq!(corrected.content, "Correction");
    assert_eq!(store.read_history("decision", &old.revision).unwrap(), old);
}

#[test]
fn stale_revision_conflicts_without_mutating_current_or_history() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::new(dir.path());
    let first = store
        .create("decision", "First", vec![], namespace(), "create")
        .unwrap();
    let second = store
        .update(
            "decision",
            &first.revision,
            "Second",
            vec![],
            namespace(),
            "update",
        )
        .unwrap();

    let error = store
        .update(
            "decision",
            &first.revision,
            "Stale write",
            vec![],
            namespace(),
            "stale",
        )
        .unwrap_err();
    assert!(matches!(error, MemoryError::Conflict { .. }));
    assert_eq!(store.read("decision").unwrap(), second);
    assert_eq!(
        store.read_history("decision", &first.revision).unwrap(),
        first
    );
    assert_eq!(
        store.list_history("decision").unwrap(),
        vec![first.revision.clone()]
    );
}
#[test]
fn stale_update_retry_does_not_overwrite_human_edit_or_history() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::new(dir.path());
    let first = store
        .create("decision", "First", vec![], namespace(), "create")
        .unwrap();
    let second = store
        .update(
            "decision",
            &first.revision,
            "Second",
            vec![],
            namespace(),
            "update",
        )
        .unwrap();
    let current_path = dir.path().join("decision.md");
    let human_edit = std::fs::read_to_string(&current_path)
        .unwrap()
        .replace("Second", "Human edit");
    std::fs::write(&current_path, human_edit).unwrap();

    assert!(matches!(
        store.update(
            "decision",
            &first.revision,
            "Second",
            vec![],
            namespace(),
            "update"
        ),
        Err(MemoryError::Conflict { .. })
    ));
    assert!(matches!(
        store.read("decision"),
        Err(MemoryError::Conflict { .. })
    ));
    assert_eq!(
        store.read_history("decision", &first.revision).unwrap(),
        first
    );
    assert_eq!(
        store.list_history("decision").unwrap(),
        vec![first.revision]
    );
    assert!(std::fs::read_to_string(current_path)
        .unwrap()
        .contains("Human edit"));
    assert_eq!(second.content, "Second");
}

#[test]
fn forgotten_memory_stays_forgotten_after_reopen_and_forget_replay() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::new(dir.path());
    let first = store
        .create(
            "decision",
            "Private decision",
            vec![],
            namespace(),
            "create",
        )
        .unwrap();
    let second = store
        .update(
            "decision",
            &first.revision,
            "Updated decision",
            vec![],
            namespace(),
            "update",
        )
        .unwrap();

    store.forget("decision").unwrap();
    store.forget("decision").unwrap();
    let reopened = MemoryStore::new(dir.path());
    assert!(matches!(
        reopened.read("decision"),
        Err(MemoryError::Forgotten)
    ));
    assert!(matches!(
        reopened.read_history("decision", &first.revision),
        Err(MemoryError::Forgotten)
    ));
    assert!(matches!(
        reopened.list_history("decision"),
        Err(MemoryError::Forgotten)
    ));
    assert!(!dir.path().join("decision.md").exists());
    assert!(!dir.path().join("history/decision").exists());

    assert!(matches!(
        reopened.create("decision", "Recreated", vec![], namespace(), "new-create"),
        Err(MemoryError::Forgotten)
    ));
    assert_eq!(second.content, "Updated decision");
}

#[test]
fn interrupted_forget_replays_erasure_before_serving_memories() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::new(dir.path());
    let first = store
        .create(
            "decision",
            "Private decision",
            vec![],
            namespace(),
            "create",
        )
        .unwrap();
    let second = store
        .update(
            "decision",
            &first.revision,
            "Updated decision",
            vec![],
            namespace(),
            "update",
        )
        .unwrap();
    let accepted = store
        .create(
            "accepted",
            "Keep this memory",
            vec![],
            namespace(),
            "accepted",
        )
        .unwrap();

    let blocker = dir.path().join("history/decision/blocker");
    std::fs::create_dir_all(&blocker).unwrap();
    assert!(store.forget("decision").is_err());

    let reopened = MemoryStore::new(dir.path());
    assert!(matches!(
        reopened.read("accepted"),
        Err(MemoryError::Invalid(_))
    ));
    std::fs::remove_dir_all(&blocker).unwrap();

    assert!(matches!(
        reopened.read("decision"),
        Err(MemoryError::Forgotten)
    ));
    assert!(matches!(
        reopened.read_history("decision", &first.revision),
        Err(MemoryError::Forgotten)
    ));
    assert!(matches!(
        reopened.read_history("decision", &second.revision),
        Err(MemoryError::Forgotten)
    ));
    assert!(matches!(
        reopened.list_history("decision"),
        Err(MemoryError::Forgotten)
    ));
    assert!(!dir.path().join("decision.md").exists());
    assert!(!dir.path().join("history/decision").exists());
    assert!(matches!(
        reopened.create(
            "decision",
            "Private decision",
            vec![],
            namespace(),
            "create",
        ),
        Err(MemoryError::Forgotten)
    ));
    assert!(matches!(
        reopened.create(
            "decision",
            "Updated decision",
            vec![],
            namespace(),
            "update"
        ),
        Err(MemoryError::Forgotten)
    ));
    assert!(matches!(
        reopened.create("decision", "Recreated", vec![], namespace(), "new-create"),
        Err(MemoryError::Forgotten)
    ));
    assert_eq!(reopened.read("accepted").unwrap(), accepted);
}
