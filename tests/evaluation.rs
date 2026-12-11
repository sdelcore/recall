//! Hermetic comparative evidence retrieval baseline. Small labeled corpus only;
//! this is not a production evaluation of memory quality or model behavior.
mod common;

use common::RecallSandbox;
use serde_json::Value;
use std::path::{Path, PathBuf};
use tempfile::{tempdir, TempDir};

const K: usize = 5;

struct Case {
    query: &'static str,
    relevant: &'static [(&'static str, u8)],
    cutoff: &'static str,
}
const CASES: &[Case] = &[
    Case {
        query: "September PostgreSQL proposal",
        relevant: &[
            ("september-proposal.md", 3),
            ("postgresql-migration-checklist.md", 1),
        ],
        cutoff: "2026-09-30",
    },
    Case {
        query: "confirmed current SQLite storage decision",
        relevant: &[
            ("october-decision.md", 3),
            ("sqlite-storage-evaluation.md", 1),
            ("december-storage-options.md", 1),
        ],
        cutoff: "2026-12-31",
    },
    Case {
        query: "November PostgreSQL speculation",
        relevant: &[("november-speculation.md", 3)],
        cutoff: "2026-11-30",
    },
];

struct ArchiveCase {
    query: &'static str,
    relevant_event: &'static str,
}
const ARCHIVE_CASES: &[ArchiveCase] = &[ArchiveCase {
    query: "SQLite PostgreSQL",
    relevant_event: "storage-review-17-decision",
}];

struct Harness {
    sandbox: RecallSandbox,
    _vault: TempDir,
    _archive_dir: TempDir,
    archive: recall::archive::EventArchive,
    root: PathBuf,
}
impl Harness {
    fn new() -> Self {
        Self::at_cutoff(None)
    }

    fn at_cutoff(cutoff: Option<&str>) -> Self {
        let sandbox = RecallSandbox::new();
        let vault = tempdir().expect("vault");
        for (name, available) in [
            ("september-proposal.md", "2026-09-12"),
            ("october-decision.md", "2026-10-15"),
            ("november-speculation.md", "2026-11-20"),
            ("december-storage-options.md", "2026-12-01"),
            ("postgresql-migration-checklist.md", "2026-09-18"),
            ("sqlite-storage-evaluation.md", "2026-08-21"),
        ] {
            if cutoff.is_none_or(|cutoff| available <= cutoff) {
                std::fs::copy(
                    Path::new(env!("CARGO_MANIFEST_DIR"))
                        .join("tests/fixtures/evaluation")
                        .join(name),
                    vault.path().join(name),
                )
                .expect("copy evidence fixture");
            }
        }
        sandbox
            .cmd()
            .args(["collection", "add"])
            .arg(vault.path())
            .args(["--name", "evaluation"])
            .assert()
            .success();
        sandbox.cmd().args(["index"]).assert().success();
        let root = std::fs::canonicalize(vault.path()).expect("canonical vault");
        let archive_dir = tempdir().expect("archive directory");
        let archive = recall::archive::EventArchive::open(archive_dir.path().join("events.jsonl"))
            .expect("event archive");
        let event: recall::contracts::EventV1 = serde_json::from_slice(
            &std::fs::read(
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/fixtures/evaluation/archived-decision-event.json"),
            )
            .expect("read archive fixture"),
        )
        .expect("parse archive fixture");
        let available = chrono::DateTime::parse_from_rfc3339(&event.times.ingested_at)
            .expect("event availability")
            .with_timezone(&chrono::Utc)
            .format("%Y-%m-%d")
            .to_string();
        if cutoff.is_none_or(|cutoff| available.as_str() <= cutoff) {
            archive.append(event).expect("append archived event");
        }
        Self {
            sandbox,
            _vault: vault,
            _archive_dir: archive_dir,
            archive,
            root,
        }
    }

    fn rankings(&self, query: &str) -> (Vec<String>, Vec<String>) {
        self.rankings_with_model(query, None)
    }

    fn rankings_with_model(&self, query: &str, model: Option<&Path>) -> (Vec<String>, Vec<String>) {
        let mut command = self.sandbox.cmd();
        if let Some(path) = model {
            command.env("RECALL_MODEL_PATH", path);
        }
        command.args(["search", query, "--trace", "--limit", "5"]);
        let output = command.assert().success().get_output().stdout.clone();
        let json: Value = serde_json::from_slice(&output).expect("search JSON");
        if model.is_some() {
            assert!(
                json["results"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|result| { result["trace"]["vec_rank"].is_number() }),
                "query did not exercise vector retrieval: {query}"
            );
        }
        let mut scores = Vec::new();
        for result in json["results"].as_array().expect("results array") {
            let file = Path::new(result["file"].as_str().expect("file"));
            let relative = file
                .strip_prefix(&self.root)
                .expect("result within fixture root")
                .to_string_lossy()
                .into_owned();
            let score = result["score"].as_f64().expect("score");
            let pre_decay_score = result["trace"]["pre_decay_score"]
                .as_f64()
                .expect("trace pre-decay score");
            scores.push((relative, score, pre_decay_score));
        }
        let shipped = scores.iter().map(|(path, _, _)| path.clone()).collect();
        let pre_decay = {
            let mut scores = scores;
            scores.sort_by(|a, b| b.2.partial_cmp(&a.2).expect("finite comparable scores"));
            scores.into_iter().map(|(path, _, _)| path).collect()
        };
        (shipped, pre_decay)
    }

    fn archive_search(&self, query: &str) -> Vec<String> {
        use recall::{
            auth::{Capability, Principal},
            event_search::{search_events_filtered, EventSearchFilters},
        };
        let principal = Principal::new(
            "evaluation",
            [Capability::Search],
            ["evaluation".to_owned()],
        );
        let result = search_events_filtered(
            &self.archive,
            &principal,
            "evaluation",
            "evaluation",
            query,
            K,
            EventSearchFilters::default(),
        )
        .expect("archived event search");
        assert!(result.historical);
        assert_eq!(result.label, "Archived historical evidence; not live state");
        result
            .events
            .into_iter()
            .map(|event| event.event_id)
            .collect()
    }
}

#[derive(Debug, PartialEq)]
struct Metrics {
    recall_at_5: f64,
    mrr_at_5: f64,
    ndcg_at_5: f64,
}
fn measure(cases: &[Case], rankings: &[Vec<String>]) -> Metrics {
    assert_eq!(cases.len(), rankings.len());
    let mut recall = 0.0;
    let mut mrr = 0.0;
    let mut ndcg = 0.0;
    for (case, ranking) in cases.iter().zip(rankings) {
        let mut seen = std::collections::HashSet::new();
        let unique: Vec<_> = ranking
            .iter()
            .take(K)
            .filter(|path| seen.insert(path.as_str()))
            .collect();
        let relevant: std::collections::HashMap<_, _> = case.relevant.iter().copied().collect();
        let hits = unique
            .iter()
            .filter(|path| relevant.contains_key(path.as_str()))
            .count();
        let total = relevant.len();
        recall += hits as f64 / total as f64;
        if let Some(rank) = ranking
            .iter()
            .take(K)
            .position(|path| relevant.contains_key(path.as_str()))
        {
            mrr += 1.0 / (rank + 1) as f64;
        }
        let mut seen = std::collections::HashSet::new();
        let dcg: f64 = ranking
            .iter()
            .take(K)
            .enumerate()
            .filter(|(_, path)| seen.insert(path.as_str()))
            .filter_map(|(rank, path)| {
                relevant
                    .get(path.as_str())
                    .map(|grade| (f64::from(*grade), rank))
            })
            .map(|(grade, rank)| grade / ((rank + 2) as f64).log2())
            .sum();
        let mut ideal: Vec<_> = relevant.values().copied().collect();
        ideal.sort_unstable_by(|a, b| b.cmp(a));
        let idcg: f64 = ideal
            .into_iter()
            .take(K)
            .enumerate()
            .map(|(rank, grade)| f64::from(grade) / ((rank + 2) as f64).log2())
            .sum();
        ndcg += dcg / idcg;
    }
    let n = cases.len() as f64;
    Metrics {
        recall_at_5: recall / n,
        mrr_at_5: mrr / n,
        ndcg_at_5: ndcg / n,
    }
}

#[test]
fn metric_calculation_handles_duplicates_grades_and_top_five_ideal_dcg() {
    let cases = [Case {
        query: "contrived",
        relevant: &[("high", 3), ("medium", 2), ("low", 1), ("outside", 1)],
        cutoff: "2026-12-31",
    }];
    let ranking = vec!["high", "high", "irrelevant", "medium", "low", "outside"]
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let metrics = measure(&cases, &[ranking]);

    let discount = |rank: usize| ((rank + 2) as f64).log2();
    let expected_dcg = 3.0 / discount(0) + 2.0 / discount(3) + 1.0 / discount(4);
    let expected_idcg =
        3.0 / discount(0) + 2.0 / discount(1) + 1.0 / discount(2) + 1.0 / discount(3);
    assert_eq!(metrics.recall_at_5, 0.75);
    assert_eq!(metrics.mrr_at_5, 1.0);
    assert!((metrics.ndcg_at_5 - expected_dcg / expected_idcg).abs() < 1e-12);
    let duplicates_before_hit = vec!["irrelevant".into(), "irrelevant".into(), "high".into()];
    assert_eq!(
        measure(&cases, &[duplicates_before_hit]).mrr_at_5,
        1.0 / 3.0
    );
}

#[test]
fn compares_shipped_and_pre_decay_evidence_retrieval_deterministically() {
    let harness = Harness::new();
    let run = || {
        CASES
            .iter()
            .map(|case| harness.rankings(case.query))
            .collect::<Vec<_>>()
    };
    let first = run();
    assert_eq!(
        first,
        run(),
        "ranked paths and trace-derived comparison must be deterministic"
    );
    let shipped: Vec<_> = first.iter().map(|pair| pair.0.clone()).collect();
    let baseline: Vec<_> = first.into_iter().map(|pair| pair.1).collect();
    let shipped_metrics = measure(CASES, &shipped);
    let baseline_metrics = measure(CASES, &baseline);
    eprintln!("shipped={shipped_metrics:?}; pre_decay={baseline_metrics:?}");
    assert!(
        shipped_metrics.recall_at_5 >= 0.6,
        "expected relevant evidence within top-{K}"
    );
    assert!(
        shipped_metrics.mrr_at_5 >= 0.5,
        "expected relevant evidence near the top"
    );
}

#[test]
#[ignore = "requires an explicitly installed embedding model"]
fn compares_fts_only_and_offline_hybrid() {
    let model = PathBuf::from(
        std::env::var_os("RECALL_MODEL_PATH")
            .expect("set RECALL_MODEL_PATH to the pinned model directory"),
    );
    let harness = Harness::new();
    let rankings = |model: Option<&Path>| {
        CASES
            .iter()
            .map(|case| harness.rankings_with_model(case.query, model).0)
            .collect::<Vec<_>>()
    };
    let fts = measure(CASES, &rankings(None));
    harness
        .sandbox
        .cmd()
        .env("RECALL_MODEL_PATH", &model)
        .arg("embed")
        .assert()
        .success();
    let output = harness
        .sandbox
        .cmd()
        .args(["status", "--json"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let status: Value = serde_json::from_slice(&output.stdout).unwrap();
    let chunks = status["chunk_count"].as_u64().unwrap();
    assert!(chunks > 0);
    assert_eq!(status["embedded_count"].as_u64(), Some(chunks));
    let hybrid = measure(CASES, &rankings(Some(&model)));
    eprintln!("coverage={chunks}/{chunks}; fts={fts:?}; hybrid={hybrid:?}");
}

#[test]
fn archived_event_search_retrieves_historical_evidence_alongside_notes() {
    let harness = Harness::new();
    for case in ARCHIVE_CASES {
        let (note_ranking, _) = harness.rankings(case.query);
        let archive_ranking = harness.archive_search(case.query);
        assert_eq!(
            archive_ranking.first().map(String::as_str),
            Some(case.relevant_event),
            "archive search should rank the matching historical evidence first"
        );
        assert!(
            archive_ranking.contains(&case.relevant_event.to_owned()),
            "archive retrieval should include the relevant historical record: {archive_ranking:?}"
        );
        assert!(
            note_ranking
                .iter()
                .any(|path| path == "october-decision.md"),
            "note retrieval should surface contemporaneous evidence: {note_ranking:?}"
        );
        assert_eq!(
            harness.archive_search(case.query),
            archive_ranking,
            "archived-event ranking must be deterministic"
        );
    }
}

#[test]
fn cutoff_excludes_future_notes_and_events_even_when_the_query_matches() {
    let early = Harness::at_cutoff(Some("2026-09-30"));
    let later = Harness::new();
    assert!(!early.root.join("october-decision.md").exists());
    assert!(!early
        .rankings("confirmed current SQLite storage decision")
        .0
        .iter()
        .any(|name| name == "october-decision.md"));
    assert!(later
        .rankings("confirmed current SQLite storage decision")
        .0
        .iter()
        .any(|name| name == "october-decision.md"));
    assert!(early.archive_search("SQLite PostgreSQL").is_empty());
    assert_eq!(
        later.archive_search("SQLite PostgreSQL"),
        vec!["storage-review-17-decision"]
    );
}

#[tokio::test]
async fn compares_all_five_retrieval_arms_on_cutoff_cases() {
    use recall::dream::{self, DreamProvider, Suggestion};
    use recall::memory::{EventReference, MemoryStore, RecallNamespace, SourceReference};

    struct FixtureProvider;
    #[async_trait::async_trait]
    impl DreamProvider for FixtureProvider {
        async fn propose(&self, evidence: &str) -> anyhow::Result<Suggestion> {
            let event: recall::contracts::EventV1 = serde_json::from_str(evidence)?;
            Ok(Suggestion {
                content: event.content.value.as_str().expect("decision text").into(),
                rationale: "Retain the decision from the source event.".into(),
                usage: None,
            })
        }
    }

    let scope = RecallNamespace {
        namespace: "evaluation".into(),
        attributes: Default::default(),
    };
    const DECISION_EVENT: &str = "storage-review-17-decision";
    const MEMORY_ID: &str = "sqlite-decision";
    const MEMORY_AVAILABLE: &str = "2026-10-04";
    let citation = EventReference {
        namespace: "evaluation".into(),
        source_id: "decision-log".into(),
        event_id: DECISION_EVENT.into(),
        revision: 1,
    };
    let cases = [
        Case {
            query: "September PostgreSQL proposal",
            relevant: &[("september-proposal.md", 3)],
            cutoff: "2026-09-30",
        },
        Case {
            query: "SQLite",
            relevant: &[
                ("october-decision.md", 3),
                (DECISION_EVENT, 3),
                (MEMORY_ID, 3),
            ],
            cutoff: "2026-10-31",
        },
        Case {
            query: "November PostgreSQL speculation",
            relevant: &[("november-speculation.md", 3)],
            cutoff: "2026-11-30",
        },
    ];

    let mut no_memory = Vec::new();
    let mut notes = Vec::new();
    let mut notes_archive = Vec::new();
    let mut managed = Vec::new();
    let mut dreamed = Vec::new();
    for case in &cases {
        no_memory.push(Vec::new());
        let harness = Harness::at_cutoff(Some(case.cutoff));
        let note_ranking = harness.rankings(case.query).0;
        let archived = harness.archive_search(case.query);
        let explicit = if case.cutoff >= MEMORY_AVAILABLE {
            MemoryStore::with_event_archive(&harness.archive, "evaluation", |store| {
                store.create(
                    MEMORY_ID,
                    "October confirmed SQLite storage decision",
                    vec![SourceReference {
                        source: "decision log".into(),
                        locator: None,
                        event: Some(citation.clone()),
                        document: None,
                    }],
                    scope.clone(),
                    "evaluation-explicit-memory",
                )?;
                store.search_current(case.query, K, 4096)
            })
            .unwrap()
            .into_iter()
            .map(|memory| {
                assert_eq!(memory.sources[0].event.as_ref(), Some(&citation));
                memory.id
            })
            .collect::<Vec<_>>()
        } else {
            assert!(archived.is_empty());
            Vec::new()
        };
        let with_dream = if case.cutoff >= MEMORY_AVAILABLE {
            let proposal = dream::propose(
                &harness.archive,
                "evaluation",
                citation.clone(),
                &FixtureProvider,
            )
            .await
            .unwrap();
            let derived = dream::apply(&harness.archive, "evaluation", proposal).unwrap();
            assert_eq!(derived.sources[0].event.as_ref(), Some(&citation));
            let hits = MemoryStore::with_event_archive(&harness.archive, "evaluation", |store| {
                store.search_current(case.query, K, 4096)
            })
            .unwrap();
            if case.query == "SQLite" {
                assert!(hits.iter().any(|memory| memory.id == derived.id));
            }
            hits.into_iter()
                .map(|memory| {
                    // The two memories cite the same event; do not credit a second artifact.
                    if memory.id == derived.id {
                        MEMORY_ID.to_owned()
                    } else {
                        memory.id
                    }
                })
                .collect::<Vec<_>>()
        } else {
            assert!(dream::propose(
                &harness.archive,
                "evaluation",
                citation.clone(),
                &FixtureProvider
            )
            .await
            .is_err());
            Vec::new()
        };
        // Reserve one slot per enabled evidence layer, then fill from notes.
        let with_archive: Vec<_> = archived
            .into_iter()
            .take(1)
            .chain(note_ranking.iter().cloned())
            .take(K)
            .collect();
        let with_managed = explicit
            .into_iter()
            .take(1)
            .chain(with_archive.iter().cloned())
            .take(K)
            .collect();
        dreamed.push(
            with_dream
                .into_iter()
                .take(1)
                .chain(with_archive.iter().cloned())
                .take(K)
                .collect(),
        );
        notes.push(note_ranking);
        notes_archive.push(with_archive);
        managed.push(with_managed);
    }
    let no_memory_metrics = measure(&cases, &no_memory);
    let notes_metrics = measure(&cases, &notes);
    let archive_metrics = measure(&cases, &notes_archive);
    let managed_metrics = measure(&cases, &managed);
    let dream_metrics = measure(&cases, &dreamed);
    eprintln!(
        "cutoff={:?}; no_memory={no_memory_metrics:?}; notes={notes_metrics:?}; notes+archive={archive_metrics:?}; explicit_managed={managed_metrics:?}; dream={dream_metrics:?}",
        cases.iter().map(|case| case.cutoff).collect::<Vec<_>>()
    );
    assert_eq!(no_memory_metrics.recall_at_5, 0.0);
    assert!(notes_metrics.recall_at_5 > no_memory_metrics.recall_at_5);
    assert!(archive_metrics.recall_at_5 > notes_metrics.recall_at_5);
    assert!(managed_metrics.recall_at_5 > archive_metrics.recall_at_5);
    assert_eq!(
        dreamed, managed,
        "repeating a cited decision should not improve evidence coverage"
    );
}

#[test]
fn newer_speculation_does_not_replace_an_explicit_storage_decision() {
    use recall::memory::{
        EventReference, MemoryStore, MemoryView, RecallNamespace, SourceReference,
    };

    let harness = Harness::new();
    let scope = RecallNamespace {
        namespace: "evaluation".into(),
        attributes: Default::default(),
    };
    let citation = EventReference {
        namespace: "evaluation".into(),
        source_id: "decision-log".into(),
        event_id: "storage-review-17-decision".into(),
        revision: 1,
    };
    MemoryStore::with_event_archive(&harness.archive, "evaluation", |store| {
        let proposal = store.create(
            "storage",
            "September PostgreSQL storage proposal",
            vec![],
            scope.clone(),
            "september",
        )?;
        store.update(
            "storage",
            &proposal.revision,
            "October confirmed SQLite storage decision",
            vec![SourceReference {
                source: "decision log".into(),
                locator: None,
                event: Some(citation.clone()),
                document: None,
            }],
            scope,
            "october",
        )?;
        Ok(())
    })
    .unwrap();

    let (speculation, _) = harness.rankings("November PostgreSQL speculation");
    assert_eq!(
        speculation.first().map(String::as_str),
        Some("november-speculation.md")
    );
    assert_eq!(
        harness.archive_search("SQLite PostgreSQL").first(),
        Some(&citation.event_id)
    );

    let archive = recall::archive::EventArchive::open(harness.archive.path()).unwrap();
    MemoryStore::with_event_archive(&archive, "evaluation", |store| {
        let current = store.search("storage", K, 4096, MemoryView::Current)?;
        let history = store.search("storage", K, 4096, MemoryView::History)?;
        assert_eq!(current.len(), 1);
        assert_eq!(history.len(), 1);
        assert_eq!(
            current[0].content,
            "October confirmed SQLite storage decision"
        );
        assert_eq!(current[0].sources[0].event.as_ref(), Some(&citation));
        assert_eq!(history[0].content, "September PostgreSQL storage proposal");
        assert_eq!(
            history[0].superseded_by_revision.as_ref(),
            Some(&current[0].revision)
        );
        Ok(())
    })
    .unwrap();
}
