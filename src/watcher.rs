use anyhow::{Context, Result};
use notify::RecursiveMode;
use notify_debouncer_mini::{new_debouncer, DebouncedEvent, DebouncedEventKind};
use std::path::Path;
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::time::{Duration, Instant};

use crate::embedder::{self, Embedder};
use crate::store::{self, Store};

/// How long the watcher waits for a path to stop changing before it indexes.
/// Obsidian and Syncthing both write a note several times in a burst; 1.5s is
/// long enough to collapse the burst and short enough that a save feels
/// indexed immediately.
const DEBOUNCE_MS: u64 = 1500;

/// How long indexed chunks may sit without a vector before a sweep embeds
/// them.
///
/// Indexing a note costs milliseconds; embedding its chunks costs a ~0.6s
/// model load plus ~110ms per chunk. Doing both inline would put the model on
/// the critical path of every save, and a sync that rewrites a hundred notes
/// would queue minutes of forward passes in front of the next one — so a note
/// saved during a bulk write would not be findable at all until the queue
/// drained. Keyword search is the half that decides whether a note is findable
/// at all; it stays first. Five minutes is long enough for a burst of writes
/// to cost one model load, and short enough that a note written now is
/// vector-searchable within the same sitting.
const EMBED_INTERVAL: Duration = Duration::from_secs(300);

/// How many chunks one sweep embeds before it returns to the event loop.
/// At ~9 chunks/sec that is about 15s, which is the longest a file change can
/// wait behind the embedder. A sweep that spends its whole budget on real work
/// schedules the next one immediately, so this bounds latency, not throughput:
/// a large backlog still drains at full speed, in slices.
const EMBED_BUDGET: usize = 128;

/// Periodic reconciliation repairs missed events and stale rows after moves.
pub(crate) const RECONCILE_INTERVAL: Duration = Duration::from_secs(300);

/// Watch every collection's root_path and auto-index modified files into the
/// collection that owns the changed file. Periodically reconcile to catch
/// missed events and removals. Between events, embed the chunks indexing
/// produced — see [`Sweeper`].
pub fn watch_directories() -> Result<()> {
    let store = Store::open()?;
    let collections = store.list_collections()?;
    if collections.is_empty() {
        anyhow::bail!(
            "No collections to watch. Add one with `recall collection add <path> --name <name>`."
        );
    }

    let (tx, rx) = channel();
    let debounce_duration = Duration::from_millis(DEBOUNCE_MS);
    let mut debouncer = new_debouncer(debounce_duration, tx)?;

    for c in &collections {
        if c.root_path.is_empty() {
            continue;
        }
        println!("Watching collection {:?}: {}", c.name, c.root_path);
        debouncer
            .watcher()
            .watch(Path::new(&c.root_path), RecursiveMode::Recursive)?;
    }

    println!("Excluding patterns: {:?}", store::EXCLUDE_GLOBS);
    println!("Debounce: {}ms", DEBOUNCE_MS);
    println!(
        "Embedding sweep: every {}s, up to {} chunks",
        EMBED_INTERVAL.as_secs(),
        EMBED_BUDGET
    );
    println!();

    let mut sweeper = Sweeper::default();
    let mut next_sweep = Instant::now() + EMBED_INTERVAL;
    let mut next_reconcile = Instant::now() + RECONCILE_INTERVAL;

    loop {
        let next_wake = next_sweep.min(next_reconcile);
        match rx.recv_timeout(next_wake.saturating_duration_since(Instant::now())) {
            Ok(Ok(events)) => {
                if let Err(error) = index_events(&store, &events) {
                    eprintln!("Watch reconciliation failed; retrying: {error:#}");
                }
            }
            Ok(Err(e)) => eprintln!("Watch error: {:?}", e),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }
        if Instant::now() >= next_reconcile {
            if let Err(error) = reconcile_collections(&store) {
                eprintln!("Periodic reconciliation failed; retrying: {error:#}");
            }
            next_reconcile = Instant::now() + RECONCILE_INTERVAL;
        }
        if Instant::now() >= next_sweep {
            next_sweep = if sweeper.sweep(&store) {
                Instant::now()
            } else {
                Instant::now() + EMBED_INTERVAL
            };
        }
    }
    Ok(())
}

pub(crate) fn reconcile_collections(store: &Store) -> Result<()> {
    for collection in store.list_collections()? {
        if !Path::new(&collection.root_path).is_dir() {
            eprintln!(
                "Skipping unavailable root for [{}]: {}",
                collection.name, collection.root_path
            );
            continue;
        }
        if let Err(error) = store.index(collection.id, &collection.root_path) {
            tracing::warn!(collection = %collection.name, %error, "Collection reconciliation failed");
        }
    }
    Ok(())
}

/// Index changed files immediately; reconcile owners of removed paths so
/// delete events and both sides of rename events remove stale index rows.
fn index_events(store: &Store, events: &[DebouncedEvent]) -> Result<()> {
    let mut removed_collections = std::collections::HashMap::new();
    for event in events {
        if event.kind != DebouncedEventKind::Any {
            continue;
        }
        let path_str = event.path.to_string_lossy().to_string();
        if !path_str.ends_with(".md") {
            continue;
        }
        if store::is_excluded(&path_str) {
            if event.path.exists() {
                store::warn_sync_conflict(&event.path);
            }
            continue;
        }
        let target = match store.collection_for_path(&path_str)? {
            Some(c) => c,
            None => {
                eprintln!("No collection owns {}, skipping", path_str);
                continue;
            }
        };
        if !event.path.exists() {
            removed_collections.insert(target.id, target);
            continue;
        }
        println!("Changed [{}]: {}", target.name, path_str);
        if let Err(e) = store.index_file(target.id, &path_str) {
            eprintln!("Failed to index {}: {}", path_str, e);
        }
    }
    for collection in removed_collections.into_values() {
        if Path::new(&collection.root_path).is_dir() {
            store
                .index(collection.id, &collection.root_path)
                .with_context(|| {
                    format!(
                        "Failed to reconcile collection [{}] after removal",
                        collection.name
                    )
                })?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn indexed_vault() -> (tempfile::TempDir, Store, String) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("vault");
        fs::create_dir_all(&root).unwrap();
        fs::write(
            root.join("before.md"),
            "# Before\n\nunique watcher content\n",
        )
        .unwrap();
        let store = Store::open_at(dir.path().join("memory.sqlite")).unwrap();
        let root = root.to_string_lossy().into_owned();
        let collection = store.create_collection("test", &root).unwrap();
        store.index(collection.id, &root).unwrap();
        (dir, store, root)
    }

    fn event(path: &Path) -> DebouncedEvent {
        DebouncedEvent {
            path: path.to_path_buf(),
            kind: DebouncedEventKind::Any,
        }
    }

    #[test]
    fn deletion_and_rename_events_reconcile_removed_paths() {
        let (_dir, store, root) = indexed_vault();
        let old = Path::new(&root).join("before.md");
        let renamed = Path::new(&root).join("after.md");

        fs::remove_file(&old).unwrap();
        index_events(&store, &[event(&old)]).unwrap();
        assert_eq!(store.get_stats().unwrap().file_count, 0);

        fs::write(&old, "# Before\n\nunique watcher content\n").unwrap();
        index_events(&store, &[event(&old)]).unwrap();
        fs::rename(&old, &renamed).unwrap();
        index_events(&store, &[event(&old), event(&renamed)]).unwrap();

        assert_eq!(store.get_stats().unwrap().file_count, 1);
        let chunks = store.get_chunks_without_embeddings(None).unwrap();
        assert_eq!(chunks.len(), 1);
        let hits = store
            .search_fts_filtered("unique watcher content", 5, &Default::default())
            .unwrap();
        assert!(!hits.is_empty());
        assert!(hits
            .iter()
            .all(|hit| hit.file_path == renamed.to_string_lossy()));
    }

    #[test]
    fn unavailable_collection_root_is_skipped_during_reconciliation() {
        let (dir, store, root) = indexed_vault();
        fs::remove_dir_all(&root).unwrap();

        reconcile_collections(&store).unwrap();

        assert_eq!(store.get_stats().unwrap().file_count, 1);
        drop(dir);
    }
}

/// The watcher's embedding half.
///
/// It embeds whatever the index is missing, not only what this process
/// indexed: the invariant worth holding is "the vectors keep up with the
/// chunks", and stating it that way also heals the backlog an earlier
/// `recall index` left behind. Without this the watcher indexed a note into
/// keyword search and left it there until someone ran `recall embed` by hand.
///
/// The model is held only while there is work. An idle vault should not cost
/// ~130MB of resident weights, and a reload is 0.6s against a sweep interval
/// measured in minutes.
#[derive(Default)]
pub(crate) struct Sweeper {
    embedder: Option<Embedder>,
    /// Set when the weights will not load. Indexing continues without them —
    /// keyword search matters more than vector search, and exiting would give
    /// neither — and the reason is printed once rather than every sweep.
    disabled: bool,
}

impl Sweeper {
    /// Embed up to [`EMBED_BUDGET`] pending chunks. Returns true when the
    /// budget ran out before the backlog did *and* the pass got work done —
    /// that is the caller's signal to come straight back, so a pass that
    /// embedded nothing must not send it there, or a model that fails on every
    /// batch turns the sweep into a busy loop.
    pub(crate) fn sweep(&mut self, store: &Store) -> bool {
        if self.disabled {
            return false;
        }

        // Counted first: an index that needs nothing must not load the model.
        let pending = match store.get_embedding_stats() {
            Ok((embedded, total)) => total - embedded,
            Err(e) => {
                eprintln!("Failed to count chunks without embeddings: {e}");
                return false;
            }
        };
        if pending == 0 {
            self.embedder = None;
            return false;
        }

        if self.embedder.is_none() {
            match Embedder::load() {
                Ok(embedder) => {
                    tracing::info!(model = embedder::EMBEDDING_MODEL, source = %embedder.source(), "Loaded embedding model");
                    self.embedder = Some(embedder);
                }
                Err(e) => {
                    eprintln!("Embedding disabled — the model failed to load: {e:#}");
                    eprintln!(
                        "Indexing continues; new notes stay keyword-only until this is fixed."
                    );
                    self.disabled = true;
                    return false;
                }
            }
        }
        let Some(embedder) = self.embedder.as_ref() else {
            return false;
        };

        match embedder::embed_pending(
            store,
            &|texts| embedder.embed_batch(texts),
            Some(EMBED_BUDGET),
            |_, _| {},
        ) {
            Ok(progress) => {
                tracing::info!(
                    embedded = progress.embedded,
                    pending = pending - progress.embedded as i64,
                    "Embedding sweep finished"
                );
                progress.attempted == EMBED_BUDGET && progress.embedded > 0
            }
            Err(e) => {
                eprintln!("Embedding sweep failed: {e}");
                false
            }
        }
    }
}
