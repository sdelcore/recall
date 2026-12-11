use crate::manifest::{Collection as ManifestCollection, Manifest};
use anyhow::{Context, Result};
use chrono::Utc;
use rmcp::schemars::{self, JsonSchema};
use rusqlite::{ffi::sqlite3_auto_extension, params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use zerocopy::AsBytes;

/// The one list of paths that are not notes.
///
/// It used to be three: globs hardcoded in `index_directory`, `[index] exclude`
/// read only by the linter, and `[watch] exclude` matched as substrings. Three
/// lists mean the linter can report an orphan the indexer never saw, and the
/// watcher can index a file `recall index` skips. Every walker over a
/// collection root goes through [`is_excluded`] instead.
pub const EXCLUDE_GLOBS: &[&str] = &[
    "**/Templates/**",
    "**/.obsidian/**",
    "**/attachments/**",
    "**/*.sync-conflict-*",
];

/// True when `path` matches [`EXCLUDE_GLOBS`]. Case-insensitive, because
/// `Templates/` and `templates/` are the same folder to the person who wrote
/// the pattern.
pub fn is_excluded(path: &str) -> bool {
    static COMPILED: OnceLock<Vec<glob::Pattern>> = OnceLock::new();
    let patterns = COMPILED.get_or_init(|| {
        EXCLUDE_GLOBS
            .iter()
            .map(|p| glob::Pattern::new(p).expect("EXCLUDE_GLOBS are compile-time constants"))
            .collect()
    });
    let opts = glob::MatchOptions {
        case_sensitive: false,
        ..glob::MatchOptions::new()
    };
    patterns.iter().any(|p| p.matches_with(path, opts))
}

pub(crate) fn warn_sync_conflict(path: &Path) {
    if path.file_name().is_some_and(|name| {
        name.to_string_lossy()
            .to_ascii_lowercase()
            .contains(".sync-conflict-")
    }) {
        eprintln!(
            "Skipping sync conflict copy {}; resolve it in the vault before indexing",
            path.display()
        );
    }
}

/// Search result from the memory store
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub file_path: String,
    /// Revision read in the same SQL statement as the excerpt.
    #[serde(skip)]
    pub(crate) indexed_revision: Option<String>,
    pub start_line: i64,
    pub end_line: i64,
    pub content: String,
    pub score: f64,
    pub date: Option<String>,
    /// Which rung of the chunker's date cascade produced `date`:
    /// `"frontmatter"`, `"filename"`, or `"mtime"`. Lets a consumer weigh a
    /// declared date differently from a filesystem timestamp.
    pub date_source: Option<String>,
    pub section: Option<String>,
    /// Frontmatter `status:`, used as an explicit note-view hint.
    pub status: Option<String>,
    /// Name of the collection that owns this chunk (None when constructed
    /// outside of a DB query, e.g. in a reranker test).
    pub collection_name: Option<String>,
    /// Description of that collection, if any. Threaded through so callers
    /// can show source context (qmd-style "context tree") with each hit.
    pub collection_description: Option<String>,
}

/// Statistics about the memory store
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoreStats {
    pub file_count: i64,
    pub chunk_count: i64,
    pub last_indexed: Option<String>,
}

/// Statistics for one collection, deliberately excluding its filesystem path.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollectionStats {
    pub name: String,
    pub file_count: i64,
    pub chunk_count: i64,
    pub embedded_chunks: i64,
    pub last_indexed: Option<String>,
    pub root_available: bool,
}

#[derive(Clone, Copy, Debug, Default, clap::ValueEnum, serde::Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NoteView {
    #[default]
    All,
    Current,
    History,
}

/// Search options for filtering
#[derive(Default)]
pub struct SearchOptions {
    pub after: Option<String>,
    /// Upper bound on `chunks.date` (inclusive). Together with `after` this
    /// bounds a window; alone it answers "what did I know before X".
    pub before: Option<String>,
    /// Restrict results to a single collection (None = all collections)
    pub collection_id: Option<i64>,
    /// Restrict results to these collections; an empty list denies all.
    pub allowed_collection_ids: Option<Vec<i64>>,
    pub view: NoteView,
}

/// A named collection: a root path that owns a set of indexed files.
/// `description` is the human-readable context string returned alongside
/// search hits so an LLM knows which source the chunk came from.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Collection {
    pub id: i64,
    pub name: String,
    pub root_path: String,
    pub description: Option<String>,
    /// Recency half-life in days for this collection's chunks. Per-collection
    /// because corpora age at wildly different rates — a half-life tuned for a
    /// daily-notes vault pins an archive to the decay floor, and vice versa.
    pub half_life_days: Option<f64>,
    pub created_at: i64,
}

/// Per-result diagnostic info for `--trace`. Fields are populated by whichever
/// search path produced the result; ranks are 0-based.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SearchTrace {
    pub bm25_rank: Option<usize>,
    pub vec_rank: Option<usize>,
    pub rrf_score: f64,
    pub rerank_score: Option<f64>,
    /// Recency factor multiplied into the final score, and the score it was
    /// multiplied into. Both `None` when decay did not run (disabled, a
    /// temporal query, or an undated chunk) so `--trace` never implies a
    /// decay step that never happened.
    pub decay_factor: Option<f64>,
    pub pre_decay_score: Option<f64>,
}

/// SQLite-based memory store with sqlite-vec for vector search
pub struct Store {
    conn: Connection,
    db_path: PathBuf,
}

/// Reciprocal Rank Fusion's rank-smoothing constant. 60 is the value from the
/// RRF paper (Cormack et al. 2009) and the one every implementation ships.
/// Tuning it needs the labeled query set in `tests/ranking.rs`, not a config
/// file, so it lives with the code that would be re-measured.
const RRF_K: f64 = 60.0;

/// Bump when the `chunks` / `files` / `collections` DDL changes, or when the
/// embedding pipeline changes in a way `EMBEDDING_MODEL`/`EMBEDDING_DIM` don't
/// capture on their own (e.g. pooling strategy, query instruction prefix) —
/// same model name and width, but every stored vector is now incomparable
/// with a freshly embedded one.
const SCHEMA_VERSION: u32 = 6;
/// Bump when the chunker's output would differ for unchanged input
/// (block splitting, size cap, metadata extraction).
const CHUNKER_VERSION: u32 = 3;
/// `config` key holding the fingerprint of the code that built the index.
const FINGERPRINT_KEY: &str = "index_fingerprint";

/// Identity of the pipeline that produced the stored chunks and embeddings.
/// A mismatch means the index on disk was built by different code (or against
/// a different embedding model) and cannot be mixed with new rows, so it is
/// cold-rebuilt. Both halves of the embedding identity are here: the model,
/// because vectors from two models are not comparable even at equal width, and
/// the width, because `vec_embeddings` is declared with it and a stored row of
/// the wrong length cannot be read back at all.
fn index_fingerprint() -> String {
    let model = crate::embedder::EMBEDDING_MODEL;
    let dim = crate::embedder::EMBEDDING_DIM;
    format!("schema={SCHEMA_VERSION};chunker={CHUNKER_VERSION};embedding={model};dim={dim}")
}

/// Register sqlite-vec extension (must be called before opening any connection)
fn register_sqlite_vec() {
    use rusqlite::ffi::{sqlite3, sqlite3_api_routines};
    type AutoExtension = unsafe extern "C" fn(
        *mut sqlite3,
        *mut *mut std::os::raw::c_char,
        *const sqlite3_api_routines,
    ) -> std::os::raw::c_int;
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| unsafe {
        sqlite3_auto_extension(Some(std::mem::transmute::<*const (), AutoExtension>(
            sqlite_vec::sqlite3_vec_init as *const (),
        )));
    });
}

impl Store {
    pub(crate) fn identity_database_path(&self) -> &std::path::Path {
        &self.db_path
    }
    /// Open or create the memory store
    pub fn open() -> Result<Self> {
        Self::open_at(Self::default_path()?)
    }

    /// Open or create a store at an explicit path. `open` derives the path
    /// from the environment; tests need to vary it per-case without racing
    /// on a process-wide env var.
    pub(crate) fn open_at(db_path: PathBuf) -> Result<Self> {
        register_sqlite_vec();

        // Ensure parent directory exists
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent).context("Failed to create data directory")?;
        }

        let conn = Connection::open(&db_path).context("Failed to open database")?;
        conn.busy_timeout(std::time::Duration::from_secs(5))?;

        // Enable foreign keys for CASCADE to work
        conn.execute_batch("PRAGMA foreign_keys = ON;")?;

        let store = Store { conn, db_path };
        let manifest_path = Manifest::path_for_database(&store.db_path);
        let _lock = Manifest::lock(&manifest_path)?;
        store.check_index_fingerprint()?;
        store.init_schema()?;
        if manifest_path.exists() {
            let manifest = Manifest::load(&manifest_path)?;
            store.reconcile_manifest(&manifest)?;
        } else {
            let legacy = store.list_collections()?;
            let collections = legacy
                .into_iter()
                .map(|c| ManifestCollection {
                    id: Manifest::id_for(&c.name, std::path::Path::new(&c.root_path)),
                    name: c.name,
                    root: PathBuf::from(c.root_path),
                    description: c.description,
                    half_life_days: c.half_life_days,
                })
                .collect();
            let manifest = Manifest::new(collections)?;
            manifest.save(&manifest_path)?;
            store.reconcile_manifest(&manifest)?;
        }
        Ok(store)
    }
    fn reconcile_manifest(&self, manifest: &Manifest) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        let old = self.list_collections()?;
        for current in &manifest.collections {
            tx.execute(
                "INSERT INTO collections(name,root_path,description,half_life_days,created_at) VALUES(?1,?2,?3,?4,?5) \
                 ON CONFLICT(name) DO UPDATE SET root_path=excluded.root_path,description=excluded.description,half_life_days=excluded.half_life_days",
                params![current.name, current.root.to_string_lossy(), current.description, current.half_life_days, Utc::now().timestamp()],
            )?;
        }
        let names: Vec<&str> = manifest
            .collections
            .iter()
            .map(|c| c.name.as_str())
            .collect();
        for c in old
            .into_iter()
            .filter(|c| !names.contains(&c.name.as_str()))
        {
            tx.execute("DELETE FROM vec_embeddings WHERE rowid IN (SELECT id FROM chunks WHERE collection_id=?1)", params![c.id])?;
            tx.execute("DELETE FROM collections WHERE id=?1", params![c.id])?;
        }
        tx.commit()?;
        Ok(())
    }
    fn mutate_manifest<T>(&self, f: impl FnOnce(&mut Manifest) -> Result<T>) -> Result<T> {
        let path = Manifest::path_for_database(&self.db_path);
        let _lock = Manifest::lock(&path)?;
        let mut manifest = Manifest::load_or_empty(&path)?;
        if !path.exists() {
            let legacy = self.list_collections()?;
            manifest = Manifest::new(
                legacy
                    .into_iter()
                    .map(|c| ManifestCollection {
                        id: Manifest::id_for(&c.name, std::path::Path::new(&c.root_path)),
                        name: c.name,
                        root: PathBuf::from(c.root_path),
                        description: c.description,
                        half_life_days: c.half_life_days,
                    })
                    .collect(),
            )?;
        }
        let value = f(&mut manifest)?;
        manifest.save(&path)?;
        self.reconcile_manifest(&manifest)?;
        Ok(value)
    }

    /// Drop the indexed data when [`index_fingerprint`] no longer matches what
    /// built it. Collections (a user's own configuration) survive; files,
    /// chunks, FTS and embeddings are recreated empty by `init_schema`, so the
    /// next `recall index` re-indexes everything from scratch.
    ///
    /// This is the only compatibility mechanism. A second one used to run
    /// first, refuse to open a pre-collections database, and demand the user
    /// delete the file by hand — a contradictory policy that also left
    /// `fts_chunks` and `vec_embeddings` behind. A stale index is a rebuild,
    /// never an error and never a migration.
    fn check_index_fingerprint(&self) -> Result<()> {
        self.conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS config (key TEXT PRIMARY KEY, value TEXT NOT NULL);",
        )?;
        self.conn.execute("INSERT OR IGNORE INTO config (key, value) VALUES ('embedding_generation', lower(hex(randomblob(16))))", [])?;
        let current = index_fingerprint();
        let stored: Option<String> = self
            .conn
            .query_row(
                "SELECT value FROM config WHERE key = ?1",
                params![FINGERPRINT_KEY],
                |row| row.get(0),
            )
            .optional()?;
        if stored.as_deref() == Some(current.as_str()) {
            return Ok(());
        }

        // The one COUNT(*) that may legitimately fail: this runs before
        // `init_schema`, so on a fresh database `chunks` does not exist yet.
        // The count only decides whether to print "discarding N chunks", so
        // treating a missing table as zero is the right answer, not a swallow.
        let chunk_count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM chunks", [], |row| row.get(0))
            .unwrap_or(0);
        if chunk_count > 0 {
            eprintln!(
                "Index fingerprint changed ({} -> {}): discarding {} chunks. \
                 Run `recall index` (and `recall embed`) to rebuild.",
                stored.as_deref().unwrap_or("none"),
                current,
                chunk_count
            );
        }
        let transaction = self.conn.unchecked_transaction()?;
        self.conn.execute_batch(
            "DROP TABLE IF EXISTS chunks; \
             DROP TABLE IF EXISTS files; \
             DROP TABLE IF EXISTS fts_chunks; \
             DROP TABLE IF EXISTS vec_embeddings;",
        )?;
        self.conn.execute(
            "INSERT OR REPLACE INTO config (key, value) VALUES (?1, ?2)",
            params![FINGERPRINT_KEY, current],
        )?;
        self.conn.execute("UPDATE config SET value = lower(hex(randomblob(16))) WHERE key = 'embedding_generation'", [])?;
        transaction.commit()?;
        Ok(())
    }

    /// Get the default database path. Honors `RECALL_DB_PATH` for tests/sandboxing.
    fn default_path() -> Result<PathBuf> {
        if let Ok(p) = std::env::var("RECALL_DB_PATH") {
            return Ok(PathBuf::from(p));
        }
        let data_dir =
            dirs::data_local_dir().context("Could not determine local data directory")?;
        Ok(data_dir.join("recall").join("memory.sqlite"))
    }

    /// Local mutations share a lease; the HTTP service holds it exclusively.
    pub fn writer_lease(hosted: bool) -> Result<std::fs::File> {
        use rustix::fs::{flock, FlockOperation};
        let db = Self::default_path()?;
        let root = db
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        std::fs::create_dir_all(root)?;
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(root.join(".recall-writer.lock"))
            .context("opening Recall writer lease")?;
        let operation = if hosted {
            FlockOperation::NonBlockingLockExclusive
        } else {
            FlockOperation::NonBlockingLockShared
        };
        match flock(&file, operation) {
            Ok(()) => Ok(file),
            Err(rustix::io::Errno::WOULDBLOCK) if hosted => anyhow::bail!("Recall data root already has an active writer"),
            Err(rustix::io::Errno::WOULDBLOCK) => anyhow::bail!("Hosted Recall owns this data root; use authenticated HTTP or stop the service before local mutations"),
            Err(error) => Err(error).context("acquiring Recall writer lease"),
        }
    }

    /// Get the database path
    pub fn path(&self) -> String {
        self.db_path.to_string_lossy().to_string()
    }

    /// Initialize the database schema
    fn init_schema(&self) -> Result<()> {
        self.conn.execute_batch(r#"
            -- Named collections (root path + metadata). Owns files transitively.
            CREATE TABLE IF NOT EXISTS collections (
                id INTEGER PRIMARY KEY,
                name TEXT UNIQUE NOT NULL,
                root_path TEXT NOT NULL,
                description TEXT,
                half_life_days REAL,
                created_at INTEGER NOT NULL
            );

            -- Metadata about indexed files
            CREATE TABLE IF NOT EXISTS files (
                id INTEGER PRIMARY KEY,
                collection_id INTEGER NOT NULL,
                file_path TEXT NOT NULL,
                mtime INTEGER NOT NULL,
                indexed_at INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY (collection_id) REFERENCES collections(id) ON DELETE CASCADE,
                UNIQUE(collection_id, file_path)
            );

            -- Text chunks with metadata. collection_id is denormalized from
            -- files for fast filtering at search time.
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY,
                file_id INTEGER NOT NULL,
                collection_id INTEGER NOT NULL,
                date TEXT,
                date_source TEXT,
                section TEXT,
                status TEXT,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                content TEXT NOT NULL,
                FOREIGN KEY (file_id) REFERENCES files(id) ON DELETE CASCADE,
                FOREIGN KEY (collection_id) REFERENCES collections(id) ON DELETE CASCADE
            );

            -- Content hash committed with each file's indexed chunks. Older
            -- databases simply have no rows until files are reindexed.
            CREATE TABLE IF NOT EXISTS indexed_revisions (
                file_id INTEGER PRIMARY KEY,
                collection_id INTEGER NOT NULL,
                revision TEXT NOT NULL,
                FOREIGN KEY (file_id) REFERENCES files(id) ON DELETE CASCADE,
                FOREIGN KEY (collection_id) REFERENCES collections(id) ON DELETE CASCADE
            );

            -- FTS5 for BM25 search
            CREATE VIRTUAL TABLE IF NOT EXISTS fts_chunks USING fts5(
                content,
                content=chunks,
                content_rowid=id
            );

            -- Triggers to keep FTS in sync
            CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                INSERT INTO fts_chunks(rowid, content) VALUES (new.id, new.content);
            END;

            CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                INSERT INTO fts_chunks(fts_chunks, rowid, content) VALUES('delete', old.id, old.content);
            END;

            CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
                INSERT INTO fts_chunks(fts_chunks, rowid, content) VALUES('delete', old.id, old.content);
                INSERT INTO fts_chunks(rowid, content) VALUES (new.id, new.content);
            END;

            -- Invalidate work captured before any chunk replacement, including
            -- rowid reuse with identical content.
            CREATE TRIGGER IF NOT EXISTS embedding_generation_insert AFTER INSERT ON chunks BEGIN
                UPDATE config SET value = lower(hex(randomblob(16))) WHERE key = 'embedding_generation';
            END;
            CREATE TRIGGER IF NOT EXISTS embedding_generation_delete AFTER DELETE ON chunks BEGIN
                UPDATE config SET value = lower(hex(randomblob(16))) WHERE key = 'embedding_generation';
            END;
            CREATE TRIGGER IF NOT EXISTS embedding_generation_update AFTER UPDATE ON chunks BEGIN
                UPDATE config SET value = lower(hex(randomblob(16))) WHERE key = 'embedding_generation';
            END;

            -- Index configuration and state
            CREATE TABLE IF NOT EXISTS config (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            -- Create indexes
            CREATE INDEX IF NOT EXISTS idx_chunks_file_id ON chunks(file_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_collection_id ON chunks(collection_id);
            CREATE INDEX IF NOT EXISTS idx_files_collection_id ON files(collection_id);
        "#).context("Failed to initialize schema")?;

        // Create vec0 virtual table for vector embeddings (sqlite-vec)
        // vec0 tables use CREATE VIRTUAL TABLE which doesn't support IF NOT EXISTS
        // in the same way, so we check first
        let has_vec_table: bool = self.conn.query_row(
            "SELECT COUNT(*) > 0 FROM sqlite_master WHERE type='table' AND name='vec_embeddings'",
            [],
            |row| row.get(0),
        ).unwrap_or(false);

        if !has_vec_table {
            // The width comes from the embedder so there is exactly one place
            // that knows it; the fingerprint carries it too, so a changed
            // width cold-rebuilds rather than colliding with this DDL.
            self.conn
                .execute_batch(&format!(
                    "CREATE VIRTUAL TABLE vec_embeddings USING vec0(embedding float[{}]);",
                    crate::embedder::EMBEDDING_DIM
                ))
                .context("Failed to create vec_embeddings table")?;
        }

        Ok(())
    }

    /// Get store statistics.
    ///
    /// Every count propagates its error. A swallowed `COUNT(*)` reports
    /// "0 files, 0 chunks" for a corrupt database, which is exactly what a
    /// fresh install reports — so `recall status` calls a broken index healthy
    /// and `run_retrieval` blames the embeddings for the empty result.
    pub fn get_stats(&self) -> Result<StoreStats> {
        let file_count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM files", [], |row| row.get(0))?;

        let chunk_count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM chunks", [], |row| row.get(0))?;

        // Emit RFC3339 with explicit UTC offset (`...Z`) so consumers can render
        // in their own timezone instead of guessing whether the naive string is
        // local or UTC. SQLite's `datetime(..., 'unixepoch')` returns a naive
        // string; we format the unix timestamp directly via chrono instead.
        let last_indexed: Option<String> = self
            .conn
            .query_row("SELECT MAX(indexed_at) FROM files", [], |row| {
                row.get::<_, Option<i64>>(0)
            })?
            .and_then(|ts| chrono::DateTime::<chrono::Utc>::from_timestamp(ts, 0))
            .map(|dt| dt.to_rfc3339_opts(chrono::SecondsFormat::Secs, true));

        Ok(StoreStats {
            file_count,
            chunk_count,
            last_indexed,
        })
    }

    /// Return counts only for explicitly allowed collection IDs.
    pub fn get_scoped_stats(&self, allowed_collection_ids: &[i64]) -> Result<Vec<CollectionStats>> {
        let mut stats = Vec::with_capacity(allowed_collection_ids.len());
        for id in allowed_collection_ids {
            let collection = self.conn.query_row(
                "SELECT c.name, (SELECT COUNT(*) FROM files f WHERE f.collection_id=c.id),
                        (SELECT COUNT(*) FROM chunks ch WHERE ch.collection_id=c.id),
                        (SELECT COUNT(*) FROM chunks ch JOIN vec_embeddings v ON v.rowid=ch.id WHERE ch.collection_id=c.id),
                        (SELECT MAX(indexed_at) FROM files f WHERE f.collection_id=c.id), c.root_path
                 FROM collections c WHERE c.id=?1",
                [id],
                |row| Ok(CollectionStats {
                    name: row.get(0)?,
                    file_count: row.get(1)?,
                    chunk_count: row.get(2)?,
                    embedded_chunks: row.get(3)?,
                    last_indexed: row.get::<_, Option<i64>>(4)?
                        .and_then(|ts| chrono::DateTime::<chrono::Utc>::from_timestamp(ts, 0))
                        .map(|dt| dt.to_rfc3339_opts(chrono::SecondsFormat::Secs, true)),
                    root_available: Path::new(&row.get::<_, String>(5)?).is_dir(),
                }),
            );
            match collection {
                Ok(collection) => stats.push(collection),
                Err(rusqlite::Error::QueryReturnedNoRows) => {}
                Err(error) => return Err(error.into()),
            }
        }
        Ok(stats)
    }

    /// Search using FTS5 (BM25) with filters. The query is sanitized first
    /// (see [`sanitize_fts_query`]) so callers can pass natural language
    /// without worrying about FTS5 operator syntax.
    pub fn search_fts_filtered(
        &self,
        query: &str,
        limit: usize,
        options: &SearchOptions,
    ) -> Result<Vec<SearchResult>> {
        // Build dynamic query with filters
        let mut sql = String::from(
            r#"
            SELECT
                f.file_path,
                c.start_line,
                c.end_line,
                c.content,
                bm25(fts_chunks) as score,
                c.date,
                c.date_source,
                c.section,
                c.status,
                col.name,
                col.description,
                ir.revision
            FROM fts_chunks
            JOIN chunks c ON c.id = fts_chunks.rowid
            JOIN files f ON f.id = c.file_id
            JOIN collections col ON col.id = c.collection_id
            LEFT JOIN indexed_revisions ir ON ir.file_id = f.id AND ir.collection_id = f.collection_id
            WHERE fts_chunks MATCH ?
        "#,
        );

        // Build parameter list dynamically
        let mut params_vec: Vec<Box<dyn rusqlite::ToSql>> =
            vec![Box::new(sanitize_fts_query(query))];

        append_filters(&mut sql, options, &mut params_vec);

        sql.push_str(" ORDER BY score LIMIT ?");
        params_vec.push(Box::new(limit as i64));

        let mut stmt = self.conn.prepare(&sql)?;

        // Convert params to references for rusqlite
        let params_refs: Vec<&dyn rusqlite::ToSql> =
            params_vec.iter().map(|p| p.as_ref()).collect();

        let results = stmt.query_map(params_refs.as_slice(), |row| {
            Ok(SearchResult {
                file_path: row.get(0)?,
                indexed_revision: row.get(11)?,
                start_line: row.get(1)?,
                end_line: row.get(2)?,
                content: row.get(3)?,
                score: row.get::<_, f64>(4)?.abs(), // BM25 returns negative scores
                date: row.get(5)?,
                date_source: row.get(6)?,
                section: row.get(7)?,
                status: row.get(8)?,
                collection_name: row.get(9)?,
                collection_description: row.get(10)?,
            })
        })?;

        let mut search_results = Vec::new();
        for result in results {
            search_results.push(result?);
        }

        Ok(search_results)
    }

    /// FTS5 search returning chunk IDs in BM25 rank order (for hybrid search).
    /// Applies the same filters as [`Store::search_fts_filtered`] — the
    /// candidate list, not just the final hydration, must be filtered or the
    /// fused result set silently comes up short of `limit`.
    fn search_fts_chunk_ids(
        &self,
        query: &str,
        limit: usize,
        options: &SearchOptions,
    ) -> Result<Vec<i64>> {
        let mut sql = String::from(
            r#"
            SELECT c.id
            FROM fts_chunks
            JOIN chunks c ON c.id = fts_chunks.rowid
            JOIN files f ON f.id = c.file_id
            WHERE fts_chunks MATCH ?
        "#,
        );
        let mut params_vec: Vec<Box<dyn rusqlite::ToSql>> =
            vec![Box::new(sanitize_fts_query(query))];
        append_filters(&mut sql, options, &mut params_vec);
        sql.push_str(" ORDER BY bm25(fts_chunks) LIMIT ?");
        params_vec.push(Box::new(limit as i64));

        let mut stmt = self.conn.prepare(&sql)?;
        let params_refs: Vec<&dyn rusqlite::ToSql> =
            params_vec.iter().map(|p| p.as_ref()).collect();
        let rows = stmt.query_map(params_refs.as_slice(), |row| row.get::<_, i64>(0))?;
        let mut ids = Vec::new();
        for row in rows {
            ids.push(row?);
        }
        Ok(ids)
    }

    /// Store only if both the chunk and index generation still match the job.
    pub fn store_embedding(
        &self,
        chunk_id: i64,
        content: &str,
        generation: &str,
        embedding: &[f32],
    ) -> Result<bool> {
        let changed = self.conn.execute(
            "INSERT OR REPLACE INTO vec_embeddings(rowid, embedding) \
             SELECT id, ?4 FROM chunks WHERE id = ?1 AND content = ?2 \
             AND (SELECT value FROM config WHERE key = 'embedding_generation') = ?3",
            params![chunk_id, content, generation, embedding.as_bytes()],
        )?;
        Ok(changed != 0)
    }

    /// Chunks that have no vector yet, lowest id first.
    ///
    /// `limit` bounds one call, for a caller that embeds the backlog a piece
    /// at a time. The order is part of the contract: without it a bounded call
    /// could be handed the same rows every time and never finish the backlog.
    /// SQLite reads a negative `LIMIT` as "no limit", so one statement covers
    /// both callers.
    pub fn get_chunks_without_embeddings(
        &self,
        limit: Option<usize>,
    ) -> Result<Vec<(i64, String, String)>> {
        let mut stmt = self.conn.prepare(
            r#"SELECT c.id, c.content, (SELECT value FROM config WHERE key = 'embedding_generation')
               FROM chunks c
               WHERE c.id NOT IN (SELECT rowid FROM vec_embeddings)
               ORDER BY c.id
               LIMIT ?1"#,
        )?;

        let bound = limit.map_or(-1, |n| n as i64);
        let results = stmt.query_map([bound], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
            ))
        })?;

        let mut chunks = Vec::new();
        for result in results {
            chunks.push(result?);
        }

        Ok(chunks)
    }

    /// Get embedding statistics.
    ///
    /// `run_retrieval` degrades to BM25-only when the embedded count is zero,
    /// so a swallowed error here silently downgrades every search instead of
    /// reporting the broken database.
    pub fn get_embedding_stats(&self) -> Result<(i64, i64)> {
        let total_chunks: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM chunks", [], |row| row.get(0))?;

        let embedded_chunks: i64 =
            self.conn
                .query_row("SELECT COUNT(*) FROM vec_embeddings", [], |row| row.get(0))?;

        Ok((embedded_chunks, total_chunks))
    }

    /// Vector search using sqlite-vec scalar distance, returning authorized
    /// chunk IDs in rank order. KNN caps its result set at 4096 before SQL
    /// filters, which can omit authorized rows behind unrelated candidates.
    fn search_vector_chunk_ids(
        &self,
        query_embedding: &[f32],
        limit: usize,
        options: &SearchOptions,
    ) -> Result<Vec<i64>> {
        let mut sql = String::from(
            "SELECT v.rowid FROM vec_embeddings v \
             JOIN chunks c ON c.id = v.rowid JOIN files f ON f.id = c.file_id \
             WHERE 1",
        );
        let mut params_vec: Vec<Box<dyn rusqlite::ToSql>> = Vec::new();
        append_filters(&mut sql, options, &mut params_vec);
        sql.push_str(" ORDER BY vec_distance_L2(v.embedding, ?) LIMIT ?");
        params_vec.push(Box::new(query_embedding.as_bytes().to_vec()));
        params_vec.push(Box::new(limit as i64));
        let params_refs: Vec<&dyn rusqlite::ToSql> =
            params_vec.iter().map(|p| p.as_ref()).collect();
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(params_refs.as_slice(), |row| row.get::<_, i64>(0))?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Hybrid search combining BM25 and vector search using Reciprocal Rank
    /// Fusion. Returns per-result trace info (BM25 rank, vector rank, fused
    /// RRF score) so callers can render `--trace` output.
    ///
    /// `options` is applied to *both* candidate lists before fusion. Filtering
    /// only the fused output would drop rows that were already counted against
    /// `limit`, returning fewer results than asked for.
    pub fn search_hybrid_traced(
        &self,
        query: &str,
        query_embedding: &[f32],
        limit: usize,
        options: &SearchOptions,
    ) -> Result<Vec<(SearchResult, SearchTrace)>> {
        let candidate_count = limit * 3;
        let transaction = self.conn.unchecked_transaction()?;
        let k = RRF_K;

        let bm25_ranked = self.search_fts_chunk_ids(query, candidate_count, options)?;
        let vector_ranked =
            self.search_vector_chunk_ids(query_embedding, candidate_count, options)?;

        let bm25_idx: HashMap<i64, usize> = bm25_ranked
            .iter()
            .enumerate()
            .map(|(i, id)| (*id, i))
            .collect();
        let vec_idx: HashMap<i64, usize> = vector_ranked
            .iter()
            .enumerate()
            .map(|(i, id)| (*id, i))
            .collect();

        // RRF: score(doc) = Σ 1/(k + rank + 1)
        let mut rrf_scores: HashMap<i64, f64> = HashMap::new();
        for (rank, chunk_id) in bm25_ranked.iter().enumerate() {
            *rrf_scores.entry(*chunk_id).or_insert(0.0) += 1.0 / (k + rank as f64 + 1.0);
        }
        for (rank, chunk_id) in vector_ranked.iter().enumerate() {
            *rrf_scores.entry(*chunk_id).or_insert(0.0) += 1.0 / (k + rank as f64 + 1.0);
        }

        let mut ranked: Vec<(i64, f64)> = rrf_scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        ranked.truncate(limit);

        // Hydration skips a chunk that vanished between the ranking query and
        // this one (`Ok(None)`), and propagates everything else. Treating a
        // database error as "no such chunk" silently returns a shorter result
        // list, which is indistinguishable from the vault simply not holding
        // the answer.
        let mut out = Vec::new();
        for (chunk_id, rrf_score) in ranked {
            let Some(result) = self.get_chunk_by_id(chunk_id, rrf_score)? else {
                continue;
            };
            let trace = SearchTrace {
                bm25_rank: bm25_idx.get(&chunk_id).copied(),
                vec_rank: vec_idx.get(&chunk_id).copied(),
                rrf_score,
                rerank_score: None,
                ..Default::default()
            };
            out.push((result, trace));
        }
        transaction.commit()?;
        Ok(out)
    }

    /// BM25-only search returning trace info. `vec_rank` is always `None`;
    /// `rrf_score` is the single-list reciprocal rank `1/(k + rank + 1)` so
    /// trace numbers are comparable across modes.
    pub fn search_fts_traced(
        &self,
        query: &str,
        limit: usize,
        options: &SearchOptions,
    ) -> Result<Vec<(SearchResult, SearchTrace)>> {
        let results = self.search_fts_filtered(query, limit, options)?;
        let k = RRF_K;
        Ok(results
            .into_iter()
            .enumerate()
            .map(|(rank, r)| {
                let trace = SearchTrace {
                    bm25_rank: Some(rank),
                    vec_rank: None,
                    rrf_score: 1.0 / (k + rank as f64 + 1.0),
                    rerank_score: None,
                    ..Default::default()
                };
                (r, trace)
            })
            .collect())
    }

    /// Get chunk by ID with score
    fn get_chunk_by_id(&self, chunk_id: i64, score: f64) -> Result<Option<SearchResult>> {
        let result = self.conn.query_row(
            r#"SELECT f.file_path, c.start_line, c.end_line, c.content,
                      c.date, c.date_source, c.section, c.status,
                      col.name, col.description, ir.revision
               FROM chunks c
               JOIN files f ON f.id = c.file_id
               JOIN collections col ON col.id = c.collection_id
               LEFT JOIN indexed_revisions ir ON ir.file_id = f.id AND ir.collection_id = f.collection_id
               WHERE c.id = ?1"#,
            params![chunk_id],
            |row| {
                Ok(SearchResult {
                    file_path: row.get(0)?,
                    indexed_revision: row.get(10)?,
                    start_line: row.get(1)?,
                    end_line: row.get(2)?,
                    content: row.get(3)?,
                    score,
                    date: row.get(4)?,
                    date_source: row.get(5)?,
                    section: row.get(6)?,
                    status: row.get(7)?,
                    collection_name: row.get(8)?,
                    collection_description: row.get(9)?,
                })
            },
        );

        match result {
            Ok(r) => Ok(Some(r)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Delete vec_embeddings for chunks belonging to a (collection, file) pair.
    /// Same physical file path can exist in multiple collections; we only
    /// drop embeddings for the one being re-indexed.
    ///
    /// One statement, and it propagates. `vec0` has no foreign keys, so a
    /// failure here leaves embeddings on chunk ids that `index_file` is about
    /// to delete and reuse — the caller then writes new chunks that inherit
    /// vectors describing the file's previous text. That is the exact
    /// corruption `orphan_counts().embeddings` exists to report, so producing
    /// it quietly is the worst possible outcome.
    fn delete_embeddings_for_file(&self, collection_id: i64, file_path: &str) -> Result<()> {
        self.conn.execute(
            "DELETE FROM vec_embeddings WHERE rowid IN \
             (SELECT c.id FROM chunks c JOIN files f ON f.id = c.file_id \
              WHERE f.collection_id = ?1 AND f.file_path = ?2)",
            params![collection_id, file_path],
        )?;
        Ok(())
    }

    /// Index a single file into its collection using an absolute stored path.
    pub fn index_file(&self, file_collection_id: i64, file_path: &str) -> Result<()> {
        let _scan_lock = Manifest::lock(self.db_path.with_extension("index-scan"))?;
        let path = std::path::Path::new(file_path).canonicalize()?;
        let root_path: String = self.conn.query_row(
            "SELECT root_path FROM collections WHERE id = ?1",
            [file_collection_id],
            |row| row.get(0),
        )?;
        let root = std::path::Path::new(&root_path).canonicalize()?;
        anyhow::ensure!(path.starts_with(&root), "File is outside collection root");
        if is_excluded(file_path) || is_excluded(&path.to_string_lossy()) {
            warn_sync_conflict(Path::new(file_path));
            if path != Path::new(file_path) {
                warn_sync_conflict(&path);
            }
            return Ok(());
        }
        let relative = path
            .strip_prefix(&root)?
            .to_string_lossy()
            .replace('\\', "/");
        let bytes = std::fs::read(&path)?;
        let content = std::str::from_utf8(&bytes)?;
        self.index_content(file_collection_id, &path, content, &bytes)?;
        let collection_name: String = self.conn.query_row(
            "SELECT name FROM collections WHERE id = ?1",
            [file_collection_id],
            |row| row.get(0),
        )?;
        let manifest = Manifest::load(Manifest::path_for_database(&self.db_path))?;
        let collection = manifest
            .collections
            .iter()
            .find(|c| c.name == collection_name)
            .context("Collection missing from manifest")?;
        let identities =
            crate::identity::IdentityStore::new(self.db_path.with_extension("identities.json"));
        let expected_revision = identities.manifest_revision()?;
        identities.reconcile_subtree(
            &collection.id,
            &relative,
            &[crate::identity::SourceInput {
                path: relative.clone(),
                content: bytes,
            }],
            &expected_revision,
        )?;
        Ok(())
    }
    fn index_content(
        &self,
        collection_id: i64,
        path: &std::path::Path,
        content: &str,
        bytes: &[u8],
    ) -> Result<()> {
        let mtime = std::fs::metadata(path)?
            .modified()?
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs() as i64;
        let stored_path = path.to_string_lossy();
        let revision = format!("{:x}", Sha256::digest(bytes));
        let unchanged: bool = self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM files f JOIN indexed_revisions r ON r.file_id = f.id AND r.collection_id = f.collection_id WHERE f.collection_id = ?1 AND f.file_path = ?2 AND f.mtime = ?3 AND r.revision = ?4)",
            params![collection_id, stored_path, mtime, revision],
            |row| row.get(0),
        )?;
        if unchanged {
            return Ok(());
        }
        let chunks = crate::chunker::chunk_file(content, &stored_path, mtime);
        let transaction = self.conn.unchecked_transaction()?;
        self.delete_embeddings_for_file(collection_id, &stored_path)?;
        self.conn.execute(
            "DELETE FROM files WHERE collection_id = ?1 AND file_path = ?2",
            params![collection_id, stored_path],
        )?;
        self.conn.execute("INSERT INTO files (collection_id, file_path, mtime, indexed_at, chunk_count) VALUES (?1, ?2, ?3, ?4, ?5)", params![collection_id, stored_path, mtime, Utc::now().timestamp(), chunks.len() as i64])?;
        let file_id = self.conn.last_insert_rowid();
        for chunk in &chunks {
            self.conn.execute(r#"INSERT INTO chunks (file_id, collection_id, date, date_source, section, start_line, end_line, content, status) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)"#, params![file_id, collection_id, chunk.date, chunk.date_source, chunk.section, chunk.start_line, chunk.end_line, chunk.content, chunk.status])?;
        }
        self.conn.execute(
            "INSERT INTO indexed_revisions (file_id, collection_id, revision) VALUES (?1, ?2, ?3)",
            params![file_id, collection_id, revision],
        )?;

        transaction.commit()?;
        Ok(())
    }

    /// Index rows commit before identity reconciliation; stale scans may error after chunks change.
    /// Do not cite search results from a failed indexing operation.
    pub fn index(&self, collection_id: i64, dir_path: &str) -> Result<()> {
        self.index_subtree(collection_id, dir_path, "")
    }

    /// Reconcile a complete collection-relative subtree and preserve identities outside it.
    pub fn index_subtree(&self, collection_id: i64, dir_path: &str, subtree: &str) -> Result<()> {
        let _scan_lock = Manifest::lock(self.db_path.with_extension("index-scan"))?;
        let collection_name: String = self.conn.query_row(
            "SELECT name FROM collections WHERE id = ?1",
            [collection_id],
            |row| row.get(0),
        )?;
        let manifest = Manifest::load(Manifest::path_for_database(&self.db_path))?;
        let collection = manifest
            .collections
            .iter()
            .find(|c| c.name == collection_name)
            .context("Collection missing from manifest")?;
        let collection_root = collection.root.canonicalize()?;
        let root = std::path::Path::new(dir_path).canonicalize()?;
        anyhow::ensure!(
            root.starts_with(&collection_root),
            "Index path is outside collection root"
        );
        let identities =
            crate::identity::IdentityStore::new(self.db_path.with_extension("identities.json"));
        let expected_revision = identities.manifest_revision()?;
        let scan = if subtree.is_empty() {
            root.clone()
        } else {
            let relative = std::path::Path::new(subtree);
            anyhow::ensure!(
                !relative.is_absolute()
                    && !relative.components().any(|c| matches!(
                        c,
                        std::path::Component::ParentDir
                            | std::path::Component::RootDir
                            | std::path::Component::Prefix(_)
                    )),
                "Subtree must be collection-relative"
            );
            collection_root.join(relative).canonicalize()?
        };
        anyhow::ensure!(
            scan.starts_with(&collection_root) && scan.is_dir(),
            "Subtree is outside collection root or unavailable"
        );
        let subtree = scan
            .strip_prefix(&collection_root)?
            .to_string_lossy()
            .replace('\\', "/")
            .trim_matches('/')
            .to_owned();
        let mut inputs = Vec::new();
        for entry in glob::glob(&format!("{}/**/*.md", scan.display()))? {
            let entry = entry?;
            if is_excluded(&entry.to_string_lossy()) {
                warn_sync_conflict(&entry);
                continue;
            }
            let path = entry.canonicalize()?;
            anyhow::ensure!(
                path.starts_with(&collection_root),
                "Indexed file is outside collection root"
            );
            if is_excluded(&path.to_string_lossy()) {
                warn_sync_conflict(&path);
                continue;
            }
            let relative = path
                .strip_prefix(&collection_root)?
                .to_string_lossy()
                .replace('\\', "/");
            let bytes = std::fs::read(&path)?;
            self.index_content(
                collection_id,
                &collection_root.join(&relative),
                std::str::from_utf8(&bytes)?,
                &bytes,
            )?;
            inputs.push(crate::identity::SourceInput {
                path: relative,
                content: bytes,
            });
        }
        let reconcile =
            identities.reconcile_subtree(&collection.id, &subtree, &inputs, &expected_revision);
        if reconcile.is_err() {
            for input in &inputs {
                self.conn.execute("DELETE FROM indexed_revisions WHERE file_id = (SELECT id FROM files WHERE collection_id = ?1 AND file_path = ?2)", params![collection_id, collection_root.join(&input.path).to_string_lossy()])?;
            }
        }
        reconcile?;
        self.prune_scanned_files(collection_id, &collection_root, &scan)?;
        Ok(())
    }

    fn prune_scanned_files(
        &self,
        collection_id: i64,
        _root: &std::path::Path,
        scan: &std::path::Path,
    ) -> Result<()> {
        let mut stmt = self
            .conn
            .prepare("SELECT file_path FROM files WHERE collection_id = ?1")?;
        let indexed: Vec<String> = stmt
            .query_map([collection_id], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        drop(stmt);
        let transaction = self.conn.unchecked_transaction()?;
        for path in indexed {
            let absolute = std::path::Path::new(&path);
            if !absolute.starts_with(scan) || absolute.exists() {
                continue;
            }
            self.delete_embeddings_for_file(collection_id, &path)?;
            self.conn.execute(
                "DELETE FROM files WHERE collection_id = ?1 AND file_path = ?2",
                params![collection_id, path],
            )?;
        }
        transaction.commit()?;
        Ok(())
    }

    pub fn search_result_identity(
        &self,
        hit: &SearchResult,
    ) -> Result<Option<crate::identity::SourceDocument>> {
        let (Some(collection), Some(revision)) = (&hit.collection_name, &hit.indexed_revision)
        else {
            return Ok(None);
        };
        Ok(self
            .document_identity(collection, &hit.file_path)?
            .filter(|doc| &doc.revision == revision))
    }

    pub fn document_identity(
        &self,
        collection_name: &str,
        file_path: &str,
    ) -> Result<Option<crate::identity::SourceDocument>> {
        let manifest = Manifest::load(Manifest::path_for_database(&self.db_path))?;
        let collection = manifest
            .collections
            .iter()
            .find(|c| c.name == collection_name)
            .context("Collection missing from manifest")?;
        let path = std::path::Path::new(file_path);
        let relative = if path.is_absolute() {
            let root = collection
                .root
                .canonicalize()
                .unwrap_or_else(|_| collection.root.clone());
            match path.strip_prefix(&root) {
                Ok(relative) => relative.to_string_lossy().replace('\\', "/"),
                Err(_) => self.conn.query_row("SELECT file_path FROM files WHERE collection_id = (SELECT id FROM collections WHERE name = ?1) AND file_path = ?2", params![collection_name, file_path], |row| row.get(0))?,
            }
        } else {
            path.to_string_lossy().replace('\\', "/")
        };
        let identities =
            crate::identity::IdentityStore::new(self.db_path.with_extension("identities.json"));
        let document = identities
            .documents(&collection.id)?
            .into_iter()
            .find(|doc| doc.path == relative);
        let Some(document) = document else {
            return Ok(None);
        };
        let indexed_path = collection
            .root
            .join(&relative)
            .to_string_lossy()
            .into_owned();
        let stored_revision: Option<String> = self.conn.query_row(
            "SELECT r.revision FROM indexed_revisions r JOIN files f ON f.id = r.file_id \
             WHERE f.collection_id = (SELECT id FROM collections WHERE name = ?1) AND f.file_path = ?2",
            params![collection_name, indexed_path],
            |row| row.get(0),
        ).optional()?;
        let current_revision =
            crate::evidence::read_note_bytes(&collection.root, Path::new(&relative))
                .ok()
                .map(|bytes| format!("{:x}", Sha256::digest(bytes)));
        if stored_revision.as_deref() != Some(document.revision.as_str())
            || current_revision.as_deref() != Some(document.revision.as_str())
        {
            return Ok(None);
        }
        Ok(Some(document))
    }

    // ── Collection CRUD ───────────────────────────────────────────────────

    /// A new collection starts with no half-life and no description;
    /// `recall collection half-life` and `recall collection describe` are the
    /// only writers of those two columns.
    pub fn create_collection(&self, name: &str, root_path: &str) -> Result<Collection> {
        self.mutate_manifest(|manifest| {
            anyhow::ensure!(
                !manifest.collections.iter().any(|c| c.name == name),
                "Collection already exists: {name}"
            );
            manifest.collections.push(ManifestCollection {
                id: Manifest::id_for(name, std::path::Path::new(root_path)),
                name: name.to_owned(),
                root: PathBuf::from(root_path),
                description: None,
                half_life_days: None,
            });
            Ok(())
        })?;
        self.get_collection(name)?
            .context("Collection missing after manifest projection")
    }

    pub fn list_collections(&self) -> Result<Vec<Collection>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, name, root_path, description, half_life_days, created_at \
             FROM collections ORDER BY name",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(Collection {
                id: row.get(0)?,
                name: row.get(1)?,
                root_path: row.get(2)?,
                description: row.get(3)?,
                half_life_days: row.get(4)?,
                created_at: row.get(5)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub fn get_collection(&self, name: &str) -> Result<Option<Collection>> {
        let result = self.conn.query_row(
            "SELECT id, name, root_path, description, half_life_days, created_at \
             FROM collections WHERE name = ?1",
            params![name],
            |row| {
                Ok(Collection {
                    id: row.get(0)?,
                    name: row.get(1)?,
                    root_path: row.get(2)?,
                    description: row.get(3)?,
                    half_life_days: row.get(4)?,
                    created_at: row.get(5)?,
                })
            },
        );
        match result {
            Ok(c) => Ok(Some(c)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Set or clear a collection's description. Returns false if no
    /// collection by that name exists.
    pub fn set_collection_description(
        &self,
        name: &str,
        description: Option<&str>,
    ) -> Result<bool> {
        self.mutate_manifest(|manifest| {
            let Some(collection) = manifest.collections.iter_mut().find(|c| c.name == name) else {
                return Ok(false);
            };
            collection.description = description.map(str::to_owned);
            Ok(true)
        })
    }

    /// Set or clear a collection's recency half-life (days). `None` clears it,
    /// so the collection falls back to `search::DEFAULT_HALF_LIFE_DAYS`.
    /// Returns false if no collection by that name exists.
    pub fn set_collection_half_life(
        &self,
        name: &str,
        half_life_days: Option<f64>,
    ) -> Result<bool> {
        self.mutate_manifest(|manifest| {
            let Some(collection) = manifest.collections.iter_mut().find(|c| c.name == name) else {
                return Ok(false);
            };
            collection.half_life_days = half_life_days;
            Ok(true)
        })
    }

    /// Remove a collection by name. Cascades to files and chunks; also drops
    /// embeddings (vec0 has no FK CASCADE).
    pub fn remove_collection(&self, name: &str) -> Result<bool> {
        self.mutate_manifest(|manifest| {
            let Some(collection) = manifest.collections.iter().find(|c| c.name == name) else {
                return Ok(false);
            };
            let id = collection.id.clone();
            manifest.remove(&id);
            Ok(true)
        })
    }

    /// Best-effort collection lookup by file path: returns the collection
    /// whose `root_path` is a prefix of `file_path`. Used by the watcher.
    pub fn collection_for_path(&self, file_path: &str) -> Result<Option<Collection>> {
        let collections = self.list_collections()?;
        // Pick the longest matching root_path (most specific).
        let mut best: Option<Collection> = None;
        for c in collections {
            if !c.root_path.is_empty()
                && file_path.starts_with(&c.root_path)
                && best
                    .as_ref()
                    .map(|b| c.root_path.len() > b.root_path.len())
                    .unwrap_or(true)
            {
                best = Some(c);
            }
        }
        Ok(best)
    }

    // ── Maintenance ───────────────────────────────────────────────────────

    /// `PRAGMA integrity_check` — returns "ok" on a healthy DB.
    pub fn integrity_check(&self) -> Result<String> {
        let result: String = self
            .conn
            .query_row("PRAGMA integrity_check", [], |row| row.get(0))?;
        Ok(result)
    }

    /// Counts of rows that should not exist if FK constraints held: chunks
    /// pointing to a missing file, files pointing to a missing collection,
    /// and embeddings pointing to a missing chunk.
    pub fn orphan_counts(&self) -> Result<OrphanCounts> {
        let chunks: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM chunks WHERE file_id NOT IN (SELECT id FROM files)",
            [],
            |row| row.get(0),
        )?;
        let files: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM files WHERE collection_id NOT IN (SELECT id FROM collections)",
            [],
            |row| row.get(0),
        )?;
        let embeddings: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM vec_embeddings WHERE rowid NOT IN (SELECT id FROM chunks)",
            [],
            |row| row.get(0),
        )?;
        Ok(OrphanCounts {
            chunks,
            files,
            embeddings,
        })
    }

    pub fn vacuum(&self) -> Result<()> {
        self.conn.execute_batch("VACUUM;")?;
        Ok(())
    }

    /// Drop and rebuild the FTS5 index from `chunks`.
    pub fn rebuild_fts(&self) -> Result<()> {
        self.conn
            .execute_batch("INSERT INTO fts_chunks(fts_chunks) VALUES('rebuild');")?;
        Ok(())
    }
}

/// Counts of rows that violate referential integrity. Always non-negative;
/// any non-zero value means the DB needs cleanup (or there's a code bug).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrphanCounts {
    pub chunks: i64,
    pub files: i64,
    pub embeddings: i64,
}

/// Append the [`SearchOptions`] predicates to a partially built `WHERE`
/// clause and push their bound values onto `params`. The caller's query must
/// already alias `chunks` as `c` and `files` as `f`, and must bind its own
/// parameters in the same textual order — placeholders are positional.
///
/// Shared by every retrieval path (BM25 rows, BM25 candidate IDs, vector
/// candidate IDs) so a filter cannot apply in one mode and silently vanish in
/// another.
fn append_filters(
    sql: &mut String,
    options: &SearchOptions,
    params: &mut Vec<Box<dyn rusqlite::ToSql>>,
) {
    match options.view {
        NoteView::All => {},
        NoteView::Current => sql.push_str(" AND COALESCE(lower(trim(c.status)), '') NOT IN ('superseded', 'withdrawn', 'retracted', 'expired', 'archived', 'draft')"),
        NoteView::History => sql.push_str(" AND lower(trim(c.status)) IN ('superseded', 'withdrawn', 'retracted', 'expired', 'archived', 'draft')"),
    }
    if let Some(after) = &options.after {
        sql.push_str(" AND c.date >= ?");
        params.push(Box::new(after.clone()));
    }
    if let Some(before) = &options.before {
        sql.push_str(" AND c.date <= ?");
        params.push(Box::new(before.clone()));
    }
    if let Some(cid) = options.collection_id {
        sql.push_str(" AND c.collection_id = ?");
        params.push(Box::new(cid));
    }
    if let Some(ids) = &options.allowed_collection_ids {
        if ids.is_empty() {
            sql.push_str(" AND 0");
        } else {
            sql.push_str(" AND c.collection_id IN (");
            sql.push_str(&vec!["?"; ids.len()].join(","));
            sql.push(')');
            params.extend(
                ids.iter()
                    .map(|id| Box::new(*id) as Box<dyn rusqlite::ToSql>),
            );
        }
    }
}

/// Sanitize a free-text query into something FTS5 will accept as a MATCH
/// expression. Drops FTS5 operators (`?`, `:`, `"`, parentheses, etc.) so
/// natural-language queries from users / classifiers don't blow up with
/// `fts5: syntax error`. Tokens are rejoined with spaces — FTS5 treats
/// multiple unquoted tokens as an implicit AND-of-OR over its tokenizer.
///
/// The hyphen is dropped too, which is less obvious. FTS5 reads `a-b` as
/// the column filter `a` applied to `-b` and fails the whole query with
/// `no such column: b`, so any hyphenated term ("half-life",
/// "bge-small-en") aborted the search instead of matching. Splitting on
/// the hyphen also matches how unicode61 tokenized the document text in the
/// first place, so the two terms are exactly what is in the index.
fn sanitize_fts_query(query: &str) -> String {
    let cleaned: String = query
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '_' || c.is_whitespace() {
                c
            } else {
                ' '
            }
        })
        .collect();
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A store plus an indexed two-file vault: one note dated 2020, one dated
    /// 2026, both matching the same query. Every chunk gets the same
    /// embedding, so the vector list is decided by the KNN tie-break, not by
    /// content — these tests are about filtering, not about ranking.
    fn indexed_store() -> (tempfile::TempDir, Store, Vec<f32>) {
        let dir = tempfile::tempdir().unwrap();
        let vault = dir.path().join("vault");
        std::fs::create_dir_all(&vault).unwrap();
        std::fs::write(vault.join("2020-01-02.md"), "# Old\n\nquokka zebra\n").unwrap();
        std::fs::write(vault.join("2026-01-02.md"), "# New\n\nquokka zebra\n").unwrap();

        let store = Store::open_at(dir.path().join("memory.sqlite")).unwrap();
        let root = vault.to_string_lossy().to_string();
        let collection = store.create_collection("t", &root).unwrap();
        store.index(collection.id, &root).unwrap();

        let embedding = vec![0.1f32; crate::embedder::EMBEDDING_DIM];
        for (chunk_id, content, generation) in store.get_chunks_without_embeddings(None).unwrap() {
            store
                .store_embedding(chunk_id, &content, &generation, &embedding)
                .unwrap();
        }
        (dir, store, embedding)
    }

    fn hybrid_paths(store: &Store, embedding: &[f32], options: &SearchOptions) -> Vec<String> {
        store
            .search_hybrid_traced("quokka zebra", embedding, 10, options)
            .unwrap()
            .into_iter()
            .map(|(r, _)| r.file_path)
            .collect()
    }

    /// The fingerprint is the only compatibility mechanism, so this is the
    /// whole upgrade story: a database built by different code is rebuilt, not
    /// migrated and not refused. Collections are the user's own configuration
    /// and survive it.
    /// One list, so the indexer, the linter, and the watcher cannot disagree
    /// about what a note is. The watcher used to substring-match `"Templates/"`
    /// against the whole path, which is not what someone writing that pattern
    /// means.
    #[test]
    fn exclusion_is_one_case_insensitive_glob_list() {
        assert!(is_excluded("/v/Templates/daily.md"));
        assert!(is_excluded("/v/templates/nested/daily.md"));
        assert!(is_excluded("/v/.obsidian/workspace.json"));
        assert!(is_excluded("/v/attachments/img.png"));
        assert!(is_excluded("/v/notes/a.sync-conflict-20260101-ABCDEF.md"));

        assert!(!is_excluded("/v/notes/a.md"));
        assert!(!is_excluded("/v/NotTemplatesReally/a.md"));
    }

    #[test]
    fn a_stale_index_fingerprint_drops_the_index_and_keeps_collections() {
        let (dir, store, _) = indexed_store();
        assert!(store.get_stats().unwrap().chunk_count > 0);

        store
            .conn
            .execute(
                "INSERT OR REPLACE INTO config (key, value) VALUES (?1, ?2)",
                params![FINGERPRINT_KEY, "schema=0;chunker=0;embedding=ancient"],
            )
            .unwrap();
        drop(store);

        let reopened = Store::open_at(dir.path().join("memory.sqlite")).unwrap();
        let stats = reopened.get_stats().unwrap();
        assert_eq!(stats.chunk_count, 0);
        assert_eq!(stats.file_count, 0);
        assert_eq!(reopened.get_embedding_stats().unwrap().0, 0);
        assert_eq!(reopened.list_collections().unwrap().len(), 1);
    }

    #[test]
    fn embedding_from_before_rebuild_cannot_attach_to_reused_chunk() {
        let (dir, store, embedding) = indexed_store();
        store
            .conn
            .execute("DELETE FROM vec_embeddings", [])
            .unwrap();
        let pending = store.get_chunks_without_embeddings(None).unwrap();
        let (id, content, generation) = &pending[0];
        store
            .conn
            .execute(
                "UPDATE config SET value = 'old' WHERE key = ?1",
                [FINGERPRINT_KEY],
            )
            .unwrap();
        let rebuilt = Store::open_at(dir.path().join("memory.sqlite")).unwrap();
        let collection = rebuilt.list_collections().unwrap().remove(0);
        rebuilt.index(collection.id, &collection.root_path).unwrap();
        assert!(!store
            .store_embedding(*id, content, generation, &embedding)
            .unwrap());
        assert_eq!(rebuilt.get_embedding_stats().unwrap().0, 0);
    }

    /// A broken database must not read as an empty one. Both stat calls used
    /// to `.unwrap_or(0)` their counts, so a corrupt index reported "0 files,
    /// 0 chunks, no embeddings" — byte for byte what a fresh install reports.
    /// `run_retrieval` then blamed the missing embeddings and quietly degraded
    /// every search to BM25.
    #[test]
    fn a_broken_database_errors_instead_of_reporting_an_empty_index() {
        let (_dir, store, _) = indexed_store();
        assert!(store.get_stats().unwrap().chunk_count > 0);

        store.conn.execute_batch("DROP TABLE chunks;").unwrap();

        assert!(store.get_stats().is_err());
        assert!(store.get_embedding_stats().is_err());
    }

    /// Hydration must propagate a database error rather than drop the hit.
    /// Dropping `collections.description` breaks only `get_chunk_by_id` — the
    /// ranking queries do not read it — so this reproduces the exact shape of
    /// the bug: ranked chunk ids that cannot be turned into results. The old
    /// `if let Ok(Some(..))` returned `Ok(vec![])` here, which the caller
    /// renders as "no matches in your vault".
    #[test]
    fn a_hydration_error_fails_the_search_instead_of_shortening_it() {
        let (_dir, store, embedding) = indexed_store();
        assert_eq!(
            hybrid_paths(&store, &embedding, &SearchOptions::default()).len(),
            2
        );

        store
            .conn
            .execute_batch("ALTER TABLE collections DROP COLUMN description;")
            .unwrap();

        assert!(store
            .search_hybrid_traced("quokka zebra", &embedding, 10, &SearchOptions::default())
            .is_err());
    }

    /// Re-indexing a file must take its embeddings with it, and must say so
    /// when it cannot. `index_file` deletes the file's chunks and inserts new
    /// ones, and SQLite hands the freed rowids straight back out — so a
    /// vector that survives the delete reattaches to a different chunk's text.
    /// `vec0` has no foreign keys, so nothing downstream catches that.
    ///
    /// Dropping `vec_embeddings` stands in for any failure of the delete: the
    /// swallowed `.ok()` let `index_file` report success and write the corrupt
    /// state anyway.
    #[test]
    fn a_failed_embedding_delete_fails_the_re_index() {
        let (dir, store, _) = indexed_store();
        let collection_id = store.list_collections().unwrap()[0].id;
        let note = dir.path().join("vault").join("2026-01-02.md");
        let note = note.to_string_lossy().to_string();

        std::fs::write(&note, "# New\n\nquokka zebra\n\n## Extra\n\nmore text\n").unwrap();
        store.index_file(collection_id, &note).unwrap();
        assert_eq!(store.orphan_counts().unwrap().embeddings, 0);

        store
            .conn
            .execute_batch("DROP TABLE vec_embeddings;")
            .unwrap();
        std::fs::write(&note, "# Changed\n\nreplacement text\n").unwrap();
        assert!(store.index_file(collection_id, &note).is_err());
        let content: String = store.conn.query_row(
            "SELECT ch.content FROM chunks ch JOIN files f ON f.id = ch.file_id WHERE f.collection_id = ?1 AND f.file_path = ?2 AND ch.content LIKE '%quokka zebra%'",
            params![collection_id, note],
            |row| row.get(0),
        ).unwrap();
        assert!(content.contains("quokka zebra"));
    }

    #[test]
    fn hybrid_search_honors_the_after_filter() {
        let (_dir, store, embedding) = indexed_store();

        let all = hybrid_paths(&store, &embedding, &SearchOptions::default());
        assert!(all.iter().any(|p| p.ends_with("2020-01-02.md")));
        assert!(all.iter().any(|p| p.ends_with("2026-01-02.md")));

        let recent = hybrid_paths(
            &store,
            &embedding,
            &SearchOptions {
                after: Some("2025-01-01".to_string()),
                ..Default::default()
            },
        );
        assert!(!recent.is_empty());
        assert!(recent.iter().all(|p| p.ends_with("2026-01-02.md")));
    }

    /// `before` alone must bound the vector path too. It once did not: the
    /// prune ran behind an "is anything filtered?" check that had never been
    /// taught about `before`, so a `before`-only search returned unbounded
    /// KNN candidates. The check is gone; this pins the behaviour.
    #[test]
    fn hybrid_search_honors_a_lone_before_filter() {
        let (_dir, store, embedding) = indexed_store();

        let old = hybrid_paths(
            &store,
            &embedding,
            &SearchOptions {
                before: Some("2025-01-01".to_string()),
                ..Default::default()
            },
        );
        assert!(!old.is_empty());
        assert!(old.iter().all(|p| p.ends_with("2020-01-02.md")));
    }

    #[test]
    fn sanitize_splits_hyphenated_terms() {
        // FTS5 read `bge-small-en` as a column filter and aborted the
        // query with `no such column: small`.
        assert_eq!(
            sanitize_fts_query("bge-small-en"),
            "bge small en".to_string()
        );
        assert_eq!(sanitize_fts_query("half-life decay"), "half life decay");
    }

    #[test]
    fn sanitize_drops_fts5_operators_but_keeps_words() {
        assert_eq!(
            sanitize_fts_query("how does \"RRF\" work?"),
            "how does RRF work"
        );
        assert_eq!(sanitize_fts_query("section: Coffee"), "section Coffee");
        assert_eq!(sanitize_fts_query("snake_case stays"), "snake_case stays");
    }

    #[test]
    fn a_hyphenated_query_returns_results_instead_of_erroring() {
        let (_dir, store, _embedding) = indexed_store();
        let results = store
            .search_fts_filtered("quokka-zebra", 5, &SearchOptions::default())
            .expect("hyphenated query must not error");
        assert_eq!(results.len(), 2);
    }
    #[test]
    fn vector_filter_finds_authorized_candidates_past_knn_cap() {
        let (_dir, store, embedding) = indexed_store();
        let unauthorized = store.create_collection("unrelated", "/unrelated").unwrap();
        for index in 0..4100 {
            let path = format!("/unrelated/{index}.md");
            store.conn.execute(
                "INSERT INTO files (collection_id, file_path, mtime, indexed_at, chunk_count) VALUES (?1, ?2, 0, 0, 1)",
                params![unauthorized.id, path],
            ).unwrap();
            let file_id = store.conn.last_insert_rowid();
            store.conn.execute(
                "INSERT INTO chunks (file_id, collection_id, content, start_line, end_line) VALUES (?1, ?2, 'unrelated', 1, 1)",
                params![file_id, unauthorized.id],
            ).unwrap();
            let chunk_id = store.conn.last_insert_rowid();
            let generation: String = store
                .conn
                .query_row(
                    "SELECT value FROM config WHERE key = 'embedding_generation'",
                    [],
                    |row| row.get(0),
                )
                .unwrap();
            store
                .store_embedding(chunk_id, "unrelated", &generation, &embedding)
                .unwrap();
        }

        let allowed_id = store.list_collections().unwrap()[0].id;
        let ids = store
            .search_vector_chunk_ids(
                &embedding,
                10,
                &SearchOptions {
                    allowed_collection_ids: Some(vec![allowed_id]),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(ids.len(), 2);
        assert!(ids.iter().all(|id| store
            .conn
            .query_row(
                "SELECT collection_id = ?1 FROM chunks WHERE id = ?2",
                params![allowed_id, id],
                |row| row.get::<_, bool>(0),
            )
            .unwrap()));
    }
    #[test]
    fn index_uses_relative_paths_and_reconciles_subtrees() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("vault");
        std::fs::create_dir_all(root.join("a")).unwrap();
        std::fs::create_dir_all(root.join("b")).unwrap();
        std::fs::write(root.join("a/note.md"), "# A\n\nquokka\n").unwrap();
        std::fs::write(root.join("b/note.md"), "# B\n\nzebra\n").unwrap();
        let store = Store::open_at(dir.path().join("memory.sqlite")).unwrap();
        let collection = store
            .create_collection("test", root.to_str().unwrap())
            .unwrap();
        store.index(collection.id, root.to_str().unwrap()).unwrap();
        let paths: Vec<String> = store
            .conn
            .prepare("SELECT file_path FROM files ORDER BY file_path")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        assert_eq!(
            paths,
            [
                root.join("a/note.md").to_string_lossy(),
                root.join("b/note.md").to_string_lossy()
            ]
        );
        std::fs::write(root.join("a/note.md"), "# Changed\n\nmoose\n").unwrap();
        store
            .index_subtree(collection.id, root.to_str().unwrap(), "a")
            .unwrap();
        assert!(store
            .document_identity("test", root.join("a/note.md").to_str().unwrap())
            .unwrap()
            .is_some());
        assert!(store
            .document_identity("test", root.join("b/note.md").to_str().unwrap())
            .unwrap()
            .is_some());
    }

    #[test]
    fn document_identity_requires_matching_indexed_revision() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("vault");
        std::fs::create_dir_all(&root).unwrap();
        let note = root.join("note.md");
        std::fs::write(&note, "# Before\n").unwrap();
        let store = Store::open_at(dir.path().join("memory.sqlite")).unwrap();
        let collection = store
            .create_collection("test", root.to_str().unwrap())
            .unwrap();
        store.index(collection.id, root.to_str().unwrap()).unwrap();
        let path = note.to_str().unwrap();
        assert!(store.document_identity("test", path).unwrap().is_some());
        let original = store
            .search_fts_filtered("Before", 1, &SearchOptions::default())
            .unwrap();
        let original = &original[0];
        assert!(store.search_result_identity(original).unwrap().is_some());

        std::fs::write(&note, "# After\n").unwrap();
        assert!(store.document_identity("test", path).unwrap().is_none());

        store.index(collection.id, root.to_str().unwrap()).unwrap();
        assert!(store.document_identity("test", path).unwrap().is_some());
        assert!(original.content.contains("Before"));
        assert!(store.search_result_identity(original).unwrap().is_none());
        let updated = store
            .search_fts_filtered("After", 1, &SearchOptions::default())
            .unwrap();
        assert!(store.search_result_identity(&updated[0]).unwrap().is_some());

        store
            .conn
            .execute("DELETE FROM indexed_revisions", [])
            .unwrap();
        assert!(store.document_identity("test", path).unwrap().is_none());
    }

    #[cfg(unix)]
    #[test]
    fn document_identity_requires_a_directly_readable_note() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("vault");
        std::fs::create_dir(&root).unwrap();
        let note = root.join("note.md");
        std::fs::write(&note, "# Indexed\n").unwrap();
        let store = Store::open_at(dir.path().join("memory.sqlite")).unwrap();
        let collection = store
            .create_collection("test", root.to_str().unwrap())
            .unwrap();
        store.index(collection.id, root.to_str().unwrap()).unwrap();
        let path = note.to_str().unwrap();
        assert!(store.document_identity("test", path).unwrap().is_some());
        std::fs::rename(&note, root.join("renamed.md")).unwrap();
        std::os::unix::fs::symlink("renamed.md", &note).unwrap();
        assert!(store.document_identity("test", path).unwrap().is_none());
    }

    #[test]
    fn index_rejects_subtrees_and_files_outside_root() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("vault");
        std::fs::create_dir_all(&root).unwrap();
        let outside = dir.path().join("outside.md");
        std::fs::write(&outside, "outside").unwrap();
        let store = Store::open_at(dir.path().join("memory.sqlite")).unwrap();
        let collection = store
            .create_collection("test", root.to_str().unwrap())
            .unwrap();
        assert!(store
            .index_subtree(collection.id, root.to_str().unwrap(), "../")
            .is_err());
        assert!(store
            .index_file(collection.id, outside.to_str().unwrap())
            .is_err());
    }
}
