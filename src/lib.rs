pub mod adapters;
pub mod archive;
pub mod archive_export;
pub mod ast;
pub mod auth;
pub mod capture;
pub mod chunker;
pub mod collector;
pub mod contracts;
pub mod dream;
pub mod dream_provider;
pub mod embedder;
pub mod event_search;
pub mod evidence;
pub mod frontmatter;
pub mod harness_import;
pub mod http;
pub mod identity;
pub mod ingest;
pub mod intent;
pub mod lint;
pub mod manifest;
pub mod mcp;
pub mod memory;
pub mod reranker;
pub mod search;
pub mod session_discovery;
pub mod source_checkpoint;
pub mod store;
pub mod watcher;

/// Expand a leading `~/` to the home directory.
pub fn expand_home(path: &str) -> String {
    if let Some(rest) = path.strip_prefix("~/") {
        if let Some(home) = dirs::home_dir() {
            return home.join(rest).to_string_lossy().to_string();
        }
    }
    path.to_string()
}
