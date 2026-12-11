use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const FORMAT_VERSION: u32 = 1;
static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Collection {
    pub id: String,
    pub name: String,
    pub root: PathBuf,
    pub description: Option<String>,
    pub half_life_days: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Manifest {
    version: u32,
    pub collections: Vec<Collection>,
}

// Platform file locks coordinate independently running recall processes.
#[cfg(unix)]
fn lock_file(file: &File) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn flock(fd: i32, operation: i32) -> i32;
    }
    if unsafe { flock(file.as_raw_fd(), 2) } == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(windows)]
fn lock_file(file: &File) -> io::Result<()> {
    use std::os::windows::io::AsRawHandle;
    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        event: *mut std::ffi::c_void,
    }
    #[link(name = "Kernel32")]
    unsafe extern "system" {
        fn LockFileEx(
            file: *mut std::ffi::c_void,
            flags: u32,
            reserved: u32,
            low: u32,
            high: u32,
            overlapped: *mut Overlapped,
        ) -> i32;
    }
    let mut overlapped = Overlapped {
        internal: 0,
        internal_high: 0,
        offset: 0,
        offset_high: 0,
        event: std::ptr::null_mut(),
    };
    if unsafe { LockFileEx(file.as_raw_handle().cast(), 2, 0, 1, 0, &mut overlapped) } != 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(not(any(unix, windows)))]
fn lock_file(_file: &File) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "manifest locking is unsupported on this platform",
    ))
}

#[cfg(unix)]
fn unlock_file(file: &File) {
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn flock(fd: i32, operation: i32) -> i32;
    }
    let _ = unsafe { flock(file.as_raw_fd(), 8) };
}

#[cfg(windows)]
fn unlock_file(file: &File) {
    use std::os::windows::io::AsRawHandle;
    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        event: *mut std::ffi::c_void,
    }
    #[link(name = "Kernel32")]
    unsafe extern "system" {
        fn UnlockFileEx(
            file: *mut std::ffi::c_void,
            reserved: u32,
            low: u32,
            high: u32,
            overlapped: *mut Overlapped,
        ) -> i32;
    }
    let mut overlapped = Overlapped {
        internal: 0,
        internal_high: 0,
        offset: 0,
        offset_high: 0,
        event: std::ptr::null_mut(),
    };
    let _ = unsafe { UnlockFileEx(file.as_raw_handle().cast(), 0, 1, 0, &mut overlapped) };
}

#[cfg(not(any(unix, windows)))]
fn unlock_file(_file: &File) {}

pub struct ManifestLock(File);
impl Drop for ManifestLock {
    fn drop(&mut self) {
        unlock_file(&self.0);
    }
}

impl Manifest {
    pub fn path_for_database(db_path: impl AsRef<Path>) -> PathBuf {
        let mut path = db_path.as_ref().as_os_str().to_os_string();
        path.push(".manifest.json");
        PathBuf::from(path)
    }
    pub fn lock(path: impl AsRef<Path>) -> io::Result<ManifestLock> {
        let mut lock_path = path.as_ref().as_os_str().to_os_string();
        lock_path.push(".lock");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(lock_path)?;
        lock_file(&file)?;
        Ok(ManifestLock(file))
    }
    pub fn id_for(_name: &str, _root: &Path) -> String {
        use std::time::{SystemTime, UNIX_EPOCH};
        let time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        format!(
            "collection-{}-{time:x}-{:x}",
            std::process::id(),
            NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed)
        )
    }

    pub fn new(collections: Vec<Collection>) -> io::Result<Self> {
        let manifest = Self {
            version: FORMAT_VERSION,
            collections,
        };
        manifest.validate()?;
        Ok(manifest)
    }
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        let manifest: Self = serde_json::from_slice(&bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        manifest.validate()?;
        Ok(manifest)
    }
    pub fn load_or_empty(path: impl AsRef<Path>) -> io::Result<Self> {
        match Self::load(path) {
            Ok(manifest) => Ok(manifest),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Self::new(Vec::new()),
            Err(error) => Err(error),
        }
    }
    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        self.validate()?;
        let path = path.as_ref();
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let name = path.file_name().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "manifest path has no filename")
        })?;
        let mut temp = None;
        for _ in 0..100 {
            let candidate = parent.join(format!(
                ".{}.{}.{}.tmp",
                name.to_string_lossy(),
                std::process::id(),
                NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed)
            ));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(file) => {
                    temp = Some((candidate, file));
                    break;
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
        let (temp_path, mut file) = temp.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::AlreadyExists,
                "could not allocate manifest temp file",
            )
        })?;
        let result = (|| {
            let bytes = serde_json::to_vec_pretty(self)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            file.write_all(&bytes)?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            drop(file);
            fs::rename(&temp_path, path)?;
            OpenOptions::new().read(true).open(parent)?.sync_all()?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(temp_path);
        }
        result
    }
    pub(crate) fn save_atomic_bytes(path: impl AsRef<Path>, bytes: &[u8]) -> io::Result<()> {
        let path = path.as_ref();
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let name = path.file_name().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "manifest path has no filename")
        })?;
        let mut temp = None;
        for _ in 0..100 {
            let candidate = parent.join(format!(
                ".{}.{}.{}.tmp",
                name.to_string_lossy(),
                std::process::id(),
                NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed)
            ));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(file) => {
                    temp = Some((candidate, file));
                    break;
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
        let (temp_path, mut file) = temp.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::AlreadyExists,
                "could not allocate manifest temp file",
            )
        })?;
        let result = (|| {
            file.write_all(bytes)?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            drop(file);
            fs::rename(&temp_path, path)?;
            OpenOptions::new().read(true).open(parent)?.sync_all()
        })();
        if result.is_err() {
            let _ = fs::remove_file(temp_path);
        }
        result
    }
    pub fn upsert(&mut self, collection: Collection) -> io::Result<()> {
        let previous = self.collections.clone();
        self.collections
            .retain(|item| item.id != collection.id && item.name != collection.name);
        self.collections.push(collection);
        if let Err(error) = self.validate() {
            self.collections = previous;
            return Err(error);
        }
        Ok(())
    }
    pub fn remove(&mut self, id: &str) {
        self.collections.retain(|item| item.id != id);
    }
    fn validate(&self) -> io::Result<()> {
        if self.version != FORMAT_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported manifest version {}", self.version),
            ));
        }
        let mut ids = HashSet::new();
        let mut names = HashSet::new();
        for collection in &self.collections {
            if collection.id.trim().is_empty() || collection.name.trim().is_empty() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "collection ID and name must not be empty",
                ));
            }
            if !ids.insert(collection.id.as_str()) || !names.insert(collection.name.as_str()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "collection IDs and names must be unique",
                ));
            }
            if collection
                .half_life_days
                .is_some_and(|days| !days.is_finite() || days <= 0.0)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "half-life must be finite and positive",
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Collection, Manifest};
    use std::path::PathBuf;

    #[test]
    fn saved_manifest_restores_collection_identity_and_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("memory.sqlite.manifest.json");
        let collection = Collection {
            id: "stable-id".to_owned(),
            name: "notes".to_owned(),
            root: PathBuf::from("/sandbox/vault"),
            description: Some("Durable description".to_owned()),
            half_life_days: Some(12.75),
        };
        Manifest::new(vec![collection.clone()])
            .unwrap()
            .save(&path)
            .unwrap();

        let restored = Manifest::load(&path).unwrap();
        assert_eq!(restored.collections, vec![collection]);
    }
}
