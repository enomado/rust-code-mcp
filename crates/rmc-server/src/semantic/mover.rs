//! Moving an item into another module and renaming a workspace crate, on the
//! project's own analysis — the edit computed by rust-analyzer's
//! `Analysis::move_item_to_module` / `Analysis::rename_crate`, the files written
//! here.
//!
//! # Why in the daemon
//!
//! The same moves used to be served by a separate rust-analyzer language
//! server kept resident for them: a second full analysis of a workspace the
//! daemon already holds, without the daemon's memory measures (texts out of the
//! heap, evicted memos dropped whole), 10–18 GB on a large workspace. The
//! analysis API is the same one `rename_symbol` uses; nothing here needs a
//! change to rust-analyzer.
//!
//! # What an edit is
//!
//! [`MoveEdit`]: for every file the change touches, the text rust-analyzer
//! computed the edit against (`before`, the database's text — not a read of the
//! disk) and the text after it. The edit is applied by byte offset on that very
//! text, so there is no column arithmetic at all: no LSP UTF-16 columns, which
//! is where a language-server client splitting a line holding an emoji fused
//! lines together.
//!
//! # Writing: all or nothing, and seen before the next query
//!
//! [`write_all`] refuses unless every file on disk is still exactly `before` —
//! an edit computed on text since changed would land at shifted offsets and
//! splice the file into garbage. Then each file is staged beside itself and
//! renamed over. The caller then has the project take the written texts in
//! (`SemanticService::take_in_written`) before answering: a batch of moves
//! where the next is computed against the text as it was before the last one
//! is exactly how fourteen moves into one file once produced an unusable file.
//!
//! # What it does not do
//!
//! No file is created, moved or deleted: rust-analyzer clears the file-system
//! part of both changes, and one that has any is refused. Manifests, the
//! package directory and the lock file of a crate rename are the caller's.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use ra_ap_ide::{Analysis, InsertUseConfig, SourceChange};
use ra_ap_ide_db::imports::insert_use::{ImportGranularity, PrefixKind};
use ra_ap_vfs::Vfs;

/// What the mover is asked to do. Both ends are named by path, as `use`
/// spells them — there is no cursor.
#[derive(Debug, Clone)]
pub(crate) enum MoverRequest {
    /// Move `item` (`krate::a::foo`) into the existing module `destination`
    /// (`krate::b`).
    MoveItem { item: String, destination: String },
    /// Rename the workspace crate whose lib target is `crate_name` to
    /// `new_name`, in `.rs` files only.
    RenameCrate { crate_name: String, new_name: String },
}

impl MoverRequest {
    /// For logs and error text.
    pub(crate) fn describe(&self) -> String {
        match self {
            MoverRequest::MoveItem { item, destination } => {
                format!("move `{item}` into `{destination}`")
            }
            MoverRequest::RenameCrate {
                crate_name,
                new_name,
            } => format!("rename crate `{crate_name}` to `{new_name}`"),
        }
    }
}

/// One file of an edit.
#[derive(Debug, Clone)]
pub(crate) struct FileRewrite {
    pub path: PathBuf,
    /// The text the edit was computed against: the database's.
    pub before: String,
    pub after: String,
    /// The text edits rust-analyzer made in this file, in order — what a
    /// preview shows.
    pub changes: Vec<TextChange>,
}

/// One text edit of a file: at 1-based `line` of `before`, `deleted` became
/// `inserted`.
#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct TextChange {
    pub line: usize,
    pub deleted: String,
    pub inserted: String,
}

/// The whole edit of one request, files sorted by path.
#[derive(Debug, Clone, Default)]
pub(crate) struct MoveEdit {
    pub files: Vec<FileRewrite>,
}

/// The start of every error that is rust-analyzer declining the request (a
/// path naming no item, a name taken), as opposed to the mover failing: the
/// endpoint tells the caller's mistake from its own by it.
pub(crate) const REFUSED: &str = "rust-analyzer refused to";

/// Import settings of the moves: rust-analyzer's defaults, which is what an
/// editor without an `imports` section of its own gets — and what the
/// resident language server did, sent no settings (its `insert_use_config`
/// with every `imports.*` at its default).
pub(crate) fn insert_use_config() -> InsertUseConfig {
    InsertUseConfig {
        granularity: ImportGranularity::Crate,
        enforce_granularity: false,
        prefix_kind: PrefixKind::ByCrate,
        group: true,
        skip_glob_imports: false,
    }
}

/// The edit of `request`, computed on `analysis` and written nowhere.
pub(crate) fn compute(analysis: &Analysis, vfs: &Vfs, request: &MoverRequest) -> Result<MoveEdit> {
    // `?` on the outer `Cancellable` keeps `Cancelled` in the error chain, so
    // a refresh landing under the query asks it again (`is_cancellation`).
    let change = match request {
        MoverRequest::MoveItem { item, destination } => {
            analysis.move_item_to_module(item, destination, &insert_use_config())?
        }
        MoverRequest::RenameCrate {
            crate_name,
            new_name,
        } => analysis.rename_crate(crate_name, new_name)?,
    }
    .map_err(|error| anyhow::anyhow!("{REFUSED} {}: {error}", request.describe()))?;
    edit_of(analysis, vfs, change)
}

fn edit_of(analysis: &Analysis, vfs: &Vfs, change: SourceChange) -> Result<MoveEdit> {
    if !change.file_system_edits.is_empty() {
        anyhow::bail!(
            "the edit creates or moves {} file(s); this mover writes file texts only",
            change.file_system_edits.len()
        );
    }
    let mut files = Vec::with_capacity(change.source_file_edits.len());
    // The snippet part is for an editor's cursor; a client that announced no
    // snippet support got the plain text edit alone, as here.
    for (file_id, (text_edit, _snippet)) in change.source_file_edits {
        let path: PathBuf = vfs
            .file_path(file_id)
            .as_path()
            .ok_or_else(|| anyhow::anyhow!("the edit touches a file with no path on disk"))?
            .to_path_buf()
            .into();
        let before = analysis.file_text(file_id)?.to_string();
        let mut after = before.clone();
        text_edit.apply(&mut after);
        if after == before {
            continue;
        }
        let changes = text_edit
            .iter()
            .map(|indel| {
                let start = usize::from(indel.delete.start());
                let end = usize::from(indel.delete.end());
                TextChange {
                    line: before[..start].matches('\n').count() + 1,
                    deleted: before[start..end].to_string(),
                    inserted: indel.insert.clone(),
                }
            })
            .collect();
        files.push(FileRewrite {
            path,
            before,
            after,
            changes,
        });
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(MoveEdit { files })
}

/// Write every file of `edit`, or none: refused unless each file on disk is
/// still the text the edit was computed against. Returns the paths written.
///
/// Each file is staged as a hidden sibling (same directory, so the rename
/// cannot cross a file system) with the original's permissions, and the
/// stagings are renamed over the originals only after all of them exist and
/// the originals are checked once more. What is left is a window between that
/// check and the last rename — the same one an editor saving several files
/// has; a rename failing inside it is reported with what was already written.
pub(crate) fn write_all(edit: &MoveEdit) -> Result<Vec<PathBuf>> {
    for file in &edit.files {
        check_unchanged(file)?;
    }
    let mut staged: Vec<(PathBuf, &FileRewrite)> = Vec::with_capacity(edit.files.len());
    let staging = (|| -> Result<()> {
        for file in &edit.files {
            let temp = staging_path(&file.path)?;
            let permissions = std::fs::metadata(&file.path)
                .with_context(|| format!("reading {}", file.path.display()))?
                .permissions();
            std::fs::write(&temp, &file.after)
                .with_context(|| format!("staging {}", temp.display()))?;
            staged.push((temp.clone(), file));
            std::fs::set_permissions(&temp, permissions)
                .with_context(|| format!("setting permissions of {}", temp.display()))?;
        }
        for file in &edit.files {
            check_unchanged(file)?;
        }
        Ok(())
    })();
    if let Err(error) = staging {
        for (temp, _) in &staged {
            let _ = std::fs::remove_file(temp);
        }
        return Err(error.context("nothing written"));
    }
    let mut written = Vec::with_capacity(staged.len());
    for (index, (temp, file)) in staged.iter().enumerate() {
        if let Err(error) = std::fs::rename(temp, &file.path) {
            for (left, _) in &staged[index..] {
                let _ = std::fs::remove_file(left);
            }
            let done = written
                .iter()
                .map(|path: &PathBuf| path.display().to_string())
                .collect::<Vec<_>>()
                .join(", ");
            anyhow::bail!(
                "writing {} failed ({error}) after {} of {} file(s) were written: [{done}]; \
                 inspect them before retrying",
                file.path.display(),
                written.len(),
                staged.len()
            );
        }
        written.push(file.path.clone());
    }
    Ok(written)
}

/// Refuse a file that is a symbolic link (the rename would replace the link,
/// not its target) or whose text is no longer the edit's `before`.
fn check_unchanged(file: &FileRewrite) -> Result<()> {
    let meta = std::fs::symlink_metadata(&file.path)
        .with_context(|| format!("reading {}", file.path.display()))?;
    if meta.file_type().is_symlink() {
        anyhow::bail!(
            "{} is a symbolic link; refusing to write through it",
            file.path.display()
        );
    }
    let now = std::fs::read_to_string(&file.path)
        .with_context(|| format!("reading {}", file.path.display()))?;
    if now != file.before {
        anyhow::bail!(
            "file changed while preparing the edit: {}; nothing written",
            file.path.display()
        );
    }
    Ok(())
}

/// A hidden sibling of `path` the stamps ignore (not `*.rs`), unique to this
/// process.
fn staging_path(path: &Path) -> Result<PathBuf> {
    let name = path
        .file_name()
        .ok_or_else(|| anyhow::anyhow!("{} has no file name", path.display()))?;
    Ok(path.with_file_name(format!(
        ".{}.rmc-mover-{}.tmp",
        name.to_string_lossy(),
        std::process::id()
    )))
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use super::*;
    use crate::deep_stack::test_holding_an_analysis as holding_an_analysis;
    use crate::semantic::SemanticService;

    fn write_file(path: &Path, contents: &str) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent dir");
        }
        fs::write(path, contents).expect("write fixture file");
    }

    fn package(root: &Path, name: &str, deps: &str) {
        write_file(
            &root.join(name).join("Cargo.toml"),
            &format!(
                "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n\
                 [dependencies]\n{deps}"
            ),
        );
    }

    /// `app` depends on `base`; `base::a::foo` is used qualified from `app`
    /// and from `base` itself; a line with an emoji sits left of an edit.
    fn workspace(root: &Path) {
        write_file(
            &root.join("Cargo.toml"),
            "[workspace]\nmembers = [\"base\", \"app\"]\nresolver = \"2\"\n",
        );
        package(root, "base", "");
        write_file(
            &root.join("base/src/lib.rs"),
            "pub mod a;\npub mod b;\n\npub fn f() -> u32 {\n    crate::a::foo()\n}\n",
        );
        write_file(&root.join("base/src/a.rs"), "pub fn foo() -> u32 {\n    1\n}\n\npub fn bar() -> u32 {\n    2\n}\n");
        write_file(&root.join("base/src/b.rs"), "");
        package(root, "app", "base = { path = \"../base\" }\n");
        write_file(
            &root.join("app/src/lib.rs"),
            "/// 🚨 🔒 keep\npub fn g() -> u32 { /* 🔑 */ base::a::foo() + base::a::bar() }\n",
        );
    }

    fn read(root: &Path, file: &str) -> String {
        fs::read_to_string(root.join(file)).expect("read fixture file")
    }

    fn move_item(item: &str, destination: &str) -> MoverRequest {
        MoverRequest::MoveItem {
            item: item.to_string(),
            destination: destination.to_string(),
        }
    }

    #[test]
    fn a_move_rewrites_references_by_byte_offset_and_writes_nothing_until_asked() {
        let _analysis = holding_an_analysis();
        let dir = tempfile::tempdir().expect("create workspace tempdir");
        let root = dir.path();
        workspace(root);
        let app_before = read(root, "app/src/lib.rs");

        let service = SemanticService::new();
        let edit = service
            .mover_edit(root, &move_item("base::a::foo", "base::b"))
            .expect("move edit");
        assert_eq!(read(root, "app/src/lib.rs"), app_before, "computing wrote a file");

        let app = edit
            .files
            .iter()
            .find(|file| file.path.ends_with("app/src/lib.rs"))
            .unwrap_or_else(|| panic!("the edit leaves the dependent alone: {edit:?}"));
        assert_eq!(app.before, app_before);
        // The emoji left of the edit stay whole; only the path changes.
        assert_eq!(
            app.after,
            "/// 🚨 🔒 keep\npub fn g() -> u32 { /* 🔑 */ base::b::foo() + base::a::bar() }\n"
        );
        let b = edit
            .files
            .iter()
            .find(|file| file.path.ends_with("base/src/b.rs"))
            .expect("the destination gains the item");
        assert!(b.after.contains("pub fn foo() -> u32"), "{}", b.after);
    }

    #[test]
    fn a_refused_move_says_rust_analyzer_refused() {
        let _analysis = holding_an_analysis();
        let dir = tempfile::tempdir().expect("create workspace tempdir");
        let root = dir.path();
        workspace(root);
        let service = SemanticService::new();
        let error = service
            .mover_edit(root, &move_item("base::a::no_such_item", "base::b"))
            .expect_err("a path naming nothing");
        assert!(error.to_string().starts_with(REFUSED), "{error:#}");
    }

    #[test]
    fn a_crate_rename_rewrites_the_dependents_paths() {
        let _analysis = holding_an_analysis();
        let dir = tempfile::tempdir().expect("create workspace tempdir");
        let root = dir.path();
        workspace(root);
        let service = SemanticService::new();
        let edit = service
            .mover_edit(
                root,
                &MoverRequest::RenameCrate {
                    crate_name: "base".to_string(),
                    new_name: "core_base".to_string(),
                },
            )
            .expect("rename edit");
        let app = edit
            .files
            .iter()
            .find(|file| file.path.ends_with("app/src/lib.rs"))
            .unwrap_or_else(|| panic!("the dependent is not rewritten: {edit:?}"));
        assert_eq!(
            app.after,
            "/// 🚨 🔒 keep\npub fn g() -> u32 { /* 🔑 */ core_base::a::foo() + core_base::a::bar() }\n"
        );
        assert!(
            edit.files.iter().all(|file| file.path.extension().is_some_and(|ext| ext == "rs")),
            "a crate rename touched a non-Rust file: {edit:?}"
        );
    }

    /// Two moves into one file in a row: the second is computed against the
    /// text the first wrote — the database took it in before the call that
    /// wrote it returned — so both items end up whole in the destination.
    #[test]
    fn the_next_move_is_computed_on_the_text_the_last_one_wrote() {
        let _analysis = holding_an_analysis();
        let dir = tempfile::tempdir().expect("create workspace tempdir");
        let root = dir.path();
        workspace(root);
        let service = SemanticService::new();

        let first = service
            .run_mover(root, &move_item("base::a::foo", "base::b"), true)
            .expect("first move");
        assert!(!first.written.is_empty(), "{first:?}");
        let second = service
            .run_mover(root, &move_item("base::a::bar", "base::b"), true)
            .expect("second move");
        assert!(!second.written.is_empty(), "{second:?}");

        let b = read(root, "base/src/b.rs");
        assert!(b.contains("pub fn foo() -> u32 {\n    1\n}"), "{b}");
        assert!(b.contains("pub fn bar() -> u32 {\n    2\n}"), "{b}");
        let a = read(root, "base/src/a.rs");
        assert!(!a.contains("fn foo") && !a.contains("fn bar"), "{a}");
        assert_eq!(
            read(root, "app/src/lib.rs"),
            "/// 🚨 🔒 keep\npub fn g() -> u32 { /* 🔑 */ base::b::foo() + base::b::bar() }\n"
        );
    }

    #[test]
    fn a_file_changed_after_the_edit_was_computed_refuses_every_write() {
        let _analysis = holding_an_analysis();
        let dir = tempfile::tempdir().expect("create workspace tempdir");
        let root = dir.path();
        workspace(root);
        let service = SemanticService::new();
        let edit = service
            .mover_edit(root, &move_item("base::a::foo", "base::b"))
            .expect("move edit");
        assert!(edit.files.len() >= 3, "{edit:?}");

        // Somebody else edits one of the files meanwhile.
        let touched = root.join("base/src/lib.rs");
        let theirs = format!("{}// theirs\n", read(root, "base/src/lib.rs"));
        write_file(&touched, &theirs);
        let untouched: Vec<(PathBuf, String)> = edit
            .files
            .iter()
            .map(|file| (file.path.clone(), fs::read_to_string(&file.path).unwrap()))
            .collect();

        let error = write_all(&edit).expect_err("a changed file");
        assert!(error.to_string().contains("file changed while preparing"), "{error:#}");
        for (path, text) in untouched {
            assert_eq!(fs::read_to_string(&path).unwrap(), text, "{} was written", path.display());
        }
        let staged: Vec<_> = walkdir(root)
            .into_iter()
            .filter(|path| path.to_string_lossy().contains(".rmc-mover-"))
            .collect();
        assert!(staged.is_empty(), "stagings left behind: {staged:?}");
    }

    fn walkdir(root: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            for entry in fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    stack.push(path);
                } else {
                    out.push(path);
                }
            }
        }
        out
    }
}
