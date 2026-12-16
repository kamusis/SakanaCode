//! Workspace confinement policy.
//!
//! A [`Policy`] decides whether a tool may read or write a given path. It is the
//! in-process boundary for the file tools (`read_file` / `write_file`) — they
//! resolve a path, then ask the policy before touching disk. `bash` reads and
//! writes by syscall, so the kernel sandbox (`crate::sandbox`) enforces the
//! same policy through its path rules ([`Policy::writable_paths`] and friends).
//!
//! Path checks are **lexical**: callers pass an already-normalized absolute path
//! (see `tools::resolve`), and containment is a prefix test. Symlinks are not
//! resolved here, except that the secret floor also covers where its paths
//! really point. The file tools touch disk only through
//! [`Policy::open_confined_read`], [`Policy::confined_write`] and
//! [`Policy::confined_remove`], which judge the symlink-resolved target too
//! and act where they judged. The trap files and the secret floor are matched
//! by name as a case-insensitive volume compares names and by what entry a
//! path reaches; [`Policy::check_write`] alone goes by name only.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::Context;
use cap_fs_ext::MetadataExt as _;
use cap_std::ambient_authority;
use cap_std::fs::Dir;
use either::*;
use path_clean::PathClean;

use crate::constants::policy::{
    ALWAYS_WRITABLE, PROTECTED_WRITE_SUBPATHS, SECRET_SUBPATHS, UNMOVABLE_DIR_SUBPATHS,
};
use crate::pathutils::{
    anchor, open_nofollow, open_parent_nofollow, resolve_symlinks, write_atomic_in_dir,
};

/// How much filesystem write access the agent's tools have.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WriteMode {
    /// No writes at all.
    Denied,
    /// Writes confined to the workspace roots.
    Workspace,
    /// No confinement. Explicit, deliberate opt-in.
    Full,
}

impl WriteMode {
    pub fn check<P, I, Q>(&self, p: P, workspaces: I) -> bool
    where
        I: IntoIterator<Item = Q>,
        P: AsRef<Path>,
        Q: AsRef<Path>,
    {
        match self {
            Self::Denied => false,
            Self::Full => true,
            Self::Workspace => within_roots(p, workspaces),
        }
    }
}

/// How much filesystem read access the agent's tools have.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReadMode {
    /// No reads at all.
    Denied,
    /// Reads confined to the workspace roots.
    Workspace,
    /// Reads confined to the workspace roots and home, except credential paths.
    WorkspaceAndConfinedHome,
    /// Reads confined to the workspace roots and the home directory.
    WorkspaceAndHome,
    /// No confinement. Explicit, deliberate opt-in.
    Full,
}

impl ReadMode {
    pub fn check<P, I, Q>(&self, p: P, workspaces: I) -> bool
    where
        I: IntoIterator<Item = Q>,
        P: AsRef<Path>,
        Q: AsRef<Path>,
    {
        self.check_under_home(p, workspaces, dirs::home_dir())
    }

    /// [`ReadMode::check`] against an explicit home directory.
    fn check_under_home<P, I, Q>(&self, p: P, workspaces: I, home: Option<PathBuf>) -> bool
    where
        I: IntoIterator<Item = Q>,
        P: AsRef<Path>,
        Q: AsRef<Path>,
    {
        match self {
            Self::Denied => false,
            Self::Full => true,
            Self::Workspace => within_roots(p, workspaces),
            Self::WorkspaceAndConfinedHome => {
                let collected: Vec<PathBuf> = workspaces
                    .into_iter()
                    .map(|p| p.as_ref().to_owned())
                    .collect();
                home.map_or_else(
                    || within_roots(p.as_ref(), &collected),
                    |home| {
                        !within_secret_subpath(p.as_ref(), &home)
                            && (within_roots(p.as_ref(), &collected)
                                || p.as_ref().starts_with(home))
                    },
                )
            }
            Self::WorkspaceAndHome => {
                within_roots(p.as_ref(), workspaces) || within_roots(p.as_ref(), home.as_slice())
            }
        }
    }
}

/// The confinement decision for a session's tools.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Policy {
    read_mode: ReadMode,
    write_mode: WriteMode,
    workspaces: Vec<PathBuf>,
    /// Whether sandboxed `bash` may reach the network. Off by default in
    /// confined modes (the exfiltration channel); ignored for `FullAccess`.
    allow_network: bool,
}

impl Policy {
    /// Confine to `roots` under `mode`. Roots are normalized lexically; relative
    /// or empty roots are dropped (a confined policy with no valid root denies
    /// everything, which is the safe failure). Network is denied by default.
    pub fn new<I>(read_mode: ReadMode, write_mode: WriteMode, roots: I) -> Self
    where
        I: IntoIterator<Item = PathBuf>,
    {
        let workspaces = roots
            .into_iter()
            .filter(|r| r.is_absolute())
            .map(|r| r.clean())
            .collect();
        Self {
            read_mode,
            write_mode,
            workspaces,
            allow_network: false,
        }
    }

    /// Allow (or deny) network access for sandboxed `bash`.
    pub const fn allow_network(mut self, yes: bool) -> Self {
        self.allow_network = yes;
        self
    }

    /// Build a read-only policy confined to workspace roots.
    pub fn read_only<I>(roots: I) -> Self
    where
        I: IntoIterator<Item = PathBuf>,
    {
        Self::new(ReadMode::WorkspaceAndConfinedHome, WriteMode::Denied, roots)
    }

    /// Build a workspace-write policy confined to workspace roots.
    pub fn workspace_write<I>(roots: I) -> Self
    where
        I: IntoIterator<Item = PathBuf>,
    {
        Self::new(
            ReadMode::WorkspaceAndConfinedHome,
            WriteMode::Workspace,
            roots,
        )
    }

    /// Constructs strict-sandbox policy.
    pub const fn strict() -> Self {
        Self {
            read_mode: ReadMode::Denied,
            write_mode: WriteMode::Denied,
            workspaces: Vec::new(),
            allow_network: false,
        }
    }

    /// An unconfined policy — every access is allowed.
    pub const fn full_access() -> Self {
        Self {
            read_mode: ReadMode::Full,
            write_mode: WriteMode::Full,
            workspaces: Vec::new(),
            allow_network: true,
        }
    }

    /// May the tools read `path`? `path` must be absolute and normalized.
    pub fn check_read(&self, path: &Path) -> bool {
        self.read_mode.check(path, &self.workspaces)
    }

    /// May the tools write `path`? `path` must be absolute and normalized.
    /// Lexical only: a write goes through [`Self::confined_write`].
    ///
    /// Inside the workspace, the trap files ([`PROTECTED_WRITE_SUBPATHS`]) stay
    /// unwritable: they execute implicitly LATER, outside the sandbox (git runs
    /// hooks on the user's next commit; cargo honors `rustc-wrapper`), so
    /// writing them turns the workspace into a delayed sandbox escape.
    pub fn check_write(&self, path: &Path) -> bool {
        self.write_mode.check(path, &self.workspaces)
            && !within_protected_subpath(path, &self.protected_paths())
    }

    /// The `(root, writable)` mounts this policy maps onto, the single source
    /// for both the sandbox preopens and the host-import write confinement.
    pub(crate) fn write_mounts(&self) -> Vec<(PathBuf, bool)> {
        match self.write_mode {
            WriteMode::Full => {
                if cfg!(windows) {
                    // Windows has no single filesystem root; mount every
                    // present drive root (`C:\`, `D:\`, ...) instead.
                    return ('A'..='Z')
                        .map(|drive| PathBuf::from(format!(r"{drive}:\")))
                        .filter(|root| root.is_dir())
                        .map(|root| (root, true))
                        .collect();
                }
                let all = PathBuf::from("/");
                if all.is_dir() {
                    return vec![(all, true)];
                }
                // backoff to workspace
                self.workspaces
                    .iter()
                    .map(|root| (root.clone(), true))
                    .collect()
            }
            WriteMode::Workspace => self
                .workspaces
                .iter()
                .map(|root| (root.clone(), true))
                .collect(),
            WriteMode::Denied => self
                .workspaces
                .iter()
                .map(|root| (root.clone(), false))
                .collect(),
        }
    }

    /// Write `content` to `path` atomically, creating missing parents and
    /// keeping an existing file's mode. A symlinked `path` is written at its
    /// target, so the link survives; the target must pass the policy too.
    pub(crate) fn confined_write(&self, path: &Path, content: &[u8]) -> anyhow::Result<()> {
        let (root, rel) = self.locate_write(path, true)?;
        open_parent_nofollow(&root, &rel, true)
            .and_then(|(dir, leaf)| write_atomic_in_dir(&dir, leaf, content))
            .with_context(|| format!("Failed to write file {}", path.display()))
    }

    /// Remove the file at `path`. A symlinked `path` is unlinked itself; its
    /// target stays.
    pub(crate) fn confined_remove(&self, path: &Path) -> anyhow::Result<()> {
        let (root, rel) = self.locate_write(path, false)?;
        open_parent_nofollow(&root, &rel, false)
            .and_then(|(dir, leaf)| dir.remove_file(leaf))
            .with_context(|| format!("Failed to delete file {}", path.display()))
    }

    /// Whether removing `removed` would delete the file a write to `written`
    /// lands on. The two can be one directory entry under different
    /// spellings (a link to it, another case on a case-insensitive volume),
    /// which only the file's identity shows.
    pub(crate) fn removal_hits_write(&self, removed: &Path, written: &Path) -> bool {
        let entry = |path: &Path, follow_leaf: bool| {
            let (root, rel) = self.locate_write(path, follow_leaf).ok()?;
            let (dir, leaf) = open_parent_nofollow(&root, &rel, false).ok()?;
            let meta = dir.symlink_metadata(leaf).ok()?;
            Some((meta.dev(), meta.ino()))
        };
        entry(removed, false).is_some_and(|removed| entry(written, true) == Some(removed))
    }

    /// The writable root confining `path` and the symlink-resolved path
    /// beneath it, or the model-facing denial. The lexical [`check_write`]
    /// can be fooled by a symlink, so the resolved path is judged again here;
    /// the callers then reach it without following links.
    ///
    /// [`check_write`]: Policy::check_write
    fn locate_write(&self, path: &Path, follow_leaf: bool) -> anyhow::Result<(PathBuf, PathBuf)> {
        let deny = || {
            anyhow::anyhow!(
                "denied: writing {} is not allowed by the policy",
                path.display()
            )
        };
        let target = path.clean();
        if !target.is_absolute() || !self.check_write(&target) {
            return Err(deny());
        }
        // A removal keeps the final component verbatim: resolving it would
        // unlink a symlink's target.
        let effective = if follow_leaf {
            resolve_symlinks(&target).with_context(|| {
                format!(
                    "cannot write {}: its symbolic links do not resolve",
                    path.display()
                )
            })?
        } else {
            let (Some(parent), Some(name)) = (target.parent(), target.file_name()) else {
                return Err(deny());
            };
            resolve_symlinks(parent).ok_or_else(deny)?.join(name)
        };
        let roots: Vec<PathBuf> = if self.write_mode == WriteMode::Full {
            // Nothing to confine, so the path's own anchor serves: a UNC
            // share has one, while the mounts list drive letters only.
            vec![anchor(&effective)]
        } else {
            // Resolve the roots too (macOS `/var -> /private/var`) so they
            // still contain the resolved target.
            self.write_mounts()
                .into_iter()
                .filter(|(_, writable)| *writable)
                .filter_map(|(root, _)| resolve_symlinks(&root))
                .collect()
        };
        // Against every root, so an overlapping grant cannot hide another
        // root's trap files (`Full` is the deliberate `--yolo` opt-out).
        let traps: Vec<_> = roots.iter().flat_map(|root| trap_paths(root)).collect();
        if self.write_mode == WriteMode::Workspace
            && (within_protected_subpath(&effective, &traps)
                || within_protected_entry(&effective, &traps))
        {
            return Err(deny());
        }
        roots
            .into_iter()
            .find_map(|root| {
                let rel = effective.strip_prefix(&root).ok()?.to_path_buf();
                Some((root, rel))
            })
            .ok_or_else(deny)
    }

    /// Open `path` for reading if both it and its symlink-resolved target pass the read policy.
    pub(crate) fn open_confined_read(&self, path: &Path) -> anyhow::Result<std::fs::File> {
        let deny = || {
            anyhow::anyhow!(
                "denied: reading {} is not allowed by the policy",
                path.display()
            )
        };
        if !self.check_read(path) {
            return Err(deny());
        }
        // Judge the real target against real roots and home (macOS `/var -> /private/var`).
        let roots: Vec<PathBuf> = self
            .workspaces
            .iter()
            .filter_map(|root| resolve_symlinks(root))
            .collect();
        let home = dirs::home_dir().map(|home| resolve_symlinks(&home).unwrap_or(home));
        let real = resolve_symlinks(path)
            .filter(|real| self.read_mode.check_under_home(real, &roots, home))
            .ok_or_else(deny)?;
        open_nofollow(&real).with_context(|| format!("open {}", path.display()))
    }

    /// Whether this policy restricts nothing, so no sandbox is needed.
    pub fn is_unrestricted(&self) -> bool {
        self.read_mode == ReadMode::Full && self.write_mode == WriteMode::Full && self.allow_network
    }

    // The kernel sandbox's rules (`crate::sandbox`), looser than the file-tool
    // checks above: system paths stay readable so processes can start.

    /// Paths a confined process may write; `None`: anywhere.
    #[cfg_attr(windows, allow(dead_code))]
    pub(crate) fn writable_paths(&self) -> Option<Vec<PathBuf>> {
        let always = ALWAYS_WRITABLE.iter().map(PathBuf::from);
        match self.write_mode {
            WriteMode::Full => None,
            WriteMode::Denied => Some(always.collect()),
            WriteMode::Workspace => Some(always.chain(self.workspaces.iter().cloned()).collect()),
        }
    }

    /// Trap files that stay unwritable inside [`Self::writable_paths`].
    pub(crate) fn protected_paths(&self) -> Vec<PathBuf> {
        match self.write_mode {
            WriteMode::Workspace => self
                .workspaces
                .iter()
                .flat_map(|root| trap_paths(root))
                .collect(),
            WriteMode::Denied | WriteMode::Full => Vec::new(),
        }
    }

    /// Paths inside the workspace that are not allowed to be unlinked.
    ///
    /// This is to prevent a jailbreak attempt via renaming the protected directory.
    pub(crate) fn unlink_denied_paths(&self) -> Vec<PathBuf> {
        match self.write_mode {
            WriteMode::Workspace => self
                .workspaces
                .iter()
                .flat_map(enumerate_unlink_policy_denied_paths)
                .collect(),
            WriteMode::Denied | WriteMode::Full => Vec::new(),
        }
    }

    /// File contents a confined process may not read.
    #[cfg_attr(windows, allow(dead_code))]
    pub(crate) fn hidden(&self, home: Option<&Path>) -> Option<Hidden> {
        match self.read_mode {
            ReadMode::Denied => Some(Hidden::Everything),
            ReadMode::Workspace => home.map(|home| Hidden::Home {
                home: home.to_owned(),
                except: self.workspaces.clone(),
            }),
            ReadMode::WorkspaceAndConfinedHome | ReadMode::WorkspaceAndHome | ReadMode::Full => {
                None
            }
        }
    }

    /// Secrets a confined process may never read, overriding everything.
    #[cfg_attr(windows, allow(dead_code))]
    pub(crate) fn secret_paths(&self, home: Option<&Path>) -> Vec<PathBuf> {
        let confines_home = matches!(
            self.read_mode,
            ReadMode::Denied | ReadMode::Workspace | ReadMode::WorkspaceAndConfinedHome
        );
        home.filter(|_| confines_home)
            .map_or_else(Vec::new, |home| {
                SECRET_SUBPATHS.iter().map(|s| home.join(s)).collect()
            })
    }

    /// Whether a confined process may reach the network.
    #[cfg_attr(windows, allow(dead_code))]
    pub(crate) const fn allows_network(&self) -> bool {
        self.allow_network
    }
}

/// File contents a confined process may not read; metadata stays visible so
/// path lookup still works.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(windows, allow(dead_code))]
pub(crate) enum Hidden {
    /// Every file.
    Everything,
    /// Files beneath `home`, except beneath `except`.
    Home { home: PathBuf, except: Vec<PathBuf> },
}

fn within_roots<P, I, Q>(path: P, roots: I) -> bool
where
    I: IntoIterator<Item = Q>,
    P: AsRef<Path>,
    Q: AsRef<Path>,
{
    let path = path.as_ref().clean();
    roots.into_iter().any(|root| path.starts_with(root))
}

/// The trap files of `root`.
fn trap_paths(root: &Path) -> impl Iterator<Item = PathBuf> + '_ {
    PROTECTED_WRITE_SUBPATHS
        .iter()
        .map(|sub| root.join(sub))
        .chain(gitdir_protected_subpaths(root))
}

/// Whether `path` is one of `protected` or lies beneath one, by name alone.
fn within_protected_subpath(path: &Path, protected: &[PathBuf]) -> bool {
    let path = name_folded(&path.clean());
    protected.iter().any(|at| path.starts_with(name_folded(at)))
}

/// `path` with what a case-insensitive volume ignores in a name removed:
/// case, and the invisible characters HFS+ skips. Upper then lower also
/// folds `ſ` (U+017F), the Kelvin sign (U+212A) and ligatures such as `ﬁ`,
/// which lowercasing alone leaves apart from `s`, `k` and `fi`.
///
/// A volume that keeps such spellings apart has `.Cargo` refused although
/// it is not `.cargo` there: the accepted cost of deciding without asking
/// the volume.
fn name_folded(path: &Path) -> PathBuf {
    let folded = path.to_string_lossy().to_uppercase().to_lowercase();
    let skipped_by_hfs = |c| {
        matches!(
            c,
            '\u{200c}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{206a}'..='\u{206f}' | '\u{feff}'
        )
    };
    PathBuf::from(folded.replace(skipped_by_hfs, ""))
}

/// Whether `path` is one of `protected` or lies beneath one, as the volume
/// has them: what exists of a protected path by device and inode, the names
/// below that as [`name_folded`] has them. Exact where names are not: an
/// existing entry under a spelling only the volume knows, another name of
/// a protected file, and the real place of a symlinked one.
fn within_protected_entry(path: &Path, protected: &[PathBuf]) -> bool {
    let protected: Vec<_> = protected
        .iter()
        .filter_map(|at| anchors(&resolve_symlinks(at)?).next())
        .collect();
    anchors(path).any(|(entry, below)| {
        protected
            .iter()
            .any(|(anchor, names)| *anchor == entry && below.starts_with(names))
    })
}

/// Each entry on the way to `path` that exists, deepest first, by device and
/// inode, with the folded names from there down to `path`.
fn anchors(path: &Path) -> impl Iterator<Item = ((u64, u64), PathBuf)> + '_ {
    path.ancestors().filter_map(move |above| {
        let below = path.strip_prefix(above).ok()?;
        Some((entry_id(above)?, name_folded(below)))
    })
}

/// The device and inode of the directory entry at `path`: of a link itself,
/// not of its target.
fn entry_id(path: &Path) -> Option<(u64, u64)> {
    let dir = Dir::open_ambient_dir(path.parent()?, ambient_authority()).ok()?;
    let meta = dir.symlink_metadata(path.file_name()?).ok()?;
    Some((meta.dev(), meta.ino()))
}

/// Whether `path` falls under the credential floor in `home`, under any
/// spelling of its names or at its symlink-resolved location.
fn within_secret_subpath(path: &Path, home: &Path) -> bool {
    let path = path.clean();
    let secrets: Vec<_> = SECRET_SUBPATHS.iter().map(|sub| home.join(sub)).collect();
    within_protected_subpath(&path, &secrets) || within_protected_entry(&path, &secrets)
}

/// Whether `path` falls under or encloses any credential path in `home`
/// (including `.ssh`), under any spelling of its names or at its
/// symlink-resolved location.
pub(crate) fn overlaps_secret_subpath(path: &Path, home: &Path) -> bool {
    let path = path.clean();
    let folded_path = name_folded(&path);
    let secrets: Vec<_> = SECRET_SUBPATHS
        .iter()
        .chain(std::iter::once(&".ssh"))
        .map(|sub| home.join(sub))
        .collect();
    if within_protected_subpath(&path, &secrets) || within_protected_entry(&path, &secrets) {
        return true;
    }
    secrets.iter().any(|secret| {
        name_folded(secret).starts_with(&folded_path)
            || resolve_symlinks(secret)
                .is_some_and(|resolved| name_folded(&resolved).starts_with(&folded_path))
    })
}

/// The trap files of a root that IS a git dir itself.
///
/// Frontends that widen
/// the workspace to a linked worktree's real git dir (and its commondir) pass
/// roots like `/main/.git` or `/main/.git/worktrees/wt1` — there the hooks
/// and config live at the TOP of the root, so the root-relative
/// `.git/hooks`-style traps above never match them. Detection is lexical
/// (a path component that folds to `.git`), consistent with the policy's
/// lexical checks.
fn gitdir_protected_subpaths<P>(root: P) -> impl Iterator<Item = PathBuf>
where
    P: AsRef<Path>,
{
    let root = root.as_ref();
    let is_gitdir_shaped = root
        .components()
        .any(|c| name_folded(Path::new(&c)) == Path::new(".git"));
    if !is_gitdir_shaped {
        Left(std::iter::empty())
    } else {
        let root = root.to_owned();
        Right(
            ["hooks", "config", "config.worktree", "commondir"]
                .iter()
                .map(move |sub| root.join(sub)),
        )
    }
}

/// Enumerate the existing paths a sandbox must refuse to unlink under `root`.
///
/// Covers [`SECRET_SUBPATHS`] and [`PROTECTED_WRITE_SUBPATHS`] and every
/// directory enclosing them, `root` included. Parent chains are resolved and
/// the final component is kept, matching the path the kernel sees for an
/// unlink, so callers can emit each path verbatim as a literal deny.
fn enumerate_unlink_policy_denied_paths<P>(root: P) -> impl Iterator<Item = PathBuf>
where
    P: AsRef<Path>,
{
    let root = root.as_ref();
    let mut return_set: BTreeSet<PathBuf> = BTreeSet::new();
    let mut add_to_return_set = |candidate: PathBuf| {
        // Skip what does not exist; a dangling symlink is still an entry.
        if std::fs::symlink_metadata(&candidate).is_err() {
            return false;
        }

        // Resolve the parent, keep the leaf, matching
        // `confined_write_handle`: the kernel resolves everything above an
        // entry but unlinks it as named (`/var` is really `/private/var`).
        let (Some(parent), Some(name)) = (candidate.parent(), candidate.file_name()) else {
            return false;
        };

        resolve_symlinks(parent).is_some_and(|parent| {
            return_set.insert(parent.join(name));
            true
        })
    };

    for subpath in UNMOVABLE_DIR_SUBPATHS.iter() {
        // A rename is an unlink of the entry, so guard the entry itself and
        // every directory enclosing it (the last is `""`, i.e. `root`):
        // `mv .git .git-moved` would otherwise leave the traps naming a path
        // that no longer exists. The entry's own deny is redundant for a write
        // trap but not for a read-denied secret.
        for subpath_ans in Path::new(subpath).ancestors() {
            let candidate = root.join(subpath_ans);
            add_to_return_set(candidate);
        }
    }

    // `~/P` where `P in SECRET_SUBPATHS` are also protected. This is for
    // when user opened the directory that includes whole home directory
    // as a workspace.
    if let Some(home) = dirs::home_dir() {
        for subpath in SECRET_SUBPATHS.iter() {
            for subpath_ans in Path::new(subpath).ancestors() {
                let candidate = home.join(subpath_ans);
                add_to_return_set(candidate);
            }
        }
    }

    return_set.into_iter()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ws() -> Policy {
        Policy::workspace_write([PathBuf::from("/work/space"), PathBuf::from("/app/uploads")])
    }

    /// A workspace-internal symlink to a protected `.git` subpath must not
    /// become a write path around the protected-subpath rule.
    #[cfg(unix)]
    #[test]
    fn locate_write_denies_protected_subpath_via_symlink() {
        let root =
            std::env::temp_dir().join(format!("sakanacode_protected_{}", std::process::id()));
        let ws = root.join("ws");
        std::fs::create_dir_all(ws.join(".git/hooks")).unwrap();
        let hook = ws.join(".git/hooks/pre-commit");
        std::fs::write(&hook, "#!/bin/sh\n").unwrap();
        // hooks-alias -> .git/hooks, entirely inside the workspace.
        std::os::unix::fs::symlink(".git/hooks", ws.join("hooks-alias")).unwrap();

        let policy = Policy::workspace_write([ws.clone()]);

        // Direct lexical path: refused by check_write already.
        assert!(policy.locate_write(&hook, true).is_err());
        // Through the symlink: lexically outside .git/hooks, so only the
        // resolved re-check can catch it.
        let via = ws.join("hooks-alias/pre-commit");
        assert!(
            policy.locate_write(&via, true).is_err(),
            "a symlinked parent must not reach a protected subpath"
        );
        // A normal file resolves and is handed back relative to the root.
        let ok = ws.join("src/main.rs");
        let (_root, rel) = policy.locate_write(&ok, true).unwrap();
        assert_eq!(rel, Path::new("src/main.rs"));

        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn extensionless_cargo_config_and_project_skills_are_protected() {
        let ws = PathBuf::from("/work/space");
        let policy = Policy::workspace_write([ws.clone()]);
        assert!(!policy.check_write(&ws.join(".cargo/config")));
        assert!(!policy.check_write(&ws.join(".cargo/config.toml")));
        assert!(!policy.check_write(&ws.join(".agents/skills/demo/SKILL.md")));
    }

    /// A link the system cannot open is not written through: what its
    /// target treats as a directory must be one. A plain dangling target is
    /// still created.
    #[cfg(unix)]
    #[test]
    fn confined_write_refuses_links_the_system_cannot_open() {
        let base = tempfile::tempdir().unwrap();
        let ws = base.path().join("ws");
        std::fs::create_dir_all(ws.join("dir")).unwrap();
        std::fs::write(ws.join("report"), "kept").unwrap();
        let policy = Policy::workspace_write([ws.clone()]);
        let link = ws.join("alias");
        let write = |target: &str, path: &str| {
            std::os::unix::fs::symlink(target, &link).unwrap();
            let result = policy.confined_write(&ws.join(path), b"new");
            std::fs::remove_file(&link).unwrap();
            result.map_err(|err| format!("{err:#}"))
        };
        for (target, path) in [
            ("report/.", "alias"),
            ("report/../report", "alias"),
            ("missing/../report", "alias"),
            ("missing/../new.txt", "alias"),
            ("missing/.", "alias"),
            ("missing/sub/..", "alias"),
            ("new.txt/.", "alias"),
            ("missing/", "alias/file.txt"),
        ] {
            let err = write(target, path).unwrap_err();
            assert!(err.contains("do not resolve"), "{target}: {err}");
        }
        assert_eq!(std::fs::read_to_string(ws.join("report")).unwrap(), "kept");
        assert!(!ws.join("missing").exists() && !ws.join("new.txt").exists());

        for (target, path, lands) in [
            ("dir/", "alias/file.txt", "dir/file.txt"),
            ("new.txt", "alias", "new.txt"),
        ] {
            write(target, path).unwrap();
            assert_eq!(std::fs::read_to_string(ws.join(lands)).unwrap(), "new");
        }

        // A directory can exist and still refuse the `..` lookup through it
        // (root is refused nothing, so there the write is allowed).
        let searchable = |mode| {
            let mode = std::os::unix::fs::PermissionsExt::from_mode(mode);
            std::fs::set_permissions(ws.join("dir"), mode).unwrap();
        };
        searchable(0o600);
        let refused = ws.join("dir/..").metadata().is_err();
        let result = write("dir/../report", "alias");
        searchable(0o700);
        assert_eq!(result.is_err(), refused, "{result:?}");
        let kept = if refused { "kept" } else { "new" };
        assert_eq!(std::fs::read_to_string(ws.join("report")).unwrap(), kept);
    }

    /// Every spelling of a symlinked path against both verbs: a write lands
    /// on the link's target and keeps the link, a removal unlinks the link and
    /// keeps the target, and neither acts where the policy forbids.
    #[cfg(unix)]
    #[test]
    fn confined_write_follows_links_and_confined_remove_unlinks_them() {
        use std::os::unix::fs::{symlink, PermissionsExt};
        let base = tempfile::tempdir().unwrap();
        let ws = base.path().join("ws");
        let outside = base.path().join("outside");
        std::fs::create_dir_all(ws.join(".git/hooks")).unwrap();
        std::fs::create_dir_all(ws.join("sub")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("secret.txt"), "secret").unwrap();
        std::fs::write(ws.join("a.sh"), "old").unwrap();
        std::fs::set_permissions(ws.join("a.sh"), std::fs::Permissions::from_mode(0o755)).unwrap();
        let links: [(&str, PathBuf); 13] = [
            ("live", "a.sh".into()),
            ("dangling", "gone.txt".into()),
            ("first", "second".into()),
            ("second", ws.join("sub/c.txt")),
            ("leak", outside.join("secret.txt")),
            ("leak-new", outside.join("new.txt")),
            ("leak-dir", outside.clone()),
            ("hook", ".git/hooks/pre-commit".into()),
            ("hooks-alias", ".git/hooks".into()),
            ("loop-a", "loop-b".into()),
            ("loop-b", "loop-a".into()),
            ("dir", "sub".into()),
            ("dangling-dir", "missing/".into()),
        ];
        for (link, target) in &links {
            symlink(target, ws.join(link)).unwrap();
        }
        let is_link = |name: &str| {
            ws.join(name)
                .symlink_metadata()
                .is_ok_and(|meta| meta.file_type().is_symlink())
        };
        let policy = Policy::workspace_write([ws.clone()]);

        for (link, target) in [
            ("live", "a.sh"),
            ("dangling", "gone.txt"),
            ("first", "sub/c.txt"),
        ] {
            policy.confined_write(&ws.join(link), b"fresh").unwrap();
            assert_eq!(std::fs::read_to_string(ws.join(target)).unwrap(), "fresh");
        }
        let mode = std::fs::metadata(ws.join("a.sh")).unwrap().permissions();
        assert_eq!(mode.mode() & 0o777, 0o755);

        for (path, expected) in [
            ("leak", "denied"),
            ("leak-new", "denied"),
            ("leak-dir/new.txt", "denied"),
            ("hook", "denied"),
            ("hooks-alias/pre-commit", "denied"),
            ("loop-a", "do not resolve"),
            ("dir", "Failed to write file"),
            ("dangling-dir", "do not resolve"),
        ] {
            let err = policy.confined_write(&ws.join(path), b"fresh").unwrap_err();
            assert!(format!("{err:#}").contains(expected), "{path}: {err:#}");
        }
        assert!(links.iter().all(|(link, _)| is_link(link)));
        assert_eq!(
            std::fs::read_to_string(outside.join("secret.txt")).unwrap(),
            "secret"
        );
        assert!(!outside.join("new.txt").exists());
        assert!(!ws.join(".git/hooks/pre-commit").exists());
        assert!(!ws.join("missing").exists());
        let debris = std::fs::read_dir(&ws)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .any(|name| name.ends_with(".tmp"));
        assert!(ws.join("sub").is_dir() && !debris);

        // An inner root listed first must not hide the outer root's trap file.
        std::fs::create_dir_all(ws.join(".cargo")).unwrap();
        symlink(".cargo", ws.join("cargo-alias")).unwrap();
        let nested = Policy::workspace_write([ws.join(".cargo"), ws.clone()]);
        let err = nested
            .confined_write(&ws.join("cargo-alias/config.toml"), b"fresh")
            .unwrap_err();
        assert!(format!("{err:#}").contains("denied"), "{err:#}");
        assert!(!ws.join(".cargo/config.toml").exists());

        // A removal reaches no target: not through a parent, not through the link.
        let err = policy
            .confined_remove(&ws.join("leak-dir/secret.txt"))
            .unwrap_err();
        assert!(format!("{err:#}").contains("denied"), "{err:#}");
        for link in ["leak", "live", "dangling"] {
            policy.confined_remove(&ws.join(link)).unwrap();
            assert!(ws.join(link).symlink_metadata().is_err(), "{link}");
        }
        assert_eq!(
            std::fs::read_to_string(outside.join("secret.txt")).unwrap(),
            "secret"
        );
        assert_eq!(std::fs::read_to_string(ws.join("a.sh")).unwrap(), "fresh");
    }

    /// Every path beneath `dir`, sorted.
    fn tree(dir: &Path) -> Vec<PathBuf> {
        let entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
        let mut paths: Vec<_> = entries
            .flat_map(|entry| std::iter::once(entry.path()).chain(tree(&entry.path())))
            .collect();
        paths.sort();
        paths
    }

    fn denied(result: anyhow::Result<()>) -> bool {
        result.is_err_and(|err| format!("{err:#}").starts_with("denied: "))
    }

    /// A trap file is protected under every spelling a case-insensitive
    /// volume takes for its name, on any volume and whether or not it exists
    /// yet.
    #[test]
    fn trap_files_are_protected_under_other_spellings_of_their_names() {
        // (trap file, another spelling, what exists beforehand)
        let cases = [
            (
                ".git/hooks/pre-commit",
                ".GIT/hooks/pre-commit",
                ".git/hooks",
            ),
            (".git/hooks/pre-commit", ".git/HOOKS/pre-commit", ".git"),
            (".git/hooks/pre-commit", ".GIT/HOOKS/pre-commit", ""),
            (".git/config", ".GIT/config", ".git"),
            (".git/config", ".git/Config", ".git"),
            (".cargo/config.toml", ".Cargo/config.toml", ".cargo"),
            (".cargo/config.toml", ".cargo/CONFIG.TOML", ".cargo"),
            (".cargo/config.toml", ".Cargo/Config.toml", ""),
            (".sakana/config.toml", ".SAKANA/config.toml", ".sakana"),
            (".sakana/config.toml", ".SAKANA/config.toml", ""),
            // LONG S, KELVIN SIGN and the `fi` ligature: lowercasing alone
            // leaves them apart from `s`, `k` and `fi`.
            (".sakana/config.toml", ".\u{17f}akana/config.toml", ""),
            (
                ".sakana/config.toml",
                ".sa\u{212a}ana/config.toml",
                ".sakana",
            ),
            (".cargo/config.toml", ".cargo/con\u{fb01}g.toml", ".cargo"),
            // ZERO WIDTH NON-JOINER and the BOM, which HFS+ skips in a name.
            (".git/config", ".g\u{200c}it/config", ".git"),
            (".cargo/config.toml", ".c\u{200c}argo/config.toml", ".cargo"),
            (".sakana/config.toml", ".sakana\u{feff}/config.toml", ""),
        ];
        for (trap, spelled, beforehand) in cases {
            for trap_exists in [false, true] {
                let base = tempfile::tempdir().unwrap();
                let ws = base.path().join("ws");
                std::fs::create_dir_all(ws.join(beforehand)).unwrap();
                if trap_exists {
                    std::fs::create_dir_all(ws.join(trap).parent().unwrap()).unwrap();
                    std::fs::write(ws.join(trap), "kept").unwrap();
                }
                let before = tree(&ws);
                let policy = Policy::workspace_write([ws.clone()]);
                let case = format!("{spelled} (beforehand {beforehand:?}, exists {trap_exists})");

                assert!(!policy.check_write(&ws.join(spelled)), "{case}");
                let written = policy.confined_write(&ws.join(spelled), b"planted");
                assert!(denied(written), "{case}");
                assert!(denied(policy.confined_remove(&ws.join(spelled))), "{case}");
                assert_eq!(tree(&ws), before, "{case}");
            }
        }
    }

    /// A symlinked trap is protected where it really lives, and so is the
    /// link. A trap file not written yet is protected there too: only its
    /// directory exists to be recognised.
    #[cfg(unix)]
    #[test]
    fn symlinked_trap_files_are_protected_at_both_ends() {
        let base = tempfile::tempdir().unwrap();
        let ws = base.path().join("ws");
        for (link, real) in [(".sakana", "real"), (".cargo", "build")] {
            std::fs::create_dir_all(ws.join(real)).unwrap();
            std::os::unix::fs::symlink(real, ws.join(link)).unwrap();
        }
        let before = tree(&ws);
        let policy = Policy::workspace_write([ws.clone()]);

        for path in [
            "real/config.toml",
            ".SAKANA/config.toml",
            "build/config.toml",
            "build/Config.toml",
            ".CARGO/config.toml",
        ] {
            assert!(
                denied(policy.confined_write(&ws.join(path), b"planted")),
                "{path}"
            );
        }
        assert!(denied(policy.confined_remove(&ws.join(".SAKANA"))));
        assert_eq!(tree(&ws), before);
        for path in ["notes.txt", "build/notes.toml"] {
            policy.confined_write(&ws.join(path), b"fine").unwrap();
        }
    }

    #[test]
    fn workspace_write_allows_inside_any_root() {
        let p = ws();
        assert!(p.check_read(Path::new("/work/space/src/main.rs")));
        assert!(p.check_write(Path::new("/work/space/out.txt")));
        assert!(p.check_read(Path::new("/app/uploads/file.pdf")));
    }

    #[test]
    fn workspace_write_denies_outside() {
        let p = ws();
        assert!(!p.check_read(Path::new("/Users/bob/.ssh/id_rsa")));
        assert!(!p.check_write(Path::new("/etc/hosts")));
        // A sibling that merely shares a name prefix is not inside the root.
        assert!(!p.check_read(Path::new("/work/space-other/x")));
    }

    #[test]
    fn dotdot_escape_is_denied() {
        let p = ws();
        // Lexically climbs out of the workspace -> outside.
        assert!(!p.check_read(Path::new("/work/space/../../etc/passwd")));
    }

    #[test]
    fn read_only_denies_all_writes_allows_reads_in_root() {
        let p = Policy::read_only([PathBuf::from("/work/space")]);
        assert!(p.check_read(Path::new("/work/space/a")));
        assert!(!p.check_write(Path::new("/work/space/a")));
    }

    #[test]
    fn full_access_allows_everything() {
        let p = Policy::full_access();
        assert!(p.is_unrestricted());
        assert!(p.check_read(Path::new("/anywhere")));
        assert!(p.check_write(Path::new("/etc/hosts")));
    }

    /// A FIFO with no writer, named directly or through a symlink, is refused
    /// at once: a blocking open(2) would wait for a writer forever.
    #[cfg(unix)]
    #[test]
    fn open_confined_read_refuses_a_fifo_without_blocking() {
        let base = tempfile::tempdir().unwrap();
        let fifo = base.path().join("pipe");
        let made = std::process::Command::new("mkfifo").arg(&fifo).status();
        assert!(made.unwrap().success());
        let link = base.path().join("link");
        std::os::unix::fs::symlink("pipe", &link).unwrap();

        // Opened on a thread, so a regression fails the wait below instead of
        // hanging the suite.
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for path in [fifo, link] {
                let _ = tx.send(Policy::full_access().open_confined_read(&path));
            }
        });
        for _ in 0..2 {
            let err = rx
                .recv_timeout(std::time::Duration::from_secs(10))
                .expect("the open blocked")
                .unwrap_err();
            assert!(format!("{err:#}").contains("only regular files"), "{err:#}");
        }
    }

    /// A FIFO is refused without being opened: opening it would wake a writer
    /// waiting in open(2), and closing it again would break the writer's pipe.
    #[cfg(unix)]
    #[test]
    fn open_confined_read_leaves_a_waiting_fifo_writer_alone() {
        use std::os::unix::fs::OpenOptionsExt as _;
        let base = tempfile::tempdir().unwrap();
        let fifo = base.path().join("pipe");
        let made = std::process::Command::new("mkfifo").arg(&fifo).status();
        assert!(made.unwrap().success());

        let (tx, rx) = std::sync::mpsc::channel();
        let path = fifo.clone();
        std::thread::spawn(move || tx.send(std::fs::write(path, "hi")));
        // Time for the writer to reach open(2); a shorter wait only weakens the test.
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert!(Policy::full_access().open_confined_read(&fifo).is_err());

        // The reader the writer waits for, non-blocking so a writer that
        // already failed cannot hang the suite.
        let _reader = std::fs::File::options()
            .read(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(&fifo)
            .unwrap();
        let wrote = rx.recv_timeout(std::time::Duration::from_secs(10));
        wrote.expect("the writer never woke").unwrap();
    }

    #[test]
    fn confined_home_read_keeps_secret_floor_above_workspace_roots() {
        let home = dirs::home_dir().unwrap();
        let secret = home.join(".aws");
        let p = Policy::read_only([secret.clone()]);

        assert!(p.check_read(&home.join(".cargo/registry/cache")));
        assert!(!p.check_read(&secret.join("credentials")));
    }

    /// A symlinked secret (`~/.aws -> ~/credential-store`) stays on the floor at its real location.
    #[cfg(unix)]
    #[test]
    fn secret_floor_covers_symlinked_secret_targets() {
        let tmp = tempfile::tempdir().unwrap();
        let home = resolve_symlinks(tmp.path()).unwrap();
        let ws = home.join("ws");
        std::fs::create_dir_all(home.join("credential-store")).unwrap();
        std::fs::create_dir_all(&ws).unwrap();
        std::os::unix::fs::symlink(home.join("credential-store"), home.join(".aws")).unwrap();
        std::os::unix::fs::symlink(home.join(".aws"), ws.join("alias")).unwrap();
        let check = |path: &Path| {
            ReadMode::WorkspaceAndConfinedHome.check_under_home(path, [&ws], Some(home.clone()))
        };

        let via_alias = resolve_symlinks(&ws.join("alias/credentials")).unwrap();
        assert!(!check(&via_alias), "{}", via_alias.display());
        assert!(!check(&home.join("credential-store/credentials")));
        assert!(check(&ws.join("notes.txt")));
    }

    /// A credential path is on the floor under any spelling of its names,
    /// whether or not the volume tells the spellings apart, and so is
    /// another name of a credential file.
    #[test]
    fn secret_floor_covers_other_spellings_of_its_names() {
        let tmp = tempfile::tempdir().unwrap();
        let home = resolve_symlinks(tmp.path()).unwrap();
        let ws = home.join("ws");
        std::fs::create_dir_all(&ws).unwrap();
        let check = |path: &str| {
            let path = home.join(path);
            ReadMode::WorkspaceAndConfinedHome.check_under_home(path, [&ws], Some(home.clone()))
        };
        let create = |path: &str| {
            let path = home.join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, "content").unwrap();
        };

        for (secret, spelled) in [
            (".aws/credentials", ".AWS/credentials"),
            (".config/gh/hosts.yml", ".CONFIG/GH/hosts.yml"),
            (".netrc", ".NETRC"),
            (".cargo/credentials.toml", ".Cargo/Credentials.TOML"),
        ] {
            assert!(!check(spelled), "{spelled} without {secret}");
            create(secret);
            assert!(!check(secret), "{secret}");
            assert!(!check(spelled), "{spelled}");
        }
        std::fs::hard_link(home.join(".netrc"), ws.join("linked")).unwrap();
        assert!(!check("ws/linked"));

        for neighbour in [".awsx/config", ".cargo/registry/index", "ws/notes.txt"] {
            create(neighbour);
            assert!(check(neighbour), "{neighbour}");
        }
    }

    /// A root that IS a gitdir (worktree widening: the real gitdir and its
    /// commondir become roots) has its hooks/config at the TOP of the root —
    /// they must be trapped there too, while commits stay possible.
    #[test]
    fn gitdir_shaped_roots_trap_their_own_hooks_and_config() {
        // A root can name the directory in another case than the disk has.
        for git in [".git", ".GIT"] {
            let main = PathBuf::from("/main").join(git);
            let p = Policy::workspace_write([
                PathBuf::from("/wt"),
                main.clone(),
                main.join("worktrees/wt1"),
            ]);
            for trap in [
                "hooks/pre-commit",
                "config",
                "commondir",
                "worktrees/wt1/config.worktree",
                "worktrees/wt1/commondir",
            ] {
                assert!(!p.check_write(&main.join(trap)), "{git}/{trap}");
            }
            for ok in [
                "objects/ab/cdef",
                "refs/heads/main",
                "worktrees/wt1/index.lock",
            ] {
                assert!(p.check_write(&main.join(ok)), "{git}/{ok}");
            }
            assert!(p.check_write(Path::new("/wt/src/lib.rs")));
            let protected = p.protected_paths();
            for trap in ["hooks", "config"] {
                assert!(protected.contains(&main.join(trap)), "{git}/{trap}");
            }
        }
    }

    /// KNOWN LIMIT (codex parity): traps guard the top level of each root
    /// only — a nested repo deeper in the workspace is not protected. Its
    /// hooks only fire if the user runs git inside that nested repo.
    #[test]
    fn nested_repo_hooks_are_not_trapped_known_limit() {
        let p = ws();
        assert!(p.check_write(Path::new("/work/space/vendor/dep/.git/hooks/x")));
    }

    #[test]
    fn trap_files_unwritable_inside_writable_roots() {
        let p = ws();
        // File-tool layer.
        assert!(p.check_write(Path::new("/work/space/src/main.rs")));
        for trap in [
            "/work/space/.git/hooks/pre-commit",
            "/work/space/.git/config",
            "/work/space/.git/commondir",
            "/work/space/.cargo/config.toml",
            "/work/space/.sakana/config.toml",
        ] {
            assert!(!p.check_write(Path::new(trap)), "{trap}");
        }
        // Ordinary .git internals stay writable (index locking must work).
        assert!(p.check_write(Path::new("/work/space/.git/index.lock")));
        // The kernel sandbox's rules mirror it.
        let protected = p.protected_paths();
        for trap in [
            "/work/space/.git/hooks",
            "/work/space/.git/config",
            "/work/space/.git/commondir",
            "/work/space/.sakana",
        ] {
            assert!(protected.contains(&PathBuf::from(trap)), "{trap}");
        }
    }

    /// The secret floor is a read deny, so nothing else refuses an unlink of a
    /// secret entry: renaming it out of the floor's path would make it readable.
    #[test]
    fn secret_entry_is_unlink_denied() {
        let tmp = tempfile::tempdir().unwrap();
        let home = resolve_symlinks(tmp.path()).unwrap();
        std::fs::create_dir_all(home.join(".git")).unwrap();
        let p = Policy::workspace_write([home.clone()]);

        let denied = p.unlink_denied_paths();
        assert!(denied.contains(&home.join(".git")), "{denied:?}");
    }

    /// Include the home directory when enumerating unlink denies for a workspace.
    #[test]
    fn home_secret_entries_are_unlink_denied() {
        let root = tempfile::tempdir().unwrap();
        let home = resolve_symlinks(&dirs::home_dir().unwrap()).unwrap();

        let denied: Vec<_> = enumerate_unlink_policy_denied_paths(root.path()).collect();

        // Each secret path includes its ancestors, so the home directory itself
        // must be denied even when the workspace is elsewhere.
        assert!(denied.contains(&home), "{denied:?}");
    }

    const HOME: &str = "/home/u";

    fn home() -> Option<&'static Path> {
        Some(Path::new(HOME))
    }

    #[test]
    fn default_confines_network_writes_and_secrets() {
        let p = ws();
        assert!(!p.allows_network());
        assert!(p.writable_paths().is_some());
        assert!(!p.secret_paths(home()).is_empty());
    }

    #[test]
    fn network_allowed_when_opted_in() {
        assert!(ws().allow_network(true).allows_network());
    }

    #[test]
    fn open_home_reads_hide_nothing_but_keep_the_floor() {
        // The CLI posture: no blanket home-read deny (toolchains work); the
        // secret floor remains.
        let p = ws();
        assert_eq!(p.hidden(home()), None);
        let secrets = p.secret_paths(home());
        for secret in [".aws", ".cargo/credentials", ".sakana/credentials.json"] {
            assert!(secrets.contains(&Path::new(HOME).join(secret)), "{secret}");
        }
    }

    #[test]
    fn secret_floor_holds_in_every_confined_mode() {
        for write_mode in [WriteMode::Denied, WriteMode::Workspace] {
            let secrets = Policy::new(
                ReadMode::Workspace,
                write_mode.clone(),
                [PathBuf::from("/work/space")],
            )
            .secret_paths(home());
            for secret in [".aws", ".cargo/credentials", ".npmrc"] {
                assert!(
                    secrets.contains(&Path::new(HOME).join(secret)),
                    "{secret} ({write_mode:?})"
                );
            }
        }
    }

    #[test]
    fn workspace_reads_hide_home_except_the_roots() {
        let p = Policy::new(
            ReadMode::Workspace,
            WriteMode::Denied,
            [PathBuf::from("/work/space")],
        );
        assert_eq!(
            p.hidden(home()),
            Some(Hidden::Home {
                home: PathBuf::from(HOME),
                except: vec![PathBuf::from("/work/space")],
            })
        );
    }

    #[test]
    fn read_only_does_not_make_workspace_writable() {
        let root = PathBuf::from("/work/space");
        let rw = Policy::workspace_write([root.clone()]);
        let ro = Policy::read_only([root.clone()]);

        assert!(rw.writable_paths().unwrap().contains(&root));
        assert!(!ro.writable_paths().unwrap().contains(&root));
        assert!(ro.protected_paths().is_empty());
    }
}
