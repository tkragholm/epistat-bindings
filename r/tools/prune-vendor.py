#!/usr/bin/env python3
"""Drop files a build never reads from a `cargo vendor` directory.

CRAN builds offline, so the R packages ship their Rust dependencies as vendored
source. That tarball is the largest thing in the package by an order of magnitude,
and roughly a fifth of it is test fixtures, benchmark corpora and repository
scaffolding that no build ever opens, `csv/examples/data/bench/` alone is 6 MB of
sample CSV.

Cargo verifies a vendored crate against `.cargo-checksum.json`, and only against the
files that manifest lists. So a file can be removed as long as its entry goes with
it. That is the whole mechanism.

Two things about it are easy to get wrong, and both produce a tree that builds on the
maintainer's machine and fails on CRAN:

  * **Delete only what the manifest names.** Matching filenames case-insensitively
    against a wanted-list and unlinking what you find breaks on macOS, where
    `bytemuck/changelog.md` answers to `CHANGELOG.md`: the file disappears and the
    manifest keeps its real, differently-cased key. Cargo then fails with
    `failed to calculate checksum`. Every deletion here is driven by a manifest key.

  * **Documentation can be source.** `getrandom` has
    `#![doc = include_str!("../README.md")]`, so removing its README is a compile
    error, not a saving. READMEs and changelogs stay. This costs about 0.9 MB and is
    not negotiable without checking every crate by hand.

Licence files are never touched, they have to ship.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys

# Top-level directories within a crate that a `cargo build` never reads. Anything
# a build script might compile (`src`, `zstd`, `wasm-shim`, ...) is absent by design.
DROP_DIRS = frozenset(
    {"tests", "test_data", "testdata", "benches", "examples", "fuzz", ".github", "ci"}
)

# Inert files, matched case-insensitively against the *manifest key's* basename.
# Note the absence of readme.md and changelog.md: see the module docstring.
#
# The last two entries are here because `R CMD check` complains about them rather
# than because of their size:
#
#   citation.cff  -> NOTE "Found the following CITATION file in a non-standard
#                    place: src/rust/vendor/chrono/CITATION.cff"
#   makefile      -> WARNING "Found the following file(s) containing GNU
#                    extensions", from `r-efi`'s Makefile. Cargo never runs these;
#                    a crate that genuinely drove `make` from a build script would
#                    fail the offline build that `vendor-r-package.sh` runs after
#                    pruning, which is that step's job to catch.
DROP_FILES = frozenset(
    {
        "cargo.toml.orig",
        ".cargo_vcs_info.json",
        "cargo.lock",
        "rustfmt.toml",
        ".rustfmt.toml",
        "clippy.toml",
        ".clippy.toml",
        "issue_template.md",
        "contributing.md",
        "code_of_conduct.md",
        ".gitignore",
        ".editorconfig",
        ".travis.yml",
        "appveyor.yml",
        "citation.cff",
        "makefile",
    }
)

# Prebuilt objects, libraries and executables. CRAN's policy admits no binary code in a
# source package, and an archive inside it is no exception. They ship in crates for
# targets an R build never uses: `wit-bindgen`, which only the WASI target compiles,
# carries a `.a`, two `.o` files and a `.wasm`. A crate that needed one of these on a
# host would fail the offline build that `vendor-r-package.sh` runs after pruning.
BINARY_SUFFIXES = (
    ".a", ".o", ".obj", ".lib", ".dll", ".so", ".dylib", ".exe", ".wasm",
)


INCLUDE = re.compile(r'include(?:_str|_bytes)?!\(\s*"([^"]+)"')


def included_dirs(crate_dir: str) -> set[str]:
    """Top-level directories that the crate's Rust sources include files from.

    `winnow` takes a documentation example from examples/ with include_str!,
    so removing the directory breaks the build of the library itself.
    """
    kept: set[str] = set()
    for dirpath, _, filenames in os.walk(crate_dir):
        for filename in filenames:
            if not filename.endswith(".rs"):
                continue
            full = os.path.join(dirpath, filename)
            with open(full, encoding="utf-8", errors="replace") as handle:
                text = handle.read()
            for target in INCLUDE.findall(text):
                resolved = os.path.normpath(os.path.join(dirpath, target))
                rel = os.path.relpath(resolved, crate_dir)
                kept.add(rel.split(os.sep)[0])
    return kept


def prune(root: str) -> tuple[int, int]:
    """Prune every crate under `root`. Returns (bytes removed, crates touched)."""
    removed = 0
    touched = 0
    for crate in sorted(os.listdir(root)):
        crate_dir = os.path.join(root, crate)
        manifest = os.path.join(crate_dir, ".cargo-checksum.json")
        if not os.path.isfile(manifest):
            continue

        with open(manifest, encoding="utf-8") as handle:
            meta = json.load(handle)
        files = meta.get("files", {})
        before = len(files)
        keep_dirs = included_dirs(crate_dir)
        drop_dirs = DROP_DIRS - keep_dirs

        for rel in list(files):
            head = rel.split("/")[0]
            base = rel.split("/")[-1].lower()
            if head in drop_dirs or base in DROP_FILES or base.endswith(BINARY_SUFFIXES):
                path = os.path.join(crate_dir, rel)
                if os.path.isfile(path):
                    removed += os.path.getsize(path)
                    os.remove(path)
                del files[rel]

        # Sweep the now-unlisted directories. A crate may ship files inside these
        # that the manifest never listed; they are equally unread, and leaving empty
        # trees behind would be untidy rather than wrong.
        for name in drop_dirs:
            path = os.path.join(crate_dir, name)
            if os.path.isdir(path):
                for dirpath, _, filenames in os.walk(path):
                    for filename in filenames:
                        full = os.path.join(dirpath, filename)
                        if os.path.isfile(full):
                            removed += os.path.getsize(full)
                shutil.rmtree(path)

        if len(files) != before:
            touched += 1
        meta["files"] = files
        with open(manifest, "w", encoding="utf-8") as handle:
            json.dump(meta, handle)

    return removed, touched


def prune_windows_modules(root: str, enabled: dict[str, set[str]]) -> int:
    """Drop the modules of the windows-* binding crates that no feature enables.

    windows-sys is 18 MiB of source in which every module sits behind a cargo
    feature named after its path, Win32_Storage_FileSystem for
    src/Windows/Win32/Storage/FileSystem. A module whose feature is off is
    never read, not even to locate its file, so its directory can go. `enabled`
    maps a crate directory name to the features the resolved graph turns on.
    """
    removed = 0
    for crate, features in enabled.items():
        base = os.path.join(root, crate, "src", "Windows")
        manifest = os.path.join(root, crate, ".cargo-checksum.json")
        if not os.path.isdir(base) or not os.path.isfile(manifest):
            continue
        with open(manifest, encoding="utf-8") as handle:
            meta = json.load(handle)
        gone: list[str] = []
        for dirpath, dirnames, _ in os.walk(base):
            for name in list(dirnames):
                full = os.path.join(dirpath, name)
                if not os.path.isfile(os.path.join(full, "mod.rs")):
                    continue
                feature = "_".join(os.path.relpath(full, base).split(os.sep))
                if feature not in features:
                    gone.append(full)
                    dirnames.remove(name)
        for full in gone:
            prefix = os.path.relpath(full, os.path.join(root, crate)).replace(os.sep, "/") + "/"
            for rel in [key for key in meta["files"] if key.startswith(prefix)]:
                del meta["files"][rel]
            for dirpath, _, filenames in os.walk(full):
                for filename in filenames:
                    removed += os.path.getsize(os.path.join(dirpath, filename))
            shutil.rmtree(full)
        with open(manifest, "w", encoding="utf-8") as handle:
            json.dump(meta, handle)
    return removed


def main() -> int:
    if len(sys.argv) not in (2, 3):
        print(f"usage: {sys.argv[0]} <vendor-directory> [<cargo metadata json>]", file=sys.stderr)
        return 2
    root = sys.argv[1]
    if not os.path.isdir(root):
        print(f"not a directory: {root}", file=sys.stderr)
        return 1
    removed, touched = prune(root)
    if len(sys.argv) == 3:
        with open(sys.argv[2], encoding="utf-8") as handle:
            metadata = json.load(handle)
        enabled = {}
        for node in metadata["resolve"]["nodes"]:
            name, _, version = node["id"].rpartition("#")[2].partition("@")
            if name.startswith("windows"):
                enabled[name] = set(node["features"])
                enabled[f"{name}-{version}"] = set(node["features"])
        removed += prune_windows_modules(root, enabled)
    print(f"  pruned {removed / 1048576:.1f} MiB from {touched} crates")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
