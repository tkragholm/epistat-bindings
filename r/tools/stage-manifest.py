#!/usr/bin/env python3
"""Rewrite the R crate's manifest so that it builds without the repository.

In the repository the R crate is a workspace of its own and reaches the core
crate by a relative path above the package. A source package has no such path,
so the core crate is copied to src/rust/bindings and the manifest becomes the
workspace root that the core crate's inherited keys need. The workspace tables
are taken from the repository's root manifest, so a dependency added to the
core is found without a second edit here.

usage: stage-manifest.py <root Cargo.toml> <R crate Cargo.toml>
"""

from __future__ import annotations

import re
import sys


def main() -> int:
    root_path, crate_path = sys.argv[1], sys.argv[2]
    with open(root_path, encoding="utf-8") as handle:
        root = handle.read()
    with open(crate_path, encoding="utf-8") as handle:
        crate = handle.read()

    start = root.find("[workspace.package]")
    if start < 0:
        print("no [workspace.package] in the root manifest", file=sys.stderr)
        return 1
    shared = root[start:].rstrip() + "\n"

    crate, hits = re.subn(
        r'^(epistat-bindings\s*=\s*\{\s*path\s*=\s*)"[^"]*"',
        r'\1"bindings"',
        crate,
        flags=re.M,
    )
    if hits != 1:
        print("the core dependency was not found in the R crate manifest", file=sys.stderr)
        return 1

    # The repository's manifest ends with its own, empty [workspace] table
    # under a comment that no longer applies.
    crate, hits = re.subn(r"^\[workspace\]\s*$", "", crate, flags=re.M)
    if hits != 1:
        print("no [workspace] table in the R crate manifest", file=sys.stderr)
        return 1
    crate = re.sub(r"^# Its own workspace.*?\n(#[^\n]*\n)*", "", crate, flags=re.M).rstrip()

    with open(crate_path, "w", encoding="utf-8") as handle:
        handle.write(
            crate
            + '\n\n[workspace]\nresolver = "3"\nmembers = ["bindings"]\n\n'
            + shared
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
