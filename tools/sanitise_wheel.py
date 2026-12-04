#!/usr/bin/env python3
"""Rewrite the build machine's paths out of a wheel's SBOM, and check none remain.

The compiled extension is built with ``--remap-path-prefix`` (``just wheel``),
so it carries no paths of the build. The CycloneDX SBOM maturin writes into
``.dist-info/sboms/`` names each local crate by its absolute location,
``path+file://`` followed by a home directory, which remapping does not reach. This
rewrites those references to ``path+file:///build``, recomputes the RECORD
line of each file it changed, and then fails if any home-directory path is
left anywhere in the wheel::

    python tools/sanitise_wheel.py target/wheels/epistat-*.whl
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
import shutil
import stat
import sys
import tempfile
import zipfile
from pathlib import Path

VIRTUAL_ROOT = b"path+file:///build"
HOME_PATH = re.compile(rb"(/U[s]ers/|/h[o]me/|[A-Za-z]:\\{1,2}Users\\{1,2})[^\"\s]*")
LOCAL_CRATE = re.compile(rb"path\+file://(/U[s]ers/|/h[o]me/|/[A-Za-z]:/)[^#\"]*")


def record_line(name: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
    return f"{name},sha256={digest.decode()},{len(data)}"


def sanitise(wheel: Path) -> int:
    """Rewrite the wheel in place and return the number of files changed."""
    with zipfile.ZipFile(wheel) as archive:
        infos = archive.infolist()
        contents = {info.filename: archive.read(info) for info in infos}
    changed = {}
    for name, data in contents.items():
        if "/sboms/" in name:
            rewritten = LOCAL_CRATE.sub(VIRTUAL_ROOT, data)
            if rewritten != data:
                changed[name] = rewritten
    if not changed:
        return 0
    record = next(name for name in contents if name.endswith(".dist-info/RECORD"))
    lines = [
        record_line(line.split(",", 1)[0], changed[line.split(",", 1)[0]])
        if line.split(",", 1)[0] in changed
        else line
        for line in contents[record].decode().splitlines()
    ]
    contents[record] = ("\n".join(lines) + "\n").encode()
    contents.update(changed)
    mode = stat.S_IMODE(wheel.stat().st_mode)
    with tempfile.NamedTemporaryFile(suffix=".whl", delete=False) as handle:
        temporary = Path(handle.name)
    with zipfile.ZipFile(temporary, "w") as out:
        for info in infos:
            out.writestr(info, contents[info.filename])
    shutil.move(str(temporary), str(wheel))
    os.chmod(wheel, mode)
    return len(changed)


def remaining(wheel: Path) -> list[str]:
    """Every home-directory path left in the wheel, as ``file: match``."""
    with zipfile.ZipFile(wheel) as archive:
        return [
            f"{name}: {match.decode(errors='replace')[:120]}"
            for name in archive.namelist()
            for match in HOME_PATH.findall(archive.read(name))
        ]


def main(paths: list[str]) -> int:
    if not paths:
        print(__doc__)
        return 2
    failed = False
    for path in paths:
        wheel = Path(path)
        count = sanitise(wheel)
        left = remaining(wheel)
        print(f"{wheel.name}: rewrote {count} file(s), {len(left)} path(s) left")
        for finding in left[:10]:
            print(f"  {finding}")
        failed = failed or bool(left)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
