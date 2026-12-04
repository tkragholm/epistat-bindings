# The release of the Python package: the Windows wheel, built on a Mac.
#
# The wheel goes to PyPI, where everything in it is public and permanent, so
# the build, the rewrite of build-machine paths and the scan are one recipe.

set shell := ["bash", "-uc"]

version := `grep -m1 '^version' python/pyproject.toml | cut -d'"' -f2`
target := "x86_64-pc-windows-msvc"
wheels := "target/wheels"
wheel_file := wheels / "epistat-" + version + "-cp312-abi3-win_amd64.whl"

# The build machine's paths that rustc would embed in the binary, and what it
# embeds instead: the workspace becomes relative, and cargo's home, the
# target directory and the standard library's source become virtual roots. Set as the target's own rustflags
# variable, which cargo joins to the `target-cpu` flag in .cargo/config.toml;
# `RUSTFLAGS` would replace it. None of these paths may contain a space.
cargo_home := env("CARGO_HOME", home_directory() / ".cargo")
target_dir := env("CARGO_TARGET_DIR", justfile_directory() / "target")
# With the rust-src component installed, rustc writes the standard library's
# paths as the local copy of its source in the toolchain, under the home
# directory, rather than as `/rustc/<commit>`.
rust_src := `rustc --print sysroot` / "lib/rustlib/src/rust"
remap_paths := "--remap-path-prefix=" + justfile_directory() + "/= --remap-path-prefix=" + cargo_home + "=/cargo --remap-path-prefix=" + target_dir + "=/target --remap-path-prefix=" + rust_src + "=/rustc/src"
target_rustflags := "CARGO_TARGET_" + replace(uppercase(target), "-", "_") + "_RUSTFLAGS"

_default:
    @just --list --unsorted

# The dist profile has fat LTO, one codegen unit and no symbols. maturin
# cross-compiles for Windows with the xwin it carries.
[doc("Build the Windows wheel, rewrite build-machine paths, and scan it")]
wheel:
    #!/usr/bin/env bash
    set -euo pipefail
    flags={{target_rustflags}}
    export "$flags=${!flags:-} {{remap_paths}}"
    rm -f {{wheel_file}}
    uvx --from 'maturin>=1.9,<2' maturin build --profile dist --target {{target}} \
        -i python3.12 --manifest-path python/Cargo.toml --out {{wheels}}
    python3 tools/sanitise_wheel.py {{wheel_file}}
    uvx twine check --strict {{wheel_file}}
    bash tools/scan_wheel.sh {{wheel_file}}
    ls -lh {{wheel_file}}

# No upload recipe: a release to PyPI is done by hand, with
# `uvx twine upload target/wheels/epistat-<version>-cp312-abi3-win_amd64.whl`, after the wheel's Windows check passes.
