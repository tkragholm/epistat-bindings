#!/usr/bin/env bash
# Builds the CRAN source tarball of the R package: epistat_<version>.tar.gz in
# r/dist, or in the directory given as the first argument.
#
# A package that is built on CRAN's machines has no network and no access to
# the repository. The tarball therefore carries the core crate beside the R
# crate and every Rust dependency, the epistat git dependency included, as
# source in src/rust/vendor.tar.xz. src/Makevars unpacks it and cargo builds
# from it offline.
#
# Needs network the first time, for cargo vendor, then cargo's cache. Run it
# before R CMD build, not during it.
#
# usage: r/tools/build-tarball.sh [--verify] [output directory]
#   --verify  also build the pruned vendor tree offline, which catches a prune
#             that removed something a build reads before R CMD check does.
set -euo pipefail

verify=0
if [ "${1:-}" = "--verify" ]; then
  verify=1
  shift
fi

repo="$(cd "$(dirname "$0")/../.." && pwd)"
tools="$repo/r/tools"
out="${1:-$repo/r/dist}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"

# Outside the repository, so that cargo finds no .cargo/config.toml above it.
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
pkg="$stage/epistat"
crate="$pkg/src/rust"

echo "==> staging the package"
rsync -a \
  --exclude '/src/rust/target' --exclude '/src/rust/vendor' \
  --exclude '/src/rust/.cargo' --exclude '/src/rust/vendor.tar.xz' \
  --exclude '*.o' --exclude '*.so' --exclude '*.dll' \
  "$repo/r/epistat/" "$pkg/"
mkdir -p "$crate/bindings"
rsync -a "$repo/crates/epistat-bindings/Cargo.toml" "$repo/crates/epistat-bindings/src" \
  "$crate/bindings/"
python3 "$tools/stage-manifest.py" "$repo/Cargo.toml" "$crate/Cargo.toml"

want=$(sed -n 's/^rust-version *= *"\(.*\)"/\1/p' "$crate/Cargo.toml" | head -n 1)
if ! grep -q "^SystemRequirements:.*rustc >= $want" "$pkg/DESCRIPTION"; then
  echo "SystemRequirements in DESCRIPTION does not name rustc >= $want," >&2
  echo "the rust-version of the R crate." >&2
  exit 1
fi

# The R crate keeps a lock of its own, and it has to name the epistat commit
# that the repository's lock names, the one the bindings are written against.
# A lock left at an older commit no longer fits the manifest, and cargo then
# resolves epistat afresh at the head of its main branch without saying so.
echo "==> locking epistat"
epistat_rev() {
  sed -n 's|^source = "git+https://github.com/tkragholm/epistat?[^#]*#\([0-9a-f]*\)"$|\1|p' "$1" | sort -u
}
want_rev=$(epistat_rev "$repo/Cargo.lock")
if [ "$(printf '%s\n' "$want_rev" | grep -c .)" -ne 1 ]; then
  echo "Cargo.lock does not name exactly one epistat commit" >&2
  exit 1
fi
if [ "$(epistat_rev "$crate/Cargo.lock")" != "$want_rev" ]; then
  (cd "$crate" && cargo update epistat-core --precise "$want_rev")
fi
echo "  epistat at ${want_rev:0:8}"

echo "==> vendoring"
(
  cd "$crate"
  cargo vendor vendor > "$stage/vendor-config.toml"
  cp Cargo.lock "$repo/r/epistat/src/rust/Cargo.lock"
)
(cd "$crate" && cargo metadata --format-version 1 --locked > "$stage/metadata.json")
before=$(du -sm "$crate/vendor" | cut -f1)
python3 "$tools/prune-vendor.py" "$crate/vendor" "$stage/metadata.json"
after=$(du -sm "$crate/vendor" | cut -f1)
echo "  vendor tree $before MiB, pruned to $after MiB"

if [ "$verify" -eq 1 ]; then
  echo "==> building the pruned tree offline"
  mkdir -p "$crate/.cargo"
  cp "$stage/vendor-config.toml" "$crate/.cargo/config.toml"
  (
    cd "$crate"
    CARGO_HOME="$stage/cargo-home" cargo build --lib --release --offline --jobs 2 \
      --target-dir "$stage/target" > "$stage/build.log" 2>&1 \
      || { tail -20 "$stage/build.log" >&2; echo "offline build failed" >&2; exit 1; }
  )
  # Source that only a Windows build reads, windows-sys in particular, is
  # checked too when the target is installed.
  if [ -d "$(rustc --print sysroot)/lib/rustlib/x86_64-pc-windows-gnu" ]; then
    echo "==> checking the pruned tree for x86_64-pc-windows-gnu"
    (
      cd "$crate"
      CARGO_HOME="$stage/cargo-home" cargo check --lib --release --offline --jobs 2 \
        --target x86_64-pc-windows-gnu --target-dir "$stage/target" > "$stage/check.log" 2>&1 \
        || { tail -20 "$stage/check.log" >&2; echo "the Windows check failed" >&2; exit 1; }
    )
  else
    echo "  x86_64-pc-windows-gnu is not installed; the Windows sources were not checked"
  fi
  rm -rf "$crate/.cargo"
fi

echo "==> writing inst/AUTHORS"
mkdir -p "$pkg/inst"
python3 "$tools/vendor-authors.py" "$crate/vendor" epistat > "$pkg/inst/AUTHORS"
grep -c '^  Licence:' "$pkg/inst/AUTHORS" | sed 's/^/  crates listed: /'

echo "==> packing"
# The lock file and the cargo source configuration travel with the sources so
# that the build resolves what was vendored. COPYFILE_DISABLE keeps macOS tar
# from storing extended attributes as ._ members, which break on Linux.
cp "$stage/vendor-config.toml" "$crate/vendor-config.toml"
(
  cd "$crate"
  COPYFILE_DISABLE=1 tar cf - vendor Cargo.lock vendor-config.toml | xz -9e -T0 > vendor.tar.xz
  rm -rf vendor vendor-config.toml target
)
if xz -dc "$crate/vendor.tar.xz" | grep -qa '/\._'; then
  echo "the vendor archive holds ._ members" >&2
  exit 1
fi

echo "==> R CMD build"
(cd "$out" && R CMD build "$pkg")
ls -l "$out"/epistat_*.tar.gz
