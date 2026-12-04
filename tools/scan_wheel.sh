#!/usr/bin/env bash
# Reports anything in a built wheel that should not be published, one count
# per check, and exits 1 if any count is not zero.
#
#     bash tools/scan_wheel.sh target/wheels/<wheel>.whl
#
# Run tools/sanitise_wheel.py first. EPISTAT_PRIVATE_TERMS may name a file of
# extended regular expressions, one per line, kept outside this repository,
# whose matches also fail the scan.
set -uo pipefail

if [ "$#" -ne 1 ]; then
    echo "usage: $0 WHEEL" >&2
    exit 2
fi
tmp=$(mktemp -d) && trap 'rm -rf "$tmp"' EXIT
unzip -q "$1" -d "$tmp" || { echo "cannot unpack $1" >&2; exit 2; }
fail=0
report() {
    printf '  %-28s %s\n' "$1" "$2"
    [ "$2" = "0" ] || fail=1
}
report "build-machine paths:" "$(grep -rlE '/U[s]ers/|/h[o]me/|[A-Za-z]:\\+(Users|a)\\+|[A-Za-z]:/a/' "$tmp" | wc -l | tr -d ' ')"
report "mangled Rust symbols:" "$(grep -rlaE '_ZN[0-9A-Za-z_]+17h[0-9a-f]{16}E' "$tmp" | wc -l | tr -d ' ')"
report "cargo registry paths:" "$(grep -rlaF '.cargo/registry' "$tmp" | wc -l | tr -d ' ')"
report "data files:" "$(find "$tmp" \( -name '*.parquet' -o -name '*.csv' -o -name '*.arrows' -o -name '*.xlsx' \) | wc -l | tr -d ' ')"
report "tests:" "$(find "$tmp" \( -name 'test_*' -o -name 'conftest.py' \) | wc -l | tr -d ' ')"
if [ -n "${EPISTAT_PRIVATE_TERMS:-}" ]; then
    report "private terms:" "$(grep -rIhoEf "$EPISTAT_PRIVATE_TERMS" "$tmp" --exclude='*.cyclonedx.json' | grep -vF 'Author-email:' | wc -l | tr -d ' ')"
fi
if [ "$fail" != "0" ]; then
    echo "  -> not publishable; see above" >&2
    exit 1
fi
echo "  -> clean"
