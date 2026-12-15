#!/usr/bin/env bash
# Rename "num_electrons=" to "num_electrons_total=" in extxyz comment lines.
# Uses word-boundary matching so num_electrons_scf (if present) is not touched.
#
# Usage:
#   bash rename_num_electrons.sh file1.extxyz [file2.extxyz ...]
#
# Creates a .bak backup of each file before modifying.

set -euo pipefail

if [ $# -eq 0 ]; then
    echo "Usage: $0 file1.extxyz [file2.extxyz ...]" >&2
    exit 1
fi

for f in "$@"; do
    if [ ! -f "$f" ]; then
        echo "SKIP (not found): $f" >&2
        continue
    fi

    count=$(grep -c ' num_electrons=' "$f" || true)
    if [ "$count" -eq 0 ]; then
        echo "SKIP (no matches): $f"
        continue
    fi

    echo "Renaming $count occurrences in $f ..."
    sed -i.bak 's/ num_electrons=/ num_electrons_total=/g' "$f"
    echo "  Done. Backup at ${f}.bak"
done
