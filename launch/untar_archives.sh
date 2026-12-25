#!/usr/bin/env bash
#
# untar_archives.sh -- standalone, dependency-free bulk extractor for a folder
# of <job>.tar.gz (+ optional <job>.tar.gz.sha256 sidecar) archives, e.g.
#   carpenter_C38N9BH45O2P_q3_m3_idx169203.tar.gz
#   carpenter_C38N9BH45O2P_q3_m3_idx169203.tar.gz.sha256
#
# Per archive:
#   1. (unless --no-verify) checks the .sha256 sidecar against the tarball;
#      mismatch -> archive is SKIPPED and reported, never extracted.
#   2. Extracts into DEST/<job>/ regardless of whether the tarball contains
#      a top-level "<job>/" folder or bare files (auto-detected, no double
#      nesting either way).
#   3. Skips archives whose DEST/<job>/ already exists and is non-empty
#      (resumable after interruption).
#   4. (only with --delete) removes the .tar.gz and .sha256 after a
#      successful verified extraction.
#
# Archives are processed in parallel (xargs -P). Works with GNU (Linux HPC)
# or BSD (macOS) userland; sha256sum / shasum detected at startup.
#
# Usage:
#   ./untar_archives.sh SRC_DIR                       # extract next to tarballs
#   ./untar_archives.sh SRC_DIR DEST_DIR              # extract elsewhere
#   ./untar_archives.sh SRC_DIR DEST_DIR -j 16        # 16 parallel extractions
#   ./untar_archives.sh SRC_DIR --sha-dir SHA_DIR     # .sha256 files live elsewhere
#   ./untar_archives.sh SRC_DIR --no-verify           # skip checksum pass
#   ./untar_archives.sh SRC_DIR --delete              # remove archives on success
#
# --sha-dir: sidecars are looked up as SHA_DIR/<job>.tar.gz.sha256 (flat
# folder of moved sidecars). Default: same folder as each tarball.
#
# This is a one-off helper, intentionally not part of the package.

set -u

usage() {
    sed -n '2,34p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
}

SRC=""
DEST=""
SHA_DIR=""
JOBS=8
VERIFY=1
DELETE=0

while [ $# -gt 0 ]; do
    case "$1" in
        -j|--jobs)    JOBS="$2"; shift 2 ;;
        --sha-dir)    SHA_DIR="$2"; shift 2 ;;
        --no-verify)  VERIFY=0; shift ;;
        --delete)     DELETE=1; shift ;;
        -h|--help)    usage ;;
        -*)           echo "unknown option: $1" >&2; usage ;;
        *)  if [ -z "$SRC" ]; then SRC="$1"
            elif [ -z "$DEST" ]; then DEST="$1"
            else echo "too many positional args" >&2; usage; fi
            shift ;;
    esac
done

[ -z "$SRC" ] && usage
[ -d "$SRC" ] || { echo "not a directory: $SRC" >&2; exit 1; }
[ -z "$DEST" ] && DEST="$SRC"
mkdir -p "$DEST" || exit 1
if [ -n "$SHA_DIR" ] && [ ! -d "$SHA_DIR" ]; then
    echo "not a directory: $SHA_DIR" >&2
    exit 1
fi

# sha256 tool: GNU coreutils vs macOS/BSD
if command -v sha256sum >/dev/null 2>&1; then
    SHA_CMD="sha256sum"
elif command -v shasum >/dev/null 2>&1; then
    SHA_CMD="shasum -a 256"
else
    if [ "$VERIFY" -eq 1 ]; then
        echo "no sha256sum/shasum found; rerun with --no-verify to proceed unchecked" >&2
        exit 1
    fi
    SHA_CMD=""
fi

export DEST SHA_DIR VERIFY DELETE SHA_CMD

process_one() {
    tgz="$1"
    base="$(basename "$tgz")"
    stem="${base%.tar.gz}"
    outdir="$DEST/$stem"

    # resumable: already extracted and non-empty
    if [ -d "$outdir" ] && [ -n "$(ls -A "$outdir" 2>/dev/null)" ]; then
        echo "SKIP(done)  $base"
        return 0
    fi

    if [ -n "$SHA_DIR" ]; then
        sidecar="$SHA_DIR/$base.sha256"
    else
        sidecar="$tgz.sha256"
    fi
    if [ "$VERIFY" -eq 1 ]; then
        if [ -f "$sidecar" ]; then
            expected="$(awk '{print tolower($1); exit}' "$sidecar")"
            actual="$($SHA_CMD "$tgz" | awk '{print tolower($1)}')"
            if [ "$expected" != "$actual" ]; then
                echo "FAIL(sha)   $base" >&2
                return 1
            fi
        else
            echo "WARN(nosha) $base" >&2
        fi
    fi

    # does the tarball carry its own top-level "<stem>/" dir?
    first_entry="$(tar -tzf "$tgz" 2>/dev/null | head -n 1)"
    if [ -z "$first_entry" ]; then
        echo "FAIL(read)  $base" >&2
        return 1
    fi

    # extract into a temp dir, then atomically rename -> never half-visible
    tmpdir="$DEST/.untar_tmp_$stem.$$"
    rm -rf "$tmpdir"
    mkdir -p "$tmpdir" || return 1

    if ! tar -xzf "$tgz" -C "$tmpdir"; then
        echo "FAIL(tar)   $base" >&2
        rm -rf "$tmpdir"
        return 1
    fi

    case "$first_entry" in
        "$stem/"*|"$stem/")
            mv "$tmpdir/$stem" "$outdir" || { rm -rf "$tmpdir"; return 1; }
            rm -rf "$tmpdir"
            ;;
        *)
            mv "$tmpdir" "$outdir" || { rm -rf "$tmpdir"; return 1; }
            ;;
    esac

    if [ "$DELETE" -eq 1 ] && [ "$VERIFY" -eq 1 ] && [ ! -f "$sidecar" ]; then
        echo "KEEP(nosha) $base: not deleted, no checksum to verify against" >&2
    elif [ "$DELETE" -eq 1 ]; then
        rm -f "$tgz" "$sidecar"
    fi
    echo "OK          $base"
    return 0
}
export -f process_one

total=$(find "$SRC" -maxdepth 1 -name '*.tar.gz' | wc -l | tr -d ' ')
if [ "$total" -eq 0 ]; then
    echo "no .tar.gz files in $SRC"
    exit 0
fi
echo "extracting $total archives from $SRC -> $DEST ($JOBS parallel, verify=$VERIFY, delete=$DELETE)"

find "$SRC" -maxdepth 1 -name '*.tar.gz' -print0 \
    | xargs -0 -n 1 -P "$JOBS" bash -c 'process_one "$1"' _
xargs_rc=$?

echo "----"
done_n=$(find "$DEST" -maxdepth 1 -type d ! -name '.untar_tmp_*' | wc -l | tr -d ' ')
echo "finished: $((done_n - 1)) extracted directories under $DEST"
if [ "$xargs_rc" -ne 0 ]; then
    echo "some archives FAILED (see FAIL lines above); failed tarballs were left in place" >&2
    exit 1
fi
