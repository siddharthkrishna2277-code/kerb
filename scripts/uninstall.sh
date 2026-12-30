#!/usr/bin/env bash
set -euo pipefail

PREFIX="$HOME/.kerb"
BIN_DIR="$HOME/.local/bin"
ASSUME_YES=0

usage() {
    cat <<'EOF'
Usage: uninstall.sh [options]

Remove a Kerb installation created by scripts/install.sh.

Options:
  --prefix <dir>    Install prefix to remove (default: $HOME/.kerb)
  --bin-dir <dir>   Directory containing the kerbc wrapper (default: $HOME/.local/bin)
  --yes, -y         Do not prompt for confirmation
  -h, --help        Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix)
            [[ $# -ge 2 ]] || { echo "error: --prefix requires a directory" >&2; exit 2; }
            PREFIX="$2"
            shift 2
            ;;
        --bin-dir)
            [[ $# -ge 2 ]] || { echo "error: --bin-dir requires a directory" >&2; exit 2; }
            BIN_DIR="$2"
            shift 2
            ;;
        --yes|-y)
            ASSUME_YES=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

canonical_dir_path() {
    local p="$1" tail=""
    if command -v realpath >/dev/null 2>&1; then
        realpath -m -- "$p" 2>/dev/null && return 0
    fi
    while [[ "$p" == */ && "$p" != "/" ]]; do
        p="${p%/}"
    done
    while [[ -n "$p" && "$p" != "/" && ! -d "$p" ]]; do
        tail="/$(basename -- "$p")${tail}"
        p="$(dirname -- "$p")"
    done
    if [[ -d "$p" ]]; then
        local resolved
        resolved="$(cd -P -- "$p" && pwd -P)"
        if [[ "$resolved" == "/" ]]; then
            printf '/%s\n' "${tail#/}"
        else
            printf '%s%s\n' "$resolved" "$tail"
        fi
        return 0
    fi
    printf '%s%s\n' "$p" "$tail"
}

is_unsafe_dir() {
    case "$1" in
        ""|"/"|"$HOME_CANON"|"/bin"|"/boot"|"/dev"|"/etc"|"/home"|"/lib"|"/lib64"|"/opt"|"/proc"|"/root"|"/run"|"/sbin"|"/sys"|"/tmp"|"/usr"|"/var"|"/System"|"/Applications"|"/Library"|"/Users")
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

PREFIX_CANON="$(canonical_dir_path "$PREFIX")"
HOME_CANON="$(canonical_dir_path "$HOME")"
if is_unsafe_dir "$PREFIX_CANON"; then
    echo "error: refusing to remove unsafe prefix '$PREFIX'" >&2
    exit 1
fi
PREFIX="$PREFIX_CANON"

BIN_DIR_CANON="$(canonical_dir_path "$BIN_DIR")"
if is_unsafe_dir "$BIN_DIR_CANON"; then
    echo "error: refusing to use unsafe bin directory '$BIN_DIR'" >&2
    exit 1
fi
BIN_DIR="$BIN_DIR_CANON"

WRAPPER_PATH="$BIN_DIR/kerbc"
if [[ ! -e "$WRAPPER_PATH" && ! -L "$WRAPPER_PATH" && ! -e "$PREFIX" ]]; then
    echo "Nothing to uninstall (neither $WRAPPER_PATH nor $PREFIX exists)."
    exit 0
fi

if [[ "$ASSUME_YES" -ne 1 ]]; then
    echo "This will remove:"
    [[ -e "$WRAPPER_PATH" || -L "$WRAPPER_PATH" ]] && echo "  - $WRAPPER_PATH"
    [[ -e "$PREFIX" ]] && echo "  - $PREFIX"
    printf "Proceed? [y/N] "
    read -r reply
    case "$reply" in
        y|Y|yes|YES) ;;
        *)
            echo "Aborted."
            exit 0
            ;;
    esac
fi

if [[ -e "$WRAPPER_PATH" || -L "$WRAPPER_PATH" ]]; then
    rm -f -- "$WRAPPER_PATH"
    echo "Removed $WRAPPER_PATH"
fi

if [[ -e "$PREFIX" ]]; then
    rm -rf -- "$PREFIX"
    echo "Removed $PREFIX"
fi

echo "Kerb uninstalled."
