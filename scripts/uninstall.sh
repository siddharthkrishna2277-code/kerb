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

if [[ -z "$PREFIX" || "$PREFIX" == "/" || "$PREFIX" == "$HOME" ]]; then
    echo "error: refusing to remove unsafe prefix '$PREFIX'" >&2
    exit 1
fi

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
    rm -f "$WRAPPER_PATH"
    echo "Removed $WRAPPER_PATH"
fi

if [[ -e "$PREFIX" ]]; then
    rm -rf "$PREFIX"
    echo "Removed $PREFIX"
fi

echo "Kerb uninstalled."
