#!/usr/bin/env bash
set -euo pipefail

REPO_URL="${KERB_REPO_URL:-https://github.com/siddharthkrishna2277-code/kerb.git}"
PREFIX="$HOME/.kerb"
BIN_DIR="$HOME/.local/bin"
LOCAL_MODE=0
PYTHON_ARG=""
SKIP_PIP=0

usage() {
    cat <<'EOF'
Usage: install.sh [options]

Install Kerb (kerbc) into a standalone prefix with an isolated Python venv.

Options:
  --prefix <dir>    Install prefix (default: $HOME/.kerb)
  --bin-dir <dir>   Directory for the kerbc wrapper (default: $HOME/.local/bin)
  --local           Install from the current local Kerb checkout instead of git clone
  --python <path>   Python interpreter to use (default: python3)
  --skip-pip        Skip venv creation/pip install (offline/test mode)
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
        --local)
            LOCAL_MODE=1
            shift
            ;;
        --python)
            [[ $# -ge 2 ]] || { echo "error: --python requires a path" >&2; exit 2; }
            PYTHON_ARG="$2"
            shift 2
            ;;
        --skip-pip)
            SKIP_PIP=1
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

if [[ -z "$PREFIX" || "$PREFIX" == "/" ]]; then
    echo "error: refusing to install to unsafe prefix '$PREFIX'" >&2
    exit 1
fi

if [[ -n "$PYTHON_ARG" ]]; then
    if [[ -x "$PYTHON_ARG" ]]; then
        PYTHON_BIN="$(cd "$(dirname "$PYTHON_ARG")" && pwd)/$(basename "$PYTHON_ARG")"
    else
        PYTHON_BIN="$(command -v "$PYTHON_ARG" || true)"
    fi
else
    PYTHON_BIN="$(command -v python3 || true)"
fi

if [[ -z "$PYTHON_BIN" || ! -x "$PYTHON_BIN" ]]; then
    echo "error: Python 3 not found. Install python3 (or pass --python <path>)." >&2
    exit 1
fi

CC_BIN=""
for candidate in cc gcc clang; do
    if command -v "$candidate" >/dev/null 2>&1; then
        CC_BIN="$(command -v "$candidate")"
        break
    fi
done
if [[ -z "$CC_BIN" ]]; then
    echo "error: no C compiler found (checked cc, gcc, clang). Install gcc or clang first." >&2
    exit 1
fi

if ! command -v cvc5 >/dev/null 2>&1; then
    echo "note: optional cvc5 not found (for --dual-solver). Install via: brew install cvc5  OR  download from https://github.com/cvc5/cvc5/releases and add to PATH."
fi

mkdir -p "$PREFIX" "$BIN_DIR"
PREFIX="$(cd "$PREFIX" && pwd)"
BIN_DIR="$(cd "$BIN_DIR" && pwd)"
REPO_DIR="$PREFIX/repo"
VENV_DIR="$PREFIX/venv"

if [[ "$LOCAL_MODE" -eq 1 ]]; then
    SRC_REPO=""
    SCRIPT_PATH="${BASH_SOURCE[0]:-}"
    if [[ -n "$SCRIPT_PATH" && -f "$SCRIPT_PATH" ]]; then
        CANDIDATE="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd)"
        if [[ -f "$CANDIDATE/kerbc.py" ]]; then
            SRC_REPO="$CANDIDATE"
        fi
    fi
    if [[ -z "$SRC_REPO" && -f "$PWD/kerbc.py" ]]; then
        SRC_REPO="$PWD"
    fi
    if [[ -z "$SRC_REPO" ]]; then
        echo "error: --local requires running from a Kerb repository checkout (kerbc.py not found)." >&2
        exit 1
    fi
    if [[ "$REPO_DIR" == "$SRC_REPO" ]]; then
        echo "error: install repo directory matches source directory ($SRC_REPO)" >&2
        exit 1
    fi
    rm -rf "$REPO_DIR"
    mkdir -p "$REPO_DIR"
    tar -C "$SRC_REPO" \
        --exclude='.git' \
        --exclude='.venv' \
        --exclude='build' \
        --exclude='.pytest_cache' \
        --exclude='__pycache__' \
        -cf - . | tar -C "$REPO_DIR" -xf -
else
    if ! command -v git >/dev/null 2>&1; then
        echo "error: git is required for remote installation." >&2
        exit 1
    fi
    TMP_CLONE="$(mktemp -d "${PREFIX}/repo_tmp_XXXXXX")"
    trap 'rm -rf "$TMP_CLONE"' EXIT
    git clone --depth 1 "$REPO_URL" "$TMP_CLONE/repo"
    rm -rf "$REPO_DIR"
    mv "$TMP_CLONE/repo" "$REPO_DIR"
    rm -rf "$TMP_CLONE"
    trap - EXIT
fi

if [[ "$SKIP_PIP" -eq 1 ]]; then
    if [[ -x "$VENV_DIR/bin/python" ]]; then
        WRAPPER_PY="$VENV_DIR/bin/python"
    else
        WRAPPER_PY="$PYTHON_BIN"
    fi
else
    if [[ ! -x "$VENV_DIR/bin/python" ]]; then
        "$PYTHON_BIN" -m venv "$VENV_DIR"
    fi
    "$VENV_DIR/bin/python" -m pip install --upgrade pip
    "$VENV_DIR/bin/python" -m pip install z3-solver angr
    WRAPPER_PY="$VENV_DIR/bin/python"
fi

if [[ -f "$REPO_DIR/SKILL.md" ]]; then
    cp "$REPO_DIR/SKILL.md" "$PREFIX/SKILL.md"
fi

WRAPPER_PATH="$BIN_DIR/kerbc"
{
    printf '#!/usr/bin/env bash\n'
    printf 'set -euo pipefail\n'
    printf 'exec %q %q "$@"\n' "$WRAPPER_PY" "$REPO_DIR/kerbc.py"
} > "$WRAPPER_PATH"
chmod +x "$WRAPPER_PATH"

echo "Running post-install smoke checks..."
"$WRAPPER_PATH" --version
"$WRAPPER_PATH" check "$REPO_DIR/examples/linear_layer.krb"

echo ""
echo "Kerb installed successfully."
echo "  CLI wrapper : $WRAPPER_PATH"
echo "  Prefix      : $PREFIX"
echo "  C compiler  : $CC_BIN"
echo "  Agent guide : $PREFIX/SKILL.md"

case ":$PATH:" in
    *":$BIN_DIR:"*)
        echo "  PATH status : $BIN_DIR is already on PATH."
        ;;
    *)
        echo ""
        echo "Add kerbc to your PATH (this installer does not edit shell rc files):"
        printf '  export PATH="%s:$PATH"\n' "$BIN_DIR"
        ;;
esac

echo ""
echo "AI coding agent starter prompt:"
echo "  Read $PREFIX/SKILL.md, run kerbc pkg init my_app, and build a verified app using kerbc build --json --dual-solver."
