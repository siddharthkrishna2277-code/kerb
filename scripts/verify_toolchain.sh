#!/usr/bin/env bash
set -euo pipefail

fail() {
    echo "error: $*" >&2
    exit 1
}

root="$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -x "$root/.venv/bin/python" ]]; then
    python="$root/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    python="$(command -v python3)"
else
    fail "Python 3 not found (checked $root/.venv/bin/python and PATH). Install Python 3.10+ or run scripts/install.sh."
fi

if [[ -x "$root/.venv/bin/z3" ]]; then
    z3_bin="$root/.venv/bin/z3"
elif command -v z3 >/dev/null 2>&1; then
    z3_bin="$(command -v z3)"
else
    fail "z3 binary not found (checked $root/.venv/bin/z3 and PATH). Install z3 or run scripts/install.sh."
fi

if [[ -x "$root/.venv/bin/cvc5" ]]; then
    cvc5_bin="$root/.venv/bin/cvc5"
elif command -v cvc5 >/dev/null 2>&1; then
    cvc5_bin="$(command -v cvc5)"
else
    fail "cvc5 binary not found (checked $root/.venv/bin/cvc5 and PATH). Install cvc5 or run scripts/install.sh."
fi

if command -v cc >/dev/null 2>&1; then
    cc="$(command -v cc)"
elif command -v gcc >/dev/null 2>&1; then
    cc="$(command -v gcc)"
elif command -v clang >/dev/null 2>&1; then
    cc="$(command -v clang)"
else
    fail "no C compiler found (checked cc, gcc, clang). Install gcc/clang or build-essential."
fi

"$python" --version
"$z3_bin" --version
cvc5_version="$("$cvc5_bin" --version)"
printf '%s\n' "${cvc5_version%%$'\n'*}"
case "$cvc5_version" in
  *"1.1.2"*) ;;
  *) fail "cvc5 1.1.2 binary required (found: ${cvc5_version%%$'\n'*}); download https://github.com/cvc5/cvc5/releases/download/cvc5-1.1.2/cvc5-Linux-static.zip, unzip, and put the cvc5 binary on PATH (pip cvc5 may not provide a binary)" ;;
esac
"$python" -c "import z3; print('z3-solver ' + z3.get_version_string())" || fail "Python package 'z3-solver' is missing. Run: pip install -r scripts/requirements.lock"
"$python" -c "import angr; print('angr ' + angr.__version__)" || fail "Python package 'angr' is missing. Run: pip install -r scripts/requirements.lock"
cc_version="$("$cc" --version)"
printf '%s\n' "${cc_version%%$'\n'*}"

tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/kerb_toolchain_XXXXXX")"
cleanup() {
    rm -rf -- "$tmp_dir"
}
trap cleanup EXIT HUP INT TERM

printf '(set-logic ALL)\n(declare-const x Int)\n(assert (< x 0))\n(assert (> x 0))\n(check-sat)\n' > "$tmp_dir/test.smt2"
z3_out="$("$z3_bin" -T:5 -smt2 "$tmp_dir/test.smt2")"
test "$z3_out" = "unsat" || fail "unexpected z3 smoke output: $z3_out"
cvc5_out="$("$cvc5_bin" --tlimit=5000 --lang=smt2 "$tmp_dir/test.smt2")"
test "$cvc5_out" = "unsat" || fail "unexpected cvc5 smoke output: $cvc5_out"

printf '#include <stdio.h>\nint main(void){puts("ok");return 0;}\n' > "$tmp_dir/hello.c"
has_avx2() {
    local arch
    arch="$(uname -m 2>/dev/null || true)"
    if [[ "$arch" != "x86_64" && "$arch" != "amd64" ]]; then
        return 1
    fi
    if [[ -r /proc/cpuinfo ]] && grep -qw "avx2" /proc/cpuinfo; then
        return 0
    fi
    if command -v sysctl >/dev/null 2>&1; then
        local feats
        feats="$(sysctl -n machdep.cpu.leaf7_features 2>/dev/null || true)"
        if [[ "$feats" == *AVX2* ]]; then
            return 0
        fi
    fi
    return 1
}

cc_flags=(-O3 -Wall -Werror)
if has_avx2; then
    cc_flags+=(-mavx2)
else
    cc_flags+=(-DKERB_FORCE_SCALAR)
fi
"$cc" "${cc_flags[@]}" -o "$tmp_dir/hello" "$tmp_dir/hello.c"

"$python" -c '
import angr
import sys

project = angr.Project(sys.argv[1], auto_load_libs=False)
assert project.arch.name in ("AMD64", "x86_64", "AARCH64", "ARM64"), project.arch.name
print(f"angr loaded {sys.argv[1]} ({project.arch.name})")
' "$tmp_dir/hello"

output="$("$tmp_dir/hello")"
test "$output" = "ok" || fail "unexpected C smoke output: $output"
printf '%s\n' "$output"
