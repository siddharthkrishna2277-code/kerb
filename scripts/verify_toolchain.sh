#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -x "$root/.venv/bin/python" ]]; then
    python="$root/.venv/bin/python"
else
    python="$(command -v python3)"
fi
if [[ -x "$root/.venv/bin/z3" ]]; then
    z3_bin="$root/.venv/bin/z3"
else
    z3_bin="$(command -v z3)"
fi
if [[ -x "$root/.venv/bin/cvc5" ]]; then
    cvc5_bin="$root/.venv/bin/cvc5"
else
    cvc5_bin="$(command -v cvc5)"
fi
cc="$(command -v cc)"

"$python" --version
"$z3_bin" --version
cvc5_version="$("$cvc5_bin" --version)"
printf '%s\n' "${cvc5_version%%$'\n'*}"
"$python" -c "import z3; print('z3-solver ' + z3.get_version_string())"
"$python" -c "import angr; print('angr ' + angr.__version__)"
cc_version="$("$cc" --version)"
printf '%s\n' "${cc_version%%$'\n'*}"

tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT

printf '(set-logic ALL)\n(declare-const x Int)\n(assert (< x 0))\n(assert (> x 0))\n(check-sat)\n' > "$tmp_dir/test.smt2"
z3_out="$("$z3_bin" -T:5 -smt2 "$tmp_dir/test.smt2")"
test "$z3_out" = "unsat"
cvc5_out="$("$cvc5_bin" --tlimit=5000 --lang=smt2 "$tmp_dir/test.smt2")"
test "$cvc5_out" = "unsat"

printf '#include <stdio.h>\nint main(void){puts("ok");return 0;}\n' > "$tmp_dir/hello.c"
"$cc" -O3 -mavx2 -Wall -Werror -o "$tmp_dir/hello" "$tmp_dir/hello.c"

"$python" -c '
import angr
import sys

project = angr.Project(sys.argv[1], auto_load_libs=False)
assert project.arch.name in ("AMD64", "x86_64"), project.arch.name
print(f"angr loaded {sys.argv[1]} ({project.arch.name})")
' "$tmp_dir/hello"

output="$("$tmp_dir/hello")"
test "$output" = "ok"
printf '%s\n' "$output"
