import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from src.backend import compile_c
from src.codegen_c import generate_c
from src.parser import parse
from src.typecheck import typecheck
from src.verifier import VerificationError, verify
from src.verify_binary import BinaryVerificationError, confirm_binary

ROOT = Path(__file__).resolve().parent.parent
STAGE2_BIN = ROOT / "build" / "kerbc-stage2"

# 36 distinct broken Stage 3 mutations covering every verified bug class in Kerb.
STAGE3_MUTATIONS: list[tuple[str, str]] = [
    # --- 1..6: Slice<T> out-of-bounds reads/writes ---
    (
        "slice_neg_read",
        "fn f(s Slice<int>) int requires s.len > 0 { return s[-1] }\nfn main() int { return 0 }\n",
    ),
    (
        "slice_eq_len_read",
        "fn f(s Slice<int>) int requires s.len > 0 { return s[s.len] }\nfn main() int { return 0 }\n",
    ),
    (
        "slice_neg_write",
        "fn f(s Slice<f32>) int requires s.len > 0 { let mut m = s\n m[-1] = 1.0\n return 0 }\nfn main() int { return 0 }\n",
    ),
    (
        "slice_eq_len_write",
        'fn f(s Slice<str>) int requires s.len > 0 { let mut m = s\n m[s.len] = "x"\n return 0 }\nfn main() int { return 0 }\n',
    ),
    (
        "slice_loop_off_by_one",
        "fn f(s Slice<int>) int requires s.len > 0 && s.len <= 100 {\n"
        "    let mut i = 0\n"
        "    while i <= s.len invariant i >= 0 && i <= s.len + 1 decreases s.len + 1 - i {\n"
        "        let v = s[i]\n"
        "        i = i + 1\n"
        "    }\n"
        "    return 0\n"
        "}\n"
        "fn main() int { return 0 }\n",
    ),
    (
        "slice_zeros_oob",
        "fn f(n int) int requires n >= 1 && n <= 10 { let s = slice_zeros_bool(n)\n if s[n] { return 1 } else { return 0 } }\nfn main() int { return 0 }\n",
    ),
    # --- 7..11: str_byte_at & str_slice out-of-bounds ---
    (
        "str_byte_neg",
        "fn f(s str) int requires str_len(s) > 0 { return str_byte_at(s, -1) }\nfn main() int { return 0 }\n",
    ),
    (
        "str_byte_eq_len",
        "fn f(s str) int requires str_len(s) > 0 { return str_byte_at(s, str_len(s)) }\nfn main() int { return 0 }\n",
    ),
    (
        "str_byte_loop_obo",
        "fn f(s str) int requires str_len(s) <= 100 {\n"
        "    let mut i = 0\n"
        "    let n = str_len(s)\n"
        "    let mut c = 0\n"
        "    while i <= n invariant i >= 0 && i <= n + 1 && c >= 0 && c <= 255 decreases n + 1 - i {\n"
        "        c = str_byte_at(s, i)\n"
        "        i = i + 1\n"
        "    }\n"
        "    return c\n"
        "}\n"
        "fn main() int { return 0 }\n",
    ),
    (
        "str_slice_start_gt_end",
        "fn f(s str) str requires str_len(s) >= 2 { return str_slice(s, 2, 1) }\nfn main() int { return 0 }\n",
    ),
    (
        "str_slice_end_gt_len",
        "fn f(s str) str requires str_len(s) >= 1 && str_len(s) < 100 { return str_slice(s, 0, str_len(s) + 1) }\nfn main() int { return 0 }\n",
    ),
    # --- 12..17: 2D/4D tensor dimensions, head counts, weight byte bounds ---
    (
        "tensor_2d_matmul_cols_ne_rows",
        "fn f(a Tensor<f32, [M, K]>, b Tensor<f32, [P, N]>) Tensor<f32, [M, N]> { return matmul(a, b) }\nfn main() int { return 0 }\n",
    ),
    (
        "tensor_2d_add_shape_mismatch",
        "fn f(a Tensor<f32, [M, K]>, b Tensor<f32, [M, N]>) Tensor<f32, [M, K]> { return tensor_add(a, b) }\nfn main() int { return 0 }\n",
    ),
    (
        "tensor_4d_head_mismatch",
        "fn f(q Tensor<f32, [B, H1, T, D]>, k Tensor<f32, [B, H2, D, S]>) Tensor<f32, [B, H1, T, S]>\n"
        "    requires q.dim0 == k.dim0 && q.cols == k.rows\n"
        "{ return matmul_batched_4d(q, k) }\n"
        "fn main() int { return 0 }\n",
    ),
    (
        "tensor_4d_batch_mismatch",
        "fn f(q Tensor<f32, [B1, H, T, D]>, k Tensor<f32, [B2, H, D, S]>) Tensor<f32, [B1, H, T, S]> { return matmul_batched_4d(q, k) }\n"
        "fn main() int { return 0 }\n",
    ),
    (
        "weights_slice_2d_oob",
        "fn f(w Weights) Tensor<f32, [2, 4]> requires w.size >= 31 { return weights_slice_f32(w, 0, 2, 4) }\nfn main() int { return 0 }\n",
    ),
    (
        "weights_slice_4d_oob",
        "fn f(w Weights) Tensor<f32, [2, 2, 2, 2]> requires w.size >= 60 { return weights_slice_f32_4d(w, 0, 2, 2, 2, 2) }\nfn main() int { return 0 }\n",
    ),
    # --- 18..23: int64_t arithmetic overflow and div/mod by zero ---
    (
        "i64_add_overflow",
        "fn f(a int, b int) int requires a >= 0 && b >= 0 { return a + b }\nfn main() int { return 0 }\n",
    ),
    (
        "i64_mul_overflow",
        "fn f(r int, c int) int requires r > 0 && c > 0 { return r * c * 4 }\nfn main() int { return 0 }\n",
    ),
    (
        "i64_div_min_neg1",
        "fn f(a int, b int) int requires b != 0 { return a / b }\nfn main() int { return 0 }\n",
    ),
    (
        "i64_sub_underflow",
        "fn f(a int, b int) int { return a - b }\nfn main() int { return 0 }\n",
    ),
    (
        "div_by_zero_unguarded",
        "fn f(a int, b int) int requires a >= -100 && a <= 100 && b >= 0 && b <= 100 { return a / b }\nfn main() int { return 0 }\n",
    ),
    (
        "mod_by_zero_unguarded",
        "fn f(a int, b int) int requires a >= 0 && a <= 100 && b >= 0 && b <= 100 { return a % b }\nfn main() int { return 0 }\n",
    ),
    # --- 24..29: while loop base case, inductive step, termination, post/return ---
    (
        "loop_bad_base_case",
        "fn f(n int) int requires n > 0 && n <= 10 {\n"
        "    let mut i = 1\n"
        "    while i < n invariant i == 0 decreases n - i { i = i + 1 }\n"
        "    return i\n"
        "}\n"
        "fn main() int { return 0 }\n",
    ),
    (
        "loop_bad_inductive_step",
        "fn f(n int) int requires n > 0 && n <= 10 {\n"
        "    let mut i = 0\n"
        "    while i < n invariant i >= 0 && i < n decreases n - i { i = i + 1 }\n"
        "    return i\n"
        "}\n"
        "fn main() int { return 0 }\n",
    ),
    (
        "loop_non_decreasing",
        "fn f(n int) int requires n > 0 && n <= 10 {\n"
        "    let mut i = 0\n"
        "    while i < n invariant i >= 0 && i <= n decreases n - i { i = i }\n"
        "    return i\n"
        "}\n"
        "fn main() int { return 0 }\n",
    ),
    (
        "loop_negative_decreases",
        "fn f(n int) int requires n >= 0 && n <= 10 {\n"
        "    let mut i = 0\n"
        "    while i <= n invariant i >= 0 && i <= n + 1 decreases n - i { i = i + 1 }\n"
        "    return i\n"
        "}\n"
        "fn main() int { return 0 }\n",
    ),
    (
        "loop_post_unsatisfied_ensures",
        "fn f(n int) int requires n >= 0 && n <= 10 ensures result == n + 1 {\n"
        "    let mut i = 0\n"
        "    while i < n invariant i >= 0 && i <= n decreases n - i { i = i + 1 }\n"
        "    return i\n"
        "}\n"
        "fn main() int { return 0 }\n",
    ),
    (
        "loop_early_return_violates_ensures",
        "fn f(n int) int requires n > 0 && n <= 10 ensures result > 5 {\n"
        "    let mut i = 0\n"
        "    while i < n invariant i >= 0 && i <= n decreases n - i {\n"
        "        if i == 0 { return 1 }\n"
        "        i = i + 1\n"
        "    }\n"
        "    return n + 6\n"
        "}\n"
        "fn main() int { return 0 }\n",
    ),
    # --- 30..36: path_safe/cmd_allowed, aliasing, arg_at, struct invariants ---
    (
        "unguarded_path_safe",
        'fn req_ps(r str, t str) bool requires path_safe(r, t) { return true }\n'
        'fn f() bool { return req_ps("ws", "ws/ok.txt") }\n'
        "fn main() int { return 0 }\n",
    ),
    (
        "unguarded_cmd_allowed",
        'fn req_ca(p str, c str) bool requires cmd_allowed(p, c) { return true }\n'
        'fn f() bool { return req_ca("echo ", "echo hi") }\n'
        "fn main() int { return 0 }\n",
    ),
    (
        "same_len_path_safe_literal_alias",
        'fn req_ps(r str, t str) bool requires path_safe(r, t) { return true }\n'
        'fn f() bool { if path_safe("ws", "safe.txt") { return req_ps("ws", "../a.txt") }\n return false }\n'
        "fn main() int { return 0 }\n",
    ),
    (
        "same_len_path_safe_param_alias",
        "fn req_ps(r str, t str) bool requires path_safe(r, t) { return true }\n"
        "fn f(r str, a str, b str) bool requires path_safe(r, a) && str_len(a) == str_len(b) { return req_ps(r, b) }\n"
        "fn main() int { return 0 }\n",
    ),
    (
        "slice_str_no_alias",
        'fn req_ps(r str, t str) bool requires path_safe(r, t) { return true }\n'
        "fn f() bool {\n"
        "    let mut s = slice_zeros_str(2)\n"
        '    s[0] = "safe.txt"\n'
        '    s[1] = "../a.txt"\n'
        '    if path_safe("ws", s[0]) { return req_ps("ws", s[1]) }\n'
        "    return false\n"
        "}\n"
        "fn main() int { return 0 }\n",
    ),
    (
        "arg_at_unguarded",
        "fn f(i int) str requires i >= 0 { return arg_at(i) }\nfn main() int { return 0 }\n",
    ),
    (
        "struct_ensures_violated",
        "struct Acc { bal int }\n"
        "fn f(a Acc, d int) Acc\n"
        "    requires a.bal >= 0 && a.bal <= 100 && d >= 1 && d <= 100\n"
        "    ensures result.bal == a.bal + d\n"
        "{ return Acc { bal: a.bal - d } }\n"
        "fn main() int { return 0 }\n",
    ),
    (
        "f32_nan_contract_cmp",
        "fn f(a f32, b f32) bool ensures result == true { let r = a / b\n return r == r }\nfn main() int { return 0 }\n",
    ),
    (
        "f32_prec_contract_cmp",
        "fn f(a f32, b f32) bool requires a > 0.0 && b > 0.0 ensures result == true { return (a + b) > a }\nfn main() int { return 0 }\n",
    ),
    (
        "f32_div_by_zero",
        "fn f(a f32, b f32) f32 { return a / b }\nfn main() int { return 0 }\n",
    ),
    (
        "unaligned_weights_slice_f32",
        "fn f(w Weights) Tensor<f32, [1, 4]> requires w.size >= 32 { return weights_slice_f32(w, 1, 1, 4) }\nfn main() int { return 0 }\n",
    ),
    (
        "spec_oob_str_byte_at",
        "fn f(s str) int requires str_len(s) == 1 ensures str_byte_at(s, 999) >= 0 { return 0 }\nfn main() int { return 0 }\n",
    ),
    # --- 42..44: spec fn reference-spec equivalence violations ---
    (
        "spec_fn_off_by_one",
        "spec fn inc_spec(x int) int { return x + 1 }\n"
        "fn f(x int) int requires x >= 0 && x <= 100 ensures result == inc_spec(x) { return x + 2 }\n"
        "fn main() int { return 0 }\n",
    ),
    (
        "spec_fn_wrong_branch",
        "spec fn clamp_s(x int, lo int, hi int) int {\n"
        "    if x < lo { return lo }\n"
        "    if x > hi { return hi }\n"
        "    return x\n"
        "}\n"
        "fn f(x int, lo int, hi int) int requires lo <= hi ensures result == clamp_s(x, lo, hi) {\n"
        "    if x < lo { return lo }\n"
        "    if x > hi { return lo }\n"
        "    return x\n"
        "}\n"
        "fn main() int { return 0 }\n",
    ),
    (
        "spec_fn_nested_wrong_diff",
        "spec fn abs_d(a int, b int) int { if a >= b { return a - b }\n return b - a }\n"
        "spec fn dist_plus1(a int, b int) int { return abs_d(a, b) + 1 }\n"
        "fn f(a int, b int) int\n"
        "    requires a >= -1000 && a <= 1000 && b >= -1000 && b <= 1000\n"
        "    ensures result == dist_plus1(a, b)\n"
        "{ return a - b + 1 }\n"
        "fn main() int { return 0 }\n",
    ),
    # --- 45: while loop callee mutation soundness ---
    (
        "while_loop_callee_mutation_clobber",
        "struct Box { v Slice<int> }\n"
        "fn clobber(b Box) int requires b.v.len >= 1 { b.v[0] = 99\n return 0 }\n"
        "fn f() int ensures result == 0 {\n"
        "    let b = Box { v: slice_zeros_int(4) }\n"
        "    let mut i = 0\n"
        "    while i < 1 invariant i >= 0 && i <= 1 && b.v.len >= 1 decreases 1 - i {\n"
        "        clobber(b)\n"
        "        i = i + 1\n"
        "    }\n"
        "    return b.v[0]\n"
        "}\n"
        "fn main() int { return 0 }\n",
    ),
]


def _compiler_cmd() -> list[str]:
    if STAGE2_BIN.is_file():
        return [str(STAGE2_BIN)]
    return [sys.executable, str(ROOT / "kerbc.py")]


def test_stage3_mutation_suite_zero_false_accepts(tmp_path):
    assert len(STAGE3_MUTATIONS) >= 30
    compiler = _compiler_cmd()
    false_accepts_python_single: list[str] = []
    false_accepts_python_dual: list[str] = []
    false_accepts_cli_single: list[str] = []
    false_accepts_cli_dual: list[str] = []

    for name, source in STAGE3_MUTATIONS:
        prog = parse(source, filename=f"{name}.krb")
        typecheck(prog)

        # Python Stage 3 (default Z3)
        try:
            verify(prog, dual_solver=False)
            false_accepts_python_single.append(name)
        except VerificationError:
            pass

        # Python Stage 3 (--dual-solver Z3 + CVC5)
        try:
            verify(prog, dual_solver=True)
            false_accepts_python_dual.append(name)
        except VerificationError:
            pass

        src_file = tmp_path / f"{name}.krb"
        src_file.write_text(source, encoding="utf-8")

        # Native kerbc build (default Z3) -> must abort at Stage 3 with no binary
        out_single = tmp_path / f"{name}_single_bin"
        r1 = subprocess.run(
            [*compiler, "build", "--json", str(src_file), "-o", str(out_single)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if r1.returncode == 0 or out_single.exists():
            false_accepts_cli_single.append(name)
        else:
            p1 = json.loads(r1.stdout)
            assert p1["stage"] == 3, f"{name} single unexpected stage: {p1}"
            assert p1["solvers"] == ["z3"]

        # Native kerbc build (--dual-solver Z3 + CVC5) -> must abort at Stage 3 with no binary
        out_dual = tmp_path / f"{name}_dual_bin"
        r2 = subprocess.run(
            [*compiler, "build", "--dual-solver", "--json", str(src_file), "-o", str(out_dual)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if r2.returncode == 0 or out_dual.exists():
            false_accepts_cli_dual.append(name)
        else:
            p2 = json.loads(r2.stdout)
            assert p2["stage"] == 3, f"{name} dual unexpected stage: {p2}"
            assert p2["solvers"] == ["z3", "cvc5"]

    assert false_accepts_python_single == []
    assert false_accepts_python_dual == []
    assert false_accepts_cli_single == []
    assert false_accepts_cli_dual == []


def test_freeze_contracts_mutation_suite_zero_false_accepts(tmp_path):
    compiler = _compiler_cmd()
    ref = tmp_path / "ref.krb"
    ref.write_text(
        "spec fn ref_add(x int, y int) int { return x + y }\n"
        "fn guard_add(x int, y int) int\n"
        "    requires x >= 0 && x <= 100 && y >= 0 && y <= 100\n"
        "    ensures result == ref_add(x, y)\n"
        "{ return x + y }\n"
        "fn main() int { return guard_add(1, 2) }\n",
        encoding="utf-8",
    )

    mutations = {
        "removed_requires": (
            "spec fn ref_add(x int, y int) int { return x + y }\n"
            "fn guard_add(x int, y int) int\n"
            "    ensures result == ref_add(x, y)\n"
            "{ return 0 }\n"
            "fn main() int { return 0 }\n"
        ),
        "weakened_ensures": (
            "spec fn ref_add(x int, y int) int { return x + y }\n"
            "fn guard_add(x int, y int) int\n"
            "    requires x >= 0 && x <= 100 && y >= 0 && y <= 100\n"
            "    ensures result >= x\n"
            "{ return x + y }\n"
            "fn main() int { return 0 }\n"
        ),
        "dropped_function": (
            "spec fn ref_add(x int, y int) int { return x + y }\n"
            "fn main() int { return 0 }\n"
        ),
        "edited_spec_fn_body": (
            "spec fn ref_add(x int, y int) int { return x + y + 1 }\n"
            "fn guard_add(x int, y int) int\n"
            "    requires x >= 0 && x <= 100 && y >= 0 && y <= 100\n"
            "    ensures result == ref_add(x, y)\n"
            "{ return x + y + 1 }\n"
            "fn main() int { return guard_add(1, 2) }\n"
        ),
    }

    # Also test adding a requires clause to a frozen function that originally had zero requires clauses
    ref_no_req = tmp_path / "ref_no_req.krb"
    ref_no_req.write_text(
        "fn half(x int) int ensures result == x { return x }\nfn main() int { return 0 }\n",
        encoding="utf-8",
    )
    added_req = tmp_path / "added_requires.krb"
    added_req.write_text(
        "fn half(x int) int requires x == 0 ensures result == x { return 0 }\nfn main() int { return 0 }\n",
        encoding="utf-8",
    )
    res_add = subprocess.run(
        [*compiler, "check", "--dual-solver", "--json", "--freeze-contracts", str(ref_no_req), str(added_req)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_add.returncode == 1, "added_requires unexpectedly passed freeze check"

    for mut_name, body in mutations.items():
        mut_path = tmp_path / f"{mut_name}.krb"
        mut_path.write_text(body, encoding="utf-8")
        out_bin = tmp_path / f"{mut_name}_bin"
        res = subprocess.run(
            [*compiler, "build", "--dual-solver", "--json", "--freeze-contracts", str(ref), str(mut_path), "-o", str(out_bin)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res.returncode == 1, f"{mut_name} unexpectedly passed freeze check"
        payload = json.loads(res.stdout)
        assert payload["stage"] == 1
        assert not out_bin.exists()


def test_stage6_elf_mutation_suite_rejects_and_deletes(tmp_path):
    # 1. Wrong implementation violating scalar contract
    spec1 = parse(
        "fn inc(x int) int requires x >= 0 && x <= 100 ensures result == x + 1 { return x + 1 }\n"
        "fn main() int { return 0 }\n",
        filename="mut_s6_scalar.krb",
    )
    typecheck(spec1)
    bad1_c = tmp_path / "mut_s6_scalar.c"
    bad1_c.write_text(
        "#include <stdint.h>\n"
        "int64_t inc(int64_t x) { return x; }\n"
        "int main(void) { return (int)inc(0); }\n",
        encoding="utf-8",
    )
    bad1_elf = tmp_path / "mut_s6_scalar_elf"
    compile_c(bad1_c, bad1_elf)
    with pytest.raises(BinaryVerificationError):
        confirm_binary(bad1_elf, spec1)
    assert not bad1_elf.exists()

    # 2. Broken loop implementation violating loop ensures
    spec2 = parse(
        "fn count_up(n int) int requires n >= 0 && n <= 16 ensures result == n {\n"
        "    let mut i = 0\n"
        "    while i < n invariant i >= 0 && i <= n decreases n - i { i = i + 1 }\n"
        "    return i\n"
        "}\n"
        "fn main() int { return 0 }\n",
        filename="mut_s6_loop.krb",
    )
    typecheck(spec2)
    bad2_c = tmp_path / "mut_s6_loop.c"
    bad2_c.write_text(
        "#include <stdint.h>\n"
        "int64_t count_up(int64_t n) { int64_t i = 0; while (i < n) { i += 1; } return i - 1; }\n"
        "int main(void) { return (int)count_up(0); }\n",
        encoding="utf-8",
    )
    bad2_elf = tmp_path / "mut_s6_loop_elf"
    compile_c(bad2_c, bad2_elf)
    with pytest.raises(BinaryVerificationError):
        confirm_binary(bad2_elf, spec2)
    assert not bad2_elf.exists()

    # 3. Direct ELF machine-code byte mutation inside verified function body -> Stage 6 rejects and deletes
    good_src = (
        "fn double_safe(x int) int requires x >= 0 && x <= 100 ensures result == x + x {\n"
        "    return x + x\n"
        "}\n"
        "fn main() int { return 0 }\n"
    )
    good_prog = parse(good_src, filename="mut_elf_bytes.krb")
    typecheck(good_prog)
    verify(good_prog)
    good_c = tmp_path / "good_bytes.c"
    good_c.write_text(generate_c(good_prog), encoding="utf-8")
    mut_elf = tmp_path / "mut_elf_bytes_bin"
    compile_c(good_c, mut_elf)

    nm = subprocess.run(["nm", "--defined-only", str(mut_elf)], capture_output=True, text=True, check=True)
    fn_addr = None
    for line in nm.stdout.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[2] == "double_safe":
            fn_addr = int(parts[0], 16)
            break
    assert fn_addr is not None

    objdump = subprocess.run(
        ["readelf", "-S", "-W", str(mut_elf)], capture_output=True, text=True, check=True
    )
    text_vaddr = text_off = None
    for line in objdump.stdout.splitlines():
        if " .text " in line:
            cols = line.split()
            idx = cols.index(".text")
            # PROGBITS Addr Off Size
            text_vaddr = int(cols[idx + 2], 16)
            text_off = int(cols[idx + 3], 16)
            break
    assert text_vaddr is not None and text_off is not None

    raw = bytearray(mut_elf.read_bytes())
    file_off = text_off + (fn_addr - text_vaddr)
    # Overwrite the first 6 bytes of double_safe with `xor eax, eax; ret; nop; nop; nop` (returns 0 instead of x + x)
    raw[file_off : file_off + 6] = b"\x31\xc0\xc3\x90\x90\x90"
    mut_elf.write_bytes(bytes(raw))

    with pytest.raises(BinaryVerificationError):
        confirm_binary(mut_elf, good_prog)
    assert not mut_elf.exists()

    # 4. Unchecked inline slice access out-of-bounds in hand-crafted C ELF -> Stage 6 catches and deletes
    spec_oob = parse(
        "fn bad_oob(s Slice<int>) int requires s.len > 0 ensures result >= 0 { return 0 }\n"
        "fn main() int { return 0 }\n",
        filename="mut_s6_slice_oob.krb",
    )
    typecheck(spec_oob)
    oob_c = tmp_path / "mut_s6_slice_oob.c"
    oob_c.write_text(
        '#include "kerb_kernels.h"\n'
        "int64_t bad_oob(KerbSlice s) {\n"
        "    int64_t v = kerb_slice_get_int_unchecked(s, s.len);\n"
        "    return v >= 0 ? v : 0;\n"
        "}\n"
        "int64_t kerb_main(void) { return 0; }\n"
        "int main(void) { KerbSlice s = kerb_slice_zeros_int(1); return (int)bad_oob(s); }\n",
        encoding="utf-8",
    )
    oob_elf = tmp_path / "mut_s6_slice_oob_elf"
    compile_c(oob_c, oob_elf)
    with pytest.raises(BinaryVerificationError) as exc_oob:
        confirm_binary(oob_elf, spec_oob)
    assert "out of bounds" in str(exc_oob.value)
    assert not oob_elf.exists()

    # 5. Hand-crafted ELF violating a spec fn ensures contract -> Stage 6 catches and deletes
    spec_eq = parse(
        "spec fn abs_s(x int) int { if x < 0 { return -x }\n return x }\n"
        "fn fast_abs(x int) int\n"
        "    requires x > -1000 && x < 1000\n"
        "    ensures result == abs_s(x)\n"
        "{ if x < 0 { return -x }\n return x }\n"
        "fn main() int { return 0 }\n",
        filename="mut_s6_spec_fn.krb",
    )
    typecheck(spec_eq)
    bad_spec_c = tmp_path / "mut_s6_spec_fn.c"
    bad_spec_c.write_text(
        "#include <stdint.h>\n"
        "int64_t fast_abs(int64_t x) { return x < 0 ? -x + 1 : x; }\n"
        "int main(void) { return (int)fast_abs(0); }\n",
        encoding="utf-8",
    )
    bad_spec_elf = tmp_path / "mut_s6_spec_fn_elf"
    compile_c(bad_spec_c, bad_spec_elf)
    with pytest.raises(BinaryVerificationError):
        confirm_binary(bad_spec_elf, spec_eq)
    assert not bad_spec_elf.exists()


def test_pkg_supply_chain_mutation_suite_zero_false_accepts(tmp_path):
    compiler = _compiler_cmd()

    # 1. Unverified dependency (div-by-zero / broken spec fn) rejected by pkg install (no kerb.lock written)
    p1 = tmp_path / "sc_unverified"
    d1 = p1 / "packages" / "bad_dep"
    (d1 / "src").mkdir(parents=True)
    (d1 / "kerb.toml").write_text(
        '[package]\nname = "bad_dep"\nversion = "0.1.0"\nentry = "src/lib.krb"\n\n[dependencies]\n',
        encoding="utf-8",
    )
    (d1 / "src" / "lib.krb").write_text(
        "spec fn s(x int) int { return x + 1 }\n"
        "fn bad(x int) int requires x >= 0 && x <= 10 ensures result == s(x) { return x + 2 }\n",
        encoding="utf-8",
    )
    (p1 / "kerb.toml").write_text(
        '[package]\nname = "sc_unverified"\nversion = "0.1.0"\nentry = "src/main.krb"\n\n'
        '[dependencies]\nbad_dep = { path = "packages/bad_dep" }\n',
        encoding="utf-8",
    )
    r1 = subprocess.run([*compiler, "pkg", "install", "--json"], cwd=p1, capture_output=True, text=True, timeout=60)
    assert r1.returncode == 1
    assert not (p1 / "kerb.lock").exists()

    # 2. Post-install 1-byte tamper of locked .krb rejected by both pkg verify and build
    p2 = tmp_path / "sc_tamper"
    d2 = p2 / "packages" / "good_dep"
    (p2 / "src").mkdir(parents=True)
    (d2 / "src").mkdir(parents=True)
    (d2 / "kerb.toml").write_text(
        '[package]\nname = "good_dep"\nversion = "0.1.0"\nentry = "src/lib.krb"\n\n[dependencies]\n',
        encoding="utf-8",
    )
    lib2 = d2 / "src" / "lib.krb"
    lib2.write_text("fn ok_fn(x int) int requires x >= 0 && x <= 10 { return x + 1 }\n", encoding="utf-8")
    (p2 / "kerb.toml").write_text(
        '[package]\nname = "sc_tamper"\nversion = "0.1.0"\nentry = "src/main.krb"\n\n'
        '[dependencies]\ngood_dep = { path = "packages/good_dep" }\n',
        encoding="utf-8",
    )
    (p2 / "src" / "main.krb").write_text('import "good_dep"\nfn main() int { return ok_fn(1) }\n', encoding="utf-8")
    r2_ok = subprocess.run([*compiler, "pkg", "install"], cwd=p2, capture_output=True, text=True, timeout=60)
    assert r2_ok.returncode == 0, r2_ok.stdout + r2_ok.stderr
    lib2.write_text(lib2.read_text(encoding="utf-8") + " ", encoding="utf-8")
    r2_v = subprocess.run([*compiler, "pkg", "verify", "--json"], cwd=p2, capture_output=True, text=True, timeout=60)
    assert r2_v.returncode == 1
    out2 = tmp_path / "sc_tamper_bin"
    r2_b = subprocess.run([*compiler, "build", "src/main.krb", "-o", str(out2)], cwd=p2, capture_output=True, text=True, timeout=60)
    assert r2_b.returncode == 1
    assert not out2.exists()

    # 3. Unpinned git dependency (missing 40-hex rev) rejected by pkg install
    p3 = tmp_path / "sc_unpinned_git"
    p3.mkdir()
    (p3 / "kerb.toml").write_text(
        '[package]\nname = "sc_unpinned"\nversion = "0.1.0"\nentry = "src/main.krb"\n\n'
        '[dependencies]\nfoo = { git = "https://example.invalid/foo.git" }\n',
        encoding="utf-8",
    )
    r3 = subprocess.run([*compiler, "pkg", "install", "--json"], cwd=p3, capture_output=True, text=True, timeout=60)
    assert r3.returncode == 1
    assert not (p3 / "kerb.lock").exists()

    # 4. Malicious package name (../escape or shell metacharacters) rejected by pkg install
    for bad_name in ("../escape", "bad;rm"):
        p4 = tmp_path / f"sc_mal_{abs(hash(bad_name))}"
        p4.mkdir()
        (p4 / "kerb.toml").write_text(
            '[package]\nname = "sc_mal"\nversion = "0.1.0"\nentry = "src/main.krb"\n\n'
            f'[dependencies]\n{bad_name} = {{ path = "packages/x" }}\n',
            encoding="utf-8",
        )
        r4 = subprocess.run([*compiler, "pkg", "install", "--json"], cwd=p4, capture_output=True, text=True, timeout=60)
        assert r4.returncode == 1
        assert not (p4 / "kerb.lock").exists()


def test_python_dual_solver_disagreement_and_missing_cvc5(tmp_path, monkeypatch):
    prog = parse(
        "fn inc(x int) int requires x >= 0 && x <= 10 ensures result == x + 1 { return x + 1 }\n"
        "fn main() int { return 0 }\n",
        filename="dual_py.krb",
    )
    typecheck(prog)

    # Missing cvc5 must fail closed (when tool overrides are explicitly enabled)
    monkeypatch.setenv("KERB_CVC5", str(tmp_path / "missing_cvc5"))
    with pytest.raises(VerificationError) as exc_miss:
        verify(prog, dual_solver=True, allow_tool_overrides=True)
    assert "cvc5" in str(exc_miss.value)

    # Disagreement (z3 unsat, cvc5 sat) must fail closed even for a solver passing the sanity probe
    fake_cvc5 = tmp_path / "fake_cvc5_py.sh"
    fake_cvc5.write_text(
        '#!/usr/bin/env bash\n'
        'if [ "$1" = "--version" ]; then echo "cvc5 fake"; exit 0; fi\n'
        'last="${@: -1}"\n'
        'if [ -f "$last" ]; then inp=$(cat "$last"); else inp=$(cat); fi\n'
        'if echo "$inp" | grep -q "(assert true)"; then echo "sat"; exit 0; fi\n'
        'if echo "$inp" | grep -q "(assert false)"; then echo "unsat"; exit 0; fi\n'
        'echo "sat"\n',
        encoding="utf-8",
    )
    fake_cvc5.chmod(0o755)
    monkeypatch.setenv("KERB_CVC5", str(fake_cvc5))
    with pytest.raises(VerificationError) as exc_dis:
        verify(prog, dual_solver=True, allow_tool_overrides=True)
    assert "disagreement" in str(exc_dis.value)


def test_sandbox_policy_and_havoc_mutation_suite_zero_false_accepts(tmp_path):
    compiler = _compiler_cmd()
    pol = tmp_path / "fuzz_policy.toml"
    pol.write_text(
        '[sandbox]\nallowed_roots = ["/tmp/workspace"]\n\n'
        '[[sandbox.allow_cmd]]\nprog = "git"\nallowed_subcommands = ["status"]\nallowed_flags = ["--stat"]\nallow_path_args = true\n',
        encoding="utf-8",
    )

    # 1. False assumption after callee mutates struct slice field (havoc check)
    havoc = tmp_path / "mut_havoc.krb"
    havoc.write_text(
        "struct Box { v Slice<int> }\n"
        "fn poison(b Box) int requires b.v.len >= 1 { b.v[0] = 100000000\n return 0 }\n"
        "fn main() int ensures result == 0 { let b = Box { v: slice_zeros_int(4) }\n poison(b)\n return b.v[0] }\n",
        encoding="utf-8",
    )
    assert subprocess.run([*compiler, "check", "--dual-solver", str(havoc)], cwd=ROOT, capture_output=True, text=True, timeout=60).returncode == 1

    # 2. --sandbox without --policy must fail closed
    ok_src = tmp_path / "mut_ok.krb"
    ok_src.write_text("fn main() int { return 0 }\n", encoding="utf-8")
    assert subprocess.run([*compiler, "check", "--sandbox", str(ok_src)], cwd=ROOT, capture_output=True, text=True, timeout=60).returncode == 1

    # 3. Legacy exec_cmd forbidden under --sandbox --policy
    legacy = tmp_path / "mut_legacy_exec.krb"
    legacy.write_text(
        'fn main() int { if cmd_allowed("ls", "ls") { match exec_cmd("ls") { ok(s) => { return 0 } err(e) => { return 1 } } } return 1 }\n',
        encoding="utf-8",
    )
    assert subprocess.run([*compiler, "check", "--sandbox", "--policy", str(pol), str(legacy)], cwd=ROOT, capture_output=True, text=True, timeout=60).returncode == 1

    # 4. Self-selected root "/" rejected against host policy allowlist
    root_esc = tmp_path / "mut_root_escape.krb"
    root_esc.write_text(
        'fn main() int { if path_safe("/", "/etc/passwd") { match fs_read("/etc/passwd") { ok(s) => { return 0 } err(e) => { return 1 } } } return 1 }\n',
        encoding="utf-8",
    )
    assert subprocess.run([*compiler, "check", "--sandbox", "--policy", str(pol), str(root_esc)], cwd=ROOT, capture_output=True, text=True, timeout=60).returncode == 1

    # 5. Unguarded weights_open rejected under --sandbox --policy
    w_esc = tmp_path / "mut_weights_escape.krb"
    w_esc.write_text(
        'fn main() int { match weights_open("/etc/passwd") { ok(w) => { return 0 } err(e) => { return 1 } } }\n',
        encoding="utf-8",
    )
    assert subprocess.run([*compiler, "check", "--sandbox", "--policy", str(pol), str(w_esc)], cwd=ROOT, capture_output=True, text=True, timeout=60).returncode == 1

    # 6. env_get forbidden under --sandbox --policy
    env_esc = tmp_path / "mut_env_escape.krb"
    env_esc.write_text(
        'fn main() int { match env_get("PATH") { ok(s) => { return 0 } err(e) => { return 1 } } }\n',
        encoding="utf-8",
    )
    assert subprocess.run([*compiler, "check", "--sandbox", "--policy", str(pol), str(env_esc)], cwd=ROOT, capture_output=True, text=True, timeout=60).returncode == 1


def test_poisoned_cache_mutation_suite_zero_false_accepts(tmp_path):
    from src.cache import compute_function_proof_key, write_cache_receipt
    from src.verifier import Verifier

    compiler = _compiler_cmd()
    proj = tmp_path / "poison_proj"
    proj.mkdir()
    bad_src = proj / "bad_cached.krb"
    bad_src.write_text(
        "fn bad_fn(x int) int requires x >= 0 && x <= 10 ensures result == x + 1 { return x + 2 }\n"
        "fn main() int { return bad_fn(1) }\n",
        encoding="utf-8",
    )

    # 1. Poisoned in-repo .kerb/ directory must never be read or trusted.
    repo_kerb = proj / ".kerb"
    repo_kerb.mkdir()
    (repo_kerb / "forged.json").write_text(
        json.dumps(
            {
                "version": "2.6.3",
                "key": "0" * 64,
                "function": "bad_fn",
                "solvers": ["z3"],
                "status": "verified",
            }
        ),
        encoding="utf-8",
    )
    assert subprocess.run([*compiler, "check", str(bad_src)], cwd=proj, capture_output=True, text=True, timeout=60).returncode == 1

    # 2. Forged cache receipt for broken function placed in KERB_CACHE_DIR:
    #    kerbc build MUST ignore cache completely and fail closed at Stage 3.
    cache_dir = tmp_path / "poison_cache"
    prog = parse(bad_src.read_text(encoding="utf-8"), filename=str(bad_src))
    typecheck(prog)
    v = Verifier(prog)
    scc = v._compute_sccs()
    v._compute_may_mutate()
    for fn in prog.functions:
        if not fn.is_spec:
            for solvers in (["z3"], ["z3", "cvc5"]):
                k = compute_function_proof_key(
                    prog,
                    fn,
                    version="2.6.3",
                    solvers=solvers,
                    sandbox=False,
                    sandbox_policy=None,
                    may_mutate=v._may_mutate,
                    scc_map=scc,
                )
                write_cache_receipt(
                    cache_dir,
                    k,
                    version="2.6.3",
                    solvers=solvers,
                    function_name=fn.name,
                )
    env = dict(os.environ)
    env["KERB_CACHE_DIR"] = str(cache_dir)
    out_bin = tmp_path / "poison_out"
    r_bld = subprocess.run(
        [*compiler, "build", "--allow-tool-overrides", "--dual-solver", str(bad_src), "-o", str(out_bin)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r_bld.returncode == 1
    assert not out_bin.exists()

    # 3. Corrupted / symlinked / wrong-key / wrong-version receipt in cache dir never causes false accept on check.
    for bad_receipt in (
        "{not json",
        json.dumps({"version": "2.6.3", "key": "a" * 64, "function": "bad_fn", "solvers": ["z3"], "status": "verified"}),
        json.dumps({"version": "0.0.0", "key": "0" * 64, "function": "bad_fn", "solvers": ["z3"], "status": "verified"}),
    ):
        for p in cache_dir.glob("*.json"):
            p.write_text(bad_receipt, encoding="utf-8")
        r_chk = subprocess.run(
            [*compiler, "check", "--allow-tool-overrides", str(bad_src)],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r_chk.returncode == 1
