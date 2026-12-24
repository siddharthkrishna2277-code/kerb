import re
import subprocess
import sys
from pathlib import Path

import pytest

from src.parser import parse, parse_file
from src.typecheck import typecheck
from src.verifier import VerificationError, verify, verify_file

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
KERBC = ROOT / "kerbc.py"


def check(source, filename="test.krb"):
    program = parse(source, filename=filename)
    typecheck(program)
    verify(program)


def check_error(source, substring, filename="test.krb"):
    with pytest.raises(VerificationError) as excinfo:
        check(source, filename)
    assert substring in excinfo.value.description
    return excinfo.value


# Passing proofs


def test_linear_layer_example_verifies():
    program = parse_file(EXAMPLES / "linear_layer.krb")
    typecheck(program)
    verify(program)
    verify_file(EXAMPLES / "linear_layer.krb")


def test_safe_file_tool_example_verifies():
    program = parse_file(EXAMPLES / "safe_file_tool.krb")
    typecheck(program)
    verify(program)
    verify_file(EXAMPLES / "safe_file_tool.krb")


def test_safe_div_passes():
    check(
        "fn safe_div(a int, b int) int\n"
        "    requires a >= 0\n"
        "    requires b > 0\n"
        "    ensures result == a / b\n"
        "{ return a / b }"
    )


def test_guarded_division_in_branch_passes():
    check(
        "fn f(a int, b int) int\n"
        "    requires a >= 0\n"
        "    requires a <= 100\n"
        "{ if b != 0 { return a / b } else { return 0 } }"
    )


def test_bounded_arithmetic_passes_no_overflow():
    check(
        "fn f(a int) int requires a >= 0 requires a <= 100 ensures result == a + 1 { return a + 1 }"
    )
    check(
        "fn f(a int) int requires a >= -100 requires a <= 100 ensures result == -a { return -a }"
    )
    check(
        "fn f(a int, b int) int requires a >= 0 requires a <= 10 requires b >= 0 requires b <= 10 "
        "ensures result == a * b { return a * b }"
    )


def test_weights_slice_alignment_passes():
    check(
        "fn f(w Weights, offset int, rows int, cols int) Tensor<f32, [rows, cols]>\n"
        "    requires offset >= 0 && offset % 4 == 0 && offset <= 1000000000\n"
        "    requires rows > 0 && cols > 0 && rows <= 65536 && cols <= 65536\n"
        "    requires offset + (rows * cols * 4) <= w.size\n"
        "{ return weights_slice_f32(w, offset, rows, cols) }"
    )


def test_weights_dequant_q4_alignment_passes():
    check(
        "fn f(w Weights, offset int, rows int, cols int) Tensor<f32, [rows, cols]>\n"
        "    requires offset >= 0 && offset <= 1000000000\n"
        "    requires rows > 0 && cols > 0 && rows <= 65536 && cols <= 65536\n"
        "    requires (rows * cols) % 2 == 0\n"
        "    requires rows * cols <= 9223372036854775807\n"
        "    requires offset + ((rows * cols) / 2) <= w.size\n"
        "{ return weights_dequant_q4(w, offset, rows, cols) }"
    )


def test_matmul_shared_symbolic_dims_pass():
    check(
        "fn f(a Tensor<f32, [M, K]>, b Tensor<f32, [K, N]>) Tensor<f32, [M, N]> { return matmul(a, b) }"
    )
    check(
        "fn f(a Tensor<f32, [M, N]>, b Tensor<f32, [M, N]>) Tensor<f32, [M, N]> { return tensor_add(a, b) }"
    )


def test_builtin_ensures_chain_passes():
    check(
        "fn f(x Tensor<f32, [M, N]>) int ensures result == x.rows { return relu(x).rows }"
    )
    check(
        "fn f(s str) int requires str_len(s) > 0 ensures result > 0 { return str_len(s) }"
    )


def test_user_function_contracts_pass():
    check(
        "fn g(v int) int requires v >= 0 requires v <= 10 ensures result >= 0 { return v }\n"
        "fn f(x int) int requires x >= 0 requires x <= 10 ensures result >= 0 { return g(x) }"
    )


def test_path_conditions_prove_branch_call_passes():
    check(
        "fn g(v int) int requires v >= 0 requires v < 10 ensures result >= 0 { return v }\n"
        "fn f(x int) int requires x >= 0 requires x <= 100 ensures result >= 0 "
        "{ if x < 10 { return g(x) } else { return 0 } }"
    )


def test_match_arms_pass():
    check(
        'fn f() int ensures result >= 0 { match weights_open("x") { ok(w) => { return w.size } err(m) => { return str_len(m) } } }'
    )


def test_f32_and_bool_pass():
    check("fn f(x f32) f32 { return x * 2.0 }")
    check_error(
        "fn f(x f32) f32 ensures result == x * 2.0 { return x * 2.0 }",
        "f32 comparisons are forbidden inside contracts",
    )
    check(
        "fn f(flag bool) int ensures result == 0 || result == 1 "
        "{ if flag { return 1 } else { return 0 } }"
    )


# Failing proofs: broken reference example


def test_broken_shape_rejected_with_counterexample():
    program = parse_file(EXAMPLES / "broken_shape.krb")
    typecheck(program)
    with pytest.raises(VerificationError) as excinfo:
        verify(program)
    error = excinfo.value
    assert error.function == "broken_linear"
    assert error.span.file.endswith("broken_shape.krb")
    assert error.span.line == 13
    assert "matmul requires a.cols == b.rows" in error.description
    assert "x.cols" in error.counterexample
    assert "out_dim" in error.counterexample
    assert error.counterexample["x.cols"] != error.counterexample["out_dim"]
    message = str(error)
    assert "[VERIFY FAILED]" in message
    assert "x.cols =" in message
    assert "out_dim =" in message


# Failing proofs: obligations


def test_out_of_bounds_weight_slice_rejected():
    error = check_error(
        "fn f(w Weights, offset int, rows int, cols int) Tensor<f32, [rows, cols]>\n"
        "    requires offset >= 0\n"
        "    requires rows > 0 && cols > 0\n"
        "{ return weights_slice_f32(w, offset, rows, cols) }",
        "weights_slice_f32 requires",
    )
    ce = error.counterexample
    assert ce["offset"] + ce["rows"] * ce["cols"] * 4 > ce["w.size"]


def test_q4_odd_element_count_rejected():
    error = check_error(
        "fn f(w Weights, rows int, cols int) Tensor<f32, [rows, cols]>\n"
        "    requires rows > 0 && rows <= 65536\n"
        "    requires cols > 0 && cols <= 65536\n"
        "    requires rows * cols <= 9223372036854775807\n"
        "    requires (rows * cols) / 2 <= w.size\n"
        "{ return weights_dequant_q4(w, 0, rows, cols) }",
        "weights_dequant_q4 requires",
    )
    ce = error.counterexample
    assert (ce["rows"] * ce["cols"]) % 2 == 1


def test_division_by_zero_rejected():
    error = check_error("fn f(a int, b int) int { return a / b }", "division by zero in a / b")
    assert error.counterexample["b"] == 0

    error = check_error("fn f(a int, b int) int { return a % b }", "division by zero in a % b")
    assert error.counterexample["b"] == 0


def test_int64_overflow_add_rejected():
    error = check_error("fn f(a int, b int) int { return a + b }", "int64 overflow in a + b")
    ce = error.counterexample
    assert ce["a"] + ce["b"] > 2**63 - 1 or ce["a"] + ce["b"] < -(2**63)


def test_int64_overflow_unary_minus_and_multiply_rejected():
    error = check_error("fn f(a int) int { return -a }", "int64 overflow in -a")
    assert error.counterexample["a"] == -(2**63)

    error = check_error(
        "fn f(a int, b int) int requires a >= 0 requires b >= 0 { return a * b }",
        "int64 overflow in a * b",
    )
    ce = error.counterexample
    assert ce["a"] * ce["b"] > 2**63 - 1


def test_int64_min_div_minus_one_overflow_rejected():
    error = check_error(
        "fn f(a int, b int) int requires b != 0 ensures result == a / b { return a / b }",
        "int64 overflow in a / b",
    )
    ce = error.counterexample
    assert ce["a"] == -(2**63) and ce["b"] == -1


def test_return_ensures_failure_rejected():
    error = check_error(
        "fn f(x int) int requires x > 0 ensures result > 0 { return x - 1 }",
        "f ensures result > 0",
    )
    assert error.counterexample["x"] == 1


def test_user_call_requires_failure_rejected():
    error = check_error(
        "fn g(v int) int requires v > 0 ensures result >= 0 { return v }\n"
        "fn f(x int) int { return g(x) }",
        "g requires v > 0",
    )
    assert error.counterexample["x"] <= 0


def test_tensor_add_shape_mismatch_rejected():
    error = check_error(
        "fn f(a Tensor<f32, [M, N]>, b Tensor<f32, [M, K]>) Tensor<f32, [M, N]> { return tensor_add(a, b) }",
        "tensor_add requires",
    )
    ce = error.counterexample
    # a.cols is the N dimension var (displayed via a.cols), b.cols is K.
    assert ce["a.cols"] != ce["b.cols"]


def test_branch_path_failure_rejected():
    error = check_error(
        "fn g(v int) int requires v >= 0 requires v < 10 ensures result >= 0 { return v }\n"
        "fn f(x int) int requires x >= 0 requires x <= 100 "
        "{ if x > 5 { return g(x) } else { return 0 } }",
        "g requires",
    )
    assert error.counterexample["x"] >= 10


def test_match_arm_ensures_failure_rejected():
    error = check_error(
        'fn f() int ensures result > 0 { match fs_read("x") { ok(s) => { return str_len(s) } err(m) => { return 0 } } }',
        "f ensures result > 0",
    )
    assert error.function == "f"


def test_verification_error_format():
    error = check_error(
        "fn f(a int, b int) int { return a / b }",
        "division by zero",
        filename="div.krb",
    )
    message = str(error)
    assert message.startswith("[VERIFY FAILED] div.krb:1 in f")
    assert "Counter-example:" in message
    assert "b = 0" in message
    assert "No C generated. No binary emitted." in message
    assert error.counterexample["b"] == 0


# kerbc check CLI (Phase 3 gate commands)


def run_kerbc(*args):
    return subprocess.run(
        [sys.executable, str(KERBC), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_kerbc_check_linear_layer_verified():
    result = run_kerbc("check", "examples/linear_layer.krb")
    assert result.returncode == 0
    assert "[VERIFIED] examples/linear_layer.krb" in result.stdout


def test_kerbc_check_safe_file_tool_verified():
    result = run_kerbc("check", "examples/safe_file_tool.krb")
    assert result.returncode == 0
    assert "[VERIFIED]" in result.stdout


def test_kerbc_check_broken_shape_fails_with_counterexample():
    result = run_kerbc("check", "examples/broken_shape.krb")
    assert result.returncode == 1
    combined = result.stdout + result.stderr
    assert "[VERIFY FAILED]" in combined
    assert "matmul requires a.cols == b.rows" in combined
    xcols = int(re.search(r"x\.cols = (-?\d+)", combined).group(1))
    out_dim = int(re.search(r"out_dim = (-?\d+)", combined).group(1))
    assert xcols != out_dim


def test_kerbc_check_type_error_and_missing_file_fail_cleanly(tmp_path):
    bad = tmp_path / "bad.krb"
    bad.write_text('fn f() int { return "s" }\n', encoding="utf-8")
    result = run_kerbc("check", str(bad))
    assert result.returncode == 1
    assert "error:" in result.stderr
    assert "Traceback" not in result.stderr

    result = run_kerbc("check", str(tmp_path / "missing.krb"))
    assert result.returncode == 1
    assert "Traceback" not in result.stderr


# Sandbox predicates (v1.1): uninterpreted in Z3, discharged by guard/requires


SANDBOX_WRITER = (
    "fn write_in_sandbox(root str, target str, content str) ToolResult<bool>\n"
    "    requires path_safe(root, target)\n"
    "    requires str_len(root) > 0\n"
    "    requires str_len(target) > 0\n"
    "{ return fs_write(target, content) }\n"
)

SANDBOX_RUNNER = (
    "fn run_allowed(prefix str, cmd str) ToolResult<str>\n"
    "    requires cmd_allowed(prefix, cmd)\n"
    "    requires str_len(prefix) > 0\n"
    "    requires str_len(cmd) > 0\n"
    "{ return exec_cmd(cmd) }\n"
)


def test_guarded_path_safe_call_passes():
    check(
        SANDBOX_WRITER
        + "fn f(root str, target str) int\n"
        "    requires str_len(root) > 0\n"
        "    requires str_len(target) > 0\n"
        "{ if path_safe(root, target) { match write_in_sandbox(root, target, \"x\") { ok(s) => { return 0 } err(m) => { return 1 } } } else { return 1 } }"
    )


def test_unguarded_path_safe_call_fails_at_stage3():
    error = check_error(
        SANDBOX_WRITER
        + "fn bad(root str, target str, content str) ToolResult<bool> { return write_in_sandbox(root, target, content) }",
        "write_in_sandbox requires path_safe(root, target)",
    )
    assert error.function == "bad"


def test_guarded_cmd_allowed_call_passes():
    check(
        SANDBOX_RUNNER
        + "fn f(prefix str, cmd str) int\n"
        "    requires str_len(prefix) > 0\n"
        "    requires str_len(cmd) > 0\n"
        "{ if cmd_allowed(prefix, cmd) { match run_allowed(prefix, cmd) { ok(o) => { return 0 } err(m) => { return 1 } } } else { return 1 } }"
    )


def test_unguarded_cmd_allowed_call_fails_at_stage3():
    error = check_error(
        SANDBOX_RUNNER
        + "fn bad(prefix str, cmd str) ToolResult<str> { return run_allowed(prefix, cmd) }",
        "run_allowed requires cmd_allowed(prefix, cmd)",
    )
    assert error.function == "bad"


def test_guard_on_safe_literal_does_not_discharge_bad_literal_same_length():
    # "safe.txt" and "../a.txt" are both length 8 but distinct strings:
    # guarding one must not prove the other (predicate aliasing regression).
    error = check_error(
        SANDBOX_WRITER
        + "fn f(root str) int\n"
        "    requires str_len(root) > 0\n"
        "{ if path_safe(root, \"safe.txt\") { match write_in_sandbox(root, \"../a.txt\", \"x\") { ok(s) => { return 0 } err(m) => { return 1 } } } else { return 1 } }",
        "write_in_sandbox requires path_safe(root, target)",
    )
    assert error.function == "f"


def test_guard_on_one_param_does_not_discharge_other_param_same_length():
    error = check_error(
        SANDBOX_WRITER
        + "fn f(root str, a str, b str) int\n"
        "    requires str_len(root) > 0\n"
        "    requires str_len(a) > 0\n"
        "    requires str_len(b) > 0\n"
        "    requires str_len(a) == str_len(b)\n"
        "{ if path_safe(root, a) { match write_in_sandbox(root, b, \"x\") { ok(s) => { return 0 } err(m) => { return 1 } } } else { return 1 } }",
        "write_in_sandbox requires path_safe(root, target)",
    )
    assert error.function == "f"


def test_let_alias_discharges_path_safe_guard():
    check(
        SANDBOX_WRITER
        + "fn f(root str, a str) int\n"
        "    requires str_len(root) > 0\n"
        "    requires str_len(a) > 0\n"
        "{ if path_safe(root, a) { let alias = a\n match write_in_sandbox(root, alias, \"x\") { ok(s) => { return 0 } err(m) => { return 1 } } } else { return 1 } }"
    )


def test_path_safe_in_requires_passes_through():
    check(
        SANDBOX_WRITER
        + "fn f(root str, target str, content str) ToolResult<bool>\n"
        "    requires path_safe(root, target)\n"
        "    requires str_len(root) > 0\n"
        "    requires str_len(target) > 0\n"
        "{ return write_in_sandbox(root, target, content) }"
    )


# Verified while loops (v1.2)


def test_while_loop_sum_and_examples_pass():
    check(
        "fn sum_to(n int) int\n"
        "    requires n >= 0 && n <= 1000\n"
        "    ensures result >= 0\n"
        "{\n"
        "    let mut i = 0\n"
        "    let mut acc = 0\n"
        "    while i < n\n"
        "        invariant i >= 0 && i <= n\n"
        "        invariant acc >= 0 && acc <= i * 1000\n"
        "        decreases n - i\n"
        "    {\n"
        "        acc = acc + i\n"
        "        i = i + 1\n"
        "    }\n"
        "    return acc\n"
        "}"
    )
    verify_file(EXAMPLES / "multi_layer_mlp.krb")
    verify_file(EXAMPLES / "retry_agent.krb")


def test_while_loop_post_condition_proves_ensures():
    check(
        "fn count_to(n int) int\n"
        "    requires n >= 0 && n <= 1000\n"
        "    ensures result == n\n"
        "{\n"
        "    let mut i = 0\n"
        "    while i < n\n"
        "        invariant i >= 0 && i <= n\n"
        "        decreases n - i\n"
        "    {\n"
        "        i = i + 1\n"
        "    }\n"
        "    return i\n"
        "}"
    )


def test_while_base_case_failure_rejected():
    error = check_error(
        "fn bad_base(n int) int\n"
        "    requires n >= 0 && n <= 100\n"
        "{\n"
        "    let mut i = -1\n"
        "    while i < n\n"
        "        invariant i >= 0 && i <= n\n"
        "        decreases n - i\n"
        "    {\n"
        "        i = i + 1\n"
        "    }\n"
        "    return i\n"
        "}",
        "loop invariant base case failed",
    )
    assert error.function == "bad_base"


def test_while_inductive_step_failure_rejected():
    error = check_error(
        "fn bad_step(n int) int\n"
        "    requires n >= 0 && n <= 100\n"
        "{\n"
        "    let mut i = 0\n"
        "    while i < n\n"
        "        invariant i >= 0 && i <= n\n"
        "        decreases n - i\n"
        "    {\n"
        "        i = i + 2\n"
        "    }\n"
        "    return i\n"
        "}",
        "loop invariant not preserved",
    )
    assert error.function == "bad_step"


def test_while_non_terminating_decreases_rejected():
    error = check_error(
        "fn bad_term(n int) int\n"
        "    requires n >= 0 && n <= 100\n"
        "{\n"
        "    let mut i = 0\n"
        "    while i < n\n"
        "        invariant i >= 0 && i <= n\n"
        "        decreases n - i\n"
        "    {\n"
        "        i = i\n"
        "    }\n"
        "    return i\n"
        "}",
        "loop decreases measure not strictly decreasing",
    )
    assert error.function == "bad_term"


def test_while_negative_decreases_rejected():
    error = check_error(
        "fn bad_neg_dec(n int) int\n"
        "    requires n >= 0 && n <= 100\n"
        "{\n"
        "    let mut i = 0\n"
        "    while i < n\n"
        "        invariant i >= 0\n"
        "        decreases 0 - i - 1\n"
        "    {\n"
        "        i = i + 1\n"
        "    }\n"
        "    return i\n"
        "}",
        "loop decreases measure may be negative",
    )
    assert error.function == "bad_neg_dec"


# Structs & verified slices (v1.3)


def test_slice_zeros_and_store_select_verified():
    check(
        "fn f() int\n"
        "    ensures result == 15\n"
        "{\n"
        "    let mut s = slice_zeros_int(3)\n"
        "    s[1] = 15\n"
        "    return s[0] + s[1]\n"
        "}"
    )
    verify_file(EXAMPLES / "verified_ledger.krb")
    verify_file(EXAMPLES / "kv_cache_step.krb")


def test_slice_out_of_bounds_read_rejected():
    error = check_error(
        "fn bad_read(s Slice<int>, i int) int\n"
        "    requires i >= 0\n"
        "{\n"
        "    return s[i]\n"
        "}",
        "slice index out of bounds in s[i]",
    )
    assert error.function == "bad_read"


def test_slice_negative_index_write_rejected():
    error = check_error(
        "fn bad_write(n int, i int) int\n"
        "    requires n > 0\n"
        "    requires i < n\n"
        "{\n"
        "    let mut s = slice_zeros_int(n)\n"
        "    s[i] = 42\n"
        "    return 0\n"
        "}",
        "slice index out of bounds in s[i]",
    )
    assert error.function == "bad_write"


def test_struct_field_overflow_rejected():
    error = check_error(
        "struct Pair { a int, b int }\n"
        "fn bad_sum(p Pair) int {\n"
        "    return p.a + p.b\n"
        "}",
        "int64 overflow",
    )
    assert error.function == "bad_sum"


# Multi-file imports & everyday stdlib (v1.4)


def test_cli_tool_and_stdlib_contracts_verified():
    verify_file(EXAMPLES / "cli_tool.krb")
    check(
        "fn join_bounded(a str, b str) str\n"
        "    requires str_len(a) <= 100 && str_len(b) <= 100\n"
        "    ensures str_len(result) == str_len(a) + str_len(b)\n"
        "{\n"
        "    return str_concat(a, b)\n"
        "}"
    )
    check(
        "fn num_banner(n int) str ensures str_len(result) > 0 {\n"
        "    return int_to_str(n)\n"
        "}"
    )


def test_unguarded_arg_at_rejected_at_stage3():
    error = check_error(
        "fn bad_arg(i int) str requires i >= 0 {\n"
        "    return arg_at(i)\n"
        "}",
        "arg_at requires i >= 0 && i < arg_count()",
    )
    assert error.function == "bad_arg"


def test_guard_on_arg_at_1_does_not_discharge_arg_at_2():
    error = check_error(
        SANDBOX_WRITER
        + "fn bad_alias(root str) int\n"
        "    requires str_len(root) > 0\n"
        "    requires arg_count() > 2\n"
        "{\n"
        "    if str_len(arg_at(2)) > 0 && path_safe(root, arg_at(1)) {\n"
        "        match write_in_sandbox(root, arg_at(2), \"x\") {\n"
        "            ok(s) => { return 0 }\n"
        "            err(m) => { return 1 }\n"
        "        }\n"
        "    } else {\n"
        "        return 1\n"
        "    }\n"
        "}",
        "write_in_sandbox requires path_safe(root, target)",
    )
    assert error.function == "bad_alias"


def test_guard_on_arg_at_1_discharges_same_arg_at_1():
    check(
        SANDBOX_WRITER
        + "fn ok_arg(root str) int\n"
        "    requires str_len(root) > 0\n"
        "    requires arg_count() > 1\n"
        "{\n"
        "    if str_len(arg_at(1)) > 0 && path_safe(root, arg_at(1)) {\n"
        "        match write_in_sandbox(root, arg_at(1), \"x\") {\n"
        "            ok(s) => { return 0 }\n"
        "            err(m) => { return 1 }\n"
        "        }\n"
        "    } else {\n"
        "        return 1\n"
        "    }\n"
        "}"
    )


def test_unbounded_str_concat_overflow_rejected():
    error = check_error(
        "fn bad_concat(a str, b str) str {\n"
        "    return str_concat(a, b)\n"
        "}",
        "int64 overflow",
    )
    assert error.function == "bad_concat"


# 3D/4D batched tensors (v1.5)


def test_multi_head_attention_and_3d_slice_verified():
    verify_file(EXAMPLES / "multi_head_attention.krb")
    check(
        "fn slice3(w Weights) int requires w.size >= 96 {\n"
        "    let t = weights_slice_f32_3d(w, 0, 2, 3, 4)\n"
        "    if t.dim0 == 2 && t.rows == 3 && t.cols == 4 { return 0 } else { return 1 }\n"
        "}"
    )


def test_mismatched_head_count_and_inner_dim_rejected_at_stage3():
    err_heads = check_error(
        "fn bad_heads(q Tensor<f32, [B, H1, T, D]>, k Tensor<f32, [B, H2, D, T]>) Tensor<f32, [B, H1, T, T]> {\n"
        "    return matmul_batched_4d(q, k)\n"
        "}",
        "matmul_batched_4d requires a.dim0 == b.dim0 && a.dim1 == b.dim1 && a.cols == b.rows",
    )
    assert err_heads.function == "bad_heads"

    err_inner = check_error(
        "fn bad_inner(q Tensor<f32, [B, H, T, D]>, k Tensor<f32, [B, H, T, D]>) Tensor<f32, [B, H, T, D]> {\n"
        "    return matmul_batched_4d(q, k)\n"
        "}",
        "matmul_batched_4d requires a.dim0 == b.dim0 && a.dim1 == b.dim1 && a.cols == b.rows",
    )
    assert err_inner.function == "bad_inner"


def test_oob_4d_weight_slice_rejected_at_stage3():
    error = check_error(
        "fn bad_slice4(w Weights) Tensor<f32, [2, 4, 8, 8]> requires w.size == 1000 {\n"
        "    return weights_slice_f32_4d(w, 0, 2, 4, 8, 8)\n"
        "}",
        "weights_slice_f32_4d requires",
    )
    assert error.function == "bad_slice4"


# Self-hosting compiler primitives (v1.6)


def test_mini_lexer_and_v16_primitives_verified():
    verify_file(EXAMPLES / "mini_lexer.krb")
    check(
        "fn scan_first(s str) str requires str_len(s) >= 2 ensures str_len(result) == 1 {\n"
        "    let mut tokens = slice_zeros_str(2)\n"
        "    tokens[0] = str_slice(s, 0, 1)\n"
        "    tokens[1] = str_slice(s, 1, 2)\n"
        "    let status = exec_cmd_status(\"true\")\n"
        "    if status == 0 { return tokens[0] } else { return tokens[1] }\n"
        "}"
    )


def test_str_byte_at_and_str_slice_bounds_rejected_at_stage3():
    err_byte = check_error(
        "fn bad_byte(s str, i int) int requires i >= 0 {\n"
        "    return str_byte_at(s, i)\n"
        "}",
        "str_byte_at requires i >= 0 && i < str_len(s)",
    )
    assert err_byte.function == "bad_byte"

    err_end = check_error(
        "fn bad_slice_end(s str) str requires str_len(s) >= 2 && str_len(s) <= 100 {\n"
        "    return str_slice(s, 0, str_len(s) + 1)\n"
        "}",
        "str_slice requires start >= 0 && end >= start && end <= str_len(s)",
    )
    assert err_end.function == "bad_slice_end"

    err_order = check_error(
        "fn bad_slice_order(s str) str requires str_len(s) >= 4 {\n"
        "    return str_slice(s, 3, 1)\n"
        "}",
        "str_slice requires start >= 0 && end >= start && end <= str_len(s)",
    )
    assert err_order.function == "bad_slice_order"


def test_slice_str_and_str_slice_do_not_falsely_alias():
    err_slice = check_error(
        SANDBOX_WRITER
        + "fn bad_slice_alias(root str) int requires str_len(root) > 0 {\n"
        "    let mut arr = slice_zeros_str(2)\n"
        "    arr[0] = \"safe.txt\"\n"
        "    arr[1] = \"../a.txt\"\n"
        "    if path_safe(root, arr[0]) {\n"
        "        match write_in_sandbox(root, arr[1], \"x\") {\n"
        "            ok(s) => { return 0 }\n"
        "            err(m) => { return 1 }\n"
        "        }\n"
        "    } else {\n"
        "        return 1\n"
        "    }\n"
        "}",
        "write_in_sandbox requires path_safe(root, target)",
    )
    assert err_slice.function == "bad_slice_alias"

    err_range = check_error(
        SANDBOX_WRITER
        + "fn bad_sub_alias(root str, s str) int\n"
        "    requires str_len(root) > 0 && str_len(s) >= 6\n"
        "{\n"
        "    if path_safe(root, str_slice(s, 0, 4)) {\n"
        "        match write_in_sandbox(root, str_slice(s, 1, 5), \"x\") {\n"
        "            ok(okv) => { return 0 }\n"
        "            err(m) => { return 1 }\n"
        "        }\n"
        "    } else {\n"
        "        return 1\n"
        "    }\n"
        "}",
        "write_in_sandbox requires path_safe(root, target)",
    )
    assert err_range.function == "bad_sub_alias"

    check(
        SANDBOX_WRITER
        + "fn ok_slice_same(root str) int requires str_len(root) > 0 {\n"
        "    let mut arr = slice_zeros_str(2)\n"
        "    arr[0] = \"safe.txt\"\n"
        "    arr[1] = \"../a.txt\"\n"
        "    if path_safe(root, arr[0]) {\n"
        "        match write_in_sandbox(root, arr[0], \"x\") {\n"
        "            ok(s) => { return 0 }\n"
        "            err(m) => { return 1 }\n"
        "        }\n"
        "    } else {\n"
        "        return 1\n"
        "    }\n"
        "}"
    )
