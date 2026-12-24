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


def check(source, filename="test.kerb"):
    program = parse(source, filename=filename)
    typecheck(program)
    verify(program)


def check_error(source, substring, filename="test.kerb"):
    with pytest.raises(VerificationError) as excinfo:
        check(source, filename)
    assert substring in excinfo.value.description
    return excinfo.value


# Passing proofs


def test_linear_layer_example_verifies():
    program = parse_file(EXAMPLES / "linear_layer.kerb")
    typecheck(program)
    verify(program)
    verify_file(EXAMPLES / "linear_layer.kerb")


def test_safe_file_tool_example_verifies():
    program = parse_file(EXAMPLES / "safe_file_tool.kerb")
    typecheck(program)
    verify(program)
    verify_file(EXAMPLES / "safe_file_tool.kerb")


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
        "    requires offset >= 0\n"
        "    requires rows > 0 && cols > 0\n"
        "    requires offset + (rows * cols * 4) <= w.size\n"
        "{ return weights_slice_f32(w, offset, rows, cols) }"
    )


def test_weights_dequant_q4_alignment_passes():
    check(
        "fn f(w Weights, offset int, rows int, cols int) Tensor<f32, [rows, cols]>\n"
        "    requires offset >= 0\n"
        "    requires rows > 0 && cols > 0\n"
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
    check("fn f(x f32) f32 ensures result == x * 2.0 { return x * 2.0 }")
    check(
        "fn f(flag bool) int ensures result == 0 || result == 1 "
        "{ if flag { return 1 } else { return 0 } }"
    )


# Failing proofs: broken reference example


def test_broken_shape_rejected_with_counterexample():
    program = parse_file(EXAMPLES / "broken_shape.kerb")
    typecheck(program)
    with pytest.raises(VerificationError) as excinfo:
        verify(program)
    error = excinfo.value
    assert error.function == "broken_linear"
    assert error.span.file.endswith("broken_shape.kerb")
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
        "    requires rows > 0\n"
        "    requires cols > 0\n"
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
        filename="div.kerb",
    )
    message = str(error)
    assert message.startswith("[VERIFY FAILED] div.kerb:1 in f")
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
    result = run_kerbc("check", "examples/linear_layer.kerb")
    assert result.returncode == 0
    assert "[VERIFIED] examples/linear_layer.kerb" in result.stdout


def test_kerbc_check_safe_file_tool_verified():
    result = run_kerbc("check", "examples/safe_file_tool.kerb")
    assert result.returncode == 0
    assert "[VERIFIED]" in result.stdout


def test_kerbc_check_broken_shape_fails_with_counterexample():
    result = run_kerbc("check", "examples/broken_shape.kerb")
    assert result.returncode == 1
    combined = result.stdout + result.stderr
    assert "[VERIFY FAILED]" in combined
    assert "matmul requires a.cols == b.rows" in combined
    xcols = int(re.search(r"x\.cols = (-?\d+)", combined).group(1))
    out_dim = int(re.search(r"out_dim = (-?\d+)", combined).group(1))
    assert xcols != out_dim


def test_kerbc_check_type_error_and_missing_file_fail_cleanly(tmp_path):
    bad = tmp_path / "bad.kerb"
    bad.write_text('fn f() int { return "s" }\n', encoding="utf-8")
    result = run_kerbc("check", str(bad))
    assert result.returncode == 1
    assert "error:" in result.stderr
    assert "Traceback" not in result.stderr

    result = run_kerbc("check", str(tmp_path / "missing.kerb"))
    assert result.returncode == 1
    assert "Traceback" not in result.stderr
