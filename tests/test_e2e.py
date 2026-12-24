import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from src.backend import CFLAGS, PLANE_A_CFLAGS, compile_c
from src.codegen_c import generate_c
from src.parser import parse, parse_file
from src.typecheck import typecheck
from src.verifier import verify
from src.verify_binary import BinaryVerificationError, confirm_binary

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = ROOT / "runtime"
CC = shutil.which("cc")
pytestmark = pytest.mark.skipif(CC is None, reason="cc is required for e2e tests")


def run_kerbc(*args, cwd=None):
    return subprocess.run(
        [sys.executable, str(ROOT / "kerbc.py"), *args],
        cwd=cwd or ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )


def generated_program(example=None, source=None, filename="prog.krb"):
    program = parse_file(ROOT / "examples" / example) if example else parse(source, filename=filename)
    typecheck(program)
    verify(program)
    return program


def compile_generated(tmp_path, program, stem="generated", extra_sources=()):
    c_path = tmp_path / f"{stem}.c"
    c_path.write_text(generate_c(program), encoding="utf-8")
    output = tmp_path / stem
    if extra_sources:
        cmd = [
            CC, "-std=c99", "-O3", "-mavx2", "-mfma", "-Wall", "-Werror",
            f"-I{RUNTIME}", str(c_path),
            *[str(s) for s in extra_sources],
            str(RUNTIME / "kerb_kernels.c"), "-lm", "-o", str(output),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        assert result.returncode == 0, result.stderr
        assert result.stderr == ""
    else:
        compile_c(c_path, output)
    return output


# kerbc check / build / run


def test_kerbc_check_examples():
    for name in ("linear_layer.krb", "safe_file_tool.krb"):
        result = run_kerbc("check", f"examples/{name}")
        assert result.returncode == 0, result.stderr
        assert f"[VERIFIED] examples/{name}" in result.stdout
    result = run_kerbc("check", "examples/broken_shape.krb")
    assert result.returncode == 1
    assert "[VERIFY FAILED]" in result.stderr
    assert "matmul requires a.cols == b.rows" in result.stderr


def test_kerbc_build_safe_file_tool_and_run_binary(tmp_path):
    output = tmp_path / "safe_file_tool"
    result = run_kerbc("build", "examples/safe_file_tool.krb", "-o", str(output))
    assert result.returncode == 0, result.stderr
    assert "[VERIFIED]" in result.stdout
    assert output.is_file()
    assert output.read_bytes()[:4] == b"\x7fELF"

    ldd = subprocess.run(["ldd", str(output)], capture_output=True, text=True, timeout=60)
    assert ldd.returncode == 0
    assert "libc.so" in ldd.stdout
    assert "python" not in ldd.stdout.lower()
    assert "libz3" not in ldd.stdout.lower()

    run = subprocess.run([str(output)], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    assert (tmp_path / "hello.txt").read_text(encoding="utf-8") == "verified by kerb"


def test_kerbc_build_creates_output_parent(tmp_path):
    output = tmp_path / "nested" / "dir" / "safe_file_tool"
    result = run_kerbc("build", "examples/safe_file_tool.krb", "-o", str(output))
    assert result.returncode == 0, result.stderr
    assert output.is_file()


def test_kerbc_run_safe_file_tool(tmp_path):
    result = run_kerbc("run", str(ROOT / "examples" / "safe_file_tool.krb"), cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "File written successfully." in result.stdout
    assert (tmp_path / "hello.txt").read_text(encoding="utf-8") == "verified by kerb"


def test_kerbc_run_returns_program_exit_code(tmp_path):
    source = tmp_path / "prog.krb"
    source.write_text(
        'fn main() int { print("yes")\n return 3 }', encoding="utf-8"
    )
    result = run_kerbc("run", str(source), cwd=tmp_path)
    assert result.returncode == 3
    assert result.stdout == "yes"


def test_kerbc_build_broken_shape_fails_and_leaves_no_binary(tmp_path):
    output = tmp_path / "broken"
    result = run_kerbc("build", "examples/broken_shape.krb", "-o", str(output))
    assert result.returncode == 1
    combined = result.stdout + result.stderr
    assert "[VERIFY FAILED]" in combined
    assert "matmul requires a.cols == b.rows" in combined
    xcols = int(re.search(r"x\.cols = (-?\d+)", combined).group(1))
    out_dim = int(re.search(r"out_dim = (-?\d+)", combined).group(1))
    assert xcols != out_dim
    assert not output.exists()


def test_kerbc_build_linear_layer_without_main_fails_cleanly(tmp_path):
    # linear_layer.krb is a library function with no main, so linking an
    # executable must fail closed with no surviving binary.
    output = tmp_path / "linear"
    result = run_kerbc("build", "examples/linear_layer.krb", "-o", str(output))
    assert result.returncode == 1
    assert "main" in result.stderr
    assert "Traceback" not in result.stderr
    assert not output.exists()


def test_kerbc_build_missing_file_fails_cleanly(tmp_path):
    output = tmp_path / "missing_bin"
    result = run_kerbc("build", str(tmp_path / "nope.krb"), "-o", str(output))
    assert result.returncode == 1
    assert "Traceback" not in result.stderr
    assert not output.exists()


# Backend


def test_backend_flags_exact():
    assert CFLAGS == ["-std=c99", "-O3", "-mavx2", "-mfma", "-Wall", "-Werror"]


def test_backend_rejects_uncompilable_c(tmp_path):
    bad = tmp_path / "bad.c"
    bad.write_text("int main(void) { return ; }\n", encoding="utf-8")
    output = tmp_path / "bad_bin"
    with pytest.raises(Exception) as excinfo:
        compile_c(bad, output)
    assert "native build failed" in str(excinfo.value)
    assert not output.exists()


# Stage 6: angr binary verification


def test_confirm_binary_passes_on_safe_file_tool(tmp_path):
    program = generated_program(example="safe_file_tool.krb")
    binary = compile_generated(tmp_path, program, stem="safe_stage6")
    confirm_binary(binary, program)
    assert binary.is_file()


def test_confirm_binary_passes_on_linear_layer(tmp_path):
    program = generated_program(example="linear_layer.krb")
    driver = tmp_path / "linear_main.c"
    driver.write_text(
        '#include "kerb_kernels.h"\n'
        "int main(void) { float d[4] = {1.0f, 2.0f, 3.0f, 4.0f}; "
        "KerbTensor t = kerb_tensor_create_f32(d, 2, 2); (void)t; return 0; }\n",
        encoding="utf-8",
    )
    binary = compile_generated(tmp_path, program, stem="linear_stage6", extra_sources=[driver])
    confirm_binary(binary, program)
    assert binary.is_file()


def _hand_program():
    return generated_program(
        source=(
            "fn f(x int) int requires x >= 0 requires x <= 100 "
            "ensures result == x + 1 { return x + 1 }"
        ),
        filename="hand.krb",
    )


def test_confirm_binary_rejects_ensures_violation_and_deletes(tmp_path):
    program = _hand_program()
    hand_c = tmp_path / "hand_bad.c"
    hand_c.write_text(
        "#include <stdint.h>\n"
        "int64_t f(int64_t x) { return x; }\n"
        "int main(void) { return (int)f(0); }\n",
        encoding="utf-8",
    )
    binary = tmp_path / "hand_bad_bin"
    compile_c(hand_c, binary)
    with pytest.raises(BinaryVerificationError) as excinfo:
        confirm_binary(binary, program)
    assert "ensures violated" in str(excinfo.value)
    assert not binary.exists()


def test_confirm_binary_passes_correct_handwritten(tmp_path):
    program = _hand_program()
    hand_c = tmp_path / "hand_good.c"
    hand_c.write_text(
        "#include <stdint.h>\n"
        "int64_t f(int64_t x) { return x + 1; }\n"
        "int main(void) { return (int)f(0); }\n",
        encoding="utf-8",
    )
    binary = tmp_path / "hand_good_bin"
    compile_c(hand_c, binary)
    confirm_binary(binary, program)
    assert binary.is_file()


def test_confirm_binary_path_safe_matches_requires_and_rejects_same_len_alias(tmp_path):
    good_program = generated_program(
        source=(
            "fn f(root str, target str) bool\n"
            "    requires path_safe(root, target)\n"
            "    ensures result == true\n"
            "{ return path_safe(root, target) }\n"
            "fn main() int { return 0 }\n"
        ),
        filename="ps_good.krb",
    )
    good_bin = compile_generated(tmp_path, good_program, stem="ps_good")
    confirm_binary(good_bin, good_program)
    assert good_bin.is_file()

    bad_program = parse(
        "fn f(root str, a str, b str) bool\n"
        "    requires path_safe(root, a)\n"
        "    requires str_len(a) == str_len(b)\n"
        "    ensures result == true\n"
        "{ return path_safe(root, b) }\n"
        "fn main() int { return 0 }\n",
        filename="ps_bad.krb",
    )
    typecheck(bad_program)
    bad_bin = compile_generated(tmp_path, bad_program, stem="ps_bad")
    with pytest.raises(BinaryVerificationError) as excinfo:
        confirm_binary(bad_bin, bad_program)
    assert "ensures violated" in str(excinfo.value)
    assert not bad_bin.exists()


# Phase 6: end-to-end AI model & agent tool integration


def _load_gen_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "gen_dummy_weights", ROOT / "scripts" / "gen_dummy_weights.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ldd_libraries(binary):
    result = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return result.stdout


def _assert_only_standard_libraries(binary):
    output = _ldd_libraries(binary)
    assert "libc.so" in output
    for banned in ("python", "libz3", "angr"):
        assert banned not in output.lower()
    for line in output.splitlines():
        stripped = line.strip()
        if "=>" in stripped:
            assert any(
                stripped.startswith(name)
                for name in ("libc.so", "libm.so", "libgomp.so", "linux-vdso")
            ), line


def test_tiny_mlp_builds_runs_and_matches_reference(tmp_path):
    gen = _load_gen_script()
    gen.write_weights(tmp_path / "dummy_weights.bin")

    binary = tmp_path / "tiny_mlp"
    result = run_kerbc("build", "examples/tiny_mlp.krb", "-o", str(binary))
    assert result.returncode == 0, result.stderr
    assert binary.is_file()
    _assert_only_standard_libraries(binary)

    run = subprocess.run(
        [str(binary)], cwd=tmp_path, capture_output=True, text=True, timeout=60
    )
    assert run.returncode == 0, run.stderr
    rows = [[float(token) for token in line.split()] for line in run.stdout.strip().splitlines()]
    expected = gen.reference_output()
    assert len(rows) == len(expected)
    for actual_row, expected_row in zip(rows, expected):
        assert len(actual_row) == len(expected_row)
        for actual, want in zip(actual_row, expected_row):
            assert abs(actual - want) <= 1e-5, (actual, want)


def test_tiny_mlp_missing_weights_fails_cleanly(tmp_path):
    binary = tmp_path / "tiny_mlp"
    result = run_kerbc("build", "examples/tiny_mlp.krb", "-o", str(binary))
    assert result.returncode == 0, result.stderr
    run = subprocess.run(
        [str(binary)], cwd=tmp_path, capture_output=True, text=True, timeout=60
    )
    assert run.returncode == 1
    assert "cannot open file" in run.stdout


def test_agent_patch_tool_builds_runs_and_patches(tmp_path):
    binary = tmp_path / "agent_patch_tool"
    result = run_kerbc("build", "examples/agent_patch_tool.krb", "-o", str(binary))
    assert result.returncode == 0, result.stderr
    assert binary.is_file()
    _assert_only_standard_libraries(binary)

    source = "print('hello from input')\n"
    (tmp_path / "input.txt").write_text(source, encoding="utf-8")
    run = subprocess.run(
        [str(binary)], cwd=tmp_path, capture_output=True, text=True, timeout=60
    )
    assert run.returncode == 0, run.stderr
    assert "agent tool ok" in run.stdout
    assert (tmp_path / "patched.txt").read_text(encoding="utf-8") == source


def test_agent_patch_tool_rejects_oversized_input(tmp_path):
    binary = tmp_path / "agent_patch_tool"
    result = run_kerbc("build", "examples/agent_patch_tool.krb", "-o", str(binary))
    assert result.returncode == 0, result.stderr

    (tmp_path / "input.txt").write_text("x" * 121, encoding="utf-8")
    run = subprocess.run(
        [str(binary)], cwd=tmp_path, capture_output=True, text=True, timeout=60
    )
    assert run.returncode == 1
    assert "input too large" in run.stdout
    assert not (tmp_path / "patched.txt").exists()


def test_agent_patch_tool_missing_input_fails(tmp_path):
    binary = tmp_path / "agent_patch_tool"
    result = run_kerbc("build", "examples/agent_patch_tool.krb", "-o", str(binary))
    assert result.returncode == 0, result.stderr
    run = subprocess.run(
        [str(binary)], cwd=tmp_path, capture_output=True, text=True, timeout=60
    )
    assert run.returncode == 1
    assert "cannot read file" in run.stdout


def test_broken_shape_build_leaves_no_c_or_binary(tmp_path):
    output = tmp_path / "broken_out"
    result = run_kerbc("build", "examples/broken_shape.krb", "-o", str(output))
    assert result.returncode == 1
    assert "[VERIFY FAILED]" in result.stderr
    assert "matmul requires a.cols == b.rows" in result.stderr
    assert not output.exists()
    assert list(tmp_path.glob("*.c")) == []
    assert list(tmp_path.iterdir()) == []


def test_tiny_mlp_build_peak_rss_under_2gb(tmp_path):
    output = tmp_path / "tiny_mlp_rss"
    time_bin = shutil.which("time")
    if time_bin is None or not Path("/usr/bin/time").exists():
        pytest.skip("/usr/bin/time not available")
    result = subprocess.run(
        [
            "/usr/bin/time", "-v",
            sys.executable, str(ROOT / "kerbc.py"), "build",
            "examples/tiny_mlp.krb", "-o", str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
    assert output.is_file()
    match = re.search(r"Maximum resident set size \(kbytes\):\s+(\d+)", result.stderr)
    assert match is not None, result.stderr
    peak_kb = int(match.group(1))
    assert peak_kb < 2 * 1024 * 1024, f"peak RSS {peak_kb} KiB exceeds 2.0 GB"


# v1.1: sandboxed agent, --json diagnostics, --freeze-contracts


def test_sandboxed_agent_builds_and_runs(tmp_path):
    binary = tmp_path / "sandboxed_agent"
    result = run_kerbc("build", "examples/sandboxed_agent.krb", "-o", str(binary))
    assert result.returncode == 0, result.stderr
    assert binary.is_file()
    _assert_only_standard_libraries(binary)

    (tmp_path / "workspace").mkdir()
    run = subprocess.run(
        [str(binary)], cwd=tmp_path, capture_output=True, text=True, timeout=60
    )
    assert run.returncode == 0, run.stderr
    assert "sandbox ok" in run.stdout
    assert (tmp_path / "workspace" / "out.txt").read_text(encoding="utf-8") == "sandboxed hello"


def test_unguarded_sandbox_call_build_fails_no_binary_no_c(tmp_path):
    source = tmp_path / "unguarded.krb"
    source.write_text(
        "fn write_in_sandbox(root str, target str, content str) ToolResult<bool>\n"
        "    requires path_safe(root, target)\n"
        "    requires str_len(root) > 0\n"
        "    requires str_len(target) > 0\n"
        "{ return fs_write(target, content) }\n"
        "fn main() int { match write_in_sandbox(\"ws\", \"ws/out.txt\", \"x\") { ok(s) => { return 0 } err(m) => { return 1 } } }\n",
        encoding="utf-8",
    )
    output = tmp_path / "unguarded_bin"
    result = run_kerbc("build", str(source), "-o", str(output))
    assert result.returncode == 1
    assert "path_safe" in result.stderr
    assert not output.exists()
    assert [p for p in tmp_path.iterdir() if p.suffix == ".c"] == []


def test_kerbc_check_json_verified_and_failed():
    import json

    ok = run_kerbc("check", "--json", "examples/linear_layer.krb")
    assert ok.returncode == 0, ok.stderr
    payload = json.loads(ok.stdout)
    assert payload["status"] == "verified"
    assert payload["stage"] == 3
    assert payload["file"] == "examples/linear_layer.krb"
    assert payload["binary_path"] is None
    assert payload["error"] is None
    assert ok.stdout.count("\n") == 1

    bad = run_kerbc("check", "--json", "examples/broken_shape.krb")
    assert bad.returncode == 1
    payload = json.loads(bad.stdout)
    assert payload["status"] == "failed"
    assert payload["stage"] == 3
    assert payload["line"] == 13
    assert payload["function"] == "broken_linear"
    assert payload["violated_contract"] == "matmul requires a.cols == b.rows"
    assert payload["counter_example"]["x.cols"] != payload["counter_example"]["out_dim"]
    assert payload["binary_path"] is None
    assert "[VERIFY FAILED]" in payload["error"]
    assert bad.stderr == ""


def test_kerbc_build_json_pass_and_fail(tmp_path):
    import json

    output = tmp_path / "json_safe"
    ok = run_kerbc("build", "--json", "examples/safe_file_tool.krb", "-o", str(output))
    assert ok.returncode == 0, ok.stderr
    payload = json.loads(ok.stdout)
    assert payload["status"] == "verified"
    assert payload["stage"] == 6
    assert payload["binary_path"] == str(output)
    assert output.is_file()

    bad_output = tmp_path / "json_broken"
    bad = run_kerbc("build", "--json", "examples/broken_shape.krb", "-o", str(bad_output))
    assert bad.returncode == 1
    payload = json.loads(bad.stdout)
    assert payload["status"] == "failed"
    assert payload["stage"] == 3
    assert payload["binary_path"] is None
    assert not bad_output.exists()


def test_freeze_contracts_identical_passes():
    result = run_kerbc(
        "check", "--freeze-contracts", "examples/safe_file_tool.krb",
        "examples/safe_file_tool.krb",
    )
    assert result.returncode == 0, result.stderr
    assert "[VERIFIED]" in result.stdout


def test_freeze_contracts_removed_clause_rejected(tmp_path):
    weakened = tmp_path / "weakened.krb"
    weakened.write_text(
        "fn write_generated_code(path str, code str, max_bytes int) ToolResult<bool>\n"
        "    requires max_bytes > 0\n"
        "{\n    return fs_write(path, code)\n}\n"
        "fn main() int { return 0 }\n",
        encoding="utf-8",
    )
    result = run_kerbc(
        "check", "--freeze-contracts", "examples/safe_file_tool.krb", str(weakened)
    )
    assert result.returncode == 1
    assert "contract freeze violation" in result.stderr
    assert "write_generated_code" in result.stderr
    assert "[VERIFIED]" not in result.stdout


def test_freeze_contracts_modified_ensures_rejected(tmp_path):
    ref = tmp_path / "ref.krb"
    ref.write_text(
        "fn g(x int) int requires x > 0 ensures result > 0 { return x }\n",
        encoding="utf-8",
    )
    changed = tmp_path / "changed.krb"
    changed.write_text(
        "fn g(x int) int requires x > 0 ensures result >= 0 { return x }\n",
        encoding="utf-8",
    )
    result = run_kerbc("check", "--freeze-contracts", str(ref), str(changed))
    assert result.returncode == 1
    assert "contract freeze violation" in result.stderr
    assert "ensures" in result.stderr


def test_freeze_contracts_build_json_rejection_leaves_no_binary(tmp_path):
    import json

    ref = ROOT / "examples" / "safe_file_tool.krb"
    weakened = tmp_path / "weakened.krb"
    weakened.write_text(
        "fn write_generated_code(path str, code str, max_bytes int) ToolResult<bool>\n"
        "    requires max_bytes > 0\n"
        "{\n    return fs_write(path, code)\n}\n"
        "fn main() int { return 0 }\n",
        encoding="utf-8",
    )
    output = tmp_path / "frozen_bin"
    result = run_kerbc(
        "build", "--json", "--freeze-contracts", str(ref), str(weakened), "-o", str(output)
    )
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload["status"] == "failed"
    assert payload["stage"] == 1
    assert payload["function"] == "write_generated_code"
    assert "requires" in payload["violated_contract"]
    assert not output.exists()


# v1.2: verified while loops (let mut, invariant, decreases), split flags, Stage 6 cut-points


def test_split_compile_flags_configured():
    assert PLANE_A_CFLAGS == ["-std=c99", "-O1", "-fno-unroll-loops", "-Wall", "-Werror"]
    assert CFLAGS == ["-std=c99", "-O3", "-mavx2", "-mfma", "-Wall", "-Werror"]


def _mlp_reference(x_mat, weight_mats):
    import math

    h = [list(row) for row in x_mat]
    for w_mat in weight_mats:
        prod = [
            [sum(h[i][k] * w_mat[k][j] for k in range(len(w_mat))) for j in range(len(w_mat[0]))]
            for i in range(len(h))
        ]
        h = [[max(0.0, v) for v in row] for row in prod]
    out = []
    for row in h:
        peak = max(row)
        exps = [math.exp(v - peak) for v in row]
        total = sum(exps)
        out.append([v / total for v in exps])
    return out


def test_multi_layer_mlp_builds_runs_and_matches_reference(tmp_path):
    import struct

    x_mat = [
        [0.5, -1.0, 1.5, 0.25],
        [-0.5, 2.0, 0.75, -1.25],
    ]
    w1 = [
        [0.5, -0.25, 0.75, 0.1],
        [-0.5, 1.0, 0.25, -0.75],
        [0.25, 0.5, -0.5, 1.0],
        [0.75, -0.5, 0.25, 0.5],
    ]
    w2 = [
        [1.0, -0.5, 0.25, 0.0],
        [0.25, 0.75, -0.5, 0.5],
        [-0.25, 0.5, 1.0, -0.25],
        [0.5, -0.25, 0.25, 0.75],
    ]
    w3 = [
        [0.5, 0.25, -0.5, 1.0],
        [-0.75, 0.5, 0.25, -0.25],
        [0.25, -0.5, 0.75, 0.5],
        [1.0, 0.25, -0.25, 0.5],
    ]
    flat = [v for mat in (x_mat, w1, w2, w3) for row in mat for v in row]
    weights_bytes = struct.pack(f"<{len(flat)}f", *flat)
    assert len(weights_bytes) == 224
    (tmp_path / "mlp_weights.bin").write_bytes(weights_bytes)

    binary = tmp_path / "multi_layer_mlp"
    result = run_kerbc("build", "examples/multi_layer_mlp.krb", "-o", str(binary))
    assert result.returncode == 0, result.stderr
    assert binary.is_file()
    _assert_only_standard_libraries(binary)

    run = subprocess.run([str(binary)], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    actual_rows = [[float(tok) for tok in line.split()] for line in run.stdout.strip().splitlines()]
    expected_rows = _mlp_reference(x_mat, [w1, w2, w3])
    assert len(actual_rows) == len(expected_rows)
    for actual_row, expected_row in zip(actual_rows, expected_rows):
        assert len(actual_row) == len(expected_row)
        for actual, want in zip(actual_row, expected_row):
            assert abs(actual - want) <= 1e-5, (actual, want)


def test_retry_agent_builds_and_runs(tmp_path):
    binary = tmp_path / "retry_agent"
    result = run_kerbc("build", "examples/retry_agent.krb", "-o", str(binary))
    assert result.returncode == 0, result.stderr
    assert binary.is_file()
    _assert_only_standard_libraries(binary)

    (tmp_path / "workspace").mkdir()
    run = subprocess.run([str(binary)], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    assert "retry write ok" in run.stdout
    assert (tmp_path / "workspace" / "retry_out.txt").read_text(encoding="utf-8") == "retried ok"


def test_loop_negative_stages_leave_no_c_or_binary(tmp_path):
    import json

    # Stage 1: missing invariant/decreases
    no_inv = tmp_path / "no_inv.krb"
    no_inv.write_text(
        "fn main() int { let mut i = 0\n while i < 3 { i = i + 1 }\n return i }\n",
        encoding="utf-8",
    )
    out1 = tmp_path / "out1"
    r1 = run_kerbc("build", "--json", str(no_inv), "-o", str(out1))
    assert r1.returncode == 1
    p1 = json.loads(r1.stdout)
    assert p1["stage"] == 1
    assert not out1.exists()

    # Stage 2: reassigning immutable let
    immut = tmp_path / "immut.krb"
    immut.write_text(
        "fn main() int { let x = 0\n x = 1\n return x }\n",
        encoding="utf-8",
    )
    out2 = tmp_path / "out2"
    r2 = run_kerbc("build", "--json", str(immut), "-o", str(out2))
    assert r2.returncode == 1
    p2 = json.loads(r2.stdout)
    assert p2["stage"] == 2
    assert not out2.exists()

    # Stage 3: non-terminating loop
    non_term = tmp_path / "non_term.krb"
    non_term.write_text(
        "fn bad_loop(n int) int requires n >= 0 && n <= 10 {\n"
        "    let mut i = 0\n"
        "    while i < n invariant i >= 0 && i <= n decreases n - i { i = i }\n"
        "    return i\n"
        "}\n"
        "fn main() int { return bad_loop(5) }\n",
        encoding="utf-8",
    )
    out3 = tmp_path / "out3"
    r3 = run_kerbc("build", "--json", str(non_term), "-o", str(out3))
    assert r3.returncode == 1
    p3 = json.loads(r3.stdout)
    assert p3["stage"] == 3
    assert p3["function"] == "bad_loop"
    assert "not strictly decreasing" in p3["violated_contract"]
    assert p3["counter_example"] is not None
    assert not out3.exists()
    assert [p for p in tmp_path.iterdir() if p.suffix == ".c"] == []


def test_confirm_binary_rejects_broken_loop_and_deletes(tmp_path):
    good_src = (
        "fn f(n int) int requires n >= 0 && n <= 100 ensures result == n {\n"
        "    let mut i = 0\n"
        "    while i < n invariant i >= 0 && i <= n decreases n - i {\n"
        "        i = i + 1\n"
        "    }\n"
        "    return i\n"
        "}\n"
        "fn main() int { return 0 }\n"
    )
    program = parse(good_src, filename="broken_loop_bin.krb")
    typecheck(program)

    bad_c = tmp_path / "broken_loop.c"
    bad_c.write_text(
        '#include <stdint.h>\n'
        '#include "kerb_kernels.h"\n'
        "__attribute__((noinline, used)) int64_t f(int64_t n) {\n"
        "    int64_t i = 0;\n"
        "    void *__kerb_cp_0[] = { (void *)&i };\n"
        "    while (kerb_loop_cutpoint(0, 0, __kerb_cp_0, 1), (i < n)) {\n"
        "        kerb_loop_cutpoint(1, 0, __kerb_cp_0, 1);\n"
        "        i = i + 0;\n"
        "    }\n"
        "    kerb_loop_cutpoint(2, 0, (void **)0, 0);\n"
        "    return i;\n"
        "}\n"
        "int main(void) { return 0; }\n",
        encoding="utf-8",
    )
    binary = tmp_path / "broken_loop_bin"
    compile_c(bad_c, binary)
    assert binary.is_file()
    with pytest.raises(BinaryVerificationError) as excinfo:
        confirm_binary(binary, program)
    assert "not strictly decreasing" in str(excinfo.value)
    assert not binary.exists()


def test_multi_layer_mlp_build_peak_rss_under_2gb(tmp_path):
    output = tmp_path / "multi_layer_mlp_rss"
    if shutil.which("time") is None or not Path("/usr/bin/time").exists():
        pytest.skip("/usr/bin/time not available")
    result = subprocess.run(
        [
            "/usr/bin/time", "-v",
            sys.executable, str(ROOT / "kerbc.py"), "build",
            "examples/multi_layer_mlp.krb", "-o", str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
    assert output.is_file()
    match = re.search(r"Maximum resident set size \(kbytes\):\s+(\d+)", result.stderr)
    assert match is not None, result.stderr
    peak_kb = int(match.group(1))
    assert peak_kb < 2 * 1024 * 1024, f"peak RSS {peak_kb} KiB exceeds 2.0 GB"


# v1.3: user-defined structs (<=16B & >16B SysV ABI) and Z3-verified Slice<T>


def test_verified_ledger_builds_and_runs(tmp_path):
    binary = tmp_path / "verified_ledger"
    result = run_kerbc("build", "examples/verified_ledger.krb", "-o", str(binary))
    assert result.returncode == 0, result.stderr
    assert binary.is_file()
    _assert_only_standard_libraries(binary)

    run = subprocess.run([str(binary)], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    assert "ledger verified" in run.stdout


def test_kv_cache_step_builds_and_runs(tmp_path):
    binary = tmp_path / "kv_cache_step"
    result = run_kerbc("build", "examples/kv_cache_step.krb", "-o", str(binary))
    assert result.returncode == 0, result.stderr
    assert binary.is_file()
    _assert_only_standard_libraries(binary)

    run = subprocess.run([str(binary)], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    assert "kv cache verified" in run.stdout


def test_small_sse_and_large_struct_stage6_confirmed_and_bad_struct_deleted(tmp_path):
    # Small (<=16B) INTEGER + SSE structs and >16B MEMORY struct across Stage 1-6
    src = (
        "struct Vec2 { x f32, y f32 }\n"
        "struct SmallPair { a int, flag bool }\n"
        "struct LargeTriple { a int, b int, c int }\n"
        "fn swap_pair(p SmallPair) SmallPair\n"
        "    requires p.a >= 0 && p.a <= 100\n"
        "    ensures result.a == p.a + 1\n"
        "{\n"
        "    return SmallPair { a: p.a + 1, flag: !p.flag }\n"
        "}\n"
        "fn bump_vec(v Vec2) Vec2 {\n"
        "    return Vec2 { x: v.y, y: v.x }\n"
        "}\n"
        "fn sum_triple(t LargeTriple) LargeTriple\n"
        "    requires t.a >= 0 && t.a <= 100\n"
        "    requires t.b >= 0 && t.b <= 100\n"
        "    requires t.c >= 0 && t.c <= 100\n"
        "    ensures result.a == t.a + t.b\n"
        "    ensures result.c == t.c\n"
        "{\n"
        "    return LargeTriple { a: t.a + t.b, b: t.b, c: t.c }\n"
        "}\n"
        "fn main() int {\n"
        "    let p = swap_pair(SmallPair { a: 4, flag: false })\n"
        "    let v = bump_vec(Vec2 { x: 1.0, y: 2.0 })\n"
        "    let t = sum_triple(LargeTriple { a: p.a, b: 2, c: 3 })\n"
        "    if v.x > 0.0 { return t.a } else { return 0 }\n"
        "}\n"
    )
    src_path = tmp_path / "structs.krb"
    src_path.write_text(src, encoding="utf-8")
    out_bin = tmp_path / "structs_bin"
    ok = run_kerbc("build", str(src_path), "-o", str(out_bin))
    assert ok.returncode == 0, ok.stderr
    assert out_bin.is_file()
    run = subprocess.run([str(out_bin)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 7

    # Deliberately contract-violating struct ELF must be rejected and deleted at Stage 6
    contract_src = (
        "struct Pair { a int, b int }\n"
        "fn f(p Pair) Pair requires p.a >= 0 && p.a <= 10 ensures result.a == p.a + 1 {\n"
        "    return Pair { a: p.a + 1, b: p.b }\n"
        "}\n"
        "fn main() int { return 0 }\n"
    )
    program = parse(contract_src, filename="bad_struct.krb")
    typecheck(program)
    bad_c = tmp_path / "bad_struct.c"
    bad_c.write_text(
        "#include <stdint.h>\n"
        "typedef struct { int64_t a; int64_t b; } KerbStruct_Pair;\n"
        "__attribute__((noinline, used)) KerbStruct_Pair f(KerbStruct_Pair p) {\n"
        "    return (KerbStruct_Pair){ .a = p.a, .b = p.b };\n"
        "}\n"
        "int main(void) { return 0; }\n",
        encoding="utf-8",
    )
    bad_bin = tmp_path / "bad_struct_bin"
    compile_c(bad_c, bad_bin)
    assert bad_bin.is_file()
    with pytest.raises(BinaryVerificationError) as excinfo:
        confirm_binary(bad_bin, program)
    assert "ensures violated" in str(excinfo.value)
    assert not bad_bin.exists()


def test_slice_and_mut_negative_stages_leave_no_c_or_binary(tmp_path):
    import json

    # Stage 2: mutating immutable struct field
    immut = tmp_path / "immut_field.krb"
    immut.write_text(
        "struct P { x int }\n"
        "fn main() int { let p = P { x: 1 }\n p.x = 2\n return p.x }\n",
        encoding="utf-8",
    )
    out1 = tmp_path / "out_immut"
    r1 = run_kerbc("build", "--json", str(immut), "-o", str(out1))
    assert r1.returncode == 1
    p1 = json.loads(r1.stdout)
    assert p1["stage"] == 2
    assert not out1.exists()

    # Stage 3: out-of-bounds slice index
    oob = tmp_path / "oob_slice.krb"
    oob.write_text(
        "fn bad_idx(s Slice<int>, i int) int requires i >= 0 { return s[i] }\n"
        "fn main() int { return 0 }\n",
        encoding="utf-8",
    )
    out2 = tmp_path / "out_oob"
    r2 = run_kerbc("build", "--json", str(oob), "-o", str(out2))
    assert r2.returncode == 1
    p2 = json.loads(r2.stdout)
    assert p2["stage"] == 3
    assert p2["function"] == "bad_idx"
    assert "slice index out of bounds" in p2["violated_contract"]
    assert p2["counter_example"] is not None
    assert not out2.exists()
    assert [p for p in tmp_path.iterdir() if p.suffix == ".c"] == []


def test_verified_ledger_build_peak_rss_under_2gb(tmp_path):
    output = tmp_path / "verified_ledger_rss"
    if shutil.which("time") is None or not Path("/usr/bin/time").exists():
        pytest.skip("/usr/bin/time not available")
    result = subprocess.run(
        [
            "/usr/bin/time", "-v",
            sys.executable, str(ROOT / "kerbc.py"), "build",
            "examples/verified_ledger.krb", "-o", str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
    assert output.is_file()
    match = re.search(r"Maximum resident set size \(kbytes\):\s+(\d+)", result.stderr)
    assert match is not None, result.stderr
    peak_kb = int(match.group(1))
    assert peak_kb < 2 * 1024 * 1024, f"peak RSS {peak_kb} KiB exceeds 2.0 GB"


# v1.4: multi-file imports & everyday stdlib basics


def test_cli_tool_builds_and_runs_with_args_and_env(tmp_path):
    import os

    binary = tmp_path / "cli_tool"
    result = run_kerbc("build", "examples/cli_tool.krb", "-o", str(binary))
    assert result.returncode == 0, result.stderr
    assert binary.is_file()
    _assert_only_standard_libraries(binary)

    env = dict(os.environ)
    env["KERB_MODE"] = "prod"
    run1 = subprocess.run([str(binary), "hello"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert run1.returncode == 0, run1.stderr
    assert run1.stdout.strip() == "total=10 arg=hello mode=prod"

    env.pop("KERB_MODE", None)
    run2 = subprocess.run([str(binary)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert run2.returncode == 0, run2.stderr
    assert run2.stdout.strip() == "total=5 arg=none mode=fallback"


def test_import_and_arg_at_negative_stages_leave_no_c_or_binary(tmp_path):
    import json

    # Stage 1: circular import
    a = tmp_path / "a.krb"
    b = tmp_path / "b.krb"
    a.write_text('import "b.krb"\nfn main() int { return 0 }\n', encoding="utf-8")
    b.write_text('import "a.krb"\nfn helper() int { return 1 }\n', encoding="utf-8")
    out1 = tmp_path / "circ_out"
    r1 = run_kerbc("build", "--json", str(a), "-o", str(out1))
    assert r1.returncode == 1
    p1 = json.loads(r1.stdout)
    assert p1["stage"] == 1
    assert "circular import" in p1["error"]
    assert not out1.exists()

    # Stage 3: unguarded arg_at(i)
    bad_arg = tmp_path / "bad_arg.krb"
    bad_arg.write_text(
        "fn pick(i int) str requires i >= 0 { return arg_at(i) }\n"
        "fn main() int { return 0 }\n",
        encoding="utf-8",
    )
    out2 = tmp_path / "arg_out"
    r2 = run_kerbc("build", "--json", str(bad_arg), "-o", str(out2))
    assert r2.returncode == 1
    p2 = json.loads(r2.stdout)
    assert p2["stage"] == 3
    assert p2["function"] == "pick"
    assert "arg_at requires i >= 0 && i < arg_count()" in p2["violated_contract"]
    assert p2["counter_example"] is not None
    assert not out2.exists()
    assert [p for p in tmp_path.iterdir() if p.suffix == ".c"] == []


def test_freeze_contracts_checks_imported_modules(tmp_path):
    ref_dir = tmp_path / "ref"
    tgt_dir = tmp_path / "tgt"
    ref_dir.mkdir()
    tgt_dir.mkdir()
    (ref_dir / "lib.krb").write_text(
        "fn safe_inc(x int) int requires x >= 0 && x <= 100 ensures result > x { return x + 1 }\n",
        encoding="utf-8",
    )
    (ref_dir / "entry.krb").write_text(
        'import "lib.krb"\nfn main() int { return safe_inc(1) }\n',
        encoding="utf-8",
    )
    (tgt_dir / "lib.krb").write_text(
        "fn safe_inc(x int) int requires x >= 0 && x <= 100 { return x + 1 }\n",
        encoding="utf-8",
    )
    (tgt_dir / "entry.krb").write_text(
        'import "lib.krb"\nfn main() int { return safe_inc(1) }\n',
        encoding="utf-8",
    )
    res = run_kerbc("check", "--freeze-contracts", str(ref_dir / "entry.krb"), str(tgt_dir / "entry.krb"))
    assert res.returncode == 1
    assert "contract freeze violation" in res.stderr
    assert "safe_inc" in res.stderr


def test_cli_tool_build_peak_rss_under_2gb(tmp_path):
    output = tmp_path / "cli_tool_rss"
    if shutil.which("time") is None or not Path("/usr/bin/time").exists():
        pytest.skip("/usr/bin/time not available")
    result = subprocess.run(
        [
            "/usr/bin/time", "-v",
            sys.executable, str(ROOT / "kerbc.py"), "build",
            "examples/cli_tool.krb", "-o", str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
    assert output.is_file()
    match = re.search(r"Maximum resident set size \(kbytes\):\s+(\d+)", result.stderr)
    assert match is not None, result.stderr
    peak_kb = int(match.group(1))
    assert peak_kb < 2 * 1024 * 1024, f"peak RSS {peak_kb} KiB exceeds 2.0 GB"


# v1.5: 3D/4D batched tensors and OpenMP multi-threading


def test_multi_head_attention_builds_runs_and_matches_reference(tmp_path):
    import importlib.util
    import os

    spec = importlib.util.spec_from_file_location("gen_mha_weights", ROOT / "scripts" / "gen_mha_weights.py")
    gen = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(gen)

    gen.write_weights(tmp_path / "mha_weights.bin")
    ref = gen.reference_output()

    binary = tmp_path / "mha"
    result = run_kerbc("build", "examples/multi_head_attention.krb", "-o", str(binary))
    assert result.returncode == 0, result.stderr
    assert binary.is_file()
    _assert_only_standard_libraries(binary)

    outputs = {}
    for threads in ("1", "4", "8"):
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = threads
        run = subprocess.run([str(binary)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
        assert run.returncode == 0, run.stderr
        outputs[threads] = run.stdout

    assert outputs["1"] == outputs["4"] == outputs["8"]
    lines = [ln.strip() for ln in outputs["1"].strip().splitlines()]
    idx = 0
    for b in range(gen.B):
        for h in range(gen.H):
            assert lines[idx] == f"[{b}, {h}]"
            idx += 1
            for t in range(gen.T):
                vals = [float(v) for v in lines[idx].split()]
                idx += 1
                assert len(vals) == gen.D
                for d in range(gen.D):
                    assert abs(vals[d] - ref[b][h][t][d]) < 1e-5
    assert idx == len(lines)


def test_4d_negative_stage3_and_mha_peak_rss_under_2gb(tmp_path):
    import json

    bad_src = (
        "fn bad_mha(q Tensor<f32, [B, H1, T, D]>, k Tensor<f32, [B, H2, T, D]>) Tensor<f32, [B, H1, T, T]> {\n"
        "    return matmul_batched_4d(q, transpose_4d_last2(k))\n"
        "}\n"
        "fn main() int { return 0 }\n"
    )
    bad_path = tmp_path / "bad_mha.krb"
    bad_path.write_text(bad_src, encoding="utf-8")
    bad_out = tmp_path / "bad_mha_bin"
    res = run_kerbc("build", "--json", str(bad_path), "-o", str(bad_out))
    assert res.returncode == 1
    payload = json.loads(res.stdout)
    assert payload["stage"] == 3
    assert payload["function"] == "bad_mha"
    assert "matmul_batched_4d requires" in payload["violated_contract"]
    assert payload["counter_example"] is not None
    assert not bad_out.exists()
    assert [p for p in tmp_path.iterdir() if p.suffix == ".c"] == []

    if shutil.which("time") is None or not Path("/usr/bin/time").exists():
        pytest.skip("/usr/bin/time not available")
    rss_out = tmp_path / "mha_rss"
    t_res = subprocess.run(
        [
            "/usr/bin/time", "-v",
            sys.executable, str(ROOT / "kerbc.py"), "build",
            "examples/multi_head_attention.krb", "-o", str(rss_out),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert t_res.returncode == 0, t_res.stderr
    assert rss_out.is_file()
    match = re.search(r"Maximum resident set size \(kbytes\):\s+(\d+)", t_res.stderr)
    assert match is not None, t_res.stderr
    peak_kb = int(match.group(1))
    assert peak_kb < 2 * 1024 * 1024, f"peak RSS {peak_kb} KiB exceeds 2.0 GB"


# v1.6: self-hosting compiler primitives (str_byte_at, str_slice, Slice<str>, exec_cmd_status)


def test_mini_lexer_and_exec_cmd_status_build_and_run(tmp_path):
    binary = tmp_path / "mini_lexer"
    result = run_kerbc("build", "examples/mini_lexer.krb", "-o", str(binary))
    assert result.returncode == 0, result.stderr
    assert binary.is_file()
    _assert_only_standard_libraries(binary)

    run1 = subprocess.run([str(binary)], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert run1.returncode == 0, run1.stderr
    assert run1.stdout == "count=3\n0:fn\n1:main\n2:42\n"

    run2 = subprocess.run(
        [str(binary), "  let   x  = 99 "], cwd=tmp_path, capture_output=True, text=True, timeout=60
    )
    assert run2.returncode == 0, run2.stderr
    assert run2.stdout == "count=4\n0:let\n1:x\n2:=\n3:99\n"

    status_src = tmp_path / "status.krb"
    status_src.write_text(
        "fn main() int {\n"
        "    let c0 = exec_cmd_status(\"true\")\n"
        "    let c7 = exec_cmd_status(\"exit 7\")\n"
        "    if c0 == 0 { return c7 } else { return 99 }\n"
        "}\n",
        encoding="utf-8",
    )
    status_bin = tmp_path / "status_bin"
    sres = run_kerbc("build", str(status_src), "-o", str(status_bin))
    assert sres.returncode == 0, sres.stderr
    srun = subprocess.run([str(status_bin)], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert srun.returncode == 7


def test_v16_negative_stage3_and_mini_lexer_peak_rss_under_2gb(tmp_path):
    import json

    bad_src = (
        "fn bad_slice(s str) str requires str_len(s) >= 2 && str_len(s) <= 100 {\n"
        "    return str_slice(s, 0, str_len(s) + 1)\n"
        "}\n"
        "fn main() int { return 0 }\n"
    )
    bad_path = tmp_path / "bad_v16.krb"
    bad_path.write_text(bad_src, encoding="utf-8")
    bad_out = tmp_path / "bad_v16_bin"
    res = run_kerbc("build", "--json", str(bad_path), "-o", str(bad_out))
    assert res.returncode == 1
    payload = json.loads(res.stdout)
    assert payload["stage"] == 3
    assert payload["function"] == "bad_slice"
    assert "str_slice requires" in payload["violated_contract"]
    assert payload["counter_example"] is not None
    assert not bad_out.exists()
    assert [p for p in tmp_path.iterdir() if p.suffix == ".c"] == []

    if shutil.which("time") is None or not Path("/usr/bin/time").exists():
        pytest.skip("/usr/bin/time not available")
    rss_out = tmp_path / "mini_lexer_rss"
    t_res = subprocess.run(
        [
            "/usr/bin/time", "-v",
            sys.executable, str(ROOT / "kerbc.py"), "build",
            "examples/mini_lexer.krb", "-o", str(rss_out),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert t_res.returncode == 0, t_res.stderr
    assert rss_out.is_file()
    match = re.search(r"Maximum resident set size \(kbytes\):\s+(\d+)", t_res.stderr)
    assert match is not None, t_res.stderr
    peak_kb = int(match.group(1))
    assert peak_kb < 2 * 1024 * 1024, f"peak RSS {peak_kb} KiB exceeds 2.0 GB"


# v2.2: .krb canonical extension (+ .kerb compat), zero-cost bounds elimination, benchmarks


def test_benchmark_slice_pipeline_dual_solver_and_checksum(tmp_path):
    binary = tmp_path / "slice_pipeline"
    res = run_kerbc("build", "--dual-solver", "benchmarks/slice_pipeline.krb", "-o", str(binary))
    assert res.returncode == 0, res.stderr
    assert binary.is_file()
    _assert_only_standard_libraries(binary)

    run = subprocess.run([str(binary)], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    assert run.stdout == "checksum=167733\nfinal_sum=812957\n"

    # Confirm proven-unchecked inline slice lowering (no calls to checked kerb_slice_get_int / kerb_slice_set_int in transform_pass)
    obj = subprocess.run(["objdump", "-d", str(binary)], capture_output=True, text=True, timeout=30)
    assert obj.returncode == 0
    fn_start = obj.stdout.find("<transform_pass>:")
    assert fn_start != -1
    fn_end = obj.stdout.find("\n\n", fn_start)
    fn_disasm = obj.stdout[fn_start : fn_end if fn_end != -1 else fn_start + 2000]
    assert "kerb_slice_get_int" not in fn_disasm
    assert "kerb_slice_set_int" not in fn_disasm


def test_legacy_kerb_extension_backward_compatible(tmp_path):
    legacy = tmp_path / "legacy_ok.kerb"
    legacy.write_text(
        "fn add1(x int) int requires x >= 0 && x <= 100 ensures result == x + 1 { return x + 1 }\n"
        "fn main() int { return add1(4) }\n",
        encoding="utf-8",
    )
    out = tmp_path / "legacy_bin"
    res = run_kerbc("build", str(legacy), "-o", str(out))
    assert res.returncode == 0, res.stderr
    run = subprocess.run([str(out)], capture_output=True, text=True, timeout=30)
    assert run.returncode == 5

