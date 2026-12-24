import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from src.backend import CFLAGS, compile_c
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


def generated_program(example=None, source=None, filename="prog.kerb"):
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
    for name in ("linear_layer.kerb", "safe_file_tool.kerb"):
        result = run_kerbc("check", f"examples/{name}")
        assert result.returncode == 0, result.stderr
        assert f"[VERIFIED] examples/{name}" in result.stdout
    result = run_kerbc("check", "examples/broken_shape.kerb")
    assert result.returncode == 1
    assert "[VERIFY FAILED]" in result.stderr
    assert "matmul requires a.cols == b.rows" in result.stderr


def test_kerbc_build_safe_file_tool_and_run_binary(tmp_path):
    output = tmp_path / "safe_file_tool"
    result = run_kerbc("build", "examples/safe_file_tool.kerb", "-o", str(output))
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
    result = run_kerbc("build", "examples/safe_file_tool.kerb", "-o", str(output))
    assert result.returncode == 0, result.stderr
    assert output.is_file()


def test_kerbc_run_safe_file_tool(tmp_path):
    result = run_kerbc("run", str(ROOT / "examples" / "safe_file_tool.kerb"), cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "File written successfully." in result.stdout
    assert (tmp_path / "hello.txt").read_text(encoding="utf-8") == "verified by kerb"


def test_kerbc_run_returns_program_exit_code(tmp_path):
    source = tmp_path / "prog.kerb"
    source.write_text(
        'fn main() int { print("yes")\n return 3 }', encoding="utf-8"
    )
    result = run_kerbc("run", str(source), cwd=tmp_path)
    assert result.returncode == 3
    assert result.stdout == "yes"


def test_kerbc_build_broken_shape_fails_and_leaves_no_binary(tmp_path):
    output = tmp_path / "broken"
    result = run_kerbc("build", "examples/broken_shape.kerb", "-o", str(output))
    assert result.returncode == 1
    combined = result.stdout + result.stderr
    assert "[VERIFY FAILED]" in combined
    assert "matmul requires a.cols == b.rows" in combined
    xcols = int(re.search(r"x\.cols = (-?\d+)", combined).group(1))
    out_dim = int(re.search(r"out_dim = (-?\d+)", combined).group(1))
    assert xcols != out_dim
    assert not output.exists()


def test_kerbc_build_linear_layer_without_main_fails_cleanly(tmp_path):
    # linear_layer.kerb is a library function with no main, so linking an
    # executable must fail closed with no surviving binary.
    output = tmp_path / "linear"
    result = run_kerbc("build", "examples/linear_layer.kerb", "-o", str(output))
    assert result.returncode == 1
    assert "main" in result.stderr
    assert "Traceback" not in result.stderr
    assert not output.exists()


def test_kerbc_build_missing_file_fails_cleanly(tmp_path):
    output = tmp_path / "missing_bin"
    result = run_kerbc("build", str(tmp_path / "nope.kerb"), "-o", str(output))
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
    program = generated_program(example="safe_file_tool.kerb")
    binary = compile_generated(tmp_path, program, stem="safe_stage6")
    confirm_binary(binary, program)
    assert binary.is_file()


def test_confirm_binary_passes_on_linear_layer(tmp_path):
    program = generated_program(example="linear_layer.kerb")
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
        filename="hand.kerb",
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
        filename="ps_good.kerb",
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
        filename="ps_bad.kerb",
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
            assert any(stripped.startswith(name) for name in ("libc.so", "libm.so", "linux-vdso")), line


def test_tiny_mlp_builds_runs_and_matches_reference(tmp_path):
    gen = _load_gen_script()
    gen.write_weights(tmp_path / "dummy_weights.bin")

    binary = tmp_path / "tiny_mlp"
    result = run_kerbc("build", "examples/tiny_mlp.kerb", "-o", str(binary))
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
    result = run_kerbc("build", "examples/tiny_mlp.kerb", "-o", str(binary))
    assert result.returncode == 0, result.stderr
    run = subprocess.run(
        [str(binary)], cwd=tmp_path, capture_output=True, text=True, timeout=60
    )
    assert run.returncode == 1
    assert "cannot open file" in run.stdout


def test_agent_patch_tool_builds_runs_and_patches(tmp_path):
    binary = tmp_path / "agent_patch_tool"
    result = run_kerbc("build", "examples/agent_patch_tool.kerb", "-o", str(binary))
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
    result = run_kerbc("build", "examples/agent_patch_tool.kerb", "-o", str(binary))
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
    result = run_kerbc("build", "examples/agent_patch_tool.kerb", "-o", str(binary))
    assert result.returncode == 0, result.stderr
    run = subprocess.run(
        [str(binary)], cwd=tmp_path, capture_output=True, text=True, timeout=60
    )
    assert run.returncode == 1
    assert "cannot read file" in run.stdout


def test_broken_shape_build_leaves_no_c_or_binary(tmp_path):
    output = tmp_path / "broken_out"
    result = run_kerbc("build", "examples/broken_shape.kerb", "-o", str(output))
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
            "examples/tiny_mlp.kerb", "-o", str(output),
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
    result = run_kerbc("build", "examples/sandboxed_agent.kerb", "-o", str(binary))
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
    source = tmp_path / "unguarded.kerb"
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

    ok = run_kerbc("check", "--json", "examples/linear_layer.kerb")
    assert ok.returncode == 0, ok.stderr
    payload = json.loads(ok.stdout)
    assert payload["status"] == "verified"
    assert payload["stage"] == 3
    assert payload["file"] == "examples/linear_layer.kerb"
    assert payload["binary_path"] is None
    assert payload["error"] is None
    assert ok.stdout.count("\n") == 1

    bad = run_kerbc("check", "--json", "examples/broken_shape.kerb")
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
    ok = run_kerbc("build", "--json", "examples/safe_file_tool.kerb", "-o", str(output))
    assert ok.returncode == 0, ok.stderr
    payload = json.loads(ok.stdout)
    assert payload["status"] == "verified"
    assert payload["stage"] == 6
    assert payload["binary_path"] == str(output)
    assert output.is_file()

    bad_output = tmp_path / "json_broken"
    bad = run_kerbc("build", "--json", "examples/broken_shape.kerb", "-o", str(bad_output))
    assert bad.returncode == 1
    payload = json.loads(bad.stdout)
    assert payload["status"] == "failed"
    assert payload["stage"] == 3
    assert payload["binary_path"] is None
    assert not bad_output.exists()


def test_freeze_contracts_identical_passes():
    result = run_kerbc(
        "check", "--freeze-contracts", "examples/safe_file_tool.kerb",
        "examples/safe_file_tool.kerb",
    )
    assert result.returncode == 0, result.stderr
    assert "[VERIFIED]" in result.stdout


def test_freeze_contracts_removed_clause_rejected(tmp_path):
    weakened = tmp_path / "weakened.kerb"
    weakened.write_text(
        "fn write_generated_code(path str, code str, max_bytes int) ToolResult<bool>\n"
        "    requires max_bytes > 0\n"
        "{\n    return fs_write(path, code)\n}\n"
        "fn main() int { return 0 }\n",
        encoding="utf-8",
    )
    result = run_kerbc(
        "check", "--freeze-contracts", "examples/safe_file_tool.kerb", str(weakened)
    )
    assert result.returncode == 1
    assert "contract freeze violation" in result.stderr
    assert "write_generated_code" in result.stderr
    assert "[VERIFIED]" not in result.stdout


def test_freeze_contracts_modified_ensures_rejected(tmp_path):
    ref = tmp_path / "ref.kerb"
    ref.write_text(
        "fn g(x int) int requires x > 0 ensures result > 0 { return x }\n",
        encoding="utf-8",
    )
    changed = tmp_path / "changed.kerb"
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

    ref = ROOT / "examples" / "safe_file_tool.kerb"
    weakened = tmp_path / "weakened.kerb"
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
