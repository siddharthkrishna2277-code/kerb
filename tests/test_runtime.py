import shutil
import subprocess
from pathlib import Path

import pytest

from src.codegen_c import generate_c
from src.parser import parse, parse_file
from src.typecheck import typecheck
from src.verifier import verify

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = ROOT / "runtime"
CC = shutil.which("cc")
pytestmark = pytest.mark.skipif(CC is None, reason="cc is required for runtime tests")

BASE_FLAGS = ["-std=c99", "-O3", "-mavx2", "-mfma", "-fopenmp", "-Wall", "-Wextra", "-Werror", f"-I{RUNTIME}"]


def run(cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=180)


def compile_ok(sources, output, extra_flags=(), cwd=None):
    result = run(
        [CC, *BASE_FLAGS, *[str(s) for s in sources], *extra_flags, "-o", str(output)],
        cwd=cwd,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    return result


def make_generated(tmp_path, source_text=None, example=None, stem="generated"):
    if example is not None:
        program = parse_file(ROOT / "examples" / example)
    else:
        program = parse(source_text, filename=f"{stem}.kerb")
    typecheck(program)
    verify(program)
    c_path = tmp_path / f"{stem}.c"
    c_path.write_text(generate_c(program), encoding="utf-8")
    return c_path


# Kernel C suite (Phase 4 gate)


def test_kernel_source_line_count_within_cap():
    lines = (RUNTIME / "kerb_kernels.c").read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 1100


def test_test_kernels_c_passes_under_sanitizers(tmp_path):
    binary = tmp_path / "test_kernels"
    compile_ok(
        [ROOT / "tests" / "test_kernels.c", RUNTIME / "kerb_kernels.c"],
        binary,
        extra_flags=["-fsanitize=address,undefined", "-lm"],
        cwd=tmp_path,
    )
    # -lm must follow sources for log/exp symbols with strict linkers; the
    # compile above already linked fine on this toolchain, so also check a
    # plain-flag build runs the same suite.
    result = run([str(binary)], cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "all tests passed" in result.stdout


def test_test_kernels_c_passes_without_sanitizers(tmp_path):
    binary = tmp_path / "test_kernels_plain"
    result = run(
        [CC, *BASE_FLAGS, str(ROOT / "tests" / "test_kernels.c"),
         str(RUNTIME / "kerb_kernels.c"), "-o", str(binary), "-lm"]
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    result = run([str(binary)], cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "all tests passed" in result.stdout


# Codegen: compilation of generated C99


@pytest.mark.parametrize("example", ["linear_layer.kerb", "safe_file_tool.kerb"])
def test_generated_examples_compile_clean(tmp_path, example):
    c_path = make_generated(tmp_path, example=example, stem=example.replace(".", "_"))
    obj = tmp_path / "generated.o"
    result = run([CC, *BASE_FLAGS, "-c", str(c_path), "-o", str(obj)])
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


def test_generated_safe_file_tool_links_and_executes(tmp_path):
    c_path = make_generated(tmp_path, example="safe_file_tool.kerb", stem="safe")
    binary = tmp_path / "safe_file_tool"
    compile_ok([c_path, RUNTIME / "kerb_kernels.c"], binary, extra_flags=["-lm"])
    # Rebuild with -lm after sources via explicit command to avoid link-order
    # variance: compile_ok already succeeded, so just run it.
    result = run([str(binary)], cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "hello.txt").read_text(encoding="utf-8") == "verified by kerb"
    assert "File written successfully." in result.stdout


def test_generated_linear_layer_executes_exact(tmp_path):
    c_path = make_generated(tmp_path, example="linear_layer.kerb", stem="linear")
    driver = tmp_path / "driver.c"
    driver.write_text(
        '#include "kerb_kernels.h"\n'
        "#include <math.h>\n"
        "#include <stdio.h>\n"
        "#include <stdlib.h>\n"
        "KerbTensor linear_relu(KerbTensor x, KerbWeights w, int64_t offset, int64_t out_dim);\n"
        "int main(void) {\n"
        "    float xdata[4] = {1.0f, 2.0f, 3.0f, 4.0f};\n"
        "    float wdata[4] = {5.0f, 6.0f, 7.0f, 8.0f};\n"
        "    FILE *f = fopen(\"weights.bin\", \"wb\");\n"
        "    KerbTensor x;\n"
        "    KerbToolResultWeights opened;\n"
        "    KerbTensor out;\n"
        "    const float *data;\n"
        "    float expected[4] = {19.0f, 22.0f, 43.0f, 50.0f};\n"
        "    int i;\n"
        "    if (f == NULL) { return 2; }\n"
        "    if (fwrite(wdata, sizeof(float), 4, f) != 4) { return 2; }\n"
        "    fclose(f);\n"
        "    x = kerb_tensor_create_f32(xdata, 2, 2);\n"
        "    opened = kerb_weights_open((KerbStr){(\"weights.bin\"), 11});\n"
        "    if (x.id < 0 || !opened.is_ok) { return 2; }\n"
        "    out = linear_relu(x, opened.value, 0, 2);\n"
        "    data = kerb_tensor_data_f32(out);\n"
        "    if (data == NULL || out.rank != 2 || out.dims[0] != 2 || out.dims[1] != 2) { return 2; }\n"
        "    for (i = 0; i < 4; i++) {\n"
        "        if (fabsf(data[i] - expected[i]) > 1e-5f) { return 1; }\n"
        "    }\n"
        "    printf(\"linear ok\\n\");\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    binary = tmp_path / "linear_driver"
    result = run(
        [CC, *BASE_FLAGS, str(driver), str(c_path), str(RUNTIME / "kerb_kernels.c"),
         "-o", str(binary), "-lm"]
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    result = run([str(binary)], cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "linear ok" in result.stdout


def test_generated_custom_program_executes(tmp_path):
    c_path = make_generated(
        tmp_path,
        source_text=(
            'fn main() int { let s = "ok"\n'
            '    if s == "ok" { print("yes")\n return 3 } else { return 4 } }'
        ),
        stem="custom",
    )
    binary = tmp_path / "custom"
    compile_ok([c_path, RUNTIME / "kerb_kernels.c"], binary, extra_flags=["-lm"])
    result = run([str(binary)], cwd=tmp_path)
    assert result.returncode == 3
    assert result.stdout == "yes"


def test_generated_nested_toolresult_typedefs_compile(tmp_path):
    c_path = make_generated(
        tmp_path,
        source_text=(
            "fn make(r ToolResult<ToolResult<int>>) ToolResult<ToolResult<int>> { return r }"
        ),
        stem="nested",
    )
    text = c_path.read_text(encoding="utf-8")
    assert "KerbToolResultToolResultInt64" in text
    assert "KerbToolResultInt64" in text
    obj = tmp_path / "nested.o"
    result = run([CC, *BASE_FLAGS, "-c", str(c_path), "-o", str(obj)])
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


def test_codegen_is_deterministic():
    program = parse_file(ROOT / "examples" / "linear_layer.kerb")
    typecheck(program)
    assert generate_c(program) == generate_c(program)
    text = generate_c(program)
    assert "requires" not in text
    assert "ensures" not in text
    assert "kerb_weights_slice_f32" in text
    assert "kerb_matmul_f32" in text
    assert "kerb_relu_f32" in text
