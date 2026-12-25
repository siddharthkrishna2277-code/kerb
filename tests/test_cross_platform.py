from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from src.ast_nodes import Program, Span
from src.backend import resolve_output_path, select_flags
from src.verify_binary import BinaryVerificationError, confirm_binary

ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = ROOT / "runtime"
KERNEL_C = RUNTIME_DIR / "kerb_kernels.c"
TEST_KERNELS_C = ROOT / "tests" / "test_kernels.c"

_PARITY_HARNESS_C = r"""
#include "kerb_kernels.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void dump_tensor(const char *name, KerbTensor t) {
    uint64_t n = 1;
    int64_t r;
    const float *d = kerb_tensor_data_f32(t);
    if (d == NULL || t.id < 0) {
        fprintf(stderr, "invalid tensor for %s\n", name);
        exit(2);
    }
    for (r = 0; r < t.rank; r++) {
        n *= (uint64_t)t.dims[r];
    }
    printf("%s %llu\n", name, (unsigned long long)n);
    for (uint64_t i = 0; i < n; i++) {
        printf("%.9g\n", (double)d[i]);
    }
}

static void fill_pattern(float *buf, int64_t n, float seed) {
    for (int64_t i = 0; i < n; i++) {
        buf[i] = sinf(seed + (float)i * 0.137f) * 1.5f;
    }
}

static KerbTensor make_4d(const float *data, int64_t b, int64_t h, int64_t t, int64_t d) {
    char path[] = "/tmp/kerb_parity_XXXXXX";
    FILE *fp;
    int fd;
    int64_t n = b * h * t * d;
    KerbToolResultWeights w;
    KerbTensor out;
    fd = mkstemp(path);
    if (fd < 0) {
        exit(3);
    }
    fp = fdopen(fd, "wb");
    if (fp == NULL || fwrite(data, sizeof(float), (size_t)n, fp) != (size_t)n) {
        exit(4);
    }
    fclose(fp);
    w = kerb_weights_open((KerbStr){path, (int64_t)strlen(path)});
    if (!w.is_ok) {
        exit(5);
    }
    out = kerb_weights_slice_f32_4d(w.value, 0, b, h, t, d);
    remove(path);
    return out;
}

int main(void) {
    /* 1. Large matmul (exercises AVX2 lanes, scalar tail, and OpenMP >= 4096) */
    const int64_t M = 19, K = 37, N = 29;
    float *a = (float *)malloc((size_t)(M * K) * sizeof(float));
    float *b = (float *)malloc((size_t)(K * N) * sizeof(float));
    fill_pattern(a, M * K, 0.3f);
    fill_pattern(b, K * N, 1.7f);
    KerbTensor ta = kerb_tensor_create_f32(a, M, K);
    KerbTensor tb = kerb_tensor_create_f32(b, K, N);
    KerbTensor prod = kerb_matmul_f32(ta, tb);
    dump_tensor("matmul", prod);

    /* 2. tensor_add & relu (with SIMD + tail elements) */
    float *c = (float *)malloc((size_t)(M * K) * sizeof(float));
    fill_pattern(c, M * K, -0.9f);
    KerbTensor tc = kerb_tensor_create_f32(c, M, K);
    dump_tensor("tensor_add", kerb_tensor_add_f32(ta, tc));
    dump_tensor("relu", kerb_relu_f32(kerb_tensor_add_f32(ta, tc)));

    /* 3. softmax 2D */
    dump_tensor("softmax", kerb_softmax_f32(ta));

    /* 4. Multi-head attention pipeline: Q @ K^T -> scale -> softmax_4d -> @ V */
    const int64_t B = 2, H = 3, T = 11, D = 13;
    const int64_t n4 = B * H * T * D;
    float *q_buf = (float *)malloc((size_t)n4 * sizeof(float));
    float *k_buf = (float *)malloc((size_t)n4 * sizeof(float));
    float *v_buf = (float *)malloc((size_t)n4 * sizeof(float));
    fill_pattern(q_buf, n4, 0.1f);
    fill_pattern(k_buf, n4, 2.2f);
    fill_pattern(v_buf, n4, -1.4f);
    KerbTensor q = make_4d(q_buf, B, H, T, D);
    KerbTensor k = make_4d(k_buf, B, H, T, D);
    KerbTensor v = make_4d(v_buf, B, H, T, D);
    KerbTensor kt = kerb_transpose_4d_last2_f32(k);
    KerbTensor scores = kerb_matmul_batched_4d_f32(q, kt);
    KerbTensor scaled = kerb_scale_4d_f32(scores, 1.0f / sqrtf((float)D));
    KerbTensor probs = kerb_softmax_4d_f32(scaled);
    KerbTensor attn = kerb_matmul_batched_4d_f32(probs, v);
    dump_tensor("transpose_4d", kt);
    dump_tensor("scale_4d", scaled);
    dump_tensor("softmax_4d", probs);
    dump_tensor("mha_out", attn);

    free(a);
    free(b);
    free(c);
    free(q_buf);
    free(k_buf);
    free(v_buf);
    return 0;
}
"""


def _parse_dumps(stdout: str) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    idx = 0
    while idx < len(lines):
        name, count_s = lines[idx].split()
        count = int(count_s)
        idx += 1
        out[name] = [float(lines[idx + j]) for j in range(count)]
        idx += count
    return out


def test_scalar_no_openmp_kernels(tmp_path: Path):
    cc = shutil.which("gcc") or shutil.which("cc")
    assert cc is not None, "no C compiler available"
    exe = tmp_path / "test_kernels_scalar"
    build = subprocess.run(
        [
            cc,
            "-std=c99",
            "-O3",
            "-DKERB_FORCE_SCALAR",
            "-mno-avx2",
            "-mno-fma",
            "-Wall",
            "-Werror",
            f"-I{RUNTIME_DIR}",
            str(KERNEL_C),
            str(TEST_KERNELS_C),
            "-lm",
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
    )
    assert build.returncode == 0, f"scalar build failed:\n{build.stderr}"
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0, f"scalar run failed:\n{run.stderr}\n{run.stdout}"
    assert "test_kernels: all tests passed" in run.stdout


def test_avx2_vs_scalar_numerical_parity(tmp_path: Path):
    cc = shutil.which("gcc") or shutil.which("cc")
    assert cc is not None, "no C compiler available"
    harness = tmp_path / "parity.c"
    harness.write_text("#define _POSIX_C_SOURCE 200809L\n#include <string.h>\n" + _PARITY_HARNESS_C, encoding="utf-8")

    avx2_bin = tmp_path / "parity_avx2"
    scalar_bin = tmp_path / "parity_scalar"

    for out_bin, extra_flags, link_flags in (
        (avx2_bin, ["-mavx2", "-mfma", "-fopenmp"], ["-fopenmp", "-lm"]),
        (scalar_bin, ["-DKERB_FORCE_SCALAR", "-mno-avx2", "-mno-fma"], ["-lm"]),
    ):
        build = subprocess.run(
            [
                cc,
                "-std=c99",
                "-O3",
                *extra_flags,
                "-Wall",
                "-Werror",
                f"-I{RUNTIME_DIR}",
                str(KERNEL_C),
                str(harness),
                *link_flags,
                "-o",
                str(out_bin),
            ],
            capture_output=True,
            text=True,
        )
        assert build.returncode == 0, f"build failed for {out_bin.name}:\n{build.stderr}"

    avx2_out = _parse_dumps(subprocess.run([str(avx2_bin)], check=True, capture_output=True, text=True).stdout)
    scalar_out = _parse_dumps(subprocess.run([str(scalar_bin)], check=True, capture_output=True, text=True).stdout)

    assert set(avx2_out.keys()) == set(scalar_out.keys())
    for name in sorted(avx2_out):
        av = avx2_out[name]
        sc = scalar_out[name]
        assert len(av) == len(sc), f"length mismatch on {name}"
        max_err = max(abs(x - y) for x, y in zip(av, sc))
        assert max_err < 1e-6, f"parity error on {name}: max_err={max_err}"


def test_select_flags_all_targets():
    pa, pb, ln = select_flags("linux", "x86_64")
    assert pa == ["-std=c99", "-O1", "-fno-unroll-loops", "-Wall", "-Werror"]
    assert pb == ["-std=c99", "-O3", "-mavx2", "-mfma", "-fopenmp", "-Wall", "-Werror"]
    assert ln == ["-fopenmp", "-lm"]

    pa, pb, ln = select_flags("linux", "aarch64")
    assert "-mavx2" not in pb and "-mfma" not in pb
    assert "-fopenmp" in pb and "-fopenmp" in ln and "-lm" in ln

    pa, pb, ln = select_flags("darwin", "arm64")
    assert "-mavx2" not in pb and "-fopenmp" not in pb and ln == ["-lm"]

    pa, pb, ln = select_flags("darwin", "x86_64")
    assert "-mavx2" in pb and "-mfma" in pb and "-fopenmp" not in pb and ln == ["-lm"]

    pa, pb, ln = select_flags("darwin", "arm64", has_openmp=True)
    assert "-fopenmp" in pb and "-fopenmp" in ln

    pa, pb, ln = select_flags("win32", "AMD64")
    assert "-mavx2" in pb and "-mfma" in pb and "-fopenmp" not in pb and ln == ["-lm"]

    pa, pb, ln = select_flags("win32", "arm64")
    assert "-mavx2" not in pb and "-fopenmp" not in pb and ln == ["-lm"]


def test_resolve_output_path_windows_exe():
    assert resolve_output_path("out/app", os_name="win32") == Path("out/app.exe")
    assert resolve_output_path("out/app.exe", os_name="win32") == Path("out/app.exe")
    assert resolve_output_path("out/app", os_name="linux") == Path("out/app")
    assert resolve_output_path("out/app", os_name="darwin") == Path("out/app")


@pytest.mark.parametrize(
    "magic_bytes",
    [
        b"MZ\x90\x00\x03\x00\x00\x00",  # PE/COFF (Windows)
        b"\xcf\xfa\xed\xfe\x0c\x00\x00\x01",  # Mach-O 64-bit (macOS ARM64)
    ],
)
def test_stage6_fails_closed_on_non_elf(tmp_path: Path, magic_bytes: bytes):
    fake_bin = tmp_path / "non_elf_bin"
    fake_bin.write_bytes(magic_bytes)
    prog = Program(structs=(), functions=(), span=Span("<test>", 1, 1))
    with pytest.raises(BinaryVerificationError, match="non-ELF"):
        confirm_binary(fake_bin, prog)
    assert not fake_bin.exists(), "non-ELF binary must be deleted on fail-closed Stage 6 error"
