#!/usr/bin/env python3
"""Reproducible benchmark suite comparing Kerb (zero runtime bounds checks)
against unproven bounds-checked C (-O3), unproven raw C (-O3), and Python 3.
"""

from __future__ import annotations

import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
N = 50000
ROUNDS = 800
MOD = 1000003
WARMUP = 1
TRIALS = 5

C_CHECKED_SOURCE = """
#include "kerb_kernels.h"
#include <stdint.h>
#include <stdio.h>

static void init_slice_c(KerbSlice s, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        kerb_slice_set_int(s, i, (i * 17 + 3) % 1000003);
    }
}

static int64_t transform_pass_c(KerbSlice s, int64_t n, int64_t seed) {
    int64_t acc = seed;
    for (int64_t i = 0; i < n; i++) {
        int64_t raw = kerb_slice_get_int(s, i);
        int64_t v = (raw >= 0 && raw < 1000003) ? raw : 0;
        int64_t next = v + acc + 1;
        if (next >= 1000003) next -= 1000003;
        kerb_slice_set_int(s, i, next);
        acc = next;
    }
    return acc;
}

static int64_t sum_slice_c(KerbSlice s, int64_t n) {
    int64_t total = 0;
    for (int64_t i = 0; i < n; i++) {
        int64_t raw = kerb_slice_get_int(s, i);
        int64_t v = (raw >= 0 && raw < 1000003) ? raw : 0;
        total += v;
        if (total >= 1000003) total -= 1000003;
    }
    return total;
}

int main(void) {
    int64_t n = 50000;
    int64_t rounds = 800;
    KerbSlice s = kerb_slice_zeros_int(n);
    init_slice_c(s, n);
    int64_t acc = 0;
    for (int64_t r = 0; r < rounds; r++) {
        acc = transform_pass_c(s, n, acc);
    }
    int64_t final_sum = sum_slice_c(s, n);
    printf("checksum=%lld\\nfinal_sum=%lld\\n", (long long)acc, (long long)final_sum);
    return 0;
}
"""

C_RAW_SOURCE = """
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void init_slice_raw(int64_t *buf, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        buf[i] = (i * 17 + 3) % 1000003;
    }
}

static int64_t transform_pass_raw(int64_t *buf, int64_t n, int64_t seed) {
    int64_t acc = seed;
    for (int64_t i = 0; i < n; i++) {
        int64_t raw = buf[i];
        int64_t v = (raw >= 0 && raw < 1000003) ? raw : 0;
        int64_t next = v + acc + 1;
        if (next >= 1000003) next -= 1000003;
        buf[i] = next;
        acc = next;
    }
    return acc;
}

static int64_t sum_slice_raw(const int64_t *buf, int64_t n) {
    int64_t total = 0;
    for (int64_t i = 0; i < n; i++) {
        int64_t raw = buf[i];
        int64_t v = (raw >= 0 && raw < 1000003) ? raw : 0;
        total += v;
        if (total >= 1000003) total -= 1000003;
    }
    return total;
}

int main(void) {
    int64_t n = 50000;
    int64_t rounds = 800;
    int64_t *buf = (int64_t *)calloc((size_t)n, sizeof(int64_t));
    if (!buf) return 2;
    init_slice_raw(buf, n);
    int64_t acc = 0;
    for (int64_t r = 0; r < rounds; r++) {
        acc = transform_pass_raw(buf, n, acc);
    }
    int64_t final_sum = sum_slice_raw(buf, n);
    printf("checksum=%lld\\nfinal_sum=%lld\\n", (long long)acc, (long long)final_sum);
    free(buf);
    return 0;
}
"""


def run_python_ref() -> str:
    buf = [(i * 17 + 3) % MOD for i in range(N)]
    acc = 0
    for _ in range(ROUNDS):
        for i in range(N):
            raw = buf[i]
            nxt = raw + acc + 1
            if nxt >= MOD:
                nxt -= MOD
            buf[i] = nxt
            acc = nxt
    total = 0
    for i in range(N):
        total += buf[i]
        if total >= MOD:
            total -= MOD
    return f"checksum={acc}\nfinal_sum={total}\n"


def time_cmd(cmd: list[str], warmup: int = WARMUP, trials: int = TRIALS) -> tuple[float, str]:
    last_out = ""
    for _ in range(warmup):
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
        last_out = res.stdout
    times: list[float] = []
    for _ in range(trials):
        t0 = time.perf_counter()
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert res.stdout == last_out
        times.append(elapsed_ms)
    return statistics.median(times), last_out


def time_python(warmup: int = 1, trials: int = 3) -> tuple[float, str]:
    last_out = ""
    for _ in range(warmup):
        last_out = run_python_ref()
    times: list[float] = []
    for _ in range(trials):
        t0 = time.perf_counter()
        out = run_python_ref()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert out == last_out
        times.append(elapsed_ms)
    return statistics.median(times), last_out


def main() -> int:
    stage2 = ROOT / "build" / "kerbc-stage2"
    compiler = [str(stage2)] if stage2.is_file() else [sys.executable, str(ROOT / "kerbc.py")]
    ver_res = subprocess.run([*compiler, "--version"], cwd=ROOT, capture_output=True, text=True, check=True)
    ver_tok = ver_res.stdout.strip().split()[-1] if ver_res.stdout.strip() else "unknown"
    kerb_label = f"Kerb v{ver_tok} (Z3+CVC5+angr, unchecked)"
    bench_src = ROOT / "benchmarks" / "slice_pipeline.krb"

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        krb_bin = tmp / "slice_pipeline_krb"
        c_checked_file = tmp / "checked.c"
        c_checked_bin = tmp / "slice_pipeline_c_checked"
        c_raw_file = tmp / "raw.c"
        c_raw_bin = tmp / "slice_pipeline_c_raw"
        kern_obj = tmp / "kerb_kernels.o"

        subprocess.run(
            [*compiler, "build", "--dual-solver", str(bench_src), "-o", str(krb_bin)],
            cwd=ROOT,
            check=True,
        )

        cc = os.environ.get("CC", "cc")
        rt = ROOT / "runtime"
        subprocess.run(
            [cc, "-std=c99", "-O3", "-mavx2", "-mfma", "-fopenmp", "-Wall", "-Werror",
             f"-I{rt}", "-c", str(rt / "kerb_kernels.c"), "-o", str(kern_obj)],
            cwd=ROOT,
            check=True,
        )

        c_checked_file.write_text(C_CHECKED_SOURCE, encoding="utf-8")
        subprocess.run(
            [cc, "-std=c99", "-O3", "-mavx2", "-mfma", "-Wall", "-Werror",
             f"-I{rt}", str(c_checked_file), str(kern_obj), "-fopenmp", "-lm", "-o", str(c_checked_bin)],
            cwd=ROOT,
            check=True,
        )

        c_raw_file.write_text(C_RAW_SOURCE, encoding="utf-8")
        subprocess.run(
            [cc, "-std=c99", "-O3", "-mavx2", "-mfma", "-Wall", "-Werror",
             str(c_raw_file), "-o", str(c_raw_bin)],
            cwd=ROOT,
            check=True,
        )

        krb_ms, krb_out = time_cmd([str(krb_bin)])
        checked_ms, checked_out = time_cmd([str(c_checked_bin)])
        raw_ms, raw_out = time_cmd([str(c_raw_bin)])
        py_ms, py_out = time_python()

        assert krb_out == checked_out == raw_out == py_out, (
            f"output mismatch:\nkrb={krb_out!r}\nchecked={checked_out!r}\nraw={raw_out!r}\npy={py_out!r}"
        )

        print(f"Benchmark: slice_pipeline (N={N}, rounds={ROUNDS}, 40,000,000 slice transforms)")
        print(f"Verified output: {krb_out.strip().replace(chr(10), ' ')}")
        print()
        print(f"{'Implementation':<36} | {'Median (ms)':>11} | {'vs Bounds-Checked C':>19} | {'vs Python 3':>11}")
        print("-" * 86)
        rows = [
            (kerb_label, krb_ms),
            ("Unproven bounds-checked C (-O3)", checked_ms),
            ("Unproven raw pointer C (-O3)", raw_ms),
            ("Python 3.12", py_ms),
        ]
        for label, ms in rows:
            vs_chk = checked_ms / ms
            vs_py = py_ms / ms
            print(f"{label:<36} | {ms:11.2f} | {vs_chk:18.2f}x | {vs_py:10.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
