import concurrent.futures
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from src.backend import compile_c
from src.parser import parse
from src.typecheck import typecheck
from src.verifier import VerificationError, verify
from src.verify_binary import BinaryVerificationError, confirm_binary

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = ROOT / "runtime"
STAGE2_BIN = ROOT / "build" / "kerbc-stage2"
CC = os.environ.get("CC", "cc")


def _compiler_cmd() -> list[str]:
    if STAGE2_BIN.is_file():
        return [str(STAGE2_BIN)]
    return [sys.executable, str(ROOT / "kerbc.py")]


def test_slice_aliasing_value_copy_preserves_caller(tmp_path):
    src = tmp_path / "slice_alias.krb"
    src.write_text(
        "fn mut_copy(x Slice<int>) int\n"
        "    requires x.len > 0\n"
        "    ensures result == 0\n"
        "{\n"
        "    let mut m = x\n"
        "    m[0] = 99\n"
        "    return 0\n"
        "}\n"
        "fn bad() int\n"
        "    ensures result == 0\n"
        "{\n"
        "    let mut s = slice_zeros_int(4)\n"
        "    s[0] = 0\n"
        "    let ign = mut_copy(s)\n"
        "    return s[0]\n"
        "}\n"
        "fn main() int { return bad() }\n",
        encoding="utf-8",
    )
    for label, comp in [("py", [sys.executable, str(ROOT / "kerbc.py")]), ("native", _compiler_cmd())]:
        out = tmp_path / f"alias_{label}"
        r = subprocess.run([*comp, "build", str(src), "-o", str(out)], cwd=ROOT, capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, f"{label}: {r.stdout}\n{r.stderr}"
        run = subprocess.run([str(out)], cwd=tmp_path, capture_output=True, text=True, timeout=30)
        assert run.returncode == 0, f"{label}: caller slice mutated (got exit {run.returncode})"


def test_runtime_slice_oom_and_unaligned_abort(tmp_path):
    drv = tmp_path / "fatal_drv.c"
    drv.write_text(
        '#include "kerb_kernels.h"\n'
        '#include <string.h>\n'
        '#include <stdlib.h>\n'
        "int main(int argc, char **argv) {\n"
        '    if (argc > 1 && strcmp(argv[1], "neg") == 0) { (void)kerb_slice_zeros_int(-1); return 0; }\n'
        '    if (argc > 1 && strcmp(argv[1], "unaligned") == 0) {\n'
        '        KerbStr p = {argv[2], (int64_t)strlen(argv[2])};\n'
        "        KerbToolResultWeights w = kerb_weights_open(p);\n"
        "        if (!w.is_ok) return 2;\n"
        "        (void)kerb_weights_slice_f32(w.value, 1, 1, 4);\n"
        "        return 0;\n"
        "    }\n"
        "    return 3;\n"
        "}\n",
        encoding="utf-8",
    )
    wbin = tmp_path / "w.bin"
    wbin.write_bytes(b"\x00" * 64)
    exe = tmp_path / "fatal_drv"
    c = subprocess.run(
        [CC, "-std=c99", "-O1", "-fsanitize=undefined", "-Wall", "-Werror",
         f"-I{RUNTIME}", str(drv), str(RUNTIME / "kerb_kernels.c"), "-o", str(exe), "-lm"],
        capture_output=True, text=True,
    )
    assert c.returncode == 0, c.stderr
    for args in (["neg"], ["unaligned", str(wbin)]):
        r = subprocess.run([str(exe), *args], capture_output=True, text=True, timeout=15)
        assert r.returncode == -signal.SIGABRT, (args, r.returncode, r.stderr)
        assert "kerb runtime fatal:" in r.stderr


def test_runtime_path_safe_and_cmd_allowed_symlinks_and_escapes(tmp_path):
    root_dir = tmp_path / "sandbox"
    root_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root_dir / "link_out").symlink_to(outside)
    (root_dir / "dangling").symlink_to(outside / "missing.txt")

    drv = tmp_path / "sb_drv.c"
    drv.write_text(
        '#include "kerb_kernels.h"\n'
        '#include <string.h>\n'
        "static KerbStr ks(const char *s) { KerbStr r = {s, (int64_t)strlen(s)}; return r; }\n"
        "int main(int argc, char **argv) {\n"
        "    KerbStr root = ks(argv[1]);\n"
        "    int ok = 0;\n"
        "    if (kerb_path_safe(root, ks(argv[2]))) ok = 1;\n"
        "    return ok;\n"
        "}\n",
        encoding="utf-8",
    )
    exe = tmp_path / "sb_drv"
    c = subprocess.run(
        [CC, "-std=c99", "-O1", "-Wall", "-Werror", f"-I{RUNTIME}", str(drv), str(RUNTIME / "kerb_kernels.c"), "-o", str(exe), "-lm"],
        capture_output=True, text=True,
    )
    assert c.returncode == 0, c.stderr

    cases = [
        (str(root_dir), str(root_dir / "ok.txt"), 1),
        (str(root_dir), str(root_dir / "nested" / "new.txt"), 1),
        (str(root_dir), "relative_escape.txt", 0),
        (str(root_dir), str(root_dir) + "2/spoof.txt", 0),
        (str(root_dir), str(root_dir / "link_out" / "evil.txt"), 0),
        (str(root_dir), str(root_dir / "dangling"), 0),
    ]
    for rpath, tpath, want in cases:
        res = subprocess.run([str(exe), rpath, tpath], cwd=tmp_path, capture_output=True, text=True)
        assert res.returncode == want, (rpath, tpath, res.returncode, want)


def test_stage3_capacity_limits_fail_closed(tmp_path):
    if not STAGE2_BIN.is_file():
        pytest.skip("requires build/kerbc-stage2")
    # > 1024 obligations (slice writes inside a straight-line function)
    lines = ["fn many_obls(s Slice<int>) int requires s.len == 2000 {"]
    for i in range(1030):
        lines.append(f"    let v{i} = s[{i % 10}]")
    lines.append("    return v0\n}\nfn main() int { return 0 }\n")
    f1 = tmp_path / "many_obls.krb"
    f1.write_text("\n".join(lines), encoding="utf-8")
    r1 = subprocess.run([str(STAGE2_BIN), "check", str(f1)], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert r1.returncode != 0
    assert "capacity exceeded" in (r1.stdout + r1.stderr)

    # > 64 contract clauses
    cl = ["fn many_clauses(x int) int"]
    for i in range(66):
        cl.append(f"    requires x >= -{i + 1}")
    cl.append("{ return 0 }\nfn main() int { return 0 }\n")
    f2 = tmp_path / "many_clauses.krb"
    f2.write_text("\n".join(cl), encoding="utf-8")
    r2 = subprocess.run([str(STAGE2_BIN), "check", str(f2)], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert r2.returncode != 0
    assert "64 contract clauses" in (r2.stdout + r2.stderr)


def test_env_override_and_fake_solver_fail_closed(tmp_path):
    if not STAGE2_BIN.is_file():
        pytest.skip("requires build/kerbc-stage2")
    src = tmp_path / "ok.krb"
    src.write_text("fn f(x int) int ensures result == x { return x }\nfn main() int { return f(0) }\n", encoding="utf-8")

    fake_z3 = tmp_path / "fake_z3.sh"
    fake_z3.write_text("#!/usr/bin/env bash\nfor i in $(seq 0 100); do echo '\"OBL_'$i'\"'; echo unsat; done\n", encoding="utf-8")
    fake_z3.chmod(0o755)

    # Without --allow-tool-overrides, KERB_PYTHON=/bin/true and KERB_Z3=fake_z3.sh are ignored, so legit build succeeds!
    out_ok = tmp_path / "ok_bin"
    env = dict(os.environ)
    env["KERB_PYTHON"] = "/bin/true"
    env["KERB_Z3"] = str(fake_z3)
    r_ok = subprocess.run([str(STAGE2_BIN), "build", str(src), "-o", str(out_ok)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    assert r_ok.returncode == 0, r_ok.stdout + r_ok.stderr
    assert out_ok.exists()

    # With --allow-tool-overrides, fake_z3.sh MUST fail the SMT-LIB2 sanity probe!
    r_bad_z3 = subprocess.run(
        [str(STAGE2_BIN), "check", "--allow-tool-overrides", str(src)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
    )
    assert r_bad_z3.returncode != 0
    assert "sanity probe" in (r_bad_z3.stdout + r_bad_z3.stderr)

    # With --allow-tool-overrides and KERB_PYTHON=/bin/true (no KERB_Z3 override), Stage 6 handshake fails & deletes binary!
    env_py = dict(os.environ)
    env_py["KERB_PYTHON"] = "/bin/true"
    out_bad_s6 = tmp_path / "bad_s6_bin"
    r_bad_s6 = subprocess.run(
        [str(STAGE2_BIN), "build", "--allow-tool-overrides", str(src), "-o", str(out_bad_s6)],
        cwd=ROOT, env=env_py, capture_output=True, text=True, timeout=60,
    )
    assert r_bad_s6.returncode != 0
    assert not out_bad_s6.exists()
    assert "handshake" in (r_bad_s6.stdout + r_bad_s6.stderr).lower()


def test_stage6_rejects_unexpected_deadended_path(tmp_path):
    spec = parse(
        "fn sneaky(x int) int ensures result == 42 { return 42 }\nfn main() int { return sneaky(1) }\n",
        filename="deadend_s6.krb",
    )
    typecheck(spec)
    c_src = tmp_path / "deadend_s6.c"
    c_src.write_text(
        "#include <stdint.h>\n"
        "#include <stdlib.h>\n"
        "__attribute__((noinline, used)) int64_t sneaky(int64_t x) {\n"
        "    if (x == 999) { abort(); }\n"
        "    return 42;\n"
        "}\n"
        "__attribute__((noinline, used)) int64_t kerb_main(void) { return sneaky(1); }\n"
        "int main(void) { return (int)kerb_main(); }\n",
        encoding="utf-8",
    )
    elf = tmp_path / "deadend_s6_elf"
    compile_c(c_src, elf)
    with pytest.raises(BinaryVerificationError):
        confirm_binary(elf, spec)
    assert not elf.exists()


def test_utf8_str_len_parity(tmp_path):
    bad = tmp_path / "utf8_bad.krb"
    bad.write_text('fn main() int ensures result == 1 { return str_len("é") }\n', encoding="utf-8")
    good = tmp_path / "utf8_good.krb"
    good.write_text('fn main() int ensures result == 2 { return str_len("é") }\n', encoding="utf-8")
    for comp in ([sys.executable, str(ROOT / "kerbc.py")], _compiler_cmd()):
        assert subprocess.run([*comp, "check", str(bad)], cwd=ROOT, capture_output=True, text=True, timeout=60).returncode != 0
        assert subprocess.run([*comp, "check", str(good)], cwd=ROOT, capture_output=True, text=True, timeout=60).returncode == 0


def test_freeze_structs_and_run_flags(tmp_path):
    ref = tmp_path / "ref.krb"
    ref.write_text(
        "struct Acc { bal int }\n"
        "fn read_bal(a Acc) int ensures result == a.bal { return a.bal }\n"
        "fn main() int { return read_bal(Acc { bal: 0 }) }\n",
        encoding="utf-8",
    )
    mut = tmp_path / "mut.krb"
    mut.write_text(
        "struct Acc { bal f32 }\n"
        "fn read_bal(a Acc) int { return 0 }\n"
        "fn main() int { return 0 }\n",
        encoding="utf-8",
    )
    for comp in ([sys.executable, str(ROOT / "kerbc.py")], _compiler_cmd()):
        r_fail = subprocess.run(
            [*comp, "run", "--dual-solver", "--freeze-contracts", str(ref), str(mut)],
            cwd=ROOT, capture_output=True, text=True, timeout=60,
        )
        assert r_fail.returncode != 0
        assert "struct 'Acc'" in (r_fail.stdout + r_fail.stderr)
        r_ok = subprocess.run(
            [*comp, "run", "--dual-solver", "--freeze-contracts", str(ref), str(ref)],
            cwd=ROOT, capture_output=True, text=True, timeout=60,
        )
        assert r_ok.returncode == 0, r_ok.stdout + r_ok.stderr


def test_concurrent_kerbc_stage2_no_temp_race(tmp_path):
    if not STAGE2_BIN.is_file():
        pytest.skip("requires build/kerbc-stage2")
    src = tmp_path / "conc.krb"
    src.write_text("fn id(x int) int requires x >= 0 && x <= 10 ensures result == x { return x }\nfn main() int { return id(3) }\n", encoding="utf-8")

    def run_one(i: int) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(STAGE2_BIN), "check", "--dual-solver", str(src)],
            cwd=ROOT, capture_output=True, text=True, timeout=60,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(run_one, range(12)))
    for i, r in enumerate(results):
        assert r.returncode == 0, f"worker {i} failed: {r.stdout}\n{r.stderr}"
