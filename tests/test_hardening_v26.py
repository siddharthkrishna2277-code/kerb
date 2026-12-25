from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = ROOT / "runtime"
KERNEL_C = RUNTIME_DIR / "kerb_kernels.c"
STAGE2_BIN = ROOT / "build" / "kerbc-stage2"
PYTHON_CLI = [sys.executable, str(ROOT / "kerbc.py")]


def _compilers() -> list[tuple[str, list[str]]]:
    items = [("python", PYTHON_CLI)]
    if STAGE2_BIN.is_file():
        items.append(("stage2", [str(STAGE2_BIN)]))
    return items


RET_ALIAS_SRC = """fn same(s Slice<int>) Slice<int>
    ensures result.len == s.len
{
    return s
}

fn main() int {
    let mut a = slice_zeros_int(4)
    let mut c = slice_zeros_int(4)
    let mut b = same(a)
    b[0] = 100000000
    c[a[0]] = 7
    if a[0] == 0 && b[0] == 100000000 && c[0] == 7 {
        return 0
    }
    return 1
}
"""

BOX_ALIAS_SRC = """struct Box { v Slice<int> }

fn main() int {
    let mut a = slice_zeros_int(4)
    let mut c = slice_zeros_int(4)
    let mut box = Box { v: a }
    box.v[0] = 100000000
    c[a[0]] = 7
    if a[0] == 0 && box.v[0] == 100000000 && c[0] == 7 {
        return 0
    }
    return 1
}
"""

FIELD_PASS_SRC = """struct Box { v Slice<int> }

fn poison(s Slice<int>) int
    requires s.len >= 1
{
    let mut t = s
    t[0] = 100000000
    return 0
}

fn main() int {
    let mut a = slice_zeros_int(4)
    let mut c = slice_zeros_int(4)
    let box = Box { v: a }
    poison(box.v)
    c[box.v[0]] = 7
    if a[0] == 0 && box.v[0] == 0 && c[0] == 7 {
        return 0
    }
    return 1
}
"""


@pytest.mark.parametrize("label,src", [("ret", RET_ALIAS_SRC), ("box_lit", BOX_ALIAS_SRC), ("field_pass", FIELD_PASS_SRC)])
def test_slice_aliasing_reproducers_verified_and_isolated(tmp_path: Path, label: str, src: str):
    krb = tmp_path / f"{label}.krb"
    krb.write_text(src, encoding="utf-8")
    for cname, cli in _compilers():
        out = tmp_path / f"{label}_{cname}"
        build = subprocess.run(
            [*cli, "build", "--dual-solver", str(krb), "-o", str(out)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert build.returncode == 0, f"{cname} build failed on {label}:\n{build.stderr}\n{build.stdout}"
        assert "[VERIFIED]" in build.stdout
        run = subprocess.run([str(out)], capture_output=True, text=True, timeout=30)
        assert run.returncode == 0, f"{cname} binary failed or crashed on {label}: rc={run.returncode}"


def test_freeze_contracts_rejects_added_requires(tmp_path: Path):
    ref = tmp_path / "ref.krb"
    mut = tmp_path / "mut.krb"
    ref.write_text(
        "fn half(x int) int ensures result == x { return x }\nfn main() int { return 0 }\n",
        encoding="utf-8",
    )
    mut.write_text(
        "fn half(x int) int requires x == 0 ensures result == x { return 0 }\nfn main() int { return 0 }\n",
        encoding="utf-8",
    )
    for cname, cli in _compilers():
        res = subprocess.run(
            [*cli, "check", "--freeze-contracts", str(ref), str(mut)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res.returncode == 1, f"{cname} failed to reject added requires:\n{res.stdout}\n{res.stderr}"
        assert "freeze" in (res.stdout + res.stderr).lower()


def test_sandbox_compulsory_guards(tmp_path: Path):
    cases = [
        (
            "unguarded_write",
            'fn main() int { match fs_write("/tmp/anywhere.txt", "x") { ok(b) => { return 0 } err(e) => { return 1 } } }\n',
            1,
        ),
        (
            "unguarded_read",
            'fn main() int { match fs_read("/tmp/anywhere.txt") { ok(s) => { return 0 } err(e) => { return 1 } } }\n',
            1,
        ),
        (
            "unguarded_exec_cmd",
            'fn main() int { match exec_cmd("ls") { ok(s) => { return 0 } err(e) => { return 1 } } }\n',
            1,
        ),
        (
            "unguarded_exec_argv",
            'fn main() int { let args = slice_zeros_str(0)\n match exec_argv("printf", args) { ok(s) => { return 0 } err(e) => { return 1 } } }\n',
            1,
        ),
        (
            "negated_path_safe",
            'fn f(r str, p str) int { if !path_safe(r, p) { match fs_read(p) { ok(s) => { return 0 } err(e) => { return 1 } } } return 1 }\nfn main() int { return 0 }\n',
            1,
        ),
        (
            "disjunctive_path_safe",
            'fn f(r str, p str, flag bool) int { if path_safe(r, p) || flag { match fs_read(p) { ok(s) => { return 0 } err(e) => { return 1 } } } return 1 }\nfn main() int { return 0 }\n',
            1,
        ),
        (
            "guarded_write",
            'fn w(r str, p str) int requires path_safe(r, p) && str_len(p) > 0 { match fs_write(p, "ok") { ok(b) => { return 0 } err(e) => { return 1 } } }\nfn main() int { return 0 }\n',
            0,
        ),
        (
            "guarded_if_exec_argv",
            'fn run_ok(prog str, args Slice<str>) int requires str_len(prog) > 0 { if argv_allowed(prog, args, "printf") { match exec_argv(prog, args) { ok(s) => { return 0 } err(e) => { return 1 } } } return 1 }\nfn main() int { return 0 }\n',
            0,
        ),
    ]
    for name, src, want_rc in cases:
        krb = tmp_path / f"{name}.krb"
        krb.write_text(src, encoding="utf-8")
        for cname, cli in _compilers():
            res = subprocess.run(
                [*cli, "check", "--sandbox", str(krb)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert res.returncode == want_rc, (
                f"{cname} --sandbox mismatch on {name}: got {res.returncode}, want {want_rc}\n"
                f"stdout={res.stdout}\nstderr={res.stderr}"
            )


def test_runtime_cmd_allowed_and_shellless_exec_argv(tmp_path: Path):
    cc = shutil.which("gcc") or shutil.which("cc")
    assert cc is not None
    c_src = tmp_path / "cmd_audit.c"
    c_src.write_text(
        r"""
#include "kerb_kernels.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static KerbStr ks(const char *s) { return (KerbStr){s, (int64_t)strlen(s)}; }

int main(void) {
    int fail = 0;
    /* All 4 Claude audit bypasses must fail */
    if (kerb_cmd_allowed(ks("rm"), ks("rm -rf /home/user"))) { fprintf(stderr, "allow rm -rf\n"); fail++; }
    if (kerb_cmd_allowed(ks("git"), ks("git -c core.pager=id log"))) { fprintf(stderr, "allow git -c\n"); fail++; }
    if (kerb_cmd_allowed(ks("find "), ks("find . -exec rm {} +"))) { fprintf(stderr, "allow find -exec\n"); fail++; }
    if (kerb_cmd_allowed(ks("ls"), ks("ls /etc"))) { fprintf(stderr, "allow ls /etc\n"); fail++; }

    /* Safe command still allowed */
    if (!kerb_cmd_allowed(ks("ls"), ks("ls -la"))) { fprintf(stderr, "deny ls -la\n"); fail++; }

    /* argv_allowed checks */
    KerbSlice args = kerb_slice_zeros_str(2);
    kerb_slice_set_str(args, 0, ks("%s"));
    kerb_slice_set_str(args, 1, ks("$(id)"));
    if (kerb_argv_allowed(ks("printf"), args, ks("printf"))) { fprintf(stderr, "argv_allowed accepted $(id)\n"); fail++; }
    kerb_slice_set_str(args, 1, ks("hello_literal"));
    if (!kerb_argv_allowed(ks("printf"), args, ks("printf"))) { fprintf(stderr, "argv_allowed rejected safe args\n"); fail++; }
    if (kerb_argv_allowed(ks("/bin/printf"), args, ks("/bin/printf"))) { fprintf(stderr, "argv_allowed accepted path sep\n"); fail++; }
    if (kerb_argv_allowed(ks("printf"), args, ks("echo"))) { fprintf(stderr, "argv_allowed accepted wrong prog\n"); fail++; }
    kerb_slice_set_str(args, 1, ks("-exec"));
    if (kerb_argv_allowed(ks("printf"), args, ks("printf"))) { fprintf(stderr, "argv_allowed accepted -exec\n"); fail++; }

    /* exec_argv runs without shell: metacharacters stay literal */
    KerbSlice lit = kerb_slice_zeros_str(2);
    kerb_slice_set_str(lit, 0, ks("%s"));
    kerb_slice_set_str(lit, 1, ks("$(echo PWNED)"));
    KerbToolResultStr r = kerb_exec_argv(ks("printf"), lit);
    if (!r.is_ok || r.value.len != 13 || memcmp(r.value.data, "$(echo PWNED)", 13) != 0) {
        fprintf(stderr, "exec_argv shell-less mismatch\n");
        fail++;
    }
    if (r.value.data != NULL) free((void *)r.value.data);
    return fail;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "cmd_audit"
    build = subprocess.run(
        [cc, "-std=c99", "-O2", "-Wall", "-Werror", f"-I{RUNTIME_DIR}", str(KERNEL_C), str(c_src), "-lm", "-o", str(exe)],
        capture_output=True,
        text=True,
    )
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_recursive_termination_decreases(tmp_path: Path):
    inf_no_dec = tmp_path / "inf_no_dec.krb"
    inf_no_dec.write_text(
        "fn inf(x int) int ensures result == 0 { return inf(x) }\nfn main() int { return 0 }\n",
        encoding="utf-8",
    )
    inf_bad_dec = tmp_path / "inf_bad_dec.krb"
    inf_bad_dec.write_text(
        "fn inf(x int) int requires x >= 0 decreases x ensures result == 0 { return inf(x) }\nfn main() int { return 0 }\n",
        encoding="utf-8",
    )
    good_rec = tmp_path / "good_rec.krb"
    good_rec.write_text(
        "fn countdown(n int) int requires n >= 0 decreases n ensures result == 0 {\n"
        "    if n == 0 { return 0 }\n"
        "    return countdown(n - 1)\n"
        "}\n"
        "fn main() int { return countdown(5) }\n",
        encoding="utf-8",
    )
    mutual_no_dec = tmp_path / "mutual_no_dec.krb"
    mutual_no_dec.write_text(
        "fn ping(n int) int { return pong(n) }\n"
        "fn pong(n int) int { return ping(n) }\n"
        "fn main() int { return 0 }\n",
        encoding="utf-8",
    )
    for cname, cli in _compilers():
        r1 = subprocess.run([*cli, "check", str(inf_no_dec)], cwd=ROOT, capture_output=True, text=True, timeout=60)
        assert r1.returncode == 1 and "decreases" in (r1.stdout + r1.stderr), f"{cname} inf_no_dec: {r1.stdout}{r1.stderr}"

        r2 = subprocess.run([*cli, "check", str(inf_bad_dec)], cwd=ROOT, capture_output=True, text=True, timeout=60)
        assert r2.returncode == 1 and "decreases" in (r2.stdout + r2.stderr), f"{cname} inf_bad_dec: {r2.stdout}{r2.stderr}"

        r3 = subprocess.run([*cli, "check", str(good_rec)], cwd=ROOT, capture_output=True, text=True, timeout=60)
        assert r3.returncode == 0, f"{cname} good_rec: {r3.stdout}{r3.stderr}"

        r4 = subprocess.run([*cli, "check", "--sandbox", str(mutual_no_dec)], cwd=ROOT, capture_output=True, text=True, timeout=60)
        assert r4.returncode == 1 and "decreases" in (r4.stdout + r4.stderr), f"{cname} mutual_no_dec: {r4.stdout}{r4.stderr}"


def test_ci_runs_full_pytest_suite():
    ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "python -m pytest tests/" in ci_text
    assert "test_cross_platform.py tests/test_pkg.py" not in ci_text
