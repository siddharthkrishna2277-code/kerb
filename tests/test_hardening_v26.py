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
    policy = tmp_path / "sandbox.toml"
    policy.write_text(
        '[sandbox]\nallowed_roots = ["/tmp/workspace"]\n\n'
        '[[sandbox.allow_cmd]]\nprog = "printf"\nallowed_subcommands = []\nallowed_flags = []\nallow_path_args = true\n',
        encoding="utf-8",
    )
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
            'fn w(p str) int requires path_safe("/tmp/workspace", p) && str_len(p) > 0 { match fs_write(p, "ok") { ok(b) => { return 0 } err(e) => { return 1 } } }\nfn main() int { return 0 }\n',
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
                [*cli, "check", "--sandbox", "--policy", str(policy), str(krb)],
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
    dummy_pol = tmp_path / "dummy_policy.toml"
    dummy_pol.write_text('[sandbox]\nallowed_roots = ["/tmp/workspace"]\n', encoding="utf-8")
    for cname, cli in _compilers():
        r1 = subprocess.run([*cli, "check", str(inf_no_dec)], cwd=ROOT, capture_output=True, text=True, timeout=60)
        assert r1.returncode == 1 and "decreases" in (r1.stdout + r1.stderr), f"{cname} inf_no_dec: {r1.stdout}{r1.stderr}"

        r2 = subprocess.run([*cli, "check", str(inf_bad_dec)], cwd=ROOT, capture_output=True, text=True, timeout=60)
        assert r2.returncode == 1 and "decreases" in (r2.stdout + r2.stderr), f"{cname} inf_bad_dec: {r2.stdout}{r2.stderr}"

        r3 = subprocess.run([*cli, "check", str(good_rec)], cwd=ROOT, capture_output=True, text=True, timeout=60)
        assert r3.returncode == 0, f"{cname} good_rec: {r3.stdout}{r3.stderr}"

        r4 = subprocess.run([*cli, "check", "--sandbox", "--policy", str(dummy_pol), str(mutual_no_dec)], cwd=ROOT, capture_output=True, text=True, timeout=60)
        assert r4.returncode == 1 and "decreases" in (r4.stdout + r4.stderr), f"{cname} mutual_no_dec: {r4.stdout}{r4.stderr}"


FIELD_ASSIGN_ALIAS_SRC = """struct Box { v Slice<int> }

fn main() int {
    let mut a = slice_zeros_int(4)
    let mut c = slice_zeros_int(4)
    let mut box = Box { v: slice_zeros_int(4) }
    box.v = a
    box.v[0] = 100000000
    c[a[0]] = 7
    if a[0] == 0 && box.v[0] == 100000000 && c[0] == 7 {
        return 0
    }
    return 1
}
"""

STRUCT_COPY_ALIAS_SRC = """struct Box { v Slice<int> }

fn main() int {
    let mut a = slice_zeros_int(4)
    let mut c = slice_zeros_int(4)
    let mut box = Box { v: a }
    let mut other = box
    other.v[0] = 100000000
    c[box.v[0]] = 7
    if box.v[0] == 0 && other.v[0] == 100000000 && c[0] == 7 {
        return 0
    }
    return 1
}
"""

RETURNED_STRUCT_ALIAS_SRC = """struct Box { v Slice<int> }

fn same(b Box) Box ensures result.v.len == b.v.len { return b }

fn main() int {
    let mut c = slice_zeros_int(4)
    let mut box = Box { v: slice_zeros_int(4) }
    let mut other = same(box)
    other.v[0] = 100000000
    c[box.v[0]] = 7
    if box.v[0] == 0 && other.v[0] == 100000000 && c[0] == 7 {
        return 0
    }
    return 1
}
"""

NESTED_STRUCT_ALIAS_SRC = """struct Inner { v Slice<int> }
struct Outer { inner Inner }

fn main() int {
    let mut a = slice_zeros_int(4)
    let mut c = slice_zeros_int(4)
    let mut outer = Outer { inner: Inner { v: a } }
    let mut other = outer
    let mut inn = other.inner
    inn.v[0] = 100000000
    c[outer.inner.v[0]] = 7
    if outer.inner.v[0] == 0 && inn.v[0] == 100000000 && c[0] == 7 {
        return 0
    }
    return 1
}
"""

CALLEE_DIRECT_MUTATION_SRC = """struct Box { v Slice<int> }

fn poison(b Box) int
    requires b.v.len >= 1
{
    b.v[0] = 100000000
    return 0
}

fn main() int {
    let mut c = slice_zeros_int(4)
    let mut box = Box { v: slice_zeros_int(4) }
    let mut r = poison(box)
    c[box.v[0]] = 7
    if box.v[0] == 0 && c[0] == 7 {
        return 0
    }
    return 1
}
"""

CALLEE_COPY_MUTATION_SRC = """struct Box { v Slice<int> }

fn poison(b Box) int
    requires b.v.len >= 1
{
    let mut x = b
    x.v[0] = 100000000
    return 0
}

fn main() int {
    let mut c = slice_zeros_int(4)
    let mut box = Box { v: slice_zeros_int(4) }
    let mut r = poison(box)
    c[box.v[0]] = 7
    if box.v[0] == 0 && c[0] == 7 {
        return 0
    }
    return 1
}
"""


@pytest.mark.parametrize(
    "label,src",
    [
        ("field_assign", FIELD_ASSIGN_ALIAS_SRC),
        ("struct_copy", STRUCT_COPY_ALIAS_SRC),
        ("returned_struct", RETURNED_STRUCT_ALIAS_SRC),
        ("nested_struct", NESTED_STRUCT_ALIAS_SRC),
        ("callee_copy", CALLEE_COPY_MUTATION_SRC),
    ],
)
def test_struct_slice_aliasing_reproducers_v261(tmp_path: Path, label: str, src: str):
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


def test_callee_direct_struct_mutation_havoc_rejected(tmp_path: Path):
    krb = tmp_path / "callee_direct.krb"
    krb.write_text(CALLEE_DIRECT_MUTATION_SRC, encoding="utf-8")
    for cname, cli in _compilers():
        res = subprocess.run(
            [*cli, "check", str(krb)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res.returncode == 1, f"{cname} accepted direct callee mutation:\n{res.stdout}\n{res.stderr}"


def test_sandbox_policy_allowlist(tmp_path: Path):
    ws = str((tmp_path / "workspace").resolve())
    policy = tmp_path / "policy.toml"
    policy.write_text(
        f'[sandbox]\nallowed_roots = ["{ws}"]\n\n'
        '[[sandbox.allow_cmd]]\nprog = "printf"\nallowed_subcommands = []\nallowed_flags = []\nallow_path_args = true\n',
        encoding="utf-8",
    )
    cases = [
        (
            "policy_ok_write",
            f'fn main() int {{ if path_safe("{ws}", "{ws}/out.txt") {{ match fs_write("{ws}/out.txt", "hi") {{ ok(b) => {{ return 0 }} err(e) => {{ return 1 }} }} }} return 2 }}\n',
            0,
        ),
        (
            "policy_bad_root",
            'fn main() int { if path_safe("elsewhere", "elsewhere/out.txt") { match fs_write("elsewhere/out.txt", "hi") { ok(b) => { return 0 } err(e) => { return 1 } } } return 2 }\n',
            1,
        ),
        (
            "policy_var_root",
            'fn w(r str, p str) int requires path_safe(r, p) && str_len(p) > 0 { match fs_write(p, "ok") { ok(b) => { return 0 } err(e) => { return 1 } } }\nfn main() int { return 0 }\n',
            1,
        ),
        (
            "policy_bad_cmd",
            'fn main() int { if cmd_allowed("echo ", "echo hi") { match exec_cmd("echo hi") { ok(s) => { return 0 } err(e) => { return 1 } } } return 2 }\n',
            1,
        ),
        (
            "policy_bad_argv",
            'fn main() int { let args = slice_zeros_str(1)\n if argv_allowed("echo", args, "echo") { match exec_argv("echo", args) { ok(s) => { return 0 } err(e) => { return 1 } } } return 2 }\n',
            1,
        ),
        (
            "policy_ok_argv",
            'fn main() int { let args = slice_zeros_str(1)\n if argv_allowed("printf", args, "printf") { match exec_argv("printf", args) { ok(s) => { return 0 } err(e) => { return 1 } } } return 2 }\n',
            0,
        ),
        (
            "policy_implies_sandbox",
            f'fn main() int {{ match fs_write("{ws}/out.txt", "hi") {{ ok(b) => {{ return 0 }} err(e) => {{ return 1 }} }} }}\n',
            1,
        ),
    ]
    for name, src, want_rc in cases:
        krb = tmp_path / f"{name}.krb"
        krb.write_text(src, encoding="utf-8")
        for cname, cli in _compilers():
            res = subprocess.run(
                [*cli, "check", "--sandbox", "--policy", str(policy), str(krb)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert res.returncode == want_rc, (
                f"{cname} --policy mismatch on {name}: got {res.returncode}, want {want_rc}\n"
                f"stdout={res.stdout}\nstderr={res.stderr}"
            )
    # Missing / malformed policy files fail closed at Stage 1.
    ok_krb = tmp_path / "policy_ok_write.krb"
    bad_policy = tmp_path / "bad_policy.toml"
    bad_policy.write_text("allow everything\n", encoding="utf-8")
    for cname, cli in _compilers():
        for pol in (tmp_path / "missing_policy.toml", bad_policy):
            res = subprocess.run(
                [*cli, "check", "--sandbox", "--policy", str(pol), str(ok_krb)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert res.returncode == 1, f"{cname} accepted bad policy {pol}"
            assert "policy" in (res.stdout + res.stderr).lower()


def test_sandbox_policy_runtime_enforcement(tmp_path: Path):
    cc = shutil.which("gcc") or shutil.which("cc")
    assert cc is not None
    c_src = tmp_path / "policy_audit.c"
    c_src.write_text(
        r"""
#include "kerb_kernels.h"
#include <stdio.h>
#include <string.h>

static KerbStr ks(const char *s) { return (KerbStr){s, (int64_t)strlen(s)}; }

int main(void) {
    int fail = 0;
    static const char *const roots[] = {"workspace"};
    static const char *const subs[] = {"status", "diff", "log"};
    static const char *const flags[] = {"--stat", "--oneline"};
    static const KerbPolicyCmd cmds[] = {
        {"git", subs, 3, flags, 2, true}
    };
    kerb_set_sandbox_policy(roots, 1, cmds, 1);
    if (kerb_path_safe(ks("/"), ks("/etc/passwd"))) { fprintf(stderr, "policy allowed path_safe(/, /etc/passwd)\n"); fail++; }
    KerbToolResultBool w = kerb_fs_write(ks("outside.txt"), ks("x"));
    if (w.is_ok) { fprintf(stderr, "policy allowed outside write\n"); fail++; }
    KerbToolResultStr r = kerb_exec_cmd(ks("echo hi"));
    if (r.is_ok) { fprintf(stderr, "policy allowed exec_cmd\n"); fail++; }
    if (kerb_exec_cmd_status(ks("echo hi")) != -1) { fprintf(stderr, "policy allowed exec_cmd_status\n"); fail++; }
    KerbSlice args = kerb_slice_zeros_str(1);
    kerb_slice_set_str(args, 0, ks("hi"));
    KerbToolResultStr a = kerb_exec_argv(ks("echo"), args);
    if (a.is_ok) { fprintf(stderr, "policy allowed exec_argv echo\n"); fail++; }
    KerbToolResultBool okw = kerb_fs_write(ks("workspace/out.txt"), ks("hi"));
    if (!okw.is_ok) { fprintf(stderr, "policy denied allowed write: %s\n", okw.err.data); fail++; }
    KerbSlice gok = kerb_slice_zeros_str(2);
    kerb_slice_set_str(gok, 0, ks("status"));
    kerb_slice_set_str(gok, 1, ks("--stat"));
    if (!kerb_argv_allowed(ks("git"), gok, ks("git"))) { fprintf(stderr, "policy denied git status --stat\n"); fail++; }
    return fail;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "policy_audit"
    build = subprocess.run(
        [cc, "-std=c99", "-O2", "-Wall", "-Werror", f"-I{RUNTIME_DIR}", str(KERNEL_C), str(c_src), "-lm", "-o", str(exe)],
        capture_output=True,
        text=True,
    )
    assert build.returncode == 0, build.stderr
    (tmp_path / "workspace").mkdir(exist_ok=True)
    run = subprocess.run([str(exe)], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr


def test_ci_runs_full_pytest_suite():
    ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "python -m pytest tests/" in ci_text
    assert "test_cross_platform.py tests/test_pkg.py" not in ci_text
