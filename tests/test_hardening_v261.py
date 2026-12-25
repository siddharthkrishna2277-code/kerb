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


FIELD_ASSIGN_SRC = """struct Box { v Slice<int> }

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

STRUCT_COPY_SRC = """struct Box { v Slice<int> }

fn main() int {
    let mut c = slice_zeros_int(4)
    let box = Box { v: slice_zeros_int(4) }
    let mut other = box
    other.v[0] = 100000000
    c[box.v[0]] = 7
    if box.v[0] == 0 && other.v[0] == 100000000 && c[0] == 7 {
        return 0
    }
    return 1
}
"""

STRUCT_RET_SRC = """struct Box { v Slice<int> }

fn same(b Box) Box
    ensures result.v.len == b.v.len
{
    return b
}

fn main() int {
    let mut c = slice_zeros_int(4)
    let box = Box { v: slice_zeros_int(4) }
    let mut other = same(box)
    other.v[0] = 100000000
    c[box.v[0]] = 7
    if box.v[0] == 0 && other.v[0] == 100000000 && c[0] == 7 {
        return 0
    }
    return 1
}
"""

HAVOC_SRC = """struct Box { v Slice<int> }

fn poison(b Box) int
    requires b.v.len >= 1
{
    b.v[0] = 100000000
    return 0
}

fn main() int
    ensures result == 0
{
    let box = Box { v: slice_zeros_int(4) }
    poison(box)
    return box.v[0]
}
"""


@pytest.mark.parametrize(
    "label,src",
    [
        ("field_assign", FIELD_ASSIGN_SRC),
        ("struct_copy", STRUCT_COPY_SRC),
        ("struct_ret", STRUCT_RET_SRC),
    ],
)
def test_v261_struct_slice_reproducers(tmp_path: Path, label: str, src: str):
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


def test_v261_stage3_havoc_rejects_mutated_struct_slice(tmp_path: Path):
    krb = tmp_path / "havoc.krb"
    krb.write_text(HAVOC_SRC, encoding="utf-8")
    for cname, cli in _compilers():
        res = subprocess.run(
            [*cli, "check", "--dual-solver", str(krb)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res.returncode == 1, f"{cname} falsely assumed box.v[0] == 0 after poison(box)"


def test_v261_sandbox_requires_policy_and_forbids_exec_cmd(tmp_path: Path):
    ok_src = tmp_path / "ok.krb"
    ok_src.write_text("fn main() int { return 0 }\n", encoding="utf-8")
    exec_cmd_src = tmp_path / "legacy_exec.krb"
    exec_cmd_src.write_text(
        'fn main() int { if cmd_allowed("ls", "ls -la") { match exec_cmd("ls -la") { ok(s) => { return 0 } err(e) => { return 1 } } } return 1 }\n',
        encoding="utf-8",
    )
    policy = tmp_path / "policy.toml"
    policy.write_text(
        '[sandbox]\nallowed_roots = ["/tmp/workspace"]\n\n'
        '[[sandbox.allow_cmd]]\nprog = "git"\nallowed_subcommands = ["status"]\nallowed_flags = ["--stat"]\nallow_path_args = true\n',
        encoding="utf-8",
    )
    for cname, cli in _compilers():
        r_missing = subprocess.run(
            [*cli, "check", "--sandbox", str(ok_src)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r_missing.returncode == 1, f"{cname} allowed --sandbox without --policy"
        assert "policy" in (r_missing.stdout + r_missing.stderr).lower()

        r_legacy = subprocess.run(
            [*cli, "check", "--sandbox", "--policy", str(policy), str(exec_cmd_src)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r_legacy.returncode == 1, f"{cname} allowed legacy exec_cmd under --sandbox"
        assert "exec_argv" in (r_legacy.stdout + r_legacy.stderr)


def test_v261_policy_runtime_blocks_all_bypasses(tmp_path: Path):
    cc = shutil.which("gcc") or shutil.which("cc")
    assert cc is not None
    ws = (tmp_path / "workspace").resolve()
    ws.mkdir()
    c_src = tmp_path / "v261_policy.c"
    c_src.write_text(
        f"""
#include "kerb_kernels.h"
#include <stdio.h>
#include <string.h>

static KerbStr ks(const char *s) {{ return (KerbStr){{s, (int64_t)strlen(s)}}; }}

static int check_denied(const char *prog, const char *a0, const char *a1) {{
    KerbSlice args = kerb_slice_zeros_str(a1 != NULL ? 2 : 1);
    kerb_slice_set_str(args, 0, ks(a0));
    if (a1 != NULL) kerb_slice_set_str(args, 1, ks(a1));
    if (kerb_argv_allowed(ks(prog), args, ks(prog))) {{
        fprintf(stderr, "BYPASS ALLOWED: %s %s %s\\n", prog, a0, a1 ? a1 : "");
        return 1;
    }}
    KerbToolResultStr r = kerb_exec_argv(ks(prog), args);
    if (r.is_ok) {{
        fprintf(stderr, "EXEC BYPASS ALLOWED: %s %s %s\\n", prog, a0, a1 ? a1 : "");
        return 1;
    }}
    return 0;
}}

int main(void) {{
    int fail = 0;
    static const char *const roots[] = {{"{ws}"}};
    static const char *const git_subs[] = {{"status", "diff", "log"}};
    static const char *const git_flags[] = {{"--stat", "--oneline"}};
    static const KerbPolicyCmd cmds[] = {{
        {{"git", git_subs, 3, git_flags, 2, true}},
        {{"cat", NULL, 0, NULL, 0, true}},
    }};
    kerb_set_sandbox_policy(roots, 1, cmds, 2);

    /* Host policy overrides self-selected root "/" */
    if (kerb_path_safe(ks("/"), ks("/etc/passwd"))) {{ fprintf(stderr, "path_safe(/, /etc/passwd) allowed\\n"); fail++; }}
    if (kerb_path_safe(ks("/"), ks("//etc/passwd"))) {{ fprintf(stderr, "path_safe(/, //etc/passwd) allowed\\n"); fail++; }}
    if (!kerb_path_safe(ks("{ws}"), ks("{ws}/sub//file.txt"))) {{ fprintf(stderr, "valid workspace path denied\\n"); fail++; }}

    /* All 5 command bypasses must fail */
    fail += check_denied("rm", "-rfv", "/home/user");
    fail += check_denied("rm", "'-rf'", "/home/user");
    fail += check_denied("find", "/home", "-delete");
    fail += check_denied("cat", "//etc/passwd", NULL);
    fail += check_denied("git", "clean", "-fdx");

    /* Explicitly allowlisted command passes */
    KerbSlice ok = kerb_slice_zeros_str(2);
    kerb_slice_set_str(ok, 0, ks("status"));
    kerb_slice_set_str(ok, 1, ks("--stat"));
    if (!kerb_argv_allowed(ks("git"), ok, ks("git"))) {{ fprintf(stderr, "git status --stat denied\\n"); fail++; }}
    return fail;
}}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "v261_policy"
    build = subprocess.run(
        [cc, "-std=c99", "-O2", "-Wall", "-Werror", f"-I{RUNTIME_DIR}", str(KERNEL_C), str(c_src), "-lm", "-o", str(exe)],
        capture_output=True,
        text=True,
    )
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
