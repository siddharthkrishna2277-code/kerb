from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from src.codegen_c import generate_c
from src.parser import parse_file
from src.typecheck import typecheck

ROOT = Path(__file__).resolve().parent.parent
VENV_PY = str(ROOT / ".venv" / "bin" / "python")
STAGE2 = ROOT / "build" / "kerbc-stage2"


def _compilers() -> list[tuple[str, list[str]]]:
    items = [("python", [VENV_PY, str(ROOT / "kerbc.py")])]
    if STAGE2.is_file():
        items.append(("stage2", [str(STAGE2)]))
    return items


def _write_policy(tmp_path: Path, workspace: Path) -> Path:
    workspace.mkdir(parents=True, exist_ok=True)
    policy = tmp_path / "policy.toml"
    policy.write_text(
        f'[sandbox]\nallowed_roots = ["{workspace}"]\n\n'
        '[[sandbox.allow_cmd]]\n'
        'prog = "git"\n'
        'allowed_subcommands = ["status", "diff"]\n'
        'allowed_flags = ["--stat"]\n'
        'allow_path_args = true\n',
        encoding="utf-8",
    )
    return policy


def test_double_arg_alias_isolated(tmp_path: Path):
    src = tmp_path / "double_arg_alias.krb"
    src.write_text(
        "struct Box { v Slice<int> }\n"
        "fn boom(a Box, b Box, c Slice<int>) int\n"
        "    requires a.v.len >= 1 && b.v.len >= 1 && c.len >= 1\n"
        "{\n"
        "    let x = a.v[0]\n"
        "    if x == 0 {\n"
        "        b.v[0] = 100000000\n"
        "        c[a.v[0]] = 7\n"
        "    }\n"
        "    return a.v[0]\n"
        "}\n"
        "fn main() int {\n"
        "    let box = Box { v: slice_zeros_int(4) }\n"
        "    let c = slice_zeros_int(4)\n"
        "    let r = boom(box, box, c)\n"
        "    if r == 0 && box.v[0] == 0 {\n"
        "        print(\"double_arg_alias.krb: isolated OK\\n\")\n"
        "        return 0\n"
        "    }\n"
        "    return 1\n"
        "}\n",
        encoding="utf-8",
    )
    for cname, cli in _compilers():
        out_bin = tmp_path / f"double_arg_{cname}"
        extra = ["--emit-c", str(tmp_path / f"double_arg_{cname}.c")] if cname == "stage2" else []
        res = subprocess.run(
            [*cli, "build", "--dual-solver", *extra, str(src), "-o", str(out_bin)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert res.returncode == 0, f"{cname} build failed:\n{res.stderr}\n{res.stdout}"
        assert "[VERIFIED]" in res.stdout
        if cname == "stage2":
            c_text = (tmp_path / f"double_arg_{cname}.c").read_text(encoding="utf-8")
        else:
            prog = parse_file(src)
            typecheck(prog)
            c_text = generate_c(prog)
        assert "kerb_clone_Box(" in c_text, f"{cname} missing kerb_clone_Box on double arg"
        run = subprocess.run([str(out_bin)], capture_output=True, text=True, timeout=30)
        assert run.returncode == 0, f"{cname} runtime failed: rc={run.returncode}\n{run.stderr}\n{run.stdout}"
        assert "isolated OK" in run.stdout


def test_double_arg_bare_slice_isolated(tmp_path: Path):
    src = tmp_path / "double_arg_slice.krb"
    src.write_text(
        "fn boom(a Slice<int>, b Slice<int>, c Slice<int>) int\n"
        "    requires a.len >= 1 && b.len >= 1 && c.len >= 1\n"
        "{\n"
        "    let x = a[0]\n"
        "    if x == 0 {\n"
        "        b[0] = 100000000\n"
        "        c[a[0]] = 7\n"
        "    }\n"
        "    return a[0]\n"
        "}\n"
        "fn main() int {\n"
        "    let s = slice_zeros_int(4)\n"
        "    let c = slice_zeros_int(4)\n"
        "    let r = boom(s, s, c)\n"
        "    if r == 0 && s[0] == 0 {\n"
        "        return 0\n"
        "    }\n"
        "    return 1\n"
        "}\n",
        encoding="utf-8",
    )
    for cname, cli in _compilers():
        out_bin = tmp_path / f"double_arg_slice_{cname}"
        extra = ["--emit-c", str(tmp_path / f"double_arg_slice_{cname}.c")] if cname == "stage2" else []
        res = subprocess.run(
            [*cli, "build", "--dual-solver", *extra, str(src), "-o", str(out_bin)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert res.returncode == 0, f"{cname} build failed:\n{res.stderr}\n{res.stdout}"
        if cname == "stage2":
            c_text = (tmp_path / f"double_arg_slice_{cname}.c").read_text(encoding="utf-8")
        else:
            prog = parse_file(src)
            typecheck(prog)
            c_text = generate_c(prog)
        assert "kerb_slice_clone_i64(" in c_text, f"{cname} missing slice clone on double arg"
        run = subprocess.run([str(out_bin)], capture_output=True, text=True, timeout=30)
        assert run.returncode == 0, f"{cname} runtime failed: rc={run.returncode}"


def test_sandbox_weights_open_and_env_get_rejected(tmp_path: Path):
    ws = tmp_path / "ws"
    policy = _write_policy(tmp_path, ws)

    unguarded_w = tmp_path / "unguarded_weights.krb"
    unguarded_w.write_text(
        'fn main() int {\n'
        '    match weights_open("/etc/passwd") {\n'
        '        ok(w) => { return 0 }\n'
        '        err(e) => { return 1 }\n'
        '    }\n'
        '}\n',
        encoding="utf-8",
    )

    env_src = tmp_path / "env_secret.krb"
    env_src.write_text(
        'fn main() int {\n'
        '    match env_get("PATH") {\n'
        '        ok(v) => { return 0 }\n'
        '        err(e) => { return 1 }\n'
        '    }\n'
        '}\n',
        encoding="utf-8",
    )

    for cname, cli in _compilers():
        r_w = subprocess.run(
            [*cli, "check", "--sandbox", "--policy", str(policy), str(unguarded_w)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r_w.returncode == 1, f"{cname} allowed unguarded weights_open under --sandbox"
        assert "path_safe" in (r_w.stdout + r_w.stderr)

        r_e = subprocess.run(
            [*cli, "check", "--sandbox", "--policy", str(policy), str(env_src)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r_e.returncode == 1, f"{cname} allowed env_get under --sandbox"
        assert "env_get" in (r_e.stdout + r_e.stderr)


def test_runtime_policy_leaks_and_subcommand_required(tmp_path: Path):
    c_test = tmp_path / "policy_v262.c"
    c_test.write_text(
        '#include <assert.h>\n'
        '#include <stdio.h>\n'
        '#include <string.h>\n'
        '#include "runtime/kerb_kernels.h"\n'
        'static KerbStr ks(const char *p) { KerbStr k; k.data = p; k.len = (int64_t)strlen(p); return k; }\n'
        'int main(void) {\n'
        '    static const char *const roots[] = { "/tmp/kerb_v262_rt_ws" };\n'
        '    static const char *const subs[] = { "status", "diff" };\n'
        '    static const char *const flags[] = { "--stat" };\n'
        '    static const KerbPolicyCmd cmds[] = { { "git", subs, 2, flags, 1, true } };\n'
        '    kerb_set_sandbox_policy(roots, 1, cmds, 1);\n'
        '    assert(!kerb_fs_read(ks("/etc/passwd")).is_ok);\n'
        '    assert(!kerb_fs_write(ks("/etc/passwd"), ks("x")).is_ok);\n'
        '    assert(!kerb_weights_open(ks("/etc/passwd")).is_ok);\n'
        '    assert(!kerb_exec_cmd(ks("ls")).is_ok);\n'
        '    assert(!kerb_env_get(ks("PATH")).is_ok);\n'
        '    KerbSlice empty_args = kerb_slice_zeros_str(0);\n'
        '    assert(!kerb_argv_allowed(ks("git"), empty_args, ks("git")));\n'
        '    KerbSlice flag_only = kerb_slice_zeros_str(1);\n'
        '    kerb_slice_set_str(flag_only, 0, ks("--stat"));\n'
        '    assert(!kerb_argv_allowed(ks("git"), flag_only, ks("git")));\n'
        '    KerbSlice ok_args = kerb_slice_zeros_str(2);\n'
        '    kerb_slice_set_str(ok_args, 0, ks("status"));\n'
        '    kerb_slice_set_str(ok_args, 1, ks("--stat"));\n'
        '    assert(kerb_argv_allowed(ks("git"), ok_args, ks("git")));\n'
        '    puts("OK");\n'
        '    return 0;\n'
        '}\n',
        encoding="utf-8",
    )
    out_bin = tmp_path / "policy_v262_asan"
    comp = subprocess.run(
        [
            "cc", "-std=c99", "-O1", "-g", "-fsanitize=address,undefined",
            "-Wall", "-Wextra", "-Werror",
            f"-I{ROOT}", str(ROOT / "runtime" / "kerb_kernels.c"), str(c_test),
            "-lm", "-o", str(out_bin),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert comp.returncode == 0, f"ASan compile failed:\n{comp.stderr}"
    run = subprocess.run([str(out_bin)], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, f"ASan run failed:\n{run.stderr}\n{run.stdout}"
    assert run.stdout.strip() == "OK"
