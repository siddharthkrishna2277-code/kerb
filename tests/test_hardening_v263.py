from __future__ import annotations

import os
import subprocess
from pathlib import Path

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


def test_while_loop_callee_mutation_rejected(tmp_path: Path):
    bad = tmp_path / "loop_callee_mut.krb"
    bad.write_text(
        "struct Box { v Slice<int> }\n"
        "fn clobber(b Box) int requires b.v.len >= 1 {\n"
        "    b.v[0] = 99\n"
        "    return 0\n"
        "}\n"
        "fn main() int ensures result == 0 {\n"
        "    let b = Box { v: slice_zeros_int(4) }\n"
        "    let mut i = 0\n"
        "    while i < 1\n"
        "        invariant i >= 0 && i <= 1 && b.v.len >= 1\n"
        "        decreases 1 - i\n"
        "    {\n"
        "        clobber(b)\n"
        "        i = i + 1\n"
        "    }\n"
        "    return b.v[0]\n"
        "}\n",
        encoding="utf-8",
    )
    good = tmp_path / "loop_callee_mut_ok.krb"
    good.write_text(
        "struct Box { v Slice<int> }\n"
        "fn clobber(b Box) int requires b.v.len >= 1 {\n"
        "    b.v[0] = 99\n"
        "    return 0\n"
        "}\n"
        "fn main() int {\n"
        "    let b = Box { v: slice_zeros_int(4) }\n"
        "    let mut i = 0\n"
        "    while i < 1\n"
        "        invariant i >= 0 && i <= 1 && b.v.len >= 1\n"
        "        decreases 1 - i\n"
        "    {\n"
        "        clobber(b)\n"
        "        i = i + 1\n"
        "    }\n"
        "    return b.v[0]\n"
        "}\n",
        encoding="utf-8",
    )
    for cname, cli in _compilers():
        r_bad = subprocess.run(
            [*cli, "check", "--dual-solver", str(bad)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r_bad.returncode == 1, f"{cname} falsely accepted loop callee mutation"

        r_good = subprocess.run(
            [*cli, "check", "--dual-solver", str(good)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r_good.returncode == 0, f"{cname} rejected valid loop:\n{r_good.stderr}\n{r_good.stdout}"


def test_toolresult_err_clone_and_match_ok_isolation(tmp_path: Path):
    src = tmp_path / "tr_slice.krb"
    src.write_text(
        "struct Box { v Slice<int> }\n"
        "fn consume_two_box(a ToolResult<Box>, b ToolResult<Box>) int {\n"
        "    match a {\n"
        "        ok(va) => {\n"
        "            match b {\n"
        "                ok(vb) => { return 0 }\n"
        "                err(eb) => { return 1 }\n"
        "            }\n"
        "        }\n"
        "        err(ea) => {\n"
        "            match b {\n"
        "                ok(vb) => { return 2 }\n"
        "                err(eb) => { return 0 }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "fn copy_tr_box(r ToolResult<Box>) int {\n"
        "    let r2 = r\n"
        "    return consume_two_box(r, r2)\n"
        "}\n"
        "fn consume_two_slice(a ToolResult<Slice<int>>, b ToolResult<Slice<int>>) int {\n"
        "    match a {\n"
        "        ok(sa) => {\n"
        "            match b {\n"
        "                ok(sb) => { return 0 }\n"
        "                err(eb) => { return 1 }\n"
        "            }\n"
        "        }\n"
        "        err(ea) => {\n"
        "            match b {\n"
        "                ok(sb) => { return 2 }\n"
        "                err(eb) => { return 0 }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "fn copy_tr_slice(r ToolResult<Slice<int>>) int {\n"
        "    let r2 = r\n"
        "    return consume_two_slice(r, r2)\n"
        "}\n"
        "fn poke_box(b Box) int {\n"
        "    if b.v.len > 0 { b.v[0] = 99 }\n"
        "    return 0\n"
        "}\n"
        "fn mutate_in_match(r ToolResult<Box>) int {\n"
        "    match r {\n"
        "        ok(v) => { return poke_box(v) }\n"
        "        err(e) => { return 1 }\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )

    for cname, cli in _compilers():
        c_out = tmp_path / f"tr_{cname}.c"
        if cname == "stage2":
            chk = subprocess.run(
                [*cli, "check", "--emit-c", str(c_out), str(src)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert chk.returncode == 0, f"{cname} check failed:\n{chk.stderr}\n{chk.stdout}"
            c_text = c_out.read_text(encoding="utf-8")
        else:
            prog = parse_file(src)
            typecheck(prog)
            c_text = generate_c(prog)
            c_out.write_text(c_text, encoding="utf-8")

        assert "kerb_clone_KerbToolResultStructBox(" in c_text
        assert "kerb_clone_KerbToolResultSliceInt64(" in c_text
        assert "if (!x.is_ok)" in c_text
        assert "kerb_clone_Box(__kerb_match_" in c_text

        # Strip duplicate typedefs from driver when linking with emitted C
        driver_link = tmp_path / f"driver_{cname}.c"
        driver_link.write_text(
            c_text + "\n"
            "#include <assert.h>\n"
            "#include <stdio.h>\n"
            "int main(void) {\n"
            '    KerbStr err_s = {"boom", 4};\n'
            "    KerbToolResultStructBox err_box = {false, {{-1, 0}}, err_s};\n"
            "    KerbToolResultSliceInt64 err_sl = {false, {-1, 0}, err_s};\n"
            "    assert(copy_tr_box(err_box) == 0);\n"
            "    assert(copy_tr_slice(err_sl) == 0);\n"
            "    KerbSlice orig = kerb_slice_zeros_int(4);\n"
            "    KerbToolResultStructBox ok_box = {true, {orig}, {NULL, 0}};\n"
            "    assert(mutate_in_match(ok_box) == 0);\n"
            "    assert(kerb_slice_get_int(orig, 0) == 0);\n"
            '    puts("OK");\n'
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        exe = tmp_path / f"tr_test_{cname}"
        comp = subprocess.run(
            [
                "cc", "-std=c99", "-O1", "-g", "-fsanitize=address,undefined",
                "-Wall", "-Wextra", "-Werror",
                f"-I{ROOT / 'runtime'}",
                str(driver_link),
                str(ROOT / "runtime" / "kerb_kernels.c"),
                "-lm", "-o", str(exe),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert comp.returncode == 0, f"{cname} C compile failed:\n{comp.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
        assert run.returncode == 0, f"{cname} runtime failed: rc={run.returncode}\n{run.stderr}\n{run.stdout}"
        assert run.stdout.strip() == "OK"


def test_successful_io_and_policy_denials_lsan_clean(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    sample = ws / "hello.txt"
    c_test = tmp_path / "io_lsan_v263.c"
    c_test.write_text(
        "#include <assert.h>\n"
        "#include <stdio.h>\n"
        "#include <string.h>\n"
        '#include "runtime/kerb_kernels.h"\n'
        "static KerbStr ks(const char *p) { KerbStr k; k.data = p; k.len = (int64_t)strlen(p); return k; }\n"
        "int main(void) {\n"
        f'    static const char *const roots[] = {{ "{ws}" }};\n'
        '    static const char *const subs[] = { "hello_kerb_v263" };\n'
        '    static const KerbPolicyCmd cmds[] = { { "echo", subs, 1, NULL, 0, false } };\n'
        "    kerb_set_sandbox_policy(roots, 1, cmds, 1);\n"
        f'    KerbToolResultBool wb = kerb_fs_write(ks("{sample}"), ks("kerb_v263_io"));\n'
        "    assert(wb.is_ok && wb.value);\n"
        f'    KerbToolResultStr rb = kerb_fs_read(ks("{sample}"));\n'
        "    assert(rb.is_ok && rb.value.len == 12 && memcmp(rb.value.data, \"kerb_v263_io\", 12) == 0);\n"
        "    KerbSlice ok_args = kerb_slice_zeros_str(1);\n"
        '    kerb_slice_set_str(ok_args, 0, ks("hello_kerb_v263"));\n'
        '    KerbToolResultStr ea = kerb_exec_argv(ks("echo"), ok_args);\n'
        '    assert(ea.is_ok && ea.value.len >= 15 && memcmp(ea.value.data, "hello_kerb_v263", 15) == 0);\n'
        '    assert(!kerb_fs_read(ks("/etc/passwd")).is_ok);\n'
        '    assert(!kerb_fs_write(ks("/etc/passwd"), ks("x")).is_ok);\n'
        '    assert(!kerb_weights_open(ks("/etc/passwd")).is_ok);\n'
        '    assert(!kerb_exec_cmd(ks("echo hi")).is_ok);\n'
        '    assert(!kerb_env_get(ks("PATH")).is_ok);\n'
        "    KerbSlice bad_args = kerb_slice_zeros_str(1);\n"
        '    kerb_slice_set_str(bad_args, 0, ks("forbidden"));\n'
        '    assert(!kerb_exec_argv(ks("echo"), bad_args).is_ok);\n'
        '    puts("OK");\n'
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    out_bin = tmp_path / "io_lsan_v263"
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
    env = dict(os.environ)
    env["ASAN_OPTIONS"] = "detect_leaks=1"
    run = subprocess.run([str(out_bin)], env=env, capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, f"ASan+LSan run failed:\n{run.stderr}\n{run.stdout}"
    assert run.stdout.strip() == "OK"
