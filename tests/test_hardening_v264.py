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


def test_shadowed_let_no_self_init_ub(tmp_path: Path):
    src = tmp_path / "shadow_let.krb"
    src.write_text(
        "fn add_nested(x int) int requires x >= 0 && x <= 1000 {\n"
        "    if x > 0 {\n"
        "        let x = x + 10\n"
        "        if x > 10 {\n"
        "            let x = x * 2\n"
        "            return x\n"
        "        }\n"
        "        return x\n"
        "    }\n"
        "    let y = 7\n"
        "    if y > 0 {\n"
        "        let y = y + 5\n"
        "        return y\n"
        "    }\n"
        "    return y\n"
        "}\n"
        "fn main() int {\n"
        "    let a = add_nested(3)\n"
        "    let b = add_nested(0)\n"
        "    if a == 26 && b == 12 { return 0 }\n"
        "    return 1\n"
        "}\n",
        encoding="utf-8",
    )
    prog = parse_file(src)
    typecheck(prog)
    c_src = generate_c(prog)
    c_file = tmp_path / "shadow_let.c"
    c_file.write_text(c_src, encoding="utf-8")
    bin_c = tmp_path / "shadow_let_c"
    g = subprocess.run(
        ["gcc", "-std=c99", "-O1", "-fno-unroll-loops", "-Wall", "-Werror", "-I", str(ROOT / "runtime"),
         str(c_file), str(ROOT / "runtime" / "kerb_kernels.c"), "-lm", "-o", str(bin_c)],
        capture_output=True, text=True, timeout=60,
    )
    assert g.returncode == 0, f"gcc -Werror failed:\n{g.stderr}"
    r = subprocess.run([str(bin_c)], capture_output=True, text=True, timeout=10)
    assert r.returncode == 0

    for cname, cli in _compilers():
        out_bin = tmp_path / f"bin_{cname}"
        b = subprocess.run([*cli, "build", str(src), "-o", str(out_bin)], cwd=ROOT, capture_output=True, text=True, timeout=60)
        assert b.returncode == 0, f"{cname} build failed:\n{b.stderr}\n{b.stdout}"
        rr = subprocess.run([str(out_bin)], capture_output=True, text=True, timeout=10)
        assert rr.returncode == 0, f"{cname} binary returned wrong value: {rr.returncode}"


def test_while_condition_purity_and_no_contradiction(tmp_path: Path):
    impure_direct = tmp_path / "while_impure.krb"
    impure_direct.write_text(
        "fn main() int {\n"
        "    let mut i = 0\n"
        "    while print(\"x\") == 0 && i < 1\n"
        "        invariant i >= 0 && i <= 1\n"
        "        decreases 1 - i\n"
        "    {\n"
        "        i = i + 1\n"
        "    }\n"
        "    return 0\n"
        "}\n",
        encoding="utf-8",
    )
    impure_helper = tmp_path / "while_helper_contract.krb"
    impure_helper.write_text(
        "fn non_spec_tick(n int) bool ensures result == true { return false }\n"
        "fn main() int ensures result == 999 {\n"
        "    let mut i = 0\n"
        "    while non_spec_tick(i)\n"
        "        invariant i >= 0 && i <= 1\n"
        "        decreases 1 - i\n"
        "    {\n"
        "        i = i + 1\n"
        "    }\n"
        "    return 0\n"
        "}\n",
        encoding="utf-8",
    )
    # Spec fn / pure helper still cannot prove bogus post-loop return via disconnected call
    contradictory = tmp_path / "while_unsound_exit.krb"
    contradictory.write_text(
        "spec fn always_true(n int) bool { true }\n"
        "fn main() int ensures result == 999 {\n"
        "    let mut i = 0\n"
        "    while always_true(i) && i < 1\n"
        "        invariant i >= 0 && i <= 1\n"
        "        decreases 1 - i\n"
        "    {\n"
        "        i = i + 1\n"
        "    }\n"
        "    return 0\n"
        "}\n",
        encoding="utf-8",
    )
    for cname, cli in _compilers():
        for p in (impure_direct, impure_helper, contradictory):
            r = subprocess.run([*cli, "check", str(p)], cwd=ROOT, capture_output=True, text=True, timeout=60)
            assert r.returncode == 1, f"{cname} falsely accepted {p.name}:\n{r.stdout}\n{r.stderr}"


def test_mutual_recursion_unconditional_and_multiple_decreases_rejected(tmp_path: Path):
    mutual = tmp_path / "mutual_no_dec.krb"
    mutual.write_text(
        "fn even_u(n int) bool {\n"
        "    if n <= 0 { return true }\n"
        "    return odd_u(n - 1)\n"
        "}\n"
        "fn odd_u(n int) bool {\n"
        "    if n <= 0 { return false }\n"
        "    return even_u(n - 1)\n"
        "}\n"
        "fn main() int { return 0 }\n",
        encoding="utf-8",
    )
    multi_dec = tmp_path / "multi_dec.krb"
    multi_dec.write_text(
        "fn f(n int) int requires n >= 0 decreases n decreases n + 1 {\n"
        "    if n == 0 { return 0 }\n"
        "    return f(n - 1)\n"
        "}\n"
        "fn main() int { return 0 }\n",
        encoding="utf-8",
    )
    for cname, cli in _compilers():
        r1 = subprocess.run([*cli, "check", str(mutual)], cwd=ROOT, capture_output=True, text=True, timeout=60)
        assert r1.returncode == 1 and "decreases" in (r1.stdout + r1.stderr), f"{cname} accepted mutual without decreases"
        r2 = subprocess.run([*cli, "check", str(multi_dec)], cwd=ROOT, capture_output=True, text=True, timeout=60)
        assert r2.returncode == 1 and "decreases" in (r2.stdout + r2.stderr), f"{cname} accepted multiple decreases"


def test_local_import_traversal_and_pkg_hardening(tmp_path: Path):
    outside = tmp_path / "outside.krb"
    outside.write_text("fn secret() int { return 1 }\n", encoding="utf-8")
    proj = tmp_path / "proj"
    proj.mkdir()
    abs_imp = proj / "abs_imp.krb"
    abs_imp.write_text(f'import "{outside}"\nfn main() int {{ return 0 }}\n', encoding="utf-8")
    rel_esc = proj / "rel_esc.krb"
    rel_esc.write_text('import "../outside.krb"\nfn main() int { return 0 }\n', encoding="utf-8")

    for cname, cli in _compilers():
        for p in (abs_imp, rel_esc):
            r = subprocess.run([*cli, "check", str(p)], cwd=proj, capture_output=True, text=True, timeout=60)
            assert r.returncode == 1, f"{cname} accepted escaping import {p.name}"

    # Package symlink and git URL scheme rejection
    pkg_proj = tmp_path / "pkg_proj"
    (pkg_proj / "dep").mkdir(parents=True)
    (pkg_proj / "dep" / "kerb.toml").write_text('[package]\nname = "dep"\nversion = "0.1.0"\nentry = "lib.krb"\n\n[dependencies]\n', encoding="utf-8")
    (pkg_proj / "dep" / "lib.krb").write_text("fn helper() int { return 1 }\n", encoding="utf-8")
    (pkg_proj / "dep" / "sym.krb").symlink_to(outside)
    (pkg_proj / "kerb.toml").write_text('[package]\nname = "app"\nversion = "0.1.0"\nentry = "main.krb"\n\n[dependencies]\ndep = { path = "dep" }\n', encoding="utf-8")
    (pkg_proj / "main.krb").write_text("import dep\nfn main() int { return 0 }\n", encoding="utf-8")

    ext_proj = tmp_path / "ext_proj"
    ext_proj.mkdir()
    (ext_proj / "kerb.toml").write_text(
        '[package]\nname = "app"\nversion = "0.1.0"\nentry = "main.krb"\n\n[dependencies]\n'
        'bad = { git = "file:///tmp/repo", rev = "0123456789abcdef0123456789abcdef01234567" }\n',
        encoding="utf-8",
    )

    for cname, cli in _compilers():
        r_sym = subprocess.run([*cli, "pkg", "install"], cwd=pkg_proj, capture_output=True, text=True, timeout=60)
        assert r_sym.returncode == 1 and "symlink" in (r_sym.stdout + r_sym.stderr).lower(), f"{cname} allowed symlink: {r_sym.stdout}{r_sym.stderr}"
        r_ext = subprocess.run([*cli, "pkg", "install"], cwd=ext_proj, capture_output=True, text=True, timeout=60)
        assert r_ext.returncode == 1, f"{cname} allowed file:// git URL"


def test_malformed_lockfile_and_policy_delimiter_rejected(tmp_path: Path):
    src = tmp_path / "ok.krb"
    src.write_text("fn main() int { return 0 }\n", encoding="utf-8")
    bad_policies = [
        '[sandbox]\nallowed_roots = ["/tmp"]\n[[sandbox.allow_cmd]]\nprog = "../sh"\nallowed_subcommands = []\nallowed_flags = []\nallow_path_args = false\n',
        '[sandbox]\nallowed_roots = ["/tmp"]\n[[sandbox.allow_cmd]]\nprog = "git"\nallowed_subcommands = ["status"]\nallowed_flags = ["stat"]\nallow_path_args = false\n',
        '[sandbox]\nallowed_roots = ["/tmp"]\n[[sandbox.allow_cmd]]\nprog = "git"\n[[sandbox.allow_cmd]]\nprog = "git"\n',
        '[sandbox]\nallowed_roots = ["relative/path"]\n',
    ]
    for idx, pol_txt in enumerate(bad_policies):
        pfile = tmp_path / f"pol_{idx}.toml"
        pfile.write_text(pol_txt, encoding="utf-8")
        for cname, cli in _compilers():
            r = subprocess.run([*cli, "check", "--sandbox", "--policy", str(pfile), str(src)], cwd=ROOT, capture_output=True, text=True, timeout=60)
            assert r.returncode == 1, f"{cname} accepted malformed policy {idx}:\n{pol_txt}"

    if STAGE2.is_file():
        delim_pol = tmp_path / "pol_delim.toml"
        for delim in ("st,atus", "st\tatus", "st\\natus"):
            delim_pol.write_text(
                '[sandbox]\nallowed_roots = ["/tmp"]\n[[sandbox.allow_cmd]]\nprog = "git"\n'
                f'allowed_subcommands = ["{delim}"]\nallowed_flags = []\nallow_path_args = false\n',
                encoding="utf-8",
            )
            r = subprocess.run([str(STAGE2), "check", "--sandbox", "--policy", str(delim_pol), str(src)], cwd=ROOT, capture_output=True, text=True, timeout=60)
            assert r.returncode == 1, f"stage2 accepted delimiter-containing policy ({delim!r})"

    # Malformed lockfile + >64 packages fail closed
    lp = tmp_path / "lock_proj"
    lp.mkdir()
    (lp / "kerb.toml").write_text('[package]\nname = "app"\nversion = "0.1.0"\nentry = "main.krb"\n\n[dependencies]\n', encoding="utf-8")
    bad_locks = [
        "lock_version = 2\n",
        "lock_version = 1\nbadline_without_eq\n",
        'lock_version = 1\n\n[[package]]\nname = "dup"\nversion = "0.1.0"\nsource = "path:dep"\nentry = "a.krb"\ntree_sha256 = "' + ("0" * 64) + '"\ncontracts_sha256 = "' + ("0" * 64) + '"\nverified_by = "z3"\n\n[[package]]\nname = "dup"\nversion = "0.1.0"\nsource = "path:dep"\nentry = "a.krb"\ntree_sha256 = "' + ("0" * 64) + '"\ncontracts_sha256 = "' + ("0" * 64) + '"\nverified_by = "z3"\n',
    ]
    over64 = ["lock_version = 1\n"]
    for i in range(65):
        over64.append(
            f'\n[[package]]\nname = "pkg_{i}"\nversion = "0.1.0"\nsource = "path:p{i}"\nentry = "m.krb"\n'
            f'tree_sha256 = "{"a" * 64}"\ncontracts_sha256 = "{"b" * 64}"\nverified_by = "z3"\n'
        )
    bad_locks.append("".join(over64))

    for idx, ltxt in enumerate(bad_locks[:3]):
        (lp / "kerb.lock").write_text(ltxt, encoding="utf-8")
        for cname, cli in _compilers():
            r = subprocess.run([*cli, "pkg", "list"], cwd=lp, capture_output=True, text=True, timeout=60)
            assert r.returncode == 1, f"{cname} accepted malformed kerb.lock #{idx}"

    if STAGE2.is_file():
        (lp / "kerb.lock").write_text(bad_locks[3], encoding="utf-8")
        r65 = subprocess.run([str(STAGE2), "pkg", "list"], cwd=lp, capture_output=True, text=True, timeout=60)
        assert r65.returncode == 1 and "PKG ERROR" in (r65.stdout + r65.stderr), "stage2 truncated >64 packages instead of failing closed"


def test_fail_closed_stage3_missing_z3_on_stage2(tmp_path: Path):
    if not STAGE2.is_file():
        return
    src = tmp_path / "simple.krb"
    src.write_text("fn main() int { return 0 }\n", encoding="utf-8")
    env = dict(os.environ)
    env["KERB_Z3"] = str(tmp_path / "nonexistent_z3_bin")
    r = subprocess.run(
        [str(STAGE2), "check", "--allow-tool-overrides", str(src)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=30,
    )
    assert r.returncode == 1


def test_toolresult_struct_field_discard_and_overwrite_rejected(tmp_path: Path):
    f1 = tmp_path / "tr_discard.krb"
    f1.write_text(
        "struct Box { res ToolResult<str> }\n"
        "fn f() int {\n"
        "    let r = fs_read(\"/nonexistent\")\n"
        "    let b = Box { res: r }\n"
        "    b.res\n"
        "    return 0\n"
        "}\n",
        encoding="utf-8",
    )
    f2 = tmp_path / "tr_overwrite.krb"
    f2.write_text(
        "struct Box { res ToolResult<str> }\n"
        "fn f() int {\n"
        "    let mut b = Box { res: fs_read(\"/a\") }\n"
        "    b.res = fs_read(\"/b\")\n"
        "    match b.res {\n"
        "        ok(v) => { return 0 }\n"
        "        err(e) => { return 1 }\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    f3 = tmp_path / "tr_struct_lit_discard.krb"
    f3.write_text(
        "struct Box { res ToolResult<str> }\n"
        "fn f() int {\n"
        "    Box { res: fs_read(\"/a\") }\n"
        "    return 0\n"
        "}\n",
        encoding="utf-8",
    )
    for cname, cli in _compilers():
        for src in (f1, f2, f3):
            r = subprocess.run([*cli, "check", str(src)], cwd=ROOT, capture_output=True, text=True, timeout=60)
            assert r.returncode == 1, f"{cname} unexpectedly accepted {src.name}:\n{r.stdout}{r.stderr}"


def test_c_identifier_mangling_keywords_and_runtime_symbols(tmp_path: Path):
    src = tmp_path / "c_collisions.krb"
    src.write_text(
        "struct struct_box { const int, register int }\n"
        "fn exit(x int) int requires x >= 0 && x <= 100 ensures result == x + 1 {\n"
        "    let const = x\n"
        "    let register = 1\n"
        "    return const + register\n"
        "}\n"
        "fn kerb_main(memcmp int) int requires memcmp >= 0 && memcmp <= 100 ensures result == memcmp + 2 {\n"
        "    return exit(memcmp) + 1\n"
        "}\n"
        "fn main() int {\n"
        "    let b = struct_box { const: 4, register: 5 }\n"
        "    if kerb_main(b.const) == 6 && b.register == 5 { return 0 }\n"
        "    return 1\n"
        "}\n",
        encoding="utf-8",
    )
    for cname, cli in _compilers():
        out_bin = tmp_path / f"coll_{cname}"
        r = subprocess.run([*cli, "build", str(src), "-o", str(out_bin)], cwd=ROOT, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, f"{cname} failed C collision build:\n{r.stdout}\n{r.stderr}"
        run_r = subprocess.run([str(out_bin)], capture_output=True, text=True, timeout=10)
        assert run_r.returncode == 0


def test_trigraph_string_escaping_and_raw_cr_rejection(tmp_path: Path):
    tri = tmp_path / "trigraph.krb"
    tri.write_text(
        "fn main() int {\n"
        "    let s = \"??/\"\n"
        "    if str_len(s) == 3 && str_byte_at(s, 0) == 63 && str_byte_at(s, 2) == 47 {\n"
        "        return 0\n"
        "    }\n"
        "    return 1\n"
        "}\n",
        encoding="utf-8",
    )
    for cname, cli in _compilers():
        out_c = tmp_path / f"tri_{cname}.c"
        out_bin = tmp_path / f"tri_{cname}"
        r = subprocess.run(
            [*cli, "build", str(tri), "-o", str(out_bin), "--emit-c", str(out_c)],
            cwd=ROOT, capture_output=True, text=True, timeout=120,
        )
        assert r.returncode == 0, f"{cname} trigraph build failed:\n{r.stdout}\n{r.stderr}"
        assert "\\?" in out_c.read_text(encoding="utf-8")
        assert subprocess.run([str(out_bin)], capture_output=True, timeout=10).returncode == 0

    cr = tmp_path / "raw_cr.krb"
    cr.write_bytes(b'fn main() int {\n    let s = "hello\rworld"\n    return 0\n}\n')
    for cname, cli in _compilers():
        r = subprocess.run([*cli, "check", str(cr)], cwd=ROOT, capture_output=True, text=True, timeout=60)
        assert r.returncode == 1, f"{cname} accepted raw \\r in string literal"


def test_overflowing_float_literal_rejected(tmp_path: Path):
    ovf = tmp_path / "float_ovf.krb"
    ovf.write_text(
        "fn f() f32 {\n"
        "    return 9999999999999999999999999999999999999999.0\n"
        "}\n",
        encoding="utf-8",
    )
    for cname, cli in _compilers():
        r = subprocess.run([*cli, "check", str(ovf)], cwd=ROOT, capture_output=True, text=True, timeout=60)
        assert r.returncode == 1, f"{cname} accepted overflowing f32 literal"


def test_inline_toml_quoted_comma(tmp_path: Path):
    from src.pkg import parse_manifest

    manifest = tmp_path / "kerb.toml"
    manifest.write_text(
        '[package]\nname = "app"\nversion = "0.1.0"\nentry = "main.krb"\n\n'
        '[dependencies]\n'
        'dep = { git = "https://example.com/org,team/repo.git", rev = "0123456789abcdef0123456789abcdef01234567" }\n',
        encoding="utf-8",
    )
    mf = parse_manifest(manifest)
    assert len(mf.deps) == 1
    assert mf.deps[0].value == "https://example.com/org,team/repo.git"


def test_emit_c_and_tool_override_gating(tmp_path: Path):
    src = tmp_path / "simple.krb"
    src.write_text("fn main() int { return 0 }\n", encoding="utf-8")

    # --emit-c works cleanly on both kerbc.py and stage2
    for cname, cli in _compilers():
        c_out = tmp_path / f"explicit_{cname}.c"
        r = subprocess.run([*cli, "check", "--emit-c", str(c_out), str(src)], cwd=ROOT, capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stderr
        assert c_out.is_file() and "kerb_main" in c_out.read_text(encoding="utf-8")

        # Without --allow-tool-overrides, KERB_EMIT_C and CC env overrides must be ignored
        blocked_c = tmp_path / f"blocked_{cname}.c"
        out_bin = tmp_path / f"bin_{cname}"
        env = dict(os.environ)
        env["KERB_EMIT_C"] = str(blocked_c)
        env["CC"] = str(tmp_path / "nonexistent_cc_override")
        rb = subprocess.run([*cli, "build", str(src), "-o", str(out_bin)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
        assert rb.returncode == 0, f"{cname} unexpectedly honored unpermitted overrides:\n{rb.stdout}\n{rb.stderr}"
        assert not blocked_c.exists(), f"{cname} wrote KERB_EMIT_C without --allow-tool-overrides"

        # With --allow-tool-overrides, KERB_EMIT_C works and bogus CC causes cc failure
        allowed_c = tmp_path / f"allowed_{cname}.c"
        env2 = dict(os.environ)
        env2["KERB_EMIT_C"] = str(allowed_c)
        rc2 = subprocess.run([*cli, "check", "--allow-tool-overrides", str(src)], cwd=ROOT, env=env2, capture_output=True, text=True, timeout=60)
        assert rc2.returncode == 0 and allowed_c.is_file()

        env3 = dict(os.environ)
        env3["CC"] = str(tmp_path / "nonexistent_cc_override")
        rb3 = subprocess.run(
            [*cli, "build", "--allow-tool-overrides", str(src), "-o", str(tmp_path / f"fail_{cname}")],
            cwd=ROOT, env=env3, capture_output=True, text=True, timeout=60,
        )
        assert rb3.returncode == 1, f"{cname} ignored CC even with --allow-tool-overrides"

