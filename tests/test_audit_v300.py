from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
VENV_PY = str(ROOT / ".venv" / "bin" / "python")
STAGE2_BIN = ROOT / "build" / "kerbc-stage2"


def _resolve_compiler(cname: str, tmp_path: Path) -> list[str]:
    if cname == "python":
        return [VENV_PY, str(ROOT / "kerbc.py")]
    if STAGE2_BIN.is_file():
        return [str(STAGE2_BIN)]
    from tests.test_self_host import _ensure_stage_binaries

    _, stage2 = _ensure_stage_binaries(tmp_path)
    return [str(stage2)]


def _run(cli, args, *, cwd=ROOT, env=None):
    return subprocess.run(
        [*cli, *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=300
    )


BOX_PREAMBLE = """struct Box {
    v Slice<int>
}
fn zap(b Box) int
    requires b.v.len == 1
    ensures result == 0
{
    b.v[0] = 0
    return 0
}
"""


@pytest.mark.parametrize("cname", ["python", "stage2"])
def test_eval_order_call_args_binary_and_structlit(tmp_path: Path, cname: str):
    cli = _resolve_compiler(cname, tmp_path)

    # Finding 1: call arguments must evaluate left-to-right (snapshot before zap).
    call_args = tmp_path / "call_args.krb"
    call_args.write_text(
        BOX_PREAMBLE
        + """fn pair(a int, z int) int
    requires a == 1
{
    return 100 / a
}
fn main() int {
    let mut s = slice_zeros_int(1)
    s[0] = 1
    let box = Box { v: s }
    return pair(box.v[0], zap(box))
}
""",
        encoding="utf-8",
    )
    out1 = tmp_path / "call_args_bin"
    r1 = _run(cli, ["build", str(call_args), "-o", str(out1)])
    assert r1.returncode == 0, r1.stdout + r1.stderr
    run1 = subprocess.run([str(out1)], capture_output=True, text=True, timeout=30)
    assert run1.returncode == 100, f"exit {run1.returncode} (136=FPE reversed order)"

    # Binary operands must evaluate left-to-right.
    binary = tmp_path / "binary.krb"
    binary.write_text(
        BOX_PREAMBLE
        + """fn main() int {
    let mut s = slice_zeros_int(1)
    s[0] = 1
    let box = Box { v: s }
    return box.v[0] + zap(box)
}
""",
        encoding="utf-8",
    )
    out2 = tmp_path / "binary_bin"
    r2 = _run(cli, ["build", str(binary), "-o", str(out2)])
    assert r2.returncode == 0, r2.stdout + r2.stderr
    run2 = subprocess.run([str(out2)], capture_output=True, text=True, timeout=30)
    assert run2.returncode == 1, f"exit {run2.returncode} (0=reversed order)"

    # Struct literal fields must evaluate left-to-right.
    structlit = tmp_path / "structlit.krb"
    structlit.write_text(
        BOX_PREAMBLE
        + """struct Pair {
    a int
    b int
}
fn main() int {
    let mut s = slice_zeros_int(1)
    s[0] = 1
    let box = Box { v: s }
    let p = Pair { a: box.v[0], b: zap(box) }
    return p.a
}
""",
        encoding="utf-8",
    )
    out3 = tmp_path / "structlit_bin"
    r3 = _run(cli, ["build", str(structlit), "-o", str(out3)])
    assert r3.returncode == 0, r3.stdout + r3.stderr
    run3 = subprocess.run([str(out3)], capture_output=True, text=True, timeout=30)
    assert run3.returncode == 1, f"exit {run3.returncode} (0=reversed order)"


@pytest.mark.parametrize("cname", ["python", "stage2"])
def test_f32_comparison_in_code_is_unknown(tmp_path: Path, cname: str):
    cli = _resolve_compiler(cname, tmp_path)
    bad = tmp_path / "f32bad.krb"
    bad.write_text(
        """fn pick(x f32) int {
    if x + 1.0 > x {
        return 0
    } else {
        let s = slice_zeros_int(1)
        return s[100000000]
    }
}
fn main() int {
    return pick(100000000.0)
}
""",
        encoding="utf-8",
    )
    r = _run(cli, ["check", "--no-cache", str(bad)])
    assert r.returncode == 1, f"{cname} falsely verified unsafe f32 branch:\n{r.stdout}{r.stderr}"

    good = tmp_path / "f32good.krb"
    good.write_text(
        """fn pick(x f32) int {
    if x > 0.0 {
        return 1
    }
    return 0
}
fn main() int {
    return 0
}
""",
        encoding="utf-8",
    )
    r2 = _run(cli, ["check", "--no-cache", str(good)])
    assert r2.returncode == 0, f"{cname} rejected branch-safe f32 program:\n{r2.stdout}{r2.stderr}"


@pytest.mark.parametrize("cname", ["python", "stage2"])
def test_param_named___argc_no_collision(tmp_path: Path, cname: str):
    cli = _resolve_compiler(cname, tmp_path)
    bad = tmp_path / "argc_bad.krb"
    bad.write_text(
        """fn bad(__argc int) int
    requires __argc < 0
    ensures result == 1
{
    let n = arg_count()
    let s = slice_zeros_int(1)
    return s[5]
}
fn main() int {
    return 0
}
""",
        encoding="utf-8",
    )
    r = _run(cli, ["check", "--no-cache", str(bad)])
    assert r.returncode == 1, f"{cname} falsely verified __argc collision program:\n{r.stdout}{r.stderr}"

    good = tmp_path / "argc_good.krb"
    good.write_text(
        """fn fine(argc2 int) int
    requires argc2 < 0
    ensures result == 1
{
    let n = arg_count()
    return 1
}
fn main() int {
    return 0
}
""",
        encoding="utf-8",
    )
    r2 = _run(cli, ["check", "--no-cache", str(good)])
    assert r2.returncode == 0, f"{cname} rejected benign arg_count program:\n{r2.stdout}{r2.stderr}"


def _make_17_param_source(*, mutate: bool) -> str:
    params = ", ".join([f"a{i} int" for i in range(16)])
    args = ", ".join([f"a{i}" for i in range(16)])
    zeros = ", ".join(["0"] * 16)
    body = "    b.v[0] = 0\n    return 7\n" if mutate else "    return 7\n"
    return (
        "struct Box {\n    v Slice<int>\n}\n"
        f"fn callee({params}, b Box) int\n"
        "    requires b.v.len == 1\n"
        "    ensures result == 7\n"
        "{\n"
        f"{body}}}\n"
        f"fn user({params}, b Box) int\n"
        "    requires b.v.len == 1\n"
        "    ensures result == 7\n"
        "{\n"
        f"    return callee({args}, b)\n"
        "}\n"
        "fn main() int\n"
        "    ensures result == 7\n"
        "{\n"
        "    let mut s = slice_zeros_int(1)\n"
        "    s[0] = 1\n"
        "    let box = Box { v: s }\n"
        f"    return user({zeros}, box)\n"
        "}\n"
    )


@pytest.mark.parametrize(
    "cname,exp_cached,exp_checked",
    [
        # Python hashes every may_mutate mask: callee body edit invalidates
        # callee, user (mask change), and main (user mask propagation).
        ("python", 0, 3),
        # Native hashes the full callee body for >16-param callees: callee
        # and user re-check; main (depending only on user's unchanged
        # contract/interface) stays cached.
        ("stage2", 1, 2),
    ],
)
def test_cache_mask_beyond_16_params_invalidates(
    tmp_path: Path, cname: str, exp_cached: int, exp_checked: int
):
    cli = _resolve_compiler(cname, tmp_path)
    proj = tmp_path / f"f2_{cname}"
    proj.mkdir()
    cache_dir = tmp_path / f"f2cache_{cname}"
    src = proj / "f2.krb"
    env = dict(os.environ)
    env["KERB_CACHE_DIR"] = str(cache_dir)

    src.write_text(_make_17_param_source(mutate=False), encoding="utf-8")
    r_cold = _run(cli, ["check", "--allow-tool-overrides", "--json", str(src)], env=env)
    assert r_cold.returncode == 0, r_cold.stdout + r_cold.stderr
    d_cold = json.loads(r_cold.stdout)
    assert (d_cold["cached_functions"], d_cold["checked_functions"]) == (0, 3)

    r_warm = _run(cli, ["check", "--allow-tool-overrides", "--json", str(src)], env=env)
    assert r_warm.returncode == 0, r_warm.stdout + r_warm.stderr
    d_warm = json.loads(r_warm.stdout)
    assert (d_warm["cached_functions"], d_warm["checked_functions"]) == (3, 0)

    src.write_text(_make_17_param_source(mutate=True), encoding="utf-8")
    r_mut = _run(cli, ["check", "--allow-tool-overrides", "--json", str(src)], env=env)
    assert r_mut.returncode == 0, r_mut.stdout + r_mut.stderr
    d_mut = json.loads(r_mut.stdout)
    assert (d_mut["cached_functions"], d_mut["checked_functions"]) == (
        exp_cached,
        exp_checked,
    ), f"{cname} stale cache after param-17 mutation edit: {d_mut}"


def test_cache_key_includes_verifier_fingerprint(monkeypatch):
    from src import cache as cache_mod
    from src.parser import parse
    from src.typecheck import typecheck
    from src.verifier import Verifier

    fp = cache_mod.verifier_fingerprint()
    assert len(fp) == 64 and all(c in "0123456789abcdef" for c in fp)

    prog = parse(
        "fn inc(x int) int requires x >= 0 && x <= 10 ensures result == x + 1 { return x + 1 }\n"
        "fn main() int { return 0 }\n",
        filename="fp.krb",
    )
    typecheck(prog)
    v = Verifier(prog)
    scc = v._compute_sccs()
    v._compute_may_mutate()
    fn = prog.functions[0]
    kw = dict(
        version="3.0.1",
        solvers=["z3"],
        sandbox=False,
        sandbox_policy=None,
        may_mutate=v._may_mutate,
        scc_map=scc,
    )
    k1 = cache_mod.compute_function_proof_key(prog, fn, **kw)
    monkeypatch.setattr(cache_mod, "_verifier_fingerprint", lambda: "0" * 64)
    k2 = cache_mod.compute_function_proof_key(prog, fn, **kw)
    assert k1 != k2


def _make_17_param_div0_source(*, mutate: bool) -> str:
    params = ", ".join([f"a{i} int" for i in range(16)])
    zeros = ", ".join(["0"] * 16)
    body = "    b.v[0] = 0\n    return 7\n" if mutate else "    return 7\n"
    return (
        "struct Box {\n    v Slice<int>\n}\n"
        f"fn callee({params}, b Box) int\n"
        "    requires b.v.len == 1\n"
        "    ensures result == 7\n"
        "{\n"
        f"{body}}}\n"
        "fn user(w int, b Box) int\n"
        "    requires w == 1 && b.v.len == 1\n"
        "    ensures result == 100\n"
        "{\n"
        "    b.v[0] = w\n"
        f"    let r = callee({zeros}, b)\n"
        "    return 100 / b.v[0]\n"
        "}\n"
        "fn main() int\n"
        "    ensures result == 100\n"
        "{\n"
        "    let mut s = slice_zeros_int(1)\n"
        "    let box = Box { v: s }\n"
        "    return user(1, box)\n"
        "}\n"
    )


@pytest.mark.parametrize("cname", ["python", "stage2"])
def test_stale_cache_div0_after_mutation(tmp_path: Path, cname: str):
    cli = _resolve_compiler(cname, tmp_path)
    proj = tmp_path / f"div0_{cname}"
    proj.mkdir()
    cache_dir = tmp_path / f"div0cache_{cname}"
    src = proj / "div0.krb"
    env = dict(os.environ)
    env["KERB_CACHE_DIR"] = str(cache_dir)

    src.write_text(_make_17_param_div0_source(mutate=False), encoding="utf-8")
    r_clean = _run(cli, ["check", "--allow-tool-overrides", "--json", str(src)], env=env)
    if cname == "python":
        # Python tracks the full may_mutate mask: clean callee verifies.
        assert r_clean.returncode == 0, r_clean.stdout + r_clean.stderr
        d_clean = json.loads(r_clean.stdout)
        assert (d_clean["cached_functions"], d_clean["checked_functions"]) == (0, 3)
        r_warm = _run(cli, ["check", "--allow-tool-overrides", "--json", str(src)], env=env)
        assert r_warm.returncode == 0, r_warm.stdout + r_warm.stderr
        d_warm = json.loads(r_warm.stdout)
        assert (d_warm["cached_functions"], d_warm["checked_functions"]) == (3, 0)
    else:
        # Native conservatively havoc's params >= 16, so even the clean
        # version fails to prove the division; it never accepted it.
        assert r_clean.returncode == 1
        assert "division by zero" in (r_clean.stdout + r_clean.stderr)

    src.write_text(_make_17_param_div0_source(mutate=True), encoding="utf-8")
    r_mut = _run(cli, ["check", "--allow-tool-overrides", "--json", str(src)], env=env)
    assert r_mut.returncode == 1, f"{cname} stale-cache accepted mutated callee:\n{r_mut.stdout}{r_mut.stderr}"
    payload = json.loads(r_mut.stdout)
    assert payload["status"] == "failed"
    assert payload["stage"] == 3
    assert payload["function"] == "user"
    assert "division by zero" in payload["error"]


def test_verifier_source_change_invalidates_cache(tmp_path: Path):
    proj = tmp_path / "fp_src"
    proj.mkdir()
    cache_dir = tmp_path / "fp_src_cache"
    src = proj / "prog.krb"
    src.write_text(
        "fn inc(x int) int requires x >= 0 && x <= 10 ensures result == x + 1 { return x + 1 }\n"
        "fn main() int { return 0 }\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["KERB_CACHE_DIR"] = str(cache_dir)
    cli = [VENV_PY, str(ROOT / "kerbc.py")]

    r1 = _run(cli, ["check", "--allow-tool-overrides", "--json", str(src)], env=env)
    assert r1.returncode == 0, r1.stdout + r1.stderr
    d1 = json.loads(r1.stdout)
    assert (d1["cached_functions"], d1["checked_functions"]) == (0, 2)
    r2 = _run(cli, ["check", "--allow-tool-overrides", "--json", str(src)], env=env)
    assert r2.returncode == 0, r2.stdout + r2.stderr
    d2 = json.loads(r2.stdout)
    assert (d2["cached_functions"], d2["checked_functions"]) == (2, 0)

    verifier_py = ROOT / "src" / "verifier.py"
    orig = verifier_py.read_bytes()
    try:
        verifier_py.write_bytes(orig + b"\n# fingerprint-change probe\n")
        r3 = _run(cli, ["check", "--allow-tool-overrides", "--json", str(src)], env=env)
        assert r3.returncode == 0, r3.stdout + r3.stderr
        d3 = json.loads(r3.stdout)
        assert (d3["cached_functions"], d3["checked_functions"]) == (0, 2), d3
    finally:
        verifier_py.write_bytes(orig)
    assert verifier_py.read_bytes() == orig

    r4 = _run(cli, ["check", "--allow-tool-overrides", "--json", str(src)], env=env)
    assert r4.returncode == 0, r4.stdout + r4.stderr
    d4 = json.loads(r4.stdout)
    assert (d4["cached_functions"], d4["checked_functions"]) == (2, 0)
