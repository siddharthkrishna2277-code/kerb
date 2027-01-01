from __future__ import annotations

import json
import os
import subprocess
import sys
import time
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


def _make_multi_fn_source(
    *,
    helper_body: str = "return x + 1",
    helper_requires: str = "x >= 0 && x <= 1000",
    helper_ensures: str = "result == x + 1",
    struct_extra: str = "",
    spec_body: str = "return a + b",
    comments_prefix: str = "",
) -> str:
    return (
        f"{comments_prefix}"
        f"struct Pair {{\n"
        f"    x int\n"
        f"    y int\n"
        f"{struct_extra}"
        f"}}\n"
        f"\n"
        f"spec fn spec_sum(a int, b int) int {{ {spec_body} }}\n"
        f"\n"
        f"fn helper(x int) int\n"
        f"    requires {helper_requires}\n"
        f"    ensures {helper_ensures}\n"
        f"{{\n"
        f"    {helper_body}\n"
        f"}}\n"
        f"\n"
        f"fn caller(a int) int\n"
        f"    requires a >= 0 && a <= 500\n"
        f"    ensures result >= 1 && result <= 501\n"
        f"{{\n"
        f"    return helper(a)\n"
        f"}}\n"
        f"\n"
        f"fn pure_math(a int, b int) int\n"
        f"    requires a >= 0 && a <= 100 && b >= 0 && b <= 100\n"
        f"    ensures result == spec_sum(a, b)\n"
        f"{{\n"
        f"    return a + b\n"
        f"}}\n"
        f"\n"
        f"fn pair_sum(p Pair) int\n"
        f"    requires p.x >= 0 && p.x <= 100 && p.y >= 0 && p.y <= 100\n"
        f"    ensures result >= 0 && result <= 200\n"
        f"{{\n"
        f"    return p.x + p.y\n"
        f"}}\n"
        f"\n"
        f"fn main() int\n"
        f"    ensures result == 0\n"
        f"{{\n"
        f"    let p = Pair {{ x: 1, y: 2 }}\n"
        f"    let s = caller(3) + pure_math(1, 2) + pair_sum(p)\n"
        f"    if s >= 0 {{ return 0 }}\n"
        f"    return 0\n"
        f"}}\n"
    )


def _run_cli(cli: list[str], args: list[str], *, cwd: Path, cache_dir: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["KERB_CACHE_DIR"] = str(cache_dir)
    return subprocess.run(
        [*cli, *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.parametrize("cname", ["python", "stage2"])
def test_incremental_check_lifecycle_and_latency(tmp_path: Path, cname: str):
    cli = _resolve_compiler(cname, tmp_path)
    proj = tmp_path / f"proj_{cname}"
    proj.mkdir()
    cache_dir = tmp_path / f"cache_{cname}"
    src = proj / "app.krb"
    src.write_text(_make_multi_fn_source(), encoding="utf-8")
    n_fns = 5  # helper, caller, pure_math, pair_sum, main (spec_sum is spec fn)

    # 1. Cold check verifies all N functions.
    r_cold = _run_cli(
        cli,
        ["check", "--allow-tool-overrides", "--json", str(src)],
        cwd=ROOT,
        cache_dir=cache_dir,
    )
    assert r_cold.returncode == 0, r_cold.stdout + r_cold.stderr
    d_cold = json.loads(r_cold.stdout)
    assert d_cold["status"] == "verified"
    assert d_cold["cached_functions"] == 0
    assert d_cold["checked_functions"] == n_fns

    # 2. Immediate warm re-check hits 100% cache.
    r_warm = _run_cli(
        cli,
        ["check", "--allow-tool-overrides", "--json", str(src)],
        cwd=ROOT,
        cache_dir=cache_dir,
    )
    assert r_warm.returncode == 0, r_warm.stdout + r_warm.stderr
    d_warm = json.loads(r_warm.stdout)
    assert d_warm["status"] == "verified"
    assert d_warm["cached_functions"] == n_fns
    assert d_warm["checked_functions"] == 0

    # Adding comments / shifting line numbers must NOT invalidate any function.
    src.write_text(
        _make_multi_fn_source(comments_prefix="// unrelated comment 1\n// unrelated comment 2\n\n"),
        encoding="utf-8",
    )
    r_comment = _run_cli(
        cli,
        ["check", "--allow-tool-overrides", "--json", str(src)],
        cwd=ROOT,
        cache_dir=cache_dir,
    )
    assert r_comment.returncode == 0, r_comment.stdout + r_comment.stderr
    d_comment = json.loads(r_comment.stdout)
    assert d_comment["cached_functions"] == n_fns
    assert d_comment["checked_functions"] == 0

    # 3. 1-line body edit in one function re-checks in < 500 ms with N-1 cache hits.
    src.write_text(
        _make_multi_fn_source(
            comments_prefix="// unrelated comment 1\n// unrelated comment 2\n\n",
            helper_body="let t = x + 1\n    return t",
        ),
        encoding="utf-8",
    )
    t0 = time.perf_counter()
    r_edit = _run_cli(
        cli,
        ["check", "--allow-tool-overrides", "--json", str(src)],
        cwd=ROOT,
        cache_dir=cache_dir,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[{cname}] 1-line body edit re-check latency: {elapsed_ms:.1f} ms")
    assert r_edit.returncode == 0, r_edit.stdout + r_edit.stderr
    d_edit = json.loads(r_edit.stdout)
    assert d_edit["status"] == "verified"
    assert d_edit["cached_functions"] == n_fns - 1
    assert d_edit["checked_functions"] == 1
    assert elapsed_ms < 500.0, f"{cname} 1-line body edit took {elapsed_ms:.1f} ms (>= 500 ms)"

    # 4. Editing callee's requires/ensures contract invalidates both callee and caller.
    src.write_text(
        _make_multi_fn_source(
            comments_prefix="// unrelated comment 1\n// unrelated comment 2\n\n",
            helper_requires="x >= 0 && x <= 900",
        ),
        encoding="utf-8",
    )
    r_ctr = _run_cli(
        cli,
        ["check", "--allow-tool-overrides", "--json", str(src)],
        cwd=ROOT,
        cache_dir=cache_dir,
    )
    assert r_ctr.returncode == 0, r_ctr.stdout + r_ctr.stderr
    d_ctr = json.loads(r_ctr.stdout)
    # helper and caller are invalidated; main calls caller (whose contract did not change),
    # pure_math and pair_sum are untouched -> 3 cached, 2 checked (helper + caller).
    assert d_ctr["cached_functions"] == n_fns - 2
    assert d_ctr["checked_functions"] == 2

    # Also verify that changing helper's ensures to break caller invalidates caller and rejects it.
    src.write_text(
        _make_multi_fn_source(
            comments_prefix="// unrelated comment 1\n// unrelated comment 2\n\n",
            helper_requires="x >= 0 && x <= 900",
            helper_body="return x + 2",
            helper_ensures="result == x + 2",
        ),
        encoding="utf-8",
    )
    r_ctr_fail = _run_cli(
        cli,
        ["check", "--allow-tool-overrides", "--json", str(src)],
        cwd=ROOT,
        cache_dir=cache_dir,
    )
    assert r_ctr_fail.returncode == 1
    d_ctr_fail = json.loads(r_ctr_fail.stdout)
    assert d_ctr_fail["function"] == "caller"
    assert d_ctr_fail["checked_functions"] == 2

    # Editing struct invalidates pair_sum and main (which construct/take Pair), not helper/caller/pure_math.
    src.write_text(
        _make_multi_fn_source(
            comments_prefix="// unrelated comment 1\n// unrelated comment 2\n\n",
            helper_requires="x >= 0 && x <= 900",
            struct_extra="    z int\n",
        ).replace("Pair { x: 1, y: 2 }", "Pair { x: 1, y: 2, z: 0 }"),
        encoding="utf-8",
    )
    r_struct = _run_cli(
        cli,
        ["check", "--allow-tool-overrides", "--json", str(src)],
        cwd=ROOT,
        cache_dir=cache_dir,
    )
    assert r_struct.returncode == 0, r_struct.stdout + r_struct.stderr
    d_struct = json.loads(r_struct.stdout)
    assert d_struct["cached_functions"] == 3
    assert d_struct["checked_functions"] == 2

    # Editing spec fn invalidates pure_math AND main (main calls pure_math whose ensures uses spec_sum).
    src.write_text(
        _make_multi_fn_source(
            comments_prefix="// unrelated comment 1\n// unrelated comment 2\n\n",
            helper_requires="x >= 0 && x <= 900",
            struct_extra="    z int\n",
            spec_body="let s = a + b\n    return s",
        ).replace("Pair { x: 1, y: 2 }", "Pair { x: 1, y: 2, z: 0 }"),
        encoding="utf-8",
    )
    r_spec = _run_cli(
        cli,
        ["check", "--allow-tool-overrides", "--json", str(src)],
        cwd=ROOT,
        cache_dir=cache_dir,
    )
    assert r_spec.returncode == 0, r_spec.stdout + r_spec.stderr
    d_spec = json.loads(r_spec.stdout)
    assert d_spec["cached_functions"] == n_fns - 2
    assert d_spec["checked_functions"] == 2

    # 5. --no-cache forces cached_functions == 0, checked_functions == N.
    r_nc = _run_cli(
        cli,
        ["check", "--allow-tool-overrides", "--no-cache", "--json", str(src)],
        cwd=ROOT,
        cache_dir=cache_dir,
    )
    assert r_nc.returncode == 0, r_nc.stdout + r_nc.stderr
    d_nc = json.loads(r_nc.stdout)
    assert d_nc["cached_functions"] == 0
    assert d_nc["checked_functions"] == n_fns

    # 6. kerbc cache status --json and kerbc cache clear --json accurately report and clear entries.
    r_st1 = _run_cli(
        cli,
        ["cache", "status", "--allow-tool-overrides", "--json"],
        cwd=ROOT,
        cache_dir=cache_dir,
    )
    assert r_st1.returncode == 0, r_st1.stdout + r_st1.stderr
    d_st1 = json.loads(r_st1.stdout)
    assert d_st1["status"] == "ok"
    assert d_st1["cache_dir"] == str(cache_dir)
    assert d_st1["entries"] >= n_fns
    assert d_st1["size_bytes"] > 0

    r_clr = _run_cli(
        cli,
        ["cache", "clear", "--allow-tool-overrides", "--json"],
        cwd=ROOT,
        cache_dir=cache_dir,
    )
    assert r_clr.returncode == 0, r_clr.stdout + r_clr.stderr
    d_clr = json.loads(r_clr.stdout)
    assert d_clr["status"] == "ok"
    assert d_clr["cleared_entries"] == d_st1["entries"]
    assert d_clr["cleared_bytes"] == d_st1["size_bytes"]

    r_st2 = _run_cli(
        cli,
        ["cache", "status", "--allow-tool-overrides", "--json"],
        cwd=ROOT,
        cache_dir=cache_dir,
    )
    assert r_st2.returncode == 0
    d_st2 = json.loads(r_st2.stdout)
    assert d_st2["entries"] == 0
    assert d_st2["size_bytes"] == 0


@pytest.mark.parametrize("cname", ["python", "stage2"])
def test_cache_tamper_and_out_of_repo_invariants(tmp_path: Path, cname: str):
    cli = _resolve_compiler(cname, tmp_path)
    proj = tmp_path / f"tamper_{cname}"
    proj.mkdir()
    cache_dir = tmp_path / f"tcache_{cname}"

    # 7a. Plant a fake .kerb/ directory inside the project checkout and isolate XDG_CACHE_HOME.
    repo_kerb = proj / ".kerb"
    repo_kerb.mkdir()
    (repo_kerb / "poison.json").write_text(
        json.dumps(
            {
                "version": "3.0.1",
                "key": "0" * 64,
                "function": "broken",
                "solvers": ["z3"],
                "status": "verified",
            }
        ),
        encoding="utf-8",
    )

    broken = proj / "broken.krb"
    broken.write_text(
        "fn broken(x int) int ensures result == x + 1 { return x + 2 }\n"
        "fn main() int { return 0 }\n",
        encoding="utf-8",
    )

    # Without --allow-tool-overrides, KERB_CACHE_DIR must be ignored and XDG_CACHE_HOME used;
    # and .kerb/ in project checkout is NEVER trusted.
    xdg_dir = tmp_path / f"xdg_{cname}"
    env_no_ov = dict(os.environ)
    env_no_ov["KERB_CACHE_DIR"] = str(cache_dir)
    env_no_ov["XDG_CACHE_HOME"] = str(xdg_dir)
    r_ig = subprocess.run(
        [*cli, "cache", "status", "--json"],
        cwd=proj,
        env=env_no_ov,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r_ig.returncode == 0
    d_ig = json.loads(r_ig.stdout)
    assert d_ig["cache_dir"] == str(xdg_dir / "kerb" / "v1")
    assert d_ig["cache_dir"] != str(cache_dir)

    # 7b. Populate valid cache for a valid program, then tamper with cached JSON entries
    # (bad JSON, wrong key, wrong solvers) and verify fail-closed re-verification.
    good = proj / "good.krb"
    good.write_text(
        "fn inc(x int) int requires x >= 0 && x <= 10 ensures result == x + 1 { return x + 1 }\n"
        "fn main() int { return 0 }\n",
        encoding="utf-8",
    )
    r_pop = _run_cli(
        cli,
        ["check", "--allow-tool-overrides", "--json", str(good)],
        cwd=ROOT,
        cache_dir=cache_dir,
    )
    assert r_pop.returncode == 0, r_pop.stdout + r_pop.stderr
    receipts = sorted(cache_dir.glob("*.json"))
    assert len(receipts) == 2

    # Tamper 1: bad JSON on first receipt
    orig_0 = receipts[0].read_text(encoding="utf-8")
    receipts[0].write_text("{corrupt json", encoding="utf-8")
    r_badjson = _run_cli(
        cli,
        ["check", "--allow-tool-overrides", "--json", str(good)],
        cwd=ROOT,
        cache_dir=cache_dir,
    )
    assert r_badjson.returncode == 0
    d_bj = json.loads(r_badjson.stdout)
    assert d_bj["cached_functions"] == 1
    assert d_bj["checked_functions"] == 1

    # Tamper 2: wrong key in JSON receipt
    parsed_0 = json.loads(orig_0)
    parsed_0["key"] = "f" * 64
    receipts[0].write_text(json.dumps(parsed_0), encoding="utf-8")
    r_wrongkey = _run_cli(
        cli,
        ["check", "--allow-tool-overrides", "--json", str(good)],
        cwd=ROOT,
        cache_dir=cache_dir,
    )
    assert r_wrongkey.returncode == 0
    d_wk = json.loads(r_wrongkey.stdout)
    assert d_wk["cached_functions"] == 1
    assert d_wk["checked_functions"] == 1

    # Tamper 3: wrong solvers in JSON receipt (e.g. ["z3"] vs --dual-solver ["z3", "cvc5"])
    r_dual = _run_cli(
        cli,
        ["check", "--allow-tool-overrides", "--dual-solver", "--json", str(good)],
        cwd=ROOT,
        cache_dir=cache_dir,
    )
    assert r_dual.returncode == 0
    d_dual = json.loads(r_dual.stdout)
    assert d_dual["cached_functions"] == 0
    assert d_dual["checked_functions"] == 2

    # Also overwrite receipt with wrong solvers field for single-solver check
    parsed_0 = json.loads(orig_0)
    parsed_0["solvers"] = ["z3", "cvc5"]
    receipts[0].write_text(json.dumps(parsed_0), encoding="utf-8")
    r_ws = _run_cli(
        cli,
        ["check", "--allow-tool-overrides", "--json", str(good)],
        cwd=ROOT,
        cache_dir=cache_dir,
    )
    assert r_ws.returncode == 0
    d_ws = json.loads(r_ws.stdout)
    assert d_ws["cached_functions"] == 1
    assert d_ws["checked_functions"] == 1

    # 7c. Poisoned cache entry with forged key matching a broken function:
    # kerbc build MUST ignore all cache entries and fail closed at Stage 3!
    from src.cache import compute_function_proof_key, write_cache_receipt
    from src.parser import parse_file
    from src.typecheck import typecheck
    from src.verifier import Verifier

    prog = parse_file(broken)
    typecheck(prog)
    v = Verifier(prog)
    scc = v._compute_sccs()
    v._compute_may_mutate()
    for fn in prog.functions:
        if not fn.is_spec:
            for solvers in (["z3"], ["z3", "cvc5"]):
                k = compute_function_proof_key(
                    prog,
                    fn,
                    version="3.0.1",
                    solvers=solvers,
                    sandbox=False,
                    sandbox_policy=None,
                    may_mutate=v._may_mutate,
                    scc_map=scc,
                )
                write_cache_receipt(
                    cache_dir,
                    k,
                    version="3.0.1",
                    solvers=solvers,
                    function_name=fn.name,
                )

    out_bin = proj / "should_not_exist"
    r_bld = _run_cli(
        cli,
        ["build", "--allow-tool-overrides", str(broken), "-o", str(out_bin)],
        cwd=ROOT,
        cache_dir=cache_dir,
    )
    assert r_bld.returncode == 1, f"{cname} build falsely accepted poisoned cache!"
    assert not out_bin.exists()


def test_verifier_fingerprint_changes_on_proof_affecting_files(tmp_path: Path):
    """Verifier fingerprint must change when any proof-affecting source file is modified."""
    from src.cache import _verifier_fingerprint, clear_verifier_fingerprint_cache

    # Get baseline fingerprint
    fp_baseline = _verifier_fingerprint()
    assert len(fp_baseline) == 64

    # Modify a proof-affecting file and verify fingerprint changes
    proof_files = [
        "src/ast_nodes.py",
        "src/lexer.py",
        "src/parser.py",
        "src/typecheck.py",
        "src/verifier.py",
        "src/cache.py",
    ]

    for pf in proof_files:
        fpath = ROOT / pf
        orig = fpath.read_text(encoding="utf-8")
        try:
            # Add a harmless comment
            fpath.write_text(orig + "\n# fingerprint test\n", encoding="utf-8")
            # Clear cache and recompute
            clear_verifier_fingerprint_cache()
            fp_new = _verifier_fingerprint()
            assert fp_new != fp_baseline, f"Fingerprint did not change after modifying {pf}"
        finally:
            fpath.write_text(orig, encoding="utf-8")

    # Verify fingerprint is stable when nothing changes
    clear_verifier_fingerprint_cache()
    fp_stable = _verifier_fingerprint()
    assert fp_stable == fp_baseline
