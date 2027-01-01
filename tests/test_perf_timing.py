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


def _many_fn_source(broken: bool = False) -> str:
    parts = []
    for i in range(10):
        bad = "return x + 2" if broken and i == 7 else "return x + 1"
        parts.append(
            f"fn f{i}(x int) int requires x >= 0 && x <= 100 ensures result == x + 1 {{ {bad} }}\n"
        )
    parts.append("fn main() int { return 0 }\n")
    return "".join(parts)


def test_timing_flag_reports_stages_functions_and_rss(tmp_path: Path):
    src = tmp_path / "timed.krb"
    src.write_text(_many_fn_source(), encoding="utf-8")
    r = _run(
        [VENV_PY, str(ROOT / "kerbc.py")],
        ["check", "--timing", "--no-cache", "--jobs", "1", str(src)],
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "[TIMING] stage parse:" in r.stderr
    assert "[TIMING] stage verify:" in r.stderr
    assert "[TIMING] slowest stage:" in r.stderr
    assert "[TIMING] slowest proof functions:" in r.stderr
    assert "f3" in r.stderr
    assert "[TIMING] peak RSS self:" in r.stderr


@pytest.mark.parametrize("jobs", ["1", "4", "0"])
def test_parallel_proofs_match_sequential(tmp_path: Path, jobs: str):
    src = tmp_path / f"par{jobs}.krb"
    src.write_text(_many_fn_source(broken=True), encoding="utf-8")
    r = _run(
        [VENV_PY, str(ROOT / "kerbc.py")],
        ["check", "--no-cache", "--jobs", jobs, "--json", str(src)],
    )
    assert r.returncode == 1
    payload = json.loads(r.stdout)
    assert payload["status"] == "failed"
    assert payload["stage"] == 3
    assert payload["function"] == "f7", payload


def test_parallel_proofs_pass_valid_program(tmp_path: Path):
    src = tmp_path / "par_valid.krb"
    src.write_text(_many_fn_source(), encoding="utf-8")
    env = dict(os.environ)
    env["KERB_CACHE_DIR"] = str(tmp_path / "cache")
    r = _run(
        [VENV_PY, str(ROOT / "kerbc.py")],
        ["check", "--no-cache", "--jobs", "4", "--proof-mem-mb", "2048", "--json", str(src)],
        env=env,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    payload = json.loads(r.stdout)
    assert payload["checked_functions"] == 11


@pytest.mark.parametrize("cname", ["python", "stage2"])
def test_fast_mode_is_labelled_unverified(tmp_path: Path, cname: str):
    cli = _resolve_compiler(cname, tmp_path)
    src = tmp_path / f"fast_{cname}.krb"
    src.write_text(
        'fn main() int { print("fast-ok\\n")\n return 0 }\n', encoding="utf-8"
    )
    out_bin = tmp_path / f"fast_{cname}_bin"
    r = _run(cli, ["build", "--fast", str(src), "-o", str(out_bin)])
    assert r.returncode == 0, r.stdout + r.stderr
    assert "UNVERIFIED-FAST" in r.stdout
    assert "[VERIFIED]" not in r.stdout.replace("UNVERIFIED-FAST", "")
    run = subprocess.run([str(out_bin)], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0
    assert run.stdout == "fast-ok\n"

    rj = _run(cli, ["build", "--fast", "--json", str(src), "-o", str(out_bin)])
    assert rj.returncode == 0, rj.stdout + rj.stderr
    payload = json.loads(rj.stdout)
    assert payload["status"] == "unverified"
    assert payload["stage"] == 5


@pytest.mark.parametrize("cname", ["python", "stage2"])
def test_default_build_still_verified(tmp_path: Path, cname: str):
    cli = _resolve_compiler(cname, tmp_path)
    src = ROOT / "examples" / "safe_file_tool.krb"
    out_bin = tmp_path / f"full_{cname}_bin"
    r = _run(cli, ["build", str(src), "-o", str(out_bin)])
    assert r.returncode == 0, r.stdout + r.stderr
    assert "[VERIFIED]" in r.stdout
    assert "UNVERIFIED-FAST" not in r.stdout


def test_parallel_worker_oom_fails_closed(tmp_path: Path):
    src = tmp_path / "oom.krb"
    src.write_text(_many_fn_source(), encoding="utf-8")
    r = _run(
        [VENV_PY, str(ROOT / "kerbc.py")],
        ["check", "--no-cache", "--jobs", "4", "--proof-mem-mb", "1", "--json", str(src)],
    )
    assert r.returncode == 1, r.stdout + r.stderr
    payload = json.loads(r.stdout)
    assert payload["status"] == "failed"
    assert payload["stage"] == 3
    assert payload["function"] == "<parallel-proof>"
    assert "parallel proof worker failed" in payload["error"]

    out_bin = tmp_path / "oom_bin"
    rb = _run(
        [VENV_PY, str(ROOT / "kerbc.py")],
        ["build", "--jobs", "4", "--proof-mem-mb", "1", str(src), "-o", str(out_bin)],
    )
    assert rb.returncode == 1
    assert not out_bin.exists()
