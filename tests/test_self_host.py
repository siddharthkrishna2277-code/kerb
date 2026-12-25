import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
STAGE1_BIN = ROOT / "build" / "kerbc-stage1"
STAGE2_BIN = ROOT / "build" / "kerbc-stage2"


def _load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _ensure_stage_binaries(tmp_path: Path) -> tuple[Path, Path]:
    if STAGE1_BIN.is_file() and STAGE2_BIN.is_file():
        return STAGE1_BIN, STAGE2_BIN
    s1 = tmp_path / "kerbc-stage1"
    s2 = tmp_path / "kerbc-stage2"
    r1 = subprocess.run(
        [sys.executable, str(ROOT / "kerbc.py"), "build", "compiler/kerbc_main.krb", "-o", str(s1)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert r1.returncode == 0, r1.stderr
    r2 = subprocess.run(
        [str(s1), "build", "compiler/kerbc_main.krb", "-o", str(s2)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert r2.returncode == 0, r2.stderr
    return s1, s2


def _parse_floats(stdout: str) -> list[float]:
    return [float(tok) for tok in re.findall(r"[-+]?\d+\.\d+(?:[eE][-+]?\d+)?", stdout)]


def test_fixed_point_bootstrap_c99_sha256_match(tmp_path):
    stage1, stage2 = _ensure_stage_binaries(tmp_path)
    c1 = tmp_path / "stage1_self.c"
    c2 = tmp_path / "stage2_self.c"

    r1 = subprocess.run(
        [str(stage1), "check", "compiler/kerbc_main.krb", "--emit-c", str(c1)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r1.returncode == 0, r1.stderr
    assert "[VERIFIED]" in r1.stdout

    r2 = subprocess.run(
        [str(stage2), "check", "compiler/kerbc_main.krb", "--emit-c", str(c2)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r2.returncode == 0, r2.stderr
    assert "[VERIFIED]" in r2.stdout

    h1 = hashlib.sha256(c1.read_bytes()).hexdigest()
    h2 = hashlib.sha256(c2.read_bytes()).hexdigest()
    assert h1 == h2


def test_stage2_runtime_dependencies_and_version(tmp_path):
    _, stage2 = _ensure_stage_binaries(tmp_path)
    ver = subprocess.run(
        [str(stage2), "--version"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert ver.returncode == 0, ver.stderr
    assert ver.stdout.strip() == "kerbc 2.5.0"

    ldd = subprocess.run(["ldd", str(stage2)], capture_output=True, text=True, timeout=30)
    assert ldd.returncode == 0, ldd.stderr
    lower = ldd.stdout.lower()
    assert "libc.so" in lower
    assert "python" not in lower
    assert "libz3" not in lower
    assert "angr" not in lower


@pytest.mark.parametrize(
    "example",
    [
        "linear_layer.krb",
        "safe_file_tool.krb",
        "tiny_mlp.krb",
        "agent_patch_tool.krb",
        "sandboxed_agent.krb",
        "multi_layer_mlp.krb",
        "retry_agent.krb",
        "verified_ledger.krb",
        "kv_cache_step.krb",
        "cli_tool.krb",
        "multi_head_attention.krb",
        "mini_lexer.krb",
        "spec_equivalence.krb",
    ],
)
def test_stage2_check_valid_examples(tmp_path, example):
    _, stage2 = _ensure_stage_binaries(tmp_path)
    res = subprocess.run(
        [str(stage2), "check", f"examples/{example}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stderr
    assert "[VERIFIED]" in res.stdout


def test_stage2_build_and_run_parity_examples(tmp_path):
    _, stage2 = _ensure_stage_binaries(tmp_path)

    def build(example: str, name: str) -> Path:
        out = tmp_path / name
        res = subprocess.run(
            [str(stage2), "build", str(ROOT / "examples" / example), "-o", str(out)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert res.returncode == 0, f"{example}: {res.stderr}"
        assert "[VERIFIED]" in res.stdout
        assert out.is_file()
        return out

    # 1. safe_file_tool
    safe_dir = tmp_path / "run_safe"
    safe_dir.mkdir()
    b_safe = build("safe_file_tool.krb", "safe_file_tool")
    r_safe = subprocess.run([str(b_safe)], cwd=safe_dir, capture_output=True, text=True, timeout=30)
    assert r_safe.returncode == 0, r_safe.stderr
    assert (safe_dir / "hello.txt").read_text(encoding="utf-8") == "verified by kerb"

    # 2. tiny_mlp
    mlp_dir = tmp_path / "run_tiny_mlp"
    mlp_dir.mkdir()
    dummy_gen = _load_script("gen_dummy_weights.py")
    dummy_gen.write_weights(mlp_dir / "dummy_weights.bin")
    b_mlp = build("tiny_mlp.krb", "tiny_mlp")
    r_mlp = subprocess.run([str(b_mlp)], cwd=mlp_dir, capture_output=True, text=True, timeout=30)
    assert r_mlp.returncode == 0, r_mlp.stderr
    vals = _parse_floats(r_mlp.stdout)
    expected_mlp = [v for row in dummy_gen.reference_output() for v in row]
    assert len(vals) == len(expected_mlp)
    for got, exp in zip(vals, expected_mlp):
        assert abs(got - exp) < 1e-5

    # 3. agent_patch_tool
    patch_dir = tmp_path / "run_patch"
    patch_dir.mkdir()
    (patch_dir / "input.txt").write_text("patch content\n", encoding="utf-8")
    b_patch = build("agent_patch_tool.krb", "agent_patch_tool")
    r_patch = subprocess.run([str(b_patch)], cwd=patch_dir, capture_output=True, text=True, timeout=30)
    assert r_patch.returncode == 0, r_patch.stderr
    assert "agent tool ok" in r_patch.stdout
    assert (patch_dir / "patched.txt").read_text(encoding="utf-8") == "patch content\n"

    # 4. sandboxed_agent
    sb_dir = tmp_path / "run_sandbox"
    (sb_dir / "workspace").mkdir(parents=True)
    b_sb = build("sandboxed_agent.krb", "sandboxed_agent")
    r_sb = subprocess.run([str(b_sb)], cwd=sb_dir, capture_output=True, text=True, timeout=30)
    assert r_sb.returncode == 0, r_sb.stderr
    assert "sandbox ok" in r_sb.stdout
    assert (sb_dir / "workspace" / "out.txt").read_text(encoding="utf-8") == "sandboxed hello"

    # 5. multi_layer_mlp
    ml_dir = tmp_path / "run_ml_mlp"
    ml_dir.mkdir()
    x_mat = [[0.5, -1.0, 1.5, 0.25], [1.0, 0.5, -0.5, 2.0]]
    w_mats = [
        [
            [0.2, -0.3, 0.5, 0.1],
            [0.4, 0.6, -0.2, 0.3],
            [-0.5, 0.1, 0.7, -0.4],
            [0.3, -0.2, 0.4, 0.8],
        ],
        [
            [0.1, 0.5, -0.2, 0.4],
            [-0.3, 0.2, 0.6, -0.1],
            [0.4, -0.5, 0.3, 0.2],
            [0.2, 0.3, -0.4, 0.5],
        ],
        [
            [0.6, -0.2, 0.1, 0.3],
            [0.2, 0.4, -0.5, 0.1],
            [-0.1, 0.3, 0.5, -0.2],
            [0.4, -0.1, 0.2, 0.6],
        ],
    ]
    flat = [v for row in x_mat for v in row]
    for wm in w_mats:
        flat.extend(v for row in wm for v in row)
    (ml_dir / "mlp_weights.bin").write_bytes(struct.pack(f"<{len(flat)}f", *flat))
    h = [list(row) for row in x_mat]
    for wm in w_mats:
        h = [
            [max(0.0, sum(h[i][k] * wm[k][j] for k in range(4))) for j in range(4)]
            for i in range(2)
        ]
    ref_ml = []
    for row in h:
        peak = max(row)
        exps = [math.exp(v - peak) for v in row]
        s = sum(exps)
        ref_ml.extend(e / s for e in exps)
    b_ml = build("multi_layer_mlp.krb", "multi_layer_mlp")
    r_ml = subprocess.run([str(b_ml)], cwd=ml_dir, capture_output=True, text=True, timeout=30)
    assert r_ml.returncode == 0, r_ml.stderr
    vals_ml = _parse_floats(r_ml.stdout)
    assert len(vals_ml) == len(ref_ml)
    for got, exp in zip(vals_ml, ref_ml):
        assert abs(got - exp) < 1e-5

    # 6. retry_agent
    ret_dir = tmp_path / "run_retry"
    (ret_dir / "workspace").mkdir(parents=True)
    b_ret = build("retry_agent.krb", "retry_agent")
    r_ret = subprocess.run([str(b_ret)], cwd=ret_dir, capture_output=True, text=True, timeout=30)
    assert r_ret.returncode == 0, r_ret.stderr
    assert "retry write ok" in r_ret.stdout
    assert (ret_dir / "workspace" / "retry_out.txt").read_text(encoding="utf-8") == "retried ok"

    # 7. verified_ledger
    b_led = build("verified_ledger.krb", "verified_ledger")
    r_led = subprocess.run([str(b_led)], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert r_led.returncode == 0, r_led.stderr
    assert "ledger verified" in r_led.stdout

    # 8. kv_cache_step
    b_kv = build("kv_cache_step.krb", "kv_cache_step")
    r_kv = subprocess.run([str(b_kv)], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert r_kv.returncode == 0, r_kv.stderr
    assert "kv cache verified" in r_kv.stdout

    # 9. cli_tool
    b_cli = build("cli_tool.krb", "cli_tool")
    env = dict(os.environ)
    env["KERB_MODE"] = "prod"
    r_cli1 = subprocess.run([str(b_cli), "hello"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert r_cli1.returncode == 0, r_cli1.stderr
    assert r_cli1.stdout.strip() == "total=10 arg=hello mode=prod"
    env.pop("KERB_MODE", None)
    r_cli2 = subprocess.run([str(b_cli)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert r_cli2.returncode == 0, r_cli2.stderr
    assert r_cli2.stdout.strip() == "total=5 arg=none mode=fallback"

    # 10. multi_head_attention
    mha_dir = tmp_path / "run_mha"
    mha_dir.mkdir()
    mha_gen = _load_script("gen_mha_weights.py")
    mha_gen.write_weights(mha_dir / "mha_weights.bin")
    b_mha = build("multi_head_attention.krb", "multi_head_attention")
    r_mha = subprocess.run([str(b_mha)], cwd=mha_dir, capture_output=True, text=True, timeout=30)
    assert r_mha.returncode == 0, r_mha.stderr
    vals_mha = _parse_floats(r_mha.stdout)
    ref_mha = [v for b in mha_gen.reference_output() for h in b for row in h for v in row]
    assert len(vals_mha) == len(ref_mha)
    for got, exp in zip(vals_mha, ref_mha):
        assert abs(got - exp) < 1e-5

    # 11. mini_lexer
    b_lex = build("mini_lexer.krb", "mini_lexer")
    r_lex = subprocess.run([str(b_lex), "let mut x = 10"], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert r_lex.returncode == 0, r_lex.stderr
    assert r_lex.stdout == "count=5\n0:let\n1:mut\n2:x\n3:=\n4:10\n"


def test_stage2_negative_parity_json_freeze_and_stage6_reject(tmp_path):
    _, stage2 = _ensure_stage_binaries(tmp_path)

    # 1. broken_shape.krb -> Stage 3 JSON failure, no binary
    broken_bin = tmp_path / "broken_bin"
    r_brk = subprocess.run(
        [str(stage2), "build", "--json", "examples/broken_shape.krb", "-o", str(broken_bin)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r_brk.returncode == 1
    p_brk = json.loads(r_brk.stdout)
    assert p_brk["status"] == "failed"
    assert p_brk["stage"] == 3
    assert not broken_bin.exists()

    # 2. Out-of-bounds Slice<int> -> Stage 3 failure, no C or binary
    oob_src = tmp_path / "oob.krb"
    oob_src.write_text(
        "fn bad_idx(s Slice<int>, i int) int requires i >= 0 { return s[i] }\n"
        "fn main() int { return 0 }\n",
        encoding="utf-8",
    )
    oob_bin = tmp_path / "oob_bin"
    r_oob = subprocess.run(
        [str(stage2), "build", "--json", str(oob_src), "-o", str(oob_bin)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r_oob.returncode == 1
    p_oob = json.loads(r_oob.stdout)
    assert p_oob["stage"] == 3
    assert not oob_bin.exists()

    # 3. Non-terminating while loop -> Stage 3 failure, no C or binary
    loop_src = tmp_path / "bad_loop.krb"
    loop_src.write_text(
        "fn bad_loop(n int) int requires n > 0 {\n"
        "    let mut i = 0\n"
        "    while i < n invariant i >= 0 decreases n - i {\n"
        "        i = i\n"
        "    }\n"
        "    return i\n"
        "}\n"
        "fn main() int { return 0 }\n",
        encoding="utf-8",
    )
    loop_bin = tmp_path / "loop_bin"
    r_loop = subprocess.run(
        [str(stage2), "build", "--json", str(loop_src), "-o", str(loop_bin)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r_loop.returncode == 1
    p_loop = json.loads(r_loop.stdout)
    assert p_loop["stage"] == 3
    assert not loop_bin.exists()

    # 4. Unguarded arg_at(i) -> Stage 3 failure
    arg_src = tmp_path / "bad_arg.krb"
    arg_src.write_text(
        "fn pick(i int) str requires i >= 0 { return arg_at(i) }\n"
        "fn main() int { return 0 }\n",
        encoding="utf-8",
    )
    arg_bin = tmp_path / "arg_bin"
    r_arg = subprocess.run(
        [str(stage2), "build", "--json", str(arg_src), "-o", str(arg_bin)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r_arg.returncode == 1
    p_arg = json.loads(r_arg.stdout)
    assert p_arg["stage"] == 3
    assert not arg_bin.exists()

    # 5. Same-length string predicate aliasing (safe.txt vs ../a.txt) -> Stage 3 failure
    alias_src = tmp_path / "alias.krb"
    alias_src.write_text(
        "fn need_safe(root str, target str) bool requires path_safe(root, target) { return true }\n"
        'fn main() int {\n'
        '    if path_safe("ws", "safe.txt") {\n'
        '        if need_safe("ws", "../a.txt") { return 0 }\n'
        "    }\n"
        "    return 1\n"
        "}\n",
        encoding="utf-8",
    )
    alias_bin = tmp_path / "alias_bin"
    r_alias = subprocess.run(
        [str(stage2), "build", "--json", str(alias_src), "-o", str(alias_bin)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r_alias.returncode == 1
    p_alias = json.loads(r_alias.stdout)
    assert p_alias["stage"] == 3
    assert not alias_bin.exists()

    # 6. Circular import -> Stage 1 failure
    c1 = tmp_path / "ca.krb"
    c2 = tmp_path / "cb.krb"
    c1.write_text('import "cb.krb"\nfn main() int { return 0 }\n', encoding="utf-8")
    c2.write_text('import "ca.krb"\nfn helper() int { return 1 }\n', encoding="utf-8")
    r_circ = subprocess.run(
        [str(stage2), "check", "--json", str(c1)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r_circ.returncode == 1
    p_circ = json.loads(r_circ.stdout)
    assert p_circ["stage"] == 1

    # 7. --freeze-contracts rejects weakened contract -> Stage 1 failure
    ref = tmp_path / "ref.krb"
    chg = tmp_path / "chg.krb"
    ref.write_text("fn g(x int) int requires x > 0 ensures result > 0 { return x }\n", encoding="utf-8")
    chg.write_text("fn g(x int) int requires x > 0 ensures result >= 0 { return x }\n", encoding="utf-8")
    r_frz = subprocess.run(
        [str(stage2), "check", "--json", "--freeze-contracts", str(ref), str(chg)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r_frz.returncode == 1
    p_frz = json.loads(r_frz.stdout)
    assert p_frz["stage"] == 1

    # 8. External Stage 6 verify_binary deletes a deliberately contract-violating ELF
    cc = shutil.which("cc")
    assert cc is not None
    spec_src = tmp_path / "bad_s6.krb"
    spec_src.write_text(
        "fn f(x int) int requires x >= 0 && x <= 100 ensures result == x + 1 { return x + 1 }\n"
        "fn main() int { return 0 }\n",
        encoding="utf-8",
    )
    bad_c = tmp_path / "bad_s6.c"
    bad_c.write_text(
        "#include <stdint.h>\n"
        "int64_t f(int64_t x) { return x; }\n"
        "int main(void) { return (int)f(0); }\n",
        encoding="utf-8",
    )
    bad_elf = tmp_path / "bad_s6_elf"
    rc_cc = subprocess.run(
        [cc, "-std=c99", "-O1", "-fno-unroll-loops", "-Wall", "-Werror", str(bad_c), "-o", str(bad_elf)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert rc_cc.returncode == 0, rc_cc.stderr
    assert bad_elf.is_file()
    r_s6 = subprocess.run(
        [sys.executable, "-m", "src.verify_binary", str(bad_elf), str(spec_src)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r_s6.returncode == 1
    assert not bad_elf.exists()


def test_stage2_dual_solver_parity_and_fail_closed(tmp_path):
    _, stage2 = _ensure_stage_binaries(tmp_path)

    # 1. Valid complex 4D attention program passes under --dual-solver --json
    ok = subprocess.run(
        [str(stage2), "check", "--dual-solver", "--json", "examples/multi_head_attention.krb"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert ok.returncode == 0, ok.stderr
    p_ok = json.loads(ok.stdout)
    assert p_ok["status"] == "verified"
    assert p_ok["stage"] == 3
    assert p_ok["solvers"] == ["z3", "cvc5"]

    # 2. Broken shape fails Stage 3 under --dual-solver --json with solvers listed
    bad_bin = tmp_path / "broken_dual_bin"
    bad = subprocess.run(
        [str(stage2), "build", "--dual-solver", "--json", "examples/broken_shape.krb", "-o", str(bad_bin)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert bad.returncode == 1
    p_bad = json.loads(bad.stdout)
    assert p_bad["status"] == "failed"
    assert p_bad["stage"] == 3
    assert p_bad["solvers"] == ["z3", "cvc5"]
    assert not bad_bin.exists()

    # 3. Missing cvc5 fails closed cleanly (never silently falls back to z3)
    env_missing = dict(os.environ)
    env_missing["KERB_CVC5"] = str(tmp_path / "missing_cvc5")
    missing_bin = tmp_path / "missing_cvc5_bin"
    miss = subprocess.run(
        [str(stage2), "build", "--dual-solver", "--allow-tool-overrides", "--json", "examples/linear_layer.krb", "-o", str(missing_bin)],
        cwd=ROOT,
        env=env_missing,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert miss.returncode == 1
    p_miss = json.loads(miss.stdout)
    assert p_miss["status"] == "failed"
    assert p_miss["stage"] == 3
    assert p_miss["solvers"] == ["z3", "cvc5"]
    assert "cvc5" in p_miss["error"]
    assert not missing_bin.exists()

    # 4. Disagreement between z3 and cvc5 fails closed (one says unsat, other says sat)
    fake_cvc5 = tmp_path / "fake_cvc5.sh"
    fake_cvc5.write_text(
        '#!/usr/bin/env bash\n'
        'if [ "$1" = "--version" ]; then echo "cvc5 fake"; exit 0; fi\n'
        'last="${@: -1}"\n'
        'if grep -q "(assert true)" "$last" 2>/dev/null; then echo "sat"; exit 0; fi\n'
        'if grep -q "(assert false)" "$last" 2>/dev/null; then echo "unsat"; exit 0; fi\n'
        'echo "\\"OBL_0\\""\n'
        'echo "sat"\n',
        encoding="utf-8",
    )
    fake_cvc5.chmod(0o755)
    env_disagree = dict(os.environ)
    env_disagree["KERB_CVC5"] = str(fake_cvc5)
    dis_bin = tmp_path / "disagree_bin"
    dis = subprocess.run(
        [str(stage2), "build", "--dual-solver", "--allow-tool-overrides", "--json", "examples/linear_layer.krb", "-o", str(dis_bin)],
        cwd=ROOT,
        env=env_disagree,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert dis.returncode == 1
    p_dis = json.loads(dis.stdout)
    assert p_dis["status"] == "failed"
    assert p_dis["stage"] == 3
    assert p_dis["solvers"] == ["z3", "cvc5"]
    assert "disagreement" in p_dis["error"]
    assert not dis_bin.exists()

