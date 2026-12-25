import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.codegen_c import generate_c
from src.parser import ParseError, parse
from src.typecheck import TypeCheckError, typecheck
from src.verifier import VerificationError, verify
from src.verify_binary import BinaryVerificationError, confirm_binary
from src.backend import compile_c

ROOT = Path(__file__).resolve().parent.parent
STAGE2_BIN = ROOT / "build" / "kerbc-stage2"


def _compilers() -> list[tuple[str, list[str]]]:
    cmds = [("python", [sys.executable, str(ROOT / "kerbc.py")])]
    if STAGE2_BIN.is_file():
        cmds.append(("native", [str(STAGE2_BIN)]))
    return cmds


@pytest.mark.parametrize(
    "name,source,expected_substr",
    [
        (
            "impure_print",
            'spec fn s(x int) int { print("hi")\n return x }\nfn main() int { return 0 }\n',
            "expression statement is not permitted in spec fn",
        ),
        (
            "impure_io_in_return",
            'spec fn s(p str) ToolResult<str> { return fs_read(p) }\nfn main() int { return 0 }\n',
            "impure or runtime call 'fs_read' in spec fn body",
        ),
        (
            "runtime_fn_call",
            "fn rt(x int) int { return x + 1 }\n"
            "spec fn s(x int) int { return rt(x) }\n"
            "fn main() int { return 0 }\n",
            "impure or runtime call 'rt' in spec fn body",
        ),
        (
            "let_mut_in_spec",
            "spec fn s(x int) int { let mut y = x\n return y }\nfn main() int { return 0 }\n",
            "'let mut' is not permitted in spec fn",
        ),
        (
            "while_in_spec",
            "spec fn s(n int) int {\n"
            "    while n > 0 invariant n >= 0 decreases n { return n }\n"
            "    return 0\n"
            "}\nfn main() int { return 0 }\n",
            "'while' loop is not permitted in spec fn",
        ),
        (
            "match_in_spec",
            "spec fn s(r ToolResult<int>) int {\n"
            "    match r { ok(v) => { return v } err(e) => { return 0 } }\n"
            "}\nfn main() int { return 0 }\n",
            "'match' statement is not permitted in spec fn",
        ),
        (
            "slice_index_in_spec",
            "spec fn s(a Slice<int>) int { return a[0] }\nfn main() int { return 0 }\n",
            "slice indexing is not permitted in spec fn",
        ),
        (
            "direct_recursion",
            "spec fn s(x int) int { if x <= 0 { return 0 }\n return s(x - 1) }\nfn main() int { return 0 }\n",
            "recursive spec fn",
        ),
        (
            "mutual_recursion",
            "spec fn a(x int) int { if x <= 0 { return 0 }\n return b(x - 1) }\n"
            "spec fn b(x int) int { return a(x) }\n"
            "fn main() int { return 0 }\n",
            "recursive spec fn",
        ),
        (
            "call_from_runtime",
            "spec fn s(x int) int { return x + 1 }\n"
            "fn main() int { return s(1) }\n",
            "cannot call spec fn 's' from runtime executable code",
        ),
    ],
)
def test_spec_fn_stage2_rejections_py_and_native(tmp_path, name, source, expected_substr):
    prog = parse(source, filename=f"{name}.krb")
    with pytest.raises(TypeCheckError) as exc:
        typecheck(prog)
    assert expected_substr in str(exc.value)

    src_file = tmp_path / f"{name}.krb"
    src_file.write_text(source, encoding="utf-8")
    for label, cmd in _compilers():
        res = subprocess.run(
            [*cmd, "check", "--json", str(src_file)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res.returncode == 1, f"{label} unexpectedly accepted {name}"
        payload = json.loads(res.stdout)
        assert payload["stage"] == 2, f"{label} unexpected stage for {name}: {payload}"
        assert expected_substr in payload["error"], f"{label} mismatch: {payload['error']}"


def test_spec_fn_main_rejected(tmp_path):
    source = "spec fn main() int { return 0 }\n"
    with pytest.raises(ParseError):
        parse(source, filename="spec_main.krb")
    src_file = tmp_path / "spec_main.krb"
    src_file.write_text(source, encoding="utf-8")
    for label, cmd in _compilers():
        res = subprocess.run([*cmd, "check", str(src_file)], cwd=ROOT, capture_output=True, text=True, timeout=60)
        assert res.returncode == 1, f"{label} accepted spec fn main"


def test_spec_fn_struct_let_and_erasure(tmp_path):
    source = (
        "struct Pair { a int\n b int }\n"
        "spec fn make_sum_spec(x int, y int) int {\n"
        "    let p = Pair { a: x, b: y }\n"
        "    if p.a >= p.b { return p.a - p.b }\n"
        "    return p.b - p.a\n"
        "}\n"
        "fn gap(x int, y int) int\n"
        "    requires x >= -1000 && x <= 1000 && y >= -1000 && y <= 1000\n"
        "    ensures result == make_sum_spec(x, y)\n"
        "{\n"
        "    let d = x - y\n"
        "    if d < 0 { return -d }\n"
        "    return d\n"
        "}\n"
        "fn main() int { return gap(3, 8) - 5 }\n"
    )
    prog = parse(source, filename="spec_struct.krb")
    typecheck(prog)
    verify(prog, dual_solver=True)
    c_code = generate_c(prog)
    assert "make_sum_spec" not in c_code

    src_file = tmp_path / "spec_struct.krb"
    src_file.write_text(source, encoding="utf-8")
    for label, cmd in _compilers():
        out_bin = tmp_path / f"spec_struct_{label}"
        res = subprocess.run(
            [*cmd, "build", "--dual-solver", str(src_file), "-o", str(out_bin)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert res.returncode == 0, f"{label} failed: {res.stdout}\n{res.stderr}"
        run_r = subprocess.run([str(out_bin)], capture_output=True, timeout=30)
        assert run_r.returncode == 0


def test_spec_fn_freeze_contracts_all_mutations(tmp_path):
    ref_src = (
        "spec fn my_spec(x int, y int) int { return (x + y) * 2 }\n"
        "fn f(x int, y int) int\n"
        "    requires x >= 0 && x <= 100 && y >= 0 && y <= 100\n"
        "    ensures result == my_spec(x, y)\n"
        "{ return x * 2 + y * 2 }\n"
        "fn main() int { return f(1, 2) }\n"
    )
    ref_file = tmp_path / "ref.krb"
    ref_file.write_text(ref_src, encoding="utf-8")

    variants = {
        "assoc_change": ref_src.replace("(x + y) * 2", "x + y * 2").replace("x * 2 + y * 2", "x + y * 2"),
        "param_rename": ref_src.replace(
            "spec fn my_spec(x int, y int) int { return (x + y) * 2 }",
            "spec fn my_spec(x int, z int) int { return (x + z) * 2 }",
        ),
        "missing_spec": "fn f(x int, y int) int { return 0 }\nfn main() int { return 0 }\n",
        "demoted_to_fn": ref_src.replace("spec fn my_spec", "fn my_spec").replace("ensures result == my_spec(x, y)", "ensures result >= 0"),
    }

    for vname, vsrc in variants.items():
        vf = tmp_path / f"{vname}.krb"
        vf.write_text(vsrc, encoding="utf-8")
        for label, cmd in _compilers():
            res = subprocess.run(
                [*cmd, "check", "--json", "--freeze-contracts", str(ref_file), str(vf)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert res.returncode == 1, f"{label} missed freeze violation {vname}"
            payload = json.loads(res.stdout)
            assert payload["stage"] == 1, f"{label} wrong stage for {vname}: {payload}"


def test_spec_fn_failing_json_diag_native(tmp_path):
    bad = tmp_path / "bad_spec.krb"
    bad.write_text(
        "spec fn double_spec(x int) int { return x + x }\n"
        "fn bad_double(x int) int requires x >= 0 && x <= 100 ensures result == double_spec(x) { return x + 1 }\n"
        "fn main() int { return 0 }\n",
        encoding="utf-8",
    )
    for label, cmd in _compilers():
        res = subprocess.run(
            [*cmd, "check", "--dual-solver", "--json", str(bad)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res.returncode == 1, f"{label} accepted bad_spec"
        payload = json.loads(res.stdout)
        assert payload["status"] == "failed"
        assert payload["stage"] == 3
        assert payload["solvers"] == ["z3", "cvc5"]
        assert payload["function"] == "bad_double"
        assert payload["counter_example"] is not None
