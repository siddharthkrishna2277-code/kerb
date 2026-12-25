import argparse
import dataclasses
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from src.codegen_c import generate_c
from src.lexer import LexError
from src.parser import ParseError, parse_file
from src.pkg import PackageError, pkg_init, pkg_install, pkg_list, pkg_verify
from src.typecheck import TypeCheckError, typecheck
from src.verifier import VerificationError, expr_to_string, verify

VERSION = "2.6.0"

_PIPELINE_ERRORS = (LexError, ParseError, PackageError, TypeCheckError, VerificationError, OSError)


class FreezeContractsError(Exception):
    def __init__(self, function: str, violated_contract: str, message: str):
        super().__init__(message)
        self.function = function
        self.violated_contract = violated_contract


def _normalize(value):
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return (
            type(value).__name__,
            tuple(
                _normalize(getattr(value, field.name))
                for field in dataclasses.fields(value)
                if field.name != "span"
            ),
        )
    if isinstance(value, tuple):
        return tuple(_normalize(item) for item in value)
    return value


def _check_freeze(ref_program, program) -> None:
    target_structs = {s.name: s for s in program.structs}
    for ref_struct in ref_program.structs:
        t_struct = target_structs.get(ref_struct.name)
        if t_struct is None:
            raise FreezeContractsError(
                ref_struct.name,
                f"struct {ref_struct.name} missing",
                f"contract freeze violation: struct '{ref_struct.name}' from the reference file is missing",
            )
        ref_fields = [(f.name, _normalize(f.type)) for f in ref_struct.fields]
        t_fields = [(f.name, _normalize(f.type)) for f in t_struct.fields]
        if ref_fields != t_fields:
            raise FreezeContractsError(
                ref_struct.name,
                f"struct {ref_struct.name} modified",
                f"contract freeze violation: struct '{ref_struct.name}' fields were modified",
            )
    by_name = {function.name: function for function in program.functions}
    for ref_function in ref_program.functions:
        target = by_name.get(ref_function.name)
        if target is None:
            kind_lbl = "spec fn" if ref_function.is_spec else "function"
            raise FreezeContractsError(
                ref_function.name,
                f"{ref_function.name} missing",
                f"contract freeze violation: {kind_lbl} '{ref_function.name}' from the reference file is missing",
            )
        if ref_function.is_spec != target.is_spec:
            raise FreezeContractsError(
                ref_function.name,
                f"spec fn {ref_function.name} modified",
                f"contract freeze violation: '{ref_function.name}' spec/runtime modifier was modified",
            )
        if ref_function.is_spec:
            if (
                _normalize(ref_function.params) != _normalize(target.params)
                or _normalize(ref_function.return_type) != _normalize(target.return_type)
                or _normalize(ref_function.body) != _normalize(target.body)
            ):
                raise FreezeContractsError(
                    ref_function.name,
                    f"spec fn {ref_function.name} modified",
                    f"contract freeze violation: spec fn '{ref_function.name}' signature or body was modified",
                )
            continue
        for kind in ("requires", "ensures"):
            ref_clauses = [c for c in ref_function.contracts if c.kind == kind]
            target_exprs = [c.expr for c in target.contracts if c.kind == kind]
            ref_norm = [_normalize(c.expr) for c in ref_clauses]
            target_norm = [_normalize(expr) for expr in target_exprs]
            if ref_norm != target_norm:
                removed = [
                    clause.expr
                    for clause, norm in zip(ref_clauses, ref_norm)
                    if norm not in target_norm
                ]
                added = [
                    expr
                    for expr, norm in zip(target_exprs, target_norm)
                    if norm not in ref_norm
                ]
                if removed:
                    shown = expr_to_string(removed[0])
                    msg = (
                        f"contract freeze violation: function '{ref_function.name}' {kind} clause "
                        f"'{shown}' was removed or modified"
                    )
                elif added:
                    shown = expr_to_string(added[0])
                    msg = (
                        f"contract freeze violation: function '{ref_function.name}' added {kind} clause "
                        f"'{shown}'"
                    )
                else:
                    shown = expr_to_string(ref_clauses[0].expr) if ref_clauses else expr_to_string(target_exprs[0])
                    msg = (
                        f"contract freeze violation: function '{ref_function.name}' {kind} clauses "
                        f"were reordered or modified"
                    )
                raise FreezeContractsError(ref_function.name, f"{kind} {shown}", msg)


def _load_verified(
    path,
    freeze_ref=None,
    dual_solver: bool = False,
    allow_tool_overrides: bool = False,
    sandbox: bool = False,
):
    program = parse_file(path)
    if freeze_ref is not None:
        _check_freeze(parse_file(freeze_ref), program)
    typecheck(program, sandbox=sandbox)
    verify(
        program,
        dual_solver=dual_solver,
        allow_tool_overrides=allow_tool_overrides,
        sandbox=sandbox,
    )
    return program


def _build_tentative(program, tentative: Path) -> None:
    from src.backend import compile_c
    from src.verify_binary import confirm_binary

    generated = tentative.with_suffix(".c")
    generated.write_text(generate_c(program), encoding="utf-8")
    compile_c(generated, tentative)
    confirm_binary(tentative, program)


def _pipeline_errors():
    from src.backend import BackendError
    from src.verify_binary import BinaryVerificationError

    return _PIPELINE_ERRORS + (BackendError, BinaryVerificationError)


def _remove_output(output: str) -> None:
    path = Path(output)
    if path.is_file() or path.is_symlink():
        path.unlink(missing_ok=True)


def _error_fields(error):
    from src.backend import BackendError
    from src.verify_binary import BinaryVerificationError

    if isinstance(error, (LexError, ParseError)):
        return 1, error.span.line, None, None, None
    if isinstance(error, PackageError):
        return 1, None, error.package, str(error), None
    if isinstance(error, FreezeContractsError):
        return 1, None, error.function, error.violated_contract, None
    if isinstance(error, TypeCheckError):
        return 2, error.span.line, None, None, None
    if isinstance(error, VerificationError):
        counter = error.counterexample if error.counterexample and not error.timed_out else None
        return 3, error.span.line, error.function, error.description, counter
    if isinstance(error, BackendError):
        return 5, None, None, None, None
    if isinstance(error, BinaryVerificationError):
        return 6, None, error.function, error.detail, None
    return 1, None, None, None, None


def _json_result(
    status,
    stage,
    file,
    line=None,
    function=None,
    violated=None,
    counter=None,
    binary_path=None,
    error=None,
    dual_solver=False,
):
    payload = {
        "status": status,
        "stage": stage,
        "file": file,
        "line": line,
        "function": function,
        "violated_contract": violated,
        "counter_example": counter,
        "binary_path": binary_path,
        "error": error,
        "solvers": ["z3", "cvc5"] if dual_solver else ["z3"],
    }
    print(json.dumps(payload))


def _report_failure(args, file, error) -> int:
    if getattr(args, "json", False):
        stage, line, function, violated, counter = _error_fields(error)
        _json_result(
            "failed",
            stage,
            file,
            line,
            function,
            violated,
            counter,
            None,
            str(error),
            dual_solver=getattr(args, "dual_solver", False),
        )
    else:
        print(error, file=sys.stderr)
    return 1


def cmd_check(args) -> int:
    dual = getattr(args, "dual_solver", False)
    allow_ov = getattr(args, "allow_tool_overrides", False)
    sandbox = getattr(args, "sandbox", False)
    try:
        _load_verified(
            args.file,
            args.freeze_contracts,
            dual_solver=dual,
            allow_tool_overrides=allow_ov,
            sandbox=sandbox,
        )
    except _PIPELINE_ERRORS + (FreezeContractsError,) as error:
        return _report_failure(args, args.file, error)
    if args.json:
        _json_result("verified", 3, args.file, dual_solver=dual)
    else:
        print(f"[VERIFIED] {args.file}")
    return 0


def cmd_build(args) -> int:
    dual = getattr(args, "dual_solver", False)
    allow_ov = getattr(args, "allow_tool_overrides", False)
    sandbox = getattr(args, "sandbox", False)
    try:
        program = _load_verified(
            args.file,
            args.freeze_contracts,
            dual_solver=dual,
            allow_tool_overrides=allow_ov,
            sandbox=sandbox,
        )
        with tempfile.TemporaryDirectory() as tmp:
            tentative = Path(tmp) / "binary"
            _build_tentative(program, tentative)
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(tentative), str(output))
    except _pipeline_errors() + (FreezeContractsError,) as error:
        _remove_output(args.output)
        return _report_failure(args, args.file, error)
    if args.json:
        _json_result("verified", 6, args.file, binary_path=args.output, dual_solver=dual)
    else:
        print(f"[VERIFIED] {args.output}")
    return 0


def cmd_run(args) -> int:
    dual = getattr(args, "dual_solver", False)
    allow_ov = getattr(args, "allow_tool_overrides", False)
    sandbox = getattr(args, "sandbox", False)
    try:
        program = _load_verified(
            args.file,
            args.freeze_contracts,
            dual_solver=dual,
            allow_tool_overrides=allow_ov,
            sandbox=sandbox,
        )
        with tempfile.TemporaryDirectory() as tmp:
            tentative = Path(tmp) / "binary"
            _build_tentative(program, tentative)
            result = subprocess.run([str(tentative)])
            return result.returncode
    except _pipeline_errors() + (FreezeContractsError,) as error:
        print(error, file=sys.stderr)
        return 1


def _pkg_json(status, cmd, packages=None, error=None, dual_solver=False, path=None):
    payload = {
        "status": status,
        "command": f"pkg {cmd}",
        "packages": [
            {
                "name": p.name,
                "version": p.version,
                "source": p.source,
                "entry": p.entry,
                "tree_sha256": p.tree_sha256,
                "contracts_sha256": p.contracts_sha256,
                "verified_by": p.verified_by,
            }
            for p in (packages or [])
        ],
        "path": path,
        "error": error,
        "solvers": ["z3", "cvc5"] if dual_solver else ["z3"],
    }
    print(json.dumps(payload))


def cmd_pkg_init(args) -> int:
    try:
        manifest_path = pkg_init(args.name, ".")
    except PackageError as error:
        if args.json:
            _pkg_json("failed", "init", error=str(error))
        else:
            print(error, file=sys.stderr)
        return 1
    if args.json:
        _pkg_json("ok", "init", path=str(manifest_path))
    else:
        print(f"[INIT] created {manifest_path} and src/main.krb")
    return 0


def cmd_pkg_install(args) -> int:
    dual = getattr(args, "dual_solver", False)
    allow_ov = getattr(args, "allow_tool_overrides", False)
    try:
        packages = pkg_install(".", dual_solver=dual, allow_tool_overrides=allow_ov)
    except _PIPELINE_ERRORS as error:
        if args.json:
            _pkg_json("failed", "install", error=str(error), dual_solver=dual)
        else:
            print(error, file=sys.stderr)
        return 1
    if args.json:
        _pkg_json("verified", "install", packages=packages, dual_solver=dual)
    else:
        print(f"[LOCKED] {len(packages)} package(s) verified and written to kerb.lock")
    return 0


def cmd_pkg_verify(args) -> int:
    dual = getattr(args, "dual_solver", False)
    allow_ov = getattr(args, "allow_tool_overrides", False)
    try:
        packages = pkg_verify(".", dual_solver=dual, allow_tool_overrides=allow_ov)
    except _PIPELINE_ERRORS as error:
        if args.json:
            _pkg_json("failed", "verify", error=str(error), dual_solver=dual)
        else:
            print(error, file=sys.stderr)
        return 1
    if args.json:
        _pkg_json("verified", "verify", packages=packages, dual_solver=dual)
    else:
        print(f"[VERIFIED] {len(packages)} locked package(s)")
    return 0


def cmd_pkg_list(args) -> int:
    try:
        packages = pkg_list(".")
    except PackageError as error:
        if args.json:
            _pkg_json("failed", "list", error=str(error))
        else:
            print(error, file=sys.stderr)
        return 1
    if args.json:
        _pkg_json("ok", "list", packages=packages)
    else:
        for p in packages:
            print(f"{p.name} {p.version} ({p.source}) tree={p.tree_sha256} contracts={p.contracts_sha256}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="kerbc")
    parser.add_argument("--version", action="version", version=f"kerbc {VERSION}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    check_parser = subparsers.add_parser("check", help="parse, typecheck, and Z3-verify a .krb file")
    check_parser.add_argument("file")
    check_parser.add_argument("--json", action="store_true", help="emit a single JSON result object")
    check_parser.add_argument("--dual-solver", action="store_true", help="require consensus between z3 and cvc5 in Stage 3")
    check_parser.add_argument("--allow-tool-overrides", action="store_true", help="allow KERB_PYTHON/KERB_Z3/KERB_CVC5/KERB_HOME env overrides")
    check_parser.add_argument("--freeze-contracts", metavar="REF", help="abort if any contract from REF was removed or modified")
    check_parser.add_argument("--sandbox", action="store_true", help="enforce compulsory path_safe/cmd_allowed/argv_allowed guards and recursive decreases")
    check_parser.set_defaults(func=cmd_check)

    build_parser = subparsers.add_parser(
        "build", help="verify (Stages 1-3), generate C99, compile, and angr-confirm (Stage 6)"
    )
    build_parser.add_argument("file")
    build_parser.add_argument("-o", "--output", required=True)
    build_parser.add_argument("--json", action="store_true", help="emit a single JSON result object")
    build_parser.add_argument("--dual-solver", action="store_true", help="require consensus between z3 and cvc5 in Stage 3")
    build_parser.add_argument("--allow-tool-overrides", action="store_true", help="allow KERB_PYTHON/KERB_Z3/KERB_CVC5/KERB_HOME env overrides")
    build_parser.add_argument("--freeze-contracts", metavar="REF", help="abort if any contract from REF was removed or modified")
    build_parser.add_argument("--sandbox", action="store_true", help="enforce compulsory path_safe/cmd_allowed/argv_allowed guards and recursive decreases")
    build_parser.set_defaults(func=cmd_build)

    run_parser = subparsers.add_parser("run", help="build (Stages 1-6) and execute the verified binary")
    run_parser.add_argument("file")
    run_parser.add_argument("--dual-solver", action="store_true", help="require consensus between z3 and cvc5 in Stage 3")
    run_parser.add_argument("--allow-tool-overrides", action="store_true", help="allow KERB_PYTHON/KERB_Z3/KERB_CVC5/KERB_HOME env overrides")
    run_parser.add_argument("--freeze-contracts", metavar="REF", help="abort if any contract from REF was removed or modified")
    run_parser.add_argument("--sandbox", action="store_true", help="enforce compulsory path_safe/cmd_allowed/argv_allowed guards and recursive decreases")
    run_parser.set_defaults(func=cmd_run)

    pkg_parser = subparsers.add_parser("pkg", help="manage verified Kerb packages (kerb.toml / kerb.lock)")
    pkg_sub = pkg_parser.add_subparsers(dest="pkg_command", required=True)

    pi = pkg_sub.add_parser("init", help="scaffold kerb.toml and src/main.krb")
    pi.add_argument("name")
    pi.add_argument("--json", action="store_true")
    pi.set_defaults(func=cmd_pkg_init)

    pinst = pkg_sub.add_parser("install", help="resolve, verify (Stages 1-3), and lock dependencies")
    pinst.add_argument("--json", action="store_true")
    pinst.add_argument("--dual-solver", action="store_true")
    pinst.add_argument("--allow-tool-overrides", action="store_true")
    pinst.set_defaults(func=cmd_pkg_install)

    pv = pkg_sub.add_parser("verify", help="re-hash and re-verify all locked dependencies")
    pv.add_argument("--json", action="store_true")
    pv.add_argument("--dual-solver", action="store_true")
    pv.add_argument("--allow-tool-overrides", action="store_true")
    pv.set_defaults(func=cmd_pkg_verify)

    pl = pkg_sub.add_parser("list", help="list locked dependencies from kerb.lock")
    pl.add_argument("--json", action="store_true")
    pl.set_defaults(func=cmd_pkg_list)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
