import argparse
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

from src.cache import cache_clear, cache_status, resolve_cache_dir
from src.codegen_c import generate_c
from src.lexer import LexError
from src.parser import ParseError, parse_file
from src.pkg import PackageError, pkg_init, pkg_install, pkg_list, pkg_verify
from src.typecheck import TypeCheckError, typecheck
from src.verifier import SandboxPolicy, SandboxPolicyCmd, VerificationError, expr_to_string, verify

VERSION = "3.0.1"

_PIPELINE_ERRORS = (LexError, ParseError, PackageError, TypeCheckError, VerificationError, OSError)
_BAD_PROG_CHARS = set("/\\ \t\r\n\x00;&|$`<>()'\"")


class PolicyError(Exception):
    pass


def _check_str_list(raw, label: str, path, *, require_dash: bool = False) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(v, str) and v and "\x00" not in v for v in raw):
        raise PolicyError(f"[POLICY ERROR] {path}: '{label}' must be a list of non-empty strings")
    if require_dash and any(not v.startswith("-") for v in raw):
        raise PolicyError(f"[POLICY ERROR] {path}: every entry in '{label}' must start with '-'")
    return tuple(raw)


def _load_policy(path) -> SandboxPolicy:
    try:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise PolicyError(f"[POLICY ERROR] cannot parse sandbox policy '{path}': {error}") from error
    if not isinstance(data, dict) or not set(data.keys()).issubset({"sandbox"}):
        raise PolicyError(f"[POLICY ERROR] {path}: only top-level [sandbox] table is allowed")
    sb = data.get("sandbox")
    if not isinstance(sb, dict) or not set(sb.keys()).issubset({"allowed_roots", "allow_cmd"}):
        raise PolicyError(f"[POLICY ERROR] {path}: invalid [sandbox] keys (allowed: allowed_roots, allow_cmd)")
    raw_roots = _check_str_list(sb.get("allowed_roots"), "sandbox.allowed_roots", path)
    roots: list[str] = []
    for r in raw_roots:
        if not os.path.isabs(r):
            raise PolicyError(f"[POLICY ERROR] {path}: allowed_roots entry '{r}' must be an absolute path")
        roots.append(os.path.realpath(r))
    raw_cmds = sb.get("allow_cmd", [])
    if not isinstance(raw_cmds, list):
        raise PolicyError(f"[POLICY ERROR] {path}: 'sandbox.allow_cmd' must be an array of tables")
    allow_cmds: list[SandboxPolicyCmd] = []
    seen_progs: set[str] = set()
    for entry in raw_cmds:
        if not isinstance(entry, dict) or not set(entry.keys()).issubset(
            {"prog", "allowed_subcommands", "allowed_flags", "allow_path_args"}
        ):
            raise PolicyError(f"[POLICY ERROR] {path}: invalid [[sandbox.allow_cmd]] entry")
        prog = entry.get("prog")
        if not isinstance(prog, str) or not prog or any(ch in _BAD_PROG_CHARS for ch in prog) or ".." in prog:
            raise PolicyError(f"[POLICY ERROR] {path}: invalid prog name {prog!r} in [[sandbox.allow_cmd]]")
        if prog in seen_progs:
            raise PolicyError(f"[POLICY ERROR] {path}: duplicate prog '{prog}' in [[sandbox.allow_cmd]]")
        seen_progs.add(prog)
        subs = _check_str_list(entry.get("allowed_subcommands"), "allowed_subcommands", path)
        flags = _check_str_list(entry.get("allowed_flags"), "allowed_flags", path, require_dash=True)
        allow_path = entry.get("allow_path_args", False)
        if not isinstance(allow_path, bool):
            raise PolicyError(f"[POLICY ERROR] {path}: 'allow_path_args' must be a boolean")
        allow_cmds.append(SandboxPolicyCmd(prog, subs, flags, allow_path))
    if not roots and not allow_cmds:
        raise PolicyError(f"[POLICY ERROR] {path}: policy file has no allowlist entries")
    return SandboxPolicy(
        roots=tuple(roots),
        cmds=(),
        argvs=tuple(c.prog for c in allow_cmds),
        allow_cmds=tuple(allow_cmds),
    )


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
    policy_path=None,
    use_cache: bool = False,
    cache_stats: dict[str, int] | None = None,
    stage_timings: dict[str, float] | None = None,
    proof_timings: dict[str, float] | None = None,
    jobs: int = 1,
    mem_limit_mb: int = 0,
):
    def _mark(stage: str, t0: float) -> None:
        if stage_timings is not None:
            stage_timings[stage] = stage_timings.get(stage, 0.0) + (time.perf_counter() - t0)

    t0 = time.perf_counter()
    policy = _load_policy(policy_path) if policy_path is not None else None
    if policy is not None:
        sandbox = True
    if sandbox and policy is None:
        raise PolicyError("[POLICY ERROR] --sandbox requires --policy <file.toml>")
    _mark("policy", t0)
    t0 = time.perf_counter()
    program = parse_file(path)
    _mark("parse", t0)
    if freeze_ref is not None:
        t0 = time.perf_counter()
        _check_freeze(parse_file(freeze_ref), program)
        _mark("freeze", t0)
    t0 = time.perf_counter()
    typecheck(program, sandbox=sandbox)
    _mark("typecheck", t0)
    t0 = time.perf_counter()
    verify(
        program,
        dual_solver=dual_solver,
        allow_tool_overrides=allow_tool_overrides,
        sandbox=sandbox,
        sandbox_policy=policy,
        use_cache=use_cache,
        cache_stats=cache_stats,
        version=VERSION,
        jobs=jobs,
        proof_timings=proof_timings,
        mem_limit_mb=mem_limit_mb,
    )
    _mark("verify", t0)
    codegen_policy = (policy.roots, policy.allow_cmds) if policy is not None else None
    return program, codegen_policy


def _peak_rss_kib() -> tuple[int | None, int | None]:
    try:
        import resource

        self_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        child_kib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        return int(self_kib), int(child_kib)
    except Exception:
        return None, None


def _report_timing(
    stage_timings: dict[str, float],
    proof_timings: dict[str, float],
    stage6_timings: dict[str, float] | None = None,
) -> None:
    for stage, dur in stage_timings.items():
        print(f"[TIMING] stage {stage}: {dur:.3f}s", file=sys.stderr)
    if stage_timings:
        slowest = max(stage_timings, key=lambda k: stage_timings[k])
        print(
            f"[TIMING] slowest stage: {slowest} {stage_timings[slowest]:.3f}s",
            file=sys.stderr,
        )
    if proof_timings:
        total = sum(proof_timings.values())
        print(f"[TIMING] proof functions: {len(proof_timings)} total {total:.3f}s", file=sys.stderr)
        top = sorted(proof_timings.items(), key=lambda kv: kv[1], reverse=True)[:20]
        print("[TIMING] slowest proof functions:", file=sys.stderr)
        for i, (name, dur) in enumerate(top, 1):
            print(f"[TIMING]   {i}. {name}: {dur:.3f}s", file=sys.stderr)
    if stage6_timings:
        total6 = sum(stage6_timings.values())
        print(f"[TIMING] stage6 functions: {len(stage6_timings)} total {total6:.3f}s", file=sys.stderr)
        top6 = sorted(stage6_timings.items(), key=lambda kv: kv[1], reverse=True)[:20]
        print("[TIMING] slowest stage6 functions:", file=sys.stderr)
        for i, (name, dur) in enumerate(top6, 1):
            print(f"[TIMING]   {i}. {name}: {dur:.3f}s", file=sys.stderr)
    self_kib, child_kib = _peak_rss_kib()
    if self_kib is not None:
        print(f"[TIMING] peak RSS self: {self_kib} KiB", file=sys.stderr)
    if child_kib:
        print(f"[TIMING] peak RSS children: {child_kib} KiB", file=sys.stderr)


def _resolve_emit_c(args, allow_tool_overrides: bool) -> str | None:
    explicit = getattr(args, "emit_c", None)
    if explicit:
        return explicit
    if allow_tool_overrides:
        env_path = os.environ.get("KERB_EMIT_C", "")
        if env_path:
            return env_path
    return None


def _build_tentative(
    program,
    tentative: Path,
    sandbox_policy=None,
    *,
    emit_c_path: str | Path | None = None,
    allow_tool_overrides: bool = False,
    confirm_stage6: bool = True,
    stage_timings: dict[str, float] | None = None,
    stage6_timings: dict[str, float] | None = None,
) -> None:
    from src.backend import compile_c

    def _mark(stage: str, t0: float) -> None:
        if stage_timings is not None:
            stage_timings[stage] = stage_timings.get(stage, 0.0) + (time.perf_counter() - t0)

    t0 = time.perf_counter()
    c_source = generate_c(program, sandbox_policy)
    generated = tentative.with_suffix(".c")
    generated.write_text(c_source, encoding="utf-8")
    if emit_c_path:
        emit_dest = Path(emit_c_path)
        if emit_dest.parent and str(emit_dest.parent) != ".":
            emit_dest.parent.mkdir(parents=True, exist_ok=True)
        emit_dest.write_text(c_source, encoding="utf-8")
    _mark("codegen", t0)
    t0 = time.perf_counter()
    compile_c(generated, tentative, allow_tool_overrides=allow_tool_overrides)
    _mark("cc", t0)
    if confirm_stage6:
        from src.verify_binary import confirm_binary

        t0 = time.perf_counter()
        confirm_binary(tentative, program, timings=stage6_timings)
        _mark("angr", t0)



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
    if isinstance(error, PolicyError):
        return 1, None, None, str(error), None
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
    cached_functions=None,
    checked_functions=None,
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
    if cached_functions is not None:
        payload["cached_functions"] = cached_functions
    if checked_functions is not None:
        payload["checked_functions"] = checked_functions
    print(json.dumps(payload))


def _report_failure(args, file, error, cache_stats=None) -> int:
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
            cached_functions=cache_stats["cached_functions"] if cache_stats is not None else None,
            checked_functions=cache_stats["checked_functions"] if cache_stats is not None else None,
        )
    else:
        print(error, file=sys.stderr)
    return 1


def cmd_check(args) -> int:
    dual = getattr(args, "dual_solver", False)
    allow_ov = getattr(args, "allow_tool_overrides", False)
    sandbox = getattr(args, "sandbox", False)
    use_cache = not getattr(args, "no_cache", False)
    emit_c_path = _resolve_emit_c(args, allow_ov)
    cache_stats = {"cached_functions": 0, "checked_functions": 0}
    stage_timings: dict[str, float] = {}
    proof_timings: dict[str, float] = {}
    stage6_timings: dict[str, float] = {}
    try:
        program, codegen_policy = _load_verified(
            args.file,
            args.freeze_contracts,
            dual_solver=dual,
            allow_tool_overrides=allow_ov,
            sandbox=sandbox,
            policy_path=getattr(args, "policy", None),
            use_cache=use_cache,
            cache_stats=cache_stats,
            stage_timings=stage_timings,
            proof_timings=proof_timings,
            jobs=getattr(args, "jobs", 0),
            mem_limit_mb=getattr(args, "proof_mem_mb", 2048),
        )
        if emit_c_path:
            t0 = time.perf_counter()
            emit_dest = Path(emit_c_path)
            if emit_dest.parent and str(emit_dest.parent) != ".":
                emit_dest.parent.mkdir(parents=True, exist_ok=True)
            emit_dest.write_text(generate_c(program, codegen_policy), encoding="utf-8")
            stage_timings["codegen"] = stage_timings.get("codegen", 0.0) + (
                time.perf_counter() - t0
            )
    except _PIPELINE_ERRORS + (FreezeContractsError, PolicyError) as error:
        if getattr(args, "timing", False):
            _report_timing(stage_timings, proof_timings, stage6_timings)
        return _report_failure(args, args.file, error, cache_stats=cache_stats)
    if args.json:
        _json_result(
            "verified",
            3,
            args.file,
            dual_solver=dual,
            cached_functions=cache_stats["cached_functions"],
            checked_functions=cache_stats["checked_functions"],
        )
    else:
        print(f"[VERIFIED] {args.file}")
    if getattr(args, "timing", False):
        _report_timing(stage_timings, proof_timings, stage6_timings)
    return 0


def cmd_build(args) -> int:
    dual = getattr(args, "dual_solver", False)
    allow_ov = getattr(args, "allow_tool_overrides", False)
    sandbox = getattr(args, "sandbox", False)
    fast = getattr(args, "fast", False)
    emit_c_path = _resolve_emit_c(args, allow_ov)
    stage_timings: dict[str, float] = {}
    proof_timings: dict[str, float] = {}
    stage6_timings: dict[str, float] = {}
    try:
        program, codegen_policy = _load_verified(
            args.file,
            args.freeze_contracts,
            dual_solver=dual,
            allow_tool_overrides=allow_ov,
            sandbox=sandbox,
            policy_path=getattr(args, "policy", None),
            use_cache=False,
            stage_timings=stage_timings,
            proof_timings=proof_timings,
            jobs=getattr(args, "jobs", 0),
            mem_limit_mb=getattr(args, "proof_mem_mb", 2048),
        )
        with tempfile.TemporaryDirectory() as tmp:
            tentative = Path(tmp) / "binary"
            _build_tentative(
                program,
                tentative,
                codegen_policy,
                emit_c_path=emit_c_path,
                allow_tool_overrides=allow_ov,
                confirm_stage6=not fast,
                stage_timings=stage_timings,
                stage6_timings=stage6_timings,
            )
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(tentative), str(output))
    except _pipeline_errors() + (FreezeContractsError, PolicyError) as error:
        if getattr(args, "timing", False):
            _report_timing(stage_timings, proof_timings, stage6_timings)
        _remove_output(args.output)
        return _report_failure(args, args.file, error)
    if getattr(args, "timing", False):
        _report_timing(stage_timings, proof_timings, stage6_timings)
    if args.json:
        _json_result(
            "unverified" if fast else "verified",
            5 if fast else 6,
            args.file,
            binary_path=args.output,
            dual_solver=dual,
        )
    elif fast:
        print(f"[UNVERIFIED-FAST] {args.output} (Stage 6 angr skipped — NOT verified)")
    else:
        print(f"[VERIFIED] {args.output}")
    return 0


def cmd_run(args) -> int:
    dual = getattr(args, "dual_solver", False)
    allow_ov = getattr(args, "allow_tool_overrides", False)
    sandbox = getattr(args, "sandbox", False)
    fast = getattr(args, "fast", False)
    emit_c_path = _resolve_emit_c(args, allow_ov)
    stage_timings: dict[str, float] = {}
    proof_timings: dict[str, float] = {}
    stage6_timings: dict[str, float] = {}
    try:
        program, codegen_policy = _load_verified(
            args.file,
            args.freeze_contracts,
            dual_solver=dual,
            allow_tool_overrides=allow_ov,
            sandbox=sandbox,
            policy_path=getattr(args, "policy", None),
            use_cache=False,
            stage_timings=stage_timings,
            proof_timings=proof_timings,
            jobs=getattr(args, "jobs", 0),
            mem_limit_mb=getattr(args, "proof_mem_mb", 2048),
        )
        if fast:
            print(
                "[UNVERIFIED-FAST] Stage 6 angr skipped — NOT verified",
                file=sys.stderr,
            )
        with tempfile.TemporaryDirectory() as tmp:
            tentative = Path(tmp) / "binary"
            _build_tentative(
                program,
                tentative,
                codegen_policy,
                emit_c_path=emit_c_path,
                allow_tool_overrides=allow_ov,
                confirm_stage6=not fast,
                stage_timings=stage_timings,
                stage6_timings=stage6_timings,
            )
            if getattr(args, "timing", False):
                _report_timing(stage_timings, proof_timings, stage6_timings)
            result = subprocess.run([str(tentative)])
            return result.returncode
    except _pipeline_errors() + (FreezeContractsError, PolicyError) as error:
        if getattr(args, "timing", False):
            _report_timing(stage_timings, proof_timings, stage6_timings)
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


def cmd_cache_status(args) -> int:
    allow_ov = getattr(args, "allow_tool_overrides", False)
    cdir = resolve_cache_dir(allow_ov)
    entries, size_bytes = cache_status(cdir)
    if args.json:
        print(
            json.dumps(
                {
                    "status": "ok",
                    "command": "cache status",
                    "cache_dir": str(cdir),
                    "entries": entries,
                    "size_bytes": size_bytes,
                    "error": None,
                }
            )
        )
    else:
        print(f"cache_dir: {cdir}\nentries: {entries}\nsize_bytes: {size_bytes}")
    return 0


def cmd_cache_clear(args) -> int:
    allow_ov = getattr(args, "allow_tool_overrides", False)
    cdir = resolve_cache_dir(allow_ov)
    cleared_entries, cleared_bytes = cache_clear(cdir)
    if args.json:
        print(
            json.dumps(
                {
                    "status": "ok",
                    "command": "cache clear",
                    "cache_dir": str(cdir),
                    "cleared_entries": cleared_entries,
                    "cleared_bytes": cleared_bytes,
                    "error": None,
                }
            )
        )
    else:
        print(f"[CACHE CLEARED] {cdir} ({cleared_entries} entries, {cleared_bytes} bytes)")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="kerbc")
    parser.add_argument("--version", action="version", version=f"kerbc {VERSION}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    check_parser = subparsers.add_parser("check", help="parse, typecheck, and Z3-verify a .krb file")
    check_parser.add_argument("file")
    check_parser.add_argument("--json", action="store_true", help="emit a single JSON result object")
    check_parser.add_argument("--dual-solver", action="store_true", help="require consensus between z3 and cvc5 in Stage 3")
    check_parser.add_argument("--allow-tool-overrides", action="store_true", help="allow KERB_PYTHON/KERB_Z3/KERB_CVC5/KERB_HOME/KERB_CACHE_DIR/CC/KERB_EMIT_C env overrides")
    check_parser.add_argument("--emit-c", metavar="PATH", help="write generated C99 code to PATH")
    check_parser.add_argument("--freeze-contracts", metavar="REF", help="abort if any contract from REF was removed or modified")
    check_parser.add_argument("--sandbox", action="store_true", help="enforce compulsory path_safe/cmd_allowed/argv_allowed guards and recursive decreases")
    check_parser.add_argument("--policy", metavar="FILE", help="host TOML sandbox policy file ([sandbox] / [[sandbox.allow_cmd]]); implies --sandbox")
    check_parser.add_argument("--no-cache", action="store_true", help="disable the per-function incremental proof cache")
    check_parser.add_argument("--timing", action="store_true", help="report per-stage and per-function proof timings and peak RSS to stderr")
    check_parser.add_argument("--jobs", type=int, default=0, metavar="N", help="parallel Stage 3 proof workers for the uncached path (0=auto up to 4, 1=sequential)")
    check_parser.add_argument("--proof-mem-mb", type=int, default=2048, metavar="MB", help="per-worker proof memory limit in MiB for parallel proofs (0=unlimited)")
    check_parser.set_defaults(func=cmd_check)

    build_parser = subparsers.add_parser(
        "build", help="verify (Stages 1-3), generate C99, compile, and angr-confirm (Stage 6)"
    )
    build_parser.add_argument("file")
    build_parser.add_argument("-o", "--output", required=True)
    build_parser.add_argument("--json", action="store_true", help="emit a single JSON result object")
    build_parser.add_argument("--dual-solver", action="store_true", help="require consensus between z3 and cvc5 in Stage 3")
    build_parser.add_argument("--allow-tool-overrides", action="store_true", help="allow KERB_PYTHON/KERB_Z3/KERB_CVC5/KERB_HOME/CC/KERB_EMIT_C env overrides")
    build_parser.add_argument("--emit-c", metavar="PATH", help="write generated C99 code to PATH")
    build_parser.add_argument("--freeze-contracts", metavar="REF", help="abort if any contract from REF was removed or modified")
    build_parser.add_argument("--sandbox", action="store_true", help="enforce compulsory path_safe/cmd_allowed/argv_allowed guards and recursive decreases")
    build_parser.add_argument("--policy", metavar="FILE", help="host TOML sandbox policy file ([sandbox] / [[sandbox.allow_cmd]]); implies --sandbox")
    build_parser.add_argument("--fast", action="store_true", help="UNVERIFIED fast build: skip Stage 6 angr confirmation (release builds must not use this)")
    build_parser.add_argument("--timing", action="store_true", help="report per-stage and per-function proof timings and peak RSS to stderr")
    build_parser.add_argument("--jobs", type=int, default=0, metavar="N", help="parallel Stage 3 proof workers for the uncached path (0=auto up to 4, 1=sequential)")
    build_parser.add_argument("--proof-mem-mb", type=int, default=2048, metavar="MB", help="per-worker proof memory limit in MiB for parallel proofs (0=unlimited)")
    build_parser.set_defaults(func=cmd_build)

    run_parser = subparsers.add_parser("run", help="build (Stages 1-6) and execute the verified binary")
    run_parser.add_argument("file")
    run_parser.add_argument("--dual-solver", action="store_true", help="require consensus between z3 and cvc5 in Stage 3")
    run_parser.add_argument("--allow-tool-overrides", action="store_true", help="allow KERB_PYTHON/KERB_Z3/KERB_CVC5/KERB_HOME/CC/KERB_EMIT_C env overrides")
    run_parser.add_argument("--emit-c", metavar="PATH", help="write generated C99 code to PATH")
    run_parser.add_argument("--freeze-contracts", metavar="REF", help="abort if any contract from REF was removed or modified")
    run_parser.add_argument("--sandbox", action="store_true", help="enforce compulsory path_safe/cmd_allowed/argv_allowed guards and recursive decreases")
    run_parser.add_argument("--policy", metavar="FILE", help="host TOML sandbox policy file ([sandbox] / [[sandbox.allow_cmd]]); implies --sandbox")
    run_parser.add_argument("--fast", action="store_true", help="UNVERIFIED fast run: skip Stage 6 angr confirmation (release builds must not use this)")
    run_parser.add_argument("--timing", action="store_true", help="report per-stage and per-function proof timings and peak RSS to stderr")
    run_parser.add_argument("--jobs", type=int, default=0, metavar="N", help="parallel Stage 3 proof workers for the uncached path (0=auto up to 4, 1=sequential)")
    run_parser.add_argument("--proof-mem-mb", type=int, default=2048, metavar="MB", help="per-worker proof memory limit in MiB for parallel proofs (0=unlimited)")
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

    cache_parser = subparsers.add_parser("cache", help="inspect or clear the out-of-repo proof cache")
    cache_sub = cache_parser.add_subparsers(dest="cache_command", required=True)

    cs = cache_sub.add_parser("status", help="report proof cache directory, entry count, and total size in bytes")
    cs.add_argument("--json", action="store_true")
    cs.add_argument("--allow-tool-overrides", action="store_true")
    cs.set_defaults(func=cmd_cache_status)

    cc = cache_sub.add_parser("clear", help="delete all cached proof receipts in the proof cache directory")
    cc.add_argument("--json", action="store_true")
    cc.add_argument("--allow-tool-overrides", action="store_true")
    cc.set_defaults(func=cmd_cache_clear)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
