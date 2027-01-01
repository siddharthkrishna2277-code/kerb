from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

from .ast_nodes import (
    AssignStmt,
    BinaryOp,
    BoolLit,
    CallExpr,
    ContractClause,
    Expr,
    ExprStmt,
    FieldAccess,
    FieldAssignStmt,
    FloatLit,
    FunctionDecl,
    Ident,
    IfStmt,
    IndexAssignStmt,
    IndexExpr,
    IntLit,
    LetStmt,
    MatchStmt,
    Program,
    ReturnStmt,
    ScalarType,
    SliceType,
    Stmt,
    StrLit,
    StructDecl,
    StructLit,
    StructType,
    TensorType,
    ToolResultType,
    Type,
    UnaryOp,
    WeightsType,
    WhileStmt,
)


def _is_under_repo_kerb(candidate: Path) -> bool:
    """True if `candidate` itself is a repo-local `.kerb` node or inside one."""
    try:
        parts = candidate.parts
    except Exception:
        return False
    return any(part == ".kerb" for part in parts)


def resolve_cache_dir(allow_tool_overrides: bool = False) -> Path:
    """Resolve the out-of-repo proof cache directory.

    NEVER inspects or trusts any `.kerb/` directory inside a project checkout.
    `KERB_CACHE_DIR` is honored ONLY when `allow_tool_overrides=True` AND the
    override path is not a repo-local `.kerb` directory.
    """
    if allow_tool_overrides:
        override = os.environ.get("KERB_CACHE_DIR", "").strip()
        if override:
            cand = Path(override)
            if not _is_under_repo_kerb(cand):
                return cand

    if sys.platform == "win32" or os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app:
            return Path(local_app) / "kerb" / "cache" / "v1"
        return Path.home() / "AppData" / "Local" / "kerb" / "cache" / "v1"

    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg and os.path.isabs(xdg):
        base = Path(xdg)
        if not _is_under_repo_kerb(base):
            return base / "kerb" / "v1"
    return Path.home() / ".cache" / "kerb" / "v1"


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canon_type(type_: Type) -> str:
    if isinstance(type_, ScalarType):
        return type_.name
    if isinstance(type_, WeightsType):
        return "Weights"
    if isinstance(type_, SliceType):
        return f"Slice<{_canon_type(type_.elem)}>"
    if isinstance(type_, ToolResultType):
        return f"ToolResult<{_canon_type(type_.inner)}>"
    if isinstance(type_, StructType):
        return type_.name
    if isinstance(type_, TensorType):
        dims = ",".join(
            f"id:{d.name}" if isinstance(d, Ident) else f"int:{d.value}"
            for d in type_.dims
        )
        return f"Tensor<{type_.dtype},[{dims}]>"
    raise AssertionError(f"unknown type {type_!r}")


def _canon_json_str(value: str) -> str:
    parts = ['"']
    for ch in value:
        if ch == '"':
            parts.append('\\"')
        elif ch == "\\":
            parts.append("\\\\")
        elif ch == "\n":
            parts.append("\\n")
        elif ch == "\t":
            parts.append("\\t")
        elif ch == "\r":
            parts.append("\\r")
        else:
            parts.append(ch)
    parts.append('"')
    return "".join(parts)


def _canon_expr(expr: Expr) -> str:
    if isinstance(expr, IntLit):
        return f"(i {expr.value})"
    if isinstance(expr, FloatLit):
        return f"(f {repr(expr.value)})"
    if isinstance(expr, BoolLit):
        return f"(b {1 if expr.value else 0})"
    if isinstance(expr, StrLit):
        return f"(s {_canon_json_str(expr.value)})"
    if isinstance(expr, Ident):
        return f"(id {expr.name})"
    if isinstance(expr, UnaryOp):
        return f"(u {expr.op} {_canon_expr(expr.operand)})"
    if isinstance(expr, BinaryOp):
        return f"(bin {expr.op} {_canon_expr(expr.left)} {_canon_expr(expr.right)})"
    if isinstance(expr, FieldAccess):
        return f"(fld {_canon_expr(expr.obj)} {expr.field})"
    if isinstance(expr, IndexExpr):
        return f"(idx {_canon_expr(expr.obj)} {_canon_expr(expr.index)})"
    if isinstance(expr, CallExpr):
        args = "".join(f" {_canon_expr(a)}" for a in expr.args)
        return f"(call {expr.name}{args})"
    if isinstance(expr, StructLit):
        fields = "".join(f" ({fname} {_canon_expr(fexpr)})" for fname, fexpr in expr.fields)
        return f"(lit {expr.name}{fields})"
    raise AssertionError(f"unknown expr {expr!r}")


def _canon_stmt(stmt: Stmt) -> str:
    if isinstance(stmt, LetStmt):
        ty = _canon_type(stmt.type) if stmt.type is not None else ""
        mut = 1 if stmt.mutable else 0
        return f"(let {stmt.name} {mut} {ty} {_canon_expr(stmt.value)})"
    if isinstance(stmt, AssignStmt):
        return f"(assign {stmt.name} {_canon_expr(stmt.value)})"
    if isinstance(stmt, FieldAssignStmt):
        return f"(fassign {stmt.obj_name} {stmt.field} {_canon_expr(stmt.value)})"
    if isinstance(stmt, IndexAssignStmt):
        return f"(iassign {_canon_expr(stmt.target)} {_canon_expr(stmt.index)} {_canon_expr(stmt.value)})"
    if isinstance(stmt, ReturnStmt):
        return f"(ret {_canon_expr(stmt.expr)})"
    if isinstance(stmt, ExprStmt):
        return f"(expr {_canon_expr(stmt.expr)})"
    if isinstance(stmt, IfStmt):
        cond = _canon_expr(stmt.cond)
        then_s = _canon_block(stmt.then_body)
        if isinstance(stmt.else_body, IfStmt):
            else_s = _canon_block((stmt.else_body,))
        elif stmt.else_body is not None:
            else_s = _canon_block(stmt.else_body)
        else:
            else_s = "()"
        return f"(if {cond} {then_s} {else_s})"
    if isinstance(stmt, WhileStmt):
        cond = _canon_expr(stmt.cond)
        invs = "".join(f" {_canon_expr(inv)}" for inv in stmt.invariants)
        dec = _canon_expr(stmt.decreases)
        body = _canon_block(stmt.body)
        return f"(while {cond} (invs{invs}) {dec} {body})"
    if isinstance(stmt, MatchStmt):
        ex = _canon_expr(stmt.expr)
        ok_b = _canon_block(stmt.ok_body)
        err_b = _canon_block(stmt.err_body)
        return f"(match {ex} {stmt.ok_param} {ok_b} {stmt.err_param} {err_b})"
    raise AssertionError(f"unknown stmt {stmt!r}")


def _canon_block(stmts: tuple[Stmt, ...]) -> str:
    if not stmts:
        return "(blk)"
    return "(blk " + " ".join(_canon_stmt(s) for s in stmts) + ")"


def _canon_signature(fn: FunctionDecl) -> str:
    params = ",".join(f"{p.name}:{_canon_type(p.type)}" for p in fn.params)
    ret = _canon_type(fn.return_type)
    kind_tag = "SPEC" if fn.is_spec else "FN"
    return f"{kind_tag} {fn.name}({params})->{ret}"


def _canon_contracts(clauses: tuple[ContractClause, ...]) -> str:
    reqs = ";".join(_canon_expr(c.expr) for c in clauses if c.kind == "requires")
    enss = ";".join(_canon_expr(c.expr) for c in clauses if c.kind == "ensures")
    decs = ";".join(_canon_expr(c.expr) for c in clauses if c.kind == "decreases")
    return f"R[{reqs}] E[{enss}] D[{decs}]"


def _canon_struct(decl: StructDecl) -> str:
    fields = ",".join(f"{f.name}:{_canon_type(f.type)}" for f in decl.fields)
    return f"STRUCT {decl.name} {fields}"


def _canon_fn_full(fn: FunctionDecl) -> str:
    return f"{_canon_signature(fn)} {_canon_contracts(fn.contracts)} {_canon_block(fn.body)}"


def _canon_callee_iface(
    callee: FunctionDecl,
    may_mutate_masks: list[int],
    same_scc: bool,
) -> str:
    mut_params = []
    for mask in may_mutate_masks:
        mut_params.append(":".join(str((mask >> (8 * ch)) & 0xFF) for ch in range(8)))
    mut_s = ",".join(mut_params)
    return (
        f"{_canon_signature(callee)} {_canon_contracts(callee.contracts)} "
        f"MUT[{mut_s}] SCC[{1 if same_scc else 0}]"
    )


def _verifier_fingerprint() -> str:
    """Hash of all proof-affecting implementation sources.

    Including the implementation fingerprint in every proof key means a
    verifier/typecheck/parser bugfix invalidates receipts issued by the
    buggy implementation even when VERSION is unchanged.
    """
    import functools

    @functools.lru_cache(maxsize=1)
    def _compute() -> str:
        h = hashlib.sha256()
        here = Path(__file__).resolve().parent
        # All files that affect proof semantics: AST, lexer, parser, typecheck, verifier, cache
        for name in (
            "ast_nodes.py",
            "lexer.py",
            "parser.py",
            "typecheck.py",
            "verifier.py",
            "cache.py",
        ):
            try:
                h.update((here / name).read_bytes())
            except OSError:
                h.update(b"missing:" + name.encode("utf-8"))
        return h.hexdigest()

    return _compute()


def verifier_fingerprint() -> str:
    return _verifier_fingerprint()


def clear_verifier_fingerprint_cache() -> None:
    """Clear the verifier fingerprint LRU cache (for testing)."""
    # Access the inner _compute function's cache_clear
    import functools
    # The _compute function is a closure inside _verifier_fingerprint
    # We need to clear it by calling _verifier_fingerprint.__wrapped__ if it exists
    # or we just re-import the module. For testing, we use a module-level cache.
    # Since _verifier_fingerprint is not decorated, we need to clear the inner function.
    # The simplest approach: use a module-level variable.
    global _VERIFIER_FINGERPRINT_CACHE
    _VERIFIER_FINGERPRINT_CACHE = None


_VERIFIER_FINGERPRINT_CACHE: str | None = None


def _verifier_fingerprint_cached() -> str:
    global _VERIFIER_FINGERPRINT_CACHE
    if _VERIFIER_FINGERPRINT_CACHE is not None:
        return _VERIFIER_FINGERPRINT_CACHE
    import functools

    @functools.lru_cache(maxsize=1)
    def _compute() -> str:
        h = hashlib.sha256()
        here = Path(__file__).resolve().parent
        for name in (
            "ast_nodes.py",
            "lexer.py",
            "parser.py",
            "typecheck.py",
            "verifier.py",
            "cache.py",
        ):
            try:
                h.update((here / name).read_bytes())
            except OSError:
                h.update(b"missing:" + name.encode("utf-8"))
        return h.hexdigest()

    _VERIFIER_FINGERPRINT_CACHE = _compute()
    return _VERIFIER_FINGERPRINT_CACHE


def _verifier_fingerprint() -> str:
    return _verifier_fingerprint_cached()


def clear_verifier_fingerprint_cache() -> None:
    global _VERIFIER_FINGERPRINT_CACHE
    _VERIFIER_FINGERPRINT_CACHE = None


def compute_policy_hash(sandbox: bool, sandbox_policy) -> str:
    if not sandbox or sandbox_policy is None:
        return "none"
    roots = "\n".join(sandbox_policy.roots)
    cmds = "\n".join(
        f"{c.prog}\t{'1' if c.allow_path_args else '0'}\t"
        f"{','.join(c.subcommands)}\t{','.join(c.flags)}"
        for c in sandbox_policy.allow_cmds
    )
    return _sha256_hex(f"ROOTS[{roots}] CMDS[{cmds}]")


def _collect_deps(
    fn: FunctionDecl,
    user_fns: dict[str, FunctionDecl],
    structs: dict[str, StructDecl],
) -> tuple[set[str], set[str], set[str]]:
    need_structs: set[str] = set()
    need_specs: set[str] = set()
    need_callees: set[str] = set()
    struct_queue: list[str] = []
    spec_queue: list[str] = []

    def add_struct(name: str) -> None:
        if name in structs and name not in need_structs:
            need_structs.add(name)
            struct_queue.append(name)

    def add_spec(name: str) -> None:
        decl = user_fns.get(name)
        if decl is not None and decl.is_spec and name not in need_specs:
            need_specs.add(name)
            spec_queue.append(name)

    def walk_type(t: Type | None) -> None:
        if t is None:
            return
        if isinstance(t, StructType):
            add_struct(t.name)
        elif isinstance(t, SliceType):
            walk_type(t.elem)
        elif isinstance(t, ToolResultType):
            walk_type(t.inner)

    def walk_expr(e: Expr, collect_callees: bool) -> None:
        if isinstance(e, UnaryOp):
            walk_expr(e.operand, collect_callees)
        elif isinstance(e, BinaryOp):
            walk_expr(e.left, collect_callees)
            walk_expr(e.right, collect_callees)
        elif isinstance(e, FieldAccess):
            walk_expr(e.obj, collect_callees)
        elif isinstance(e, IndexExpr):
            walk_expr(e.obj, collect_callees)
            walk_expr(e.index, collect_callees)
        elif isinstance(e, StructLit):
            add_struct(e.name)
            for _, fexpr in e.fields:
                walk_expr(fexpr, collect_callees)
        elif isinstance(e, CallExpr):
            target = user_fns.get(e.name)
            if target is not None:
                if target.is_spec:
                    add_spec(e.name)
                elif collect_callees and e.name != fn.name:
                    need_callees.add(e.name)
            for arg in e.args:
                walk_expr(arg, collect_callees)

    def walk_block(stmts: tuple[Stmt, ...], collect_callees: bool) -> None:
        for stmt in stmts:
            if isinstance(stmt, LetStmt):
                walk_type(stmt.type)
                walk_expr(stmt.value, collect_callees)
            elif isinstance(stmt, (AssignStmt, FieldAssignStmt, ReturnStmt, ExprStmt)):
                walk_expr(stmt.value if hasattr(stmt, "value") else stmt.expr, collect_callees)
            elif isinstance(stmt, IndexAssignStmt):
                walk_expr(stmt.target, collect_callees)
                walk_expr(stmt.index, collect_callees)
                walk_expr(stmt.value, collect_callees)
            elif isinstance(stmt, IfStmt):
                walk_expr(stmt.cond, collect_callees)
                walk_block(stmt.then_body, collect_callees)
                if isinstance(stmt.else_body, IfStmt):
                    walk_block((stmt.else_body,), collect_callees)
                elif stmt.else_body is not None:
                    walk_block(stmt.else_body, collect_callees)
            elif isinstance(stmt, WhileStmt):
                walk_expr(stmt.cond, collect_callees)
                for inv in stmt.invariants:
                    walk_expr(inv, collect_callees)
                walk_expr(stmt.decreases, collect_callees)
                walk_block(stmt.body, collect_callees)
            elif isinstance(stmt, MatchStmt):
                walk_expr(stmt.expr, collect_callees)
                walk_block(stmt.ok_body, collect_callees)
                walk_block(stmt.err_body, collect_callees)

    for p in fn.params:
        walk_type(p.type)
    walk_type(fn.return_type)
    for c in fn.contracts:
        walk_expr(c.expr, collect_callees=False)
    walk_block(fn.body, collect_callees=True)

    # Walk callee signatures and contracts ONLY (never callee bodies).
    for callee_name in sorted(need_callees):
        callee = user_fns[callee_name]
        for p in callee.params:
            walk_type(p.type)
        walk_type(callee.return_type)
        for c in callee.contracts:
            walk_expr(c.expr, collect_callees=False)

    # Close transitive structs and spec fns.
    while struct_queue or spec_queue:
        while struct_queue:
            sname = struct_queue.pop()
            for fld in structs[sname].fields:
                walk_type(fld.type)
        while spec_queue:
            pname = spec_queue.pop()
            sfn = user_fns[pname]
            for p in sfn.params:
                walk_type(p.type)
            walk_type(sfn.return_type)
            for c in sfn.contracts:
                walk_expr(c.expr, collect_callees=False)
            walk_block(sfn.body, collect_callees=False)

    return need_structs, need_specs, need_callees


def compute_function_proof_key(
    program: Program,
    function: FunctionDecl,
    *,
    version: str,
    solvers: list[str],
    sandbox: bool,
    sandbox_policy,
    may_mutate: dict[str, list[int]],
    scc_map: dict[str, int],
) -> str:
    user_fns = {f.name: f for f in program.functions}
    structs = {s.name: s for s in program.structs}

    need_structs, need_specs, need_callees = _collect_deps(function, user_fns, structs)
    fn_scc = scc_map.get(function.name)

    parts = [
        "kerb-proof-v1",
        f"version:{version}",
        f"solvers:{','.join(solvers)}",
        f"sandbox:{1 if sandbox else 0}",
        f"policy:{compute_policy_hash(sandbox, sandbox_policy)}",
        f"verifier:{_verifier_fingerprint()}",
        f"fn:{function.name}:{_sha256_hex(_canon_fn_full(function))}",
    ]
    for sname in sorted(need_structs):
        parts.append(f"struct:{sname}:{_sha256_hex(_canon_struct(structs[sname]))}")
    for pname in sorted(need_specs):
        parts.append(f"spec:{pname}:{_sha256_hex(_canon_fn_full(user_fns[pname]))}")
    for gname in sorted(need_callees):
        g = user_fns[gname]
        same_scc = fn_scc is not None and fn_scc == scc_map.get(gname)
        g_hash = _sha256_hex(
            _canon_callee_iface(g, may_mutate.get(gname, []), same_scc)
        )
        parts.append(f"callee:{gname}:{g_hash}")

    return _sha256_hex("\n".join(parts))


def _is_hex64(value: str) -> bool:
    if len(value) != 64:
        return False
    return all(ch in "0123456789abcdef" for ch in value)


def read_cache_receipt(
    cache_dir: Path,
    key: str,
    *,
    version: str,
    solvers: list[str],
    function_name: str,
) -> bool:
    if not _is_hex64(key):
        return False
    if cache_dir.is_symlink():
        return False
    entry_path = cache_dir / f"{key}.json"
    try:
        if entry_path.is_symlink() or not entry_path.is_file():
            return False
        raw = entry_path.read_text(encoding="utf-8")

        def _strict_pairs(pairs):
            obj = {}
            for k, v in pairs:
                if k in obj:
                    raise ValueError("duplicate key")
                obj[k] = v
            return obj

        data = json.loads(raw, object_pairs_hook=_strict_pairs)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return False

    if not isinstance(data, dict):
        return False
    expected_keys = {"version", "key", "function", "solvers", "status"}
    if set(data.keys()) != expected_keys:
        return False
    if data.get("key") != key:
        return False
    if data.get("status") != "verified":
        return False
    if data.get("version") != version:
        return False
    if data.get("solvers") != solvers:
        return False
    if data.get("function") != function_name:
        return False
    return True


def write_cache_receipt(
    cache_dir: Path,
    key: str,
    *,
    version: str,
    solvers: list[str],
    function_name: str,
) -> None:
    if not _is_hex64(key):
        return
    if cache_dir.is_symlink():
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    entry_path = cache_dir / f"{key}.json"
    payload = {
        "version": version,
        "key": key,
        "function": function_name,
        "solvers": solvers,
        "status": "verified",
    }
    text = json.dumps(payload) + "\n"
    tmp_path: str | None = None
    try:
        fd, tmp_path = tempfile.mkstemp(
            prefix=f".tmp_{key}_", suffix=".json", dir=str(cache_dir)
        )
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
        os.replace(tmp_path, entry_path)
        tmp_path = None
    except OSError:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def cache_status(cache_dir: Path) -> tuple[int, int]:
    if not cache_dir.is_dir() or cache_dir.is_symlink():
        return 0, 0
    entries = 0
    total_bytes = 0
    try:
        for item in cache_dir.iterdir():
            if item.is_symlink() or not item.is_file():
                continue
            if not item.name.endswith(".json") or item.name.startswith(".tmp_"):
                continue
            entries += 1
            total_bytes += item.stat().st_size
    except OSError:
        return 0, 0
    return entries, total_bytes


def cache_clear(cache_dir: Path) -> tuple[int, int]:
    if not cache_dir.is_dir() or cache_dir.is_symlink():
        return 0, 0
    cleared = 0
    total_bytes = 0
    try:
        for item in list(cache_dir.iterdir()):
            if item.is_symlink() or not item.is_file():
                continue
            if not item.name.endswith(".json"):
                continue
            is_tmp = item.name.startswith(".tmp_")
            try:
                sz = item.stat().st_size
                item.unlink()
                if not is_tmp:
                    cleared += 1
                    total_bytes += sz
            except OSError:
                pass
    except OSError:
        return 0, 0
    return cleared, total_bytes
