import os
import shutil
import time
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import z3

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
    Span,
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
from .cache import (
    compute_function_proof_key,
    read_cache_receipt,
    resolve_cache_dir,
    write_cache_receipt,
)
from .parser import parse_file
from .typecheck import BUILTINS, typecheck

INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1


class VerificationError(Exception):
    def __init__(
        self,
        span: Span,
        function: str,
        description: str,
        counterexample=None,
        timed_out=False,
        solver_label: str = "Z3",
        extra_note: str | None = None,
    ):
        self.span = span
        self.function = function
        self.description = description
        self.counterexample = counterexample or {}
        self.timed_out = timed_out
        lines = [
            f"[VERIFY FAILED] {span.file}:{span.line} in {function}",
            f"  Violated contract: {description}",
        ]
        if extra_note:
            lines.append(f"  {extra_note}")
        if timed_out:
            lines.append("  Solver returned unknown (timeout). Unproven code is never compiled.")
        else:
            lines.append("  Counter-example:")
            for name, value in self.counterexample.items():
                lines.append(f"    {name} = {value}")
        lines.append(f"Build aborted at Stage 3 ({solver_label}). No C generated. No binary emitted.")
        super().__init__("\n".join(lines))


def expr_to_string(expr: Expr) -> str:
    if isinstance(expr, IntLit):
        return str(expr.value)
    if isinstance(expr, FloatLit):
        return repr(expr.value)
    if isinstance(expr, BoolLit):
        return "true" if expr.value else "false"
    if isinstance(expr, StrLit):
        return repr(expr.value)
    if isinstance(expr, Ident):
        return expr.name
    if isinstance(expr, UnaryOp):
        return f"{expr.op}{expr_to_string(expr.operand)}"
    if isinstance(expr, BinaryOp):
        return f"{expr_to_string(expr.left)} {expr.op} {expr_to_string(expr.right)}"
    if isinstance(expr, CallExpr):
        return f"{expr.name}({', '.join(expr_to_string(arg) for arg in expr.args)})"
    if isinstance(expr, FieldAccess):
        return f"{expr_to_string(expr.obj)}.{expr.field}"
    if isinstance(expr, StructLit):
        inner = ", ".join(f"{k}: {expr_to_string(v)}" for k, v in expr.fields)
        return f"{expr.name} {{ {inner} }}"
    if isinstance(expr, IndexExpr):
        return f"{expr_to_string(expr.obj)}[{expr_to_string(expr.index)}]"
    raise AssertionError(f"unknown expression {expr!r}")


@dataclass(frozen=True)
class SymInt:
    value: z3.ArithRef


@dataclass(frozen=True)
class SymBool:
    value: z3.BoolRef


@dataclass(frozen=True)
class SymFloat:
    value: z3.ArithRef


@dataclass(frozen=True)
class SymStr:
    length: z3.ArithRef
    sym_id: z3.ArithRef


@dataclass(frozen=True)
class SymWeights:
    size: z3.ArithRef


@dataclass(frozen=True)
class SymTensor:
    dims: tuple[z3.ArithRef, ...]

    @property
    def rank(self) -> int:
        return len(self.dims)

    @property
    def rows(self) -> z3.ArithRef:
        return self.dims[-2]

    @property
    def cols(self) -> z3.ArithRef:
        return self.dims[-1]

    def get_dim_field(self, field: str) -> z3.ArithRef:
        if field == "rows":
            return self.rows
        if field == "cols":
            return self.cols
        if field.startswith("dim") and field[3:].isdigit():
            return self.dims[int(field[3:])]
        raise AssertionError(f"unknown tensor field {field}")


@dataclass(frozen=True)
class SymSlice:
    elem_type: str
    length: z3.ArithRef
    array: z3.ArrayRef
    str_id_array: z3.ArrayRef | None = None


@dataclass(frozen=True)
class SymStruct:
    type_name: str
    fields: tuple[tuple[str, "Sym"], ...]

    def get_field(self, name: str) -> "Sym":
        for fname, sym in self.fields:
            if fname == name:
                return sym
        raise AssertionError(f"missing field {name} on {self.type_name}")

    def with_field(self, name: str, value: "Sym") -> "SymStruct":
        return SymStruct(
            self.type_name,
            tuple((fname, value if fname == name else sym) for fname, sym in self.fields),
        )


@dataclass(frozen=True)
class SymToolResult:
    ok: "Sym"
    err: SymStr


Sym = SymInt | SymBool | SymFloat | SymStr | SymWeights | SymTensor | SymSlice | SymStruct | SymToolResult


@dataclass(frozen=True)
class SandboxPolicyCmd:
    prog: str
    subcommands: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    allow_path_args: bool = False


@dataclass(frozen=True)
class SandboxPolicy:
    """Host-supplied `--policy <file.toml>` allowlist (v2.6.1)."""

    roots: tuple[str, ...] = ()
    cmds: tuple[str, ...] = ()
    argvs: tuple[str, ...] = ()
    allow_cmds: tuple[SandboxPolicyCmd, ...] = ()


def _abs_expr(value):
    return z3.If(value >= 0, value, -value)


def trunc_div(dividend, divisor):
    quotient = _abs_expr(dividend) / _abs_expr(divisor)
    return z3.If((dividend < 0) != (divisor < 0), -quotient, quotient)


class Verifier:
    def __init__(
        self,
        program: Program,
        timeout_ms: int = 5000,
        dual_solver: bool = False,
        allow_tool_overrides: bool = False,
        sandbox: bool = False,
        sandbox_policy: SandboxPolicy | None = None,
        use_cache: bool = False,
        cache_stats: dict[str, int] | None = None,
        version: str = "3.0.1",
        jobs: int = 1,
        proof_timings: dict[str, float] | None = None,
        mem_limit_mb: int = 0,
    ):
        self.program = program
        self.timeout_ms = timeout_ms
        self.dual_solver = dual_solver
        self.allow_tool_overrides = allow_tool_overrides
        self.sandbox = sandbox
        self.sandbox_policy = sandbox_policy
        self.use_cache = use_cache
        self.cache_stats = cache_stats
        self.version = version
        self.jobs = jobs
        self.proof_timings = proof_timings
        self.mem_limit_mb = mem_limit_mb
        self._may_mutate: dict[str, list[int]] = {}
        self.cvc5_bin: str | None = None
        self.functions: dict[str, FunctionDecl] = dict(BUILTINS)
        for function in program.functions:
            self.functions[function.name] = function
        self.structs: dict[str, StructDecl] = {s.name: s for s in program.structs}
        self.solver: z3.Solver | None = None
        self.env: list[dict[str, Sym]] = []
        self.display_vars: list[tuple[z3.ExprRef, str]] = []
        self._display_seen: set[int] = set()
        self.fresh_counter = 0
        self.check_obligations = True
        self.in_contract = False
        self._in_while_post = False
        self.result_sym: Sym | None = None
        self.current_function = ""
        self.entry_decreases_sym: z3.ArithRef | None = None
        self.entry_param_syms: dict[str, Sym] = {}
        self.literal_ids: dict[str, z3.ArithRef] = {}
        self.str_id_counter = 0
        self.argc_var: z3.ArithRef | None = None
        self.path_safe_fn = z3.Function("path_safe", z3.IntSort(), z3.IntSort(), z3.BoolSort())
        self.cmd_allowed_fn = z3.Function("cmd_allowed", z3.IntSort(), z3.IntSort(), z3.BoolSort())
        self.argv_allowed_fn = z3.Function(
            "argv_allowed",
            z3.IntSort(),
            z3.IntSort(),
            z3.ArraySort(z3.IntSort(), z3.IntSort()),
            z3.IntSort(),
            z3.BoolSort(),
        )
        self.arg_at_len_fn = z3.Function("arg_at_len", z3.IntSort(), z3.IntSort())
        self.arg_at_id_fn = z3.Function("arg_at_id", z3.IntSort(), z3.IntSort())
        self.str_byte_at_fn = z3.Function("str_byte_at", z3.IntSort(), z3.IntSort(), z3.IntSort())
        self._guard_facts: list[list] = []
        self._sandbox_path_guards: list[tuple] = []
        self._sandbox_cmd_guards: list[tuple] = []
        self._sandbox_argv_guards: list[tuple] = []

    def add_fact(self, *conditions) -> None:
        assert self.solver is not None
        for condition in conditions:
            self.solver.add(condition)
            if self._guard_facts:
                self._guard_facts[-1].append(condition)

    def _get_argc(self) -> z3.ArithRef:
        if self.argc_var is None:
            self.argc_var = self.fresh_int("$argc")
            self.add_fact(self.argc_var >= 0)
            self.register_display(self.argc_var, "arg_count()")
        return self.argc_var

    def fresh_str_id(self, prefix: str) -> z3.ArithRef:
        self.str_id_counter += 1
        return z3.Int(f"strid:{prefix}#{self.str_id_counter}")

    def literal_str_id(self, value: str) -> z3.ArithRef:
        if value not in self.literal_ids:
            self.literal_ids[value] = z3.IntVal(1000000 + len(self.literal_ids))
        return self.literal_ids[value]

    # Counter-example display names

    def register_display(self, var, name: str):
        if id(var) in self._display_seen:
            return
        self._display_seen.add(id(var))
        self.display_vars.append((var, name))

    def extract_counterexample(self) -> dict:
        model = self.solver.model()
        counterexample = {}
        for var, name in self.display_vars:
            value = model.eval(var, model_completion=True)
            if z3.is_int_value(value):
                counterexample[name] = value.as_long()
            elif z3.is_bool(value):
                counterexample[name] = bool(z3.is_true(value))
            elif z3.is_rational_value(value) or z3.is_algebraic_value(value):
                counterexample[name] = str(value)
            else:
                counterexample[name] = str(value)
        return counterexample

    def _resolve_cvc5_bin(self) -> str:
        env_bin = os.environ.get("KERB_CVC5", "").strip() if self.allow_tool_overrides else ""
        if env_bin:
            found = shutil.which(env_bin) or (env_bin if os.path.isfile(env_bin) and os.access(env_bin, os.X_OK) else None)
            if not found:
                span = self.program.functions[0].span if self.program.functions else Span("<program>", 1, 1)
                raise VerificationError(
                    span,
                    "<dual-solver>",
                    f"dual-solver requires cvc5, but KERB_CVC5='{env_bin}' was not found or is not executable",
                    timed_out=True,
                    solver_label="z3 + cvc5",
                )
            return found
        venv_cvc5 = Path(__file__).resolve().parent.parent / ".venv" / "bin" / "cvc5"
        if venv_cvc5.is_file() and os.access(venv_cvc5, os.X_OK):
            return str(venv_cvc5)
        sys_cvc5 = shutil.which("cvc5")
        if sys_cvc5:
            return sys_cvc5
        span = self.program.functions[0].span if self.program.functions else Span("<program>", 1, 1)
        raise VerificationError(
            span,
            "<dual-solver>",
            "dual-solver requires cvc5, but cvc5 binary was not found on PATH",
            timed_out=True,
            solver_label="z3 + cvc5",
        )

    def _run_cvc5_smt2(self, smt2: str) -> str:
        assert self.cvc5_bin is not None
        with tempfile.NamedTemporaryFile("w", suffix=".smt2", encoding="utf-8") as tmp:
            tmp.write(smt2)
            tmp.flush()
            proc = subprocess.run(
                [self.cvc5_bin, f"--tlimit={self.timeout_ms}", "--lang=smt2", tmp.name],
                capture_output=True,
                text=True,
                timeout=max(10, self.timeout_ms // 1000 + 10),
            )
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        status = lines[-1] if lines else ""
        if status in ("unsat", "sat", "unknown"):
            return status
        err_text = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        return f"error: {err_text}"

    # Obligations

    def prove_unsat(self, condition, span: Span, description: str):
        self.solver.push()
        self.solver.add(condition)
        smt2 = "(set-logic ALL)\n" + self.solver.to_smt2() if self.dual_solver else ""
        z3_result = self.solver.check()
        if not self.dual_solver:
            if z3_result == z3.sat:
                counterexample = self.extract_counterexample()
                self.solver.pop()
                raise VerificationError(span, self.current_function, description, counterexample)
            self.solver.pop()
            if z3_result == z3.unknown:
                raise VerificationError(
                    span,
                    self.current_function,
                    f"{description} (solver unknown after {self.timeout_ms}ms timeout)",
                    timed_out=True,
                )
            return

        cvc5_status = self._run_cvc5_smt2(smt2)
        z3_str = str(z3_result)
        if z3_result == z3.unsat and cvc5_status == "unsat":
            self.solver.pop()
            return
        counterexample = self.extract_counterexample() if z3_result == z3.sat else {}
        self.solver.pop()
        if z3_str != cvc5_status:
            note = f"Dual-solver disagreement: z3 returned {z3_str}, cvc5 returned {cvc5_status}."
        else:
            note = f"Dual-solver consensus failure: z3={z3_str}, cvc5={cvc5_status}."
        raise VerificationError(
            span,
            self.current_function,
            description if z3_result == z3.sat and cvc5_status == "sat" else f"{description} ({note})",
            counterexample=counterexample,
            timed_out=(z3_result != z3.sat),
            solver_label="z3 + cvc5",
            extra_note=note,
        )

    def check_overflow(self, span: Span, expr: Expr, result_expr, extra_condition=None):
        if not self.check_obligations:
            return
        out_of_range = z3.Or(result_expr < INT64_MIN, result_expr > INT64_MAX)
        condition = out_of_range if extra_condition is None else z3.Or(out_of_range, extra_condition)
        self.prove_unsat(condition, span, f"int64 overflow in {expr_to_string(expr)}")

    # Fresh symbolic values

    def fresh_int(self, prefix: str) -> z3.ArithRef:
        var = z3.Int(prefix)
        self.add_fact(var >= INT64_MIN, var <= INT64_MAX)
        return var

    def _fresh_sym_tensor(self, rank: int, prefix: str, register_name: str | None = None) -> SymTensor:
        dims: list[z3.ArithRef] = []
        for i in range(rank):
            suffix = ("rows" if i == 0 else "cols") if rank == 2 else f"dim{i}"
            d = self.fresh_int(f"{prefix}.{suffix}")
            self.add_fact(d > 0)
            if register_name is not None:
                self.register_display(d, f"{register_name}.{suffix}")
            dims.append(d)
        return SymTensor(tuple(dims))

    def _fresh_sym_slice(self, elem_name: str, prefix: str, register_name: str | None = None) -> SymSlice:
        length = self.fresh_int(f"{prefix}.len")
        self.add_fact(length >= 0)
        if register_name is not None:
            self.register_display(length, f"{register_name}.len")
        if elem_name == "str":
            return SymSlice(
                "str",
                length,
                z3.Array(f"{prefix}.arr", z3.IntSort(), z3.IntSort()),
                z3.Array(f"{prefix}.id_arr", z3.IntSort(), z3.IntSort()),
            )
        sort = {"int": z3.IntSort(), "f32": z3.RealSort(), "bool": z3.BoolSort()}[elem_name]
        return SymSlice(elem_name, length, z3.Array(f"{prefix}.arr", z3.IntSort(), sort))

    def fresh_sym(self, type_: Type, prefix: str, register: bool = False) -> Sym:
        if isinstance(type_, ScalarType):
            if type_.name == "int":
                var = self.fresh_int(prefix)
                if register:
                    self.register_display(var, prefix)
                return SymInt(var)
            if type_.name == "bool":
                var = z3.Bool(prefix)
                if register:
                    self.register_display(var, prefix)
                return SymBool(var)
            if type_.name == "f32":
                var = z3.Real(prefix)
                if register:
                    self.register_display(var, prefix)
                return SymFloat(var)
            if type_.name == "str":
                length = self.fresh_int(f"{prefix}.length")
                self.add_fact(length >= 0)
                if register:
                    self.register_display(length, f"{prefix}.length")
                return SymStr(length, self.fresh_str_id(prefix))
        if isinstance(type_, WeightsType):
            size = self.fresh_int(f"{prefix}.size")
            self.add_fact(size >= 0)
            if register:
                self.register_display(size, f"{prefix}.size")
            return SymWeights(size)
        if isinstance(type_, TensorType):
            return self._fresh_sym_tensor(len(type_.dims), prefix, prefix if register else None)
        if isinstance(type_, SliceType):
            elem_name = type_.elem.name  # type: ignore[union-attr]
            return self._fresh_sym_slice(elem_name, prefix, prefix if register else None)
        if isinstance(type_, StructType):
            decl = self.structs[type_.name]
            fields = tuple(
                (f.name, self.fresh_sym(f.type, f"{prefix}.{f.name}", register))
                for f in decl.fields
            )
            return SymStruct(type_.name, fields)
        if isinstance(type_, ToolResultType):
            ok = self.fresh_sym(type_.inner, f"{prefix}.ok", register)
            err_length = self.fresh_int(f"{prefix}.err.length")
            self.add_fact(err_length >= 0)
            if register:
                self.register_display(err_length, f"{prefix}.err.length")
            return SymToolResult(ok, SymStr(err_length, self.fresh_str_id(f"{prefix}.err")))
        raise AssertionError(f"unknown type {type_!r}")

    def next_fresh_sym(self, type_: Type, callee: str) -> Sym:
        self.fresh_counter += 1
        return self.fresh_sym(type_, f"{callee}#{self.fresh_counter}")

    def fresh_sym_like(self, sym: Sym, prefix: str, register_name: str | None = None) -> Sym:
        if isinstance(sym, SymInt):
            var = self.fresh_int(prefix)
            if register_name is not None:
                self.register_display(var, register_name)
            return SymInt(var)
        if isinstance(sym, SymBool):
            var = z3.Bool(prefix)
            if register_name is not None:
                self.register_display(var, register_name)
            return SymBool(var)
        if isinstance(sym, SymFloat):
            var = z3.Real(prefix)
            if register_name is not None:
                self.register_display(var, register_name)
            return SymFloat(var)
        if isinstance(sym, SymStr):
            length = self.fresh_int(f"{prefix}.length")
            self.add_fact(length >= 0)
            if register_name is not None:
                self.register_display(length, f"{register_name}.length")
            return SymStr(length, self.fresh_str_id(prefix))
        if isinstance(sym, SymWeights):
            size = self.fresh_int(f"{prefix}.size")
            self.add_fact(size >= 0)
            if register_name is not None:
                self.register_display(size, f"{register_name}.size")
            return SymWeights(size)
        if isinstance(sym, SymTensor):
            return self._fresh_sym_tensor(
                sym.rank, prefix, register_name if register_name is not None else None
            )
        if isinstance(sym, SymSlice):
            return self._fresh_sym_slice(
                sym.elem_type, prefix, register_name if register_name is not None else None
            )
        if isinstance(sym, SymStruct):
            fields = tuple(
                (
                    fname,
                    self.fresh_sym_like(
                        fsym,
                        f"{prefix}.{fname}",
                        f"{register_name}.{fname}" if register_name else None,
                    ),
                )
                for fname, fsym in sym.fields
            )
            return SymStruct(sym.type_name, fields)
        if isinstance(sym, SymToolResult):
            ok = self.fresh_sym_like(sym.ok, f"{prefix}.ok", f"{register_name}.ok" if register_name else None)
            err = self.fresh_sym_like(sym.err, f"{prefix}.err", f"{register_name}.err" if register_name else None)
            return SymToolResult(ok, err)  # type: ignore[arg-type]
        raise AssertionError(f"unknown sym {sym!r}")

    def ite_sym(self, cond, then_sym: Sym, else_sym: Sym) -> Sym:
        if isinstance(then_sym, SymInt):
            assert isinstance(else_sym, SymInt)
            return SymInt(z3.If(cond, then_sym.value, else_sym.value))
        if isinstance(then_sym, SymBool):
            assert isinstance(else_sym, SymBool)
            return SymBool(z3.If(cond, then_sym.value, else_sym.value))
        if isinstance(then_sym, SymFloat):
            assert isinstance(else_sym, SymFloat)
            return SymFloat(z3.If(cond, then_sym.value, else_sym.value))
        if isinstance(then_sym, SymStr):
            assert isinstance(else_sym, SymStr)
            return SymStr(
                z3.If(cond, then_sym.length, else_sym.length),
                z3.If(cond, then_sym.sym_id, else_sym.sym_id),
            )
        if isinstance(then_sym, SymWeights):
            assert isinstance(else_sym, SymWeights)
            return SymWeights(z3.If(cond, then_sym.size, else_sym.size))
        if isinstance(then_sym, SymTensor):
            assert isinstance(else_sym, SymTensor) and then_sym.rank == else_sym.rank
            return SymTensor(tuple(z3.If(cond, td, ed) for td, ed in zip(then_sym.dims, else_sym.dims)))
        if isinstance(then_sym, SymSlice):
            assert isinstance(else_sym, SymSlice)
            id_arr = (
                z3.If(cond, then_sym.str_id_array, else_sym.str_id_array)
                if then_sym.str_id_array is not None and else_sym.str_id_array is not None
                else None
            )
            return SymSlice(
                then_sym.elem_type,
                z3.If(cond, then_sym.length, else_sym.length),
                z3.If(cond, then_sym.array, else_sym.array),
                id_arr,
            )
        if isinstance(then_sym, SymStruct):
            assert isinstance(else_sym, SymStruct)
            return SymStruct(
                then_sym.type_name,
                tuple(
                    (fname, self.ite_sym(cond, ts, es))
                    for (fname, ts), (_, es) in zip(then_sym.fields, else_sym.fields)
                ),
            )
        if isinstance(then_sym, SymToolResult):
            assert isinstance(else_sym, SymToolResult)
            err = self.ite_sym(cond, then_sym.err, else_sym.err)
            assert isinstance(err, SymStr)
            return SymToolResult(self.ite_sym(cond, then_sym.ok, else_sym.ok), err)
        raise AssertionError(f"unknown sym {then_sym!r}")

    # Environment

    def lookup(self, name: str) -> Sym:
        for scope in reversed(self.env):
            if name in scope:
                return scope[name]
        raise AssertionError(f"unbound identifier {name} in verifier (typecheck should have rejected)")

    # Contract translation (obligations checked when verifying declaring fn)

    def translate_contracts(
        self,
        decl: FunctionDecl,
        clauses,
        param_syms: dict[str, Sym],
        result_sym,
        *,
        check_safety: bool = True,
    ):
        outer_obligations = self.check_obligations
        outer_in_contract = self.in_contract
        if not check_safety:
            self.check_obligations = False
        self.in_contract = True
        outer_result = self.result_sym
        self.env.append(dict(param_syms))
        self.result_sym = result_sym
        try:
            translated = [self.eval_expr(clause.expr) for clause in clauses]
        finally:
            self.env.pop()
            self.result_sym = outer_result
            self.check_obligations = outer_obligations
            self.in_contract = outer_in_contract
        return [sym.value for sym in translated]

    def _probe_cvc5_sanity(self, cvc5_bin: str) -> None:
        span = self.program.functions[0].span if self.program.functions else Span("<program>", 1, 1)
        for query, expected in (("(set-logic ALL)\n(assert true)\n(check-sat)\n", "sat"), ("(set-logic ALL)\n(assert false)\n(check-sat)\n", "unsat")):
            try:
                proc = subprocess.run(
                    [cvc5_bin, "--lang=smt2", "--tlimit=5000"],
                    input=query,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise VerificationError(
                    span, "<dual-solver>", f"dual-solver failed to execute cvc5 ({exc})",
                    timed_out=True, solver_label="z3 + cvc5",
                ) from exc
            out_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            if proc.returncode != 0 or out_lines != [expected]:
                raise VerificationError(
                    span, "<dual-solver>",
                    f"cvc5 sanity probe failed (expected '{expected}', got {out_lines!r}, rc={proc.returncode})",
                    timed_out=True, solver_label="z3 + cvc5",
                )

    # Callee may-mutate analysis: per-param bitmask over the struct's field
    # indices whose slice elements may be written through that parameter
    # (directly, or transitively by passing the whole struct onward).

    def _mm_expr_mask(self, expr: Expr, param_name: str, mm: dict[str, list[int]]) -> int:
        if isinstance(expr, CallExpr):
            mask = 0
            muts = mm.get(expr.name)
            if muts is not None:
                for i, arg in enumerate(expr.args):
                    if i < len(muts) and isinstance(arg, Ident) and arg.name == param_name:
                        mask |= muts[i]
            for arg in expr.args:
                mask |= self._mm_expr_mask(arg, param_name, mm)
            return mask
        if isinstance(expr, UnaryOp):
            return self._mm_expr_mask(expr.operand, param_name, mm)
        if isinstance(expr, BinaryOp):
            return self._mm_expr_mask(expr.left, param_name, mm) | self._mm_expr_mask(
                expr.right, param_name, mm
            )
        if isinstance(expr, FieldAccess):
            return self._mm_expr_mask(expr.obj, param_name, mm)
        if isinstance(expr, IndexExpr):
            return self._mm_expr_mask(expr.obj, param_name, mm) | self._mm_expr_mask(
                expr.index, param_name, mm
            )
        if isinstance(expr, StructLit):
            mask = 0
            for _, fexpr in expr.fields:
                mask |= self._mm_expr_mask(fexpr, param_name, mm)
            return mask
        return 0

    def _mm_stmts_mask(self, stmts, param_name: str, field_index: dict[str, int], mm) -> int:
        mask = 0
        for stmt in stmts:
            if isinstance(stmt, IndexAssignStmt):
                if isinstance(stmt.target, FieldAccess) and isinstance(stmt.target.obj, Ident):
                    if stmt.target.obj.name == param_name and stmt.target.field in field_index:
                        mask |= 1 << field_index[stmt.target.field]
                mask |= self._mm_expr_mask(stmt.index, param_name, mm)
                mask |= self._mm_expr_mask(stmt.value, param_name, mm)
            elif isinstance(stmt, LetStmt):
                mask |= self._mm_expr_mask(stmt.value, param_name, mm)
            elif isinstance(stmt, AssignStmt):
                mask |= self._mm_expr_mask(stmt.value, param_name, mm)
            elif isinstance(stmt, FieldAssignStmt):
                mask |= self._mm_expr_mask(stmt.value, param_name, mm)
            elif isinstance(stmt, ReturnStmt):
                mask |= self._mm_expr_mask(stmt.expr, param_name, mm)
            elif isinstance(stmt, ExprStmt):
                mask |= self._mm_expr_mask(stmt.expr, param_name, mm)
            elif isinstance(stmt, IfStmt):
                mask |= self._mm_expr_mask(stmt.cond, param_name, mm)
                mask |= self._mm_stmts_mask(stmt.then_body, param_name, field_index, mm)
                if isinstance(stmt.else_body, IfStmt):
                    mask |= self._mm_stmts_mask((stmt.else_body,), param_name, field_index, mm)
                elif stmt.else_body is not None:
                    mask |= self._mm_stmts_mask(stmt.else_body, param_name, field_index, mm)
            elif isinstance(stmt, WhileStmt):
                mask |= self._mm_expr_mask(stmt.cond, param_name, mm)
                mask |= self._mm_stmts_mask(stmt.body, param_name, field_index, mm)
            elif isinstance(stmt, MatchStmt):
                mask |= self._mm_expr_mask(stmt.expr, param_name, mm)
                mask |= self._mm_stmts_mask(stmt.ok_body, param_name, field_index, mm)
                mask |= self._mm_stmts_mask(stmt.err_body, param_name, field_index, mm)
        return mask

    def _compute_may_mutate(self) -> None:
        mm: dict[str, list[int]] = {
            f.name: [0] * len(f.params)
            for f in self.program.functions
            if not f.is_spec
        }
        changed = True
        while changed:
            changed = False
            for f in self.program.functions:
                if f.is_spec:
                    continue
                for i, param in enumerate(f.params):
                    field_index: dict[str, int] = {}
                    if isinstance(param.type, StructType):
                        field_index = {
                            fld.name: idx
                            for idx, fld in enumerate(self.structs[param.type.name].fields)
                        }
                    new_mask = self._mm_stmts_mask(f.body, param.name, field_index, mm)
                    merged = mm[f.name][i] | new_mask
                    if merged != mm[f.name][i]:
                        mm[f.name][i] = merged
                        changed = True
        self._may_mutate = mm

    def _havoc_slice_fields(self, sym: Sym, mask: int | None = None) -> Sym:
        if isinstance(sym, SymStruct) and mask is not None:
            return SymStruct(
                sym.type_name,
                tuple(
                    (
                        fname,
                        self._havoc_slice_fields(fsym)
                        if mask & (1 << idx)
                        else fsym,
                    )
                    for idx, (fname, fsym) in enumerate(sym.fields)
                ),
            )
        if isinstance(sym, SymSlice):
            self.fresh_counter += 1
            prefix = f"havoc#{self.fresh_counter}"
            if sym.elem_type == "str":
                return SymSlice(
                    "str",
                    sym.length,
                    z3.Array(f"{prefix}.arr", z3.IntSort(), z3.IntSort()),
                    z3.Array(f"{prefix}.id_arr", z3.IntSort(), z3.IntSort()),
                )
            sort = {"int": z3.IntSort(), "f32": z3.RealSort(), "bool": z3.BoolSort()}[
                sym.elem_type
            ]
            return SymSlice(
                sym.elem_type,
                sym.length,
                z3.Array(f"{prefix}.arr", z3.IntSort(), sort),
            )
        if isinstance(sym, SymStruct):
            return SymStruct(
                sym.type_name,
                tuple((fname, self._havoc_slice_fields(fsym)) for fname, fsym in sym.fields),
            )
        if isinstance(sym, SymToolResult):
            return SymToolResult(self._havoc_slice_fields(sym.ok), sym.err)
        return sym

    # Function verification

    def _compute_sccs(self) -> dict[str, int]:
        from .parser import CallExpr

        def _body_callees(node) -> set[str]:
            out: set[str] = set()
            if node is None:
                return out
            if isinstance(node, CallExpr):
                out.add(node.name)
                for a in node.args:
                    out.update(_body_callees(a))
            elif isinstance(node, (list, tuple)):
                for x in node:
                    out.update(_body_callees(x))
            elif hasattr(node, "__dict__"):
                for v in node.__dict__.values():
                    if isinstance(v, (list, tuple)) or hasattr(v, "__dict__"):
                        out.update(_body_callees(v))
            return out

        fn_map = {f.name: f for f in self.program.functions if not f.is_spec}
        index_counter = [0]
        indices: dict[str, int] = {}
        lowlink: dict[str, int] = {}
        stack: list[str] = []
        on_stack: set[str] = set()
        scc_map: dict[str, int] = {}
        scc_id = [0]

        def strongconnect(v: str):
            indices[v] = lowlink[v] = index_counter[0]
            index_counter[0] += 1
            stack.append(v)
            on_stack.add(v)
            fn = fn_map.get(v)
            if fn is not None:
                for callee in _body_callees(fn.body):
                    if callee not in fn_map:
                        continue
                    if callee not in indices:
                        strongconnect(callee)
                        lowlink[v] = min(lowlink[v], lowlink[callee])
                    elif callee in on_stack:
                        lowlink[v] = min(lowlink[v], indices[callee])
            if lowlink[v] == indices[v]:
                cid = scc_id[0]
                scc_id[0] += 1
                while True:
                    w = stack.pop()
                    on_stack.remove(w)
                    scc_map[w] = cid
                    if w == v:
                        break

        for name in fn_map:
            if name not in indices:
                strongconnect(name)
        self._scc_map = scc_map
        return scc_map

    def _same_scc(self, caller: str | None, callee: str) -> bool:
        if not caller:
            return False
        if caller == callee:
            return True
        scc_map = getattr(self, "_scc_map", None)
        if scc_map is None:
            scc_map = self._compute_sccs()
        c1 = scc_map.get(caller)
        c2 = scc_map.get(callee)
        return c1 is not None and c1 == c2

    def verify_program(self):
        scc_map = self._compute_sccs()
        self._compute_may_mutate()
        if self.cache_stats is not None:
            self.cache_stats["cached_functions"] = 0
            self.cache_stats["checked_functions"] = 0

        if self.dual_solver:
            self.cvc5_bin = self._resolve_cvc5_bin()
            self._probe_cvc5_sanity(self.cvc5_bin)
        if not self.use_cache:
            fns = [f for f in self.program.functions if not f.is_spec]
            workers = self.jobs if self.jobs > 0 else min(4, os.cpu_count() or 1)
            if self.jobs != 1 and workers > 1 and len(fns) >= 8:
                self._verify_program_parallel(fns, workers)
                return
            for function in fns:
                if self.cache_stats is not None:
                    self.cache_stats["checked_functions"] += 1
                self._timed_verify(function)
            return

        cache_dir = resolve_cache_dir(self.allow_tool_overrides)
        solvers = ["z3", "cvc5"] if self.dual_solver else ["z3"]
        for function in self.program.functions:
            if function.is_spec:
                continue
            key = compute_function_proof_key(
                self.program,
                function,
                version=self.version,
                solvers=solvers,
                sandbox=self.sandbox,
                sandbox_policy=self.sandbox_policy,
                may_mutate=self._may_mutate,
                scc_map=scc_map,
            )
            if read_cache_receipt(
                cache_dir,
                key,
                version=self.version,
                solvers=solvers,
                function_name=function.name,
            ):
                if self.cache_stats is not None:
                    self.cache_stats["cached_functions"] += 1
                continue
            if self.cache_stats is not None:
                self.cache_stats["checked_functions"] += 1
            self._timed_verify(function)
            write_cache_receipt(
                cache_dir,
                key,
                version=self.version,
                solvers=solvers,
                function_name=function.name,
            )

    def _timed_verify(self, function: FunctionDecl) -> None:
        t0 = time.perf_counter()
        try:
            self.verify_function(function)
        finally:
            if self.proof_timings is not None:
                self.proof_timings[function.name] = time.perf_counter() - t0

    def _verify_program_parallel(self, fns, workers: int) -> None:
        import multiprocessing as mp

        workers = max(1, min(workers, len(fns)))
        kwargs = dict(
            timeout_ms=self.timeout_ms,
            dual_solver=self.dual_solver,
            allow_tool_overrides=self.allow_tool_overrides,
            sandbox=self.sandbox,
            sandbox_policy=self.sandbox_policy,
            use_cache=False,
            cache_stats=None,
            version=self.version,
        )
        ctx = mp.get_context("fork")
        errors: dict[str, tuple] = {}
        from concurrent.futures import ProcessPoolExecutor, as_completed

        executor = ProcessPoolExecutor(
            workers,
            mp_context=ctx,
            initializer=_proof_worker_init,
            initargs=(self.program, kwargs, self.mem_limit_mb),
        )
        try:
            futs = {executor.submit(_proof_worker, f.name): f.name for f in fns}
            for fut in as_completed(futs):
                name, dur, err = fut.result()
                if self.proof_timings is not None:
                    self.proof_timings[name] = dur
                if self.cache_stats is not None:
                    self.cache_stats["checked_functions"] += 1
                if err is not None:
                    errors[name] = err
        except VerificationError:
            raise
        except Exception as exc:
            # Worker OOM/crash/broken pool must fail closed as a Stage 3
            # verification failure, never fall through to success.
            span = fns[0].span if fns else Span("<program>", 1, 1)
            raise VerificationError(
                span,
                "<parallel-proof>",
                f"parallel proof worker failed (OOM/crash): {type(exc).__name__}: {exc}",
                timed_out=True,
            ) from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
        if errors:
            for function in fns:
                if function.name in errors:
                    file, line, col, fn_name, desc, cex, timed_out, label, note = errors[
                        function.name
                    ]
                    raise VerificationError(
                        Span(file, line, col),
                        fn_name,
                        desc,
                        counterexample=cex,
                        timed_out=timed_out,
                        solver_label=label,
                        extra_note=note,
                    )

    def verify_function(self, function: FunctionDecl):
        self.current_function = function.name
        self.solver = z3.Solver()
        self.solver.set("timeout", self.timeout_ms)
        self.env = [{}]
        self.display_vars = []
        self._display_seen = set()
        self.fresh_counter = 0
        self.check_obligations = True
        self.result_sym = None
        self.literal_ids = {}
        self.str_id_counter = 0
        self.argc_var = None
        self._guard_facts = []
        self._sandbox_path_guards = []
        self._sandbox_cmd_guards = []
        self._sandbox_argv_guards = []
        self.entry_decreases_sym = None

        param_syms = self.make_param_syms(function)
        self.entry_param_syms = dict(param_syms)
        self.env[0].update(param_syms)

        requires = [c for c in function.contracts if c.kind == "requires"]
        dec_clauses = [c for c in function.contracts if c.kind == "decreases"]
        outer_in_contract = self.in_contract
        self.in_contract = True
        self.env.append(dict(param_syms))
        try:
            for clause in requires:
                sym = self.eval_expr(clause.expr)
                self.solver.add(sym.value)
            if dec_clauses:
                dec_sym = self.eval_expr(dec_clauses[0].expr)
                assert isinstance(dec_sym, SymInt)
                self.prove_unsat(
                    dec_sym.value < 0,
                    dec_clauses[0].span,
                    f"function '{function.name}' decreases measure must be >= 0 on entry",
                )
                self.entry_decreases_sym = dec_sym.value
        finally:
            self.env.pop()
            self.in_contract = outer_in_contract

        self.check_block(function.body, top_level=True)

    def make_param_syms(self, function: FunctionDecl) -> dict[str, Sym]:
        syms: dict[str, Sym] = {}
        int_vars: dict[str, z3.ArithRef] = {}

        for param in function.params:
            type_ = param.type
            if isinstance(type_, ScalarType) and type_.name == "int":
                var = self.fresh_int(param.name)
                self.register_display(var, param.name)
                int_vars[param.name] = var
                syms[param.name] = SymInt(var)
            elif isinstance(type_, ScalarType) and type_.name == "bool":
                var = z3.Bool(param.name)
                self.register_display(var, param.name)
                syms[param.name] = SymBool(var)
            elif isinstance(type_, ScalarType) and type_.name == "f32":
                var = z3.Real(param.name)
                self.register_display(var, param.name)
                syms[param.name] = SymFloat(var)
            elif isinstance(type_, ScalarType) and type_.name == "str":
                length = self.fresh_int(f"{param.name}.length")
                self.solver.add(length >= 0)
                self.register_display(length, f"{param.name}.length")
                syms[param.name] = SymStr(length, self.fresh_str_id(param.name))
            elif isinstance(type_, WeightsType):
                size = self.fresh_int(f"{param.name}.size")
                self.solver.add(size >= 0)
                self.register_display(size, f"{param.name}.size")
                syms[param.name] = SymWeights(size)

        dim_vars: dict[str, z3.ArithRef] = dict(int_vars)

        def dim_expr(dim, display: str):
            if isinstance(dim, IntLit):
                return z3.IntVal(dim.value)
            if dim.name in dim_vars:
                var = dim_vars[dim.name]
                self.register_display(var, display)
                return var
            var = z3.Int(f"dim:{dim.name}")
            self.solver.add(var > 0, var <= INT64_MAX)
            dim_vars[dim.name] = var
            self.register_display(var, display)
            return var

        for param in function.params:
            if isinstance(param.type, TensorType):
                rank = len(param.type.dims)
                dims = tuple(
                    dim_expr(
                        dim_node,
                        f"{param.name}.{('rows' if i == 0 else 'cols') if rank == 2 else f'dim{i}'}",
                    )
                    for i, dim_node in enumerate(param.type.dims)
                )
                syms[param.name] = SymTensor(dims)
            elif isinstance(param.type, (ToolResultType, SliceType, StructType)):
                syms[param.name] = self.fresh_sym(param.type, param.name, register=True)

        def collect_vars(sym: Sym):
            if isinstance(sym, SymTensor):
                return list(sym.dims)
            if isinstance(sym, SymStr):
                return [sym.length]
            if isinstance(sym, SymWeights):
                return [sym.size]
            if isinstance(sym, SymSlice):
                return [sym.length]
            if isinstance(sym, SymStruct):
                out = []
                for _, fsym in sym.fields:
                    out.extend(collect_vars(fsym))
                return out
            if isinstance(sym, SymToolResult):
                return collect_vars(sym.ok) + collect_vars(sym.err)
            return [sym.value]

        display_by_id = {id(var): (var, name) for var, name in self.display_vars}
        ordered = []
        seen = set()
        for param in function.params:
            for var in collect_vars(syms[param.name]):
                if id(var) in display_by_id and id(var) not in seen:
                    seen.add(id(var))
                    ordered.append(display_by_id[id(var)])
        self.display_vars = ordered + [
            entry for entry in self.display_vars if id(entry[0]) not in seen
        ]
        return syms

    # Statements

    def check_block(self, statements, top_level: bool = False):
        if not top_level:
            self.env.append({})
        try:
            for stmt in statements:
                self.check_stmt(stmt)
                if self.stmt_returns(stmt):
                    break
        finally:
            if not top_level:
                self.env.pop()

    def block_returns(self, statements) -> bool:
        return any(self.stmt_returns(stmt) for stmt in statements)

    def stmt_returns(self, stmt: Stmt) -> bool:
        if isinstance(stmt, ReturnStmt):
            return True
        if isinstance(stmt, IfStmt):
            if not self.block_returns(stmt.then_body):
                return False
            if isinstance(stmt.else_body, IfStmt):
                return self.stmt_returns(stmt.else_body)
            if stmt.else_body is None:
                return False
            return self.block_returns(stmt.else_body)
        if isinstance(stmt, MatchStmt):
            return self.block_returns(stmt.ok_body) and self.block_returns(stmt.err_body)
        return False

    def snapshot_env(self) -> list[dict[str, Sym]]:
        return [dict(scope) for scope in self.env]

    def restore_env(self, snap: list[dict[str, Sym]]) -> None:
        self.env = [dict(scope) for scope in snap]

    def merge_env(self, cond, left_env: list[dict[str, Sym]], right_env: list[dict[str, Sym]]) -> None:
        for scope, left_scope, right_scope in zip(self.env, left_env, right_env):
            for name in list(scope.keys()):
                if left_scope[name] is not right_scope[name]:
                    scope[name] = self.ite_sym(cond, left_scope[name], right_scope[name])

    def eval_spec_expr(self, expr: Expr, *, check_safety: bool = True) -> Sym:
        outer_obligations = self.check_obligations
        outer_in_contract = self.in_contract
        if not check_safety:
            self.check_obligations = False
        self.in_contract = True
        try:
            return self.eval_expr(expr)
        finally:
            self.check_obligations = outer_obligations
            self.in_contract = outer_in_contract

    def _assigned_vars_expr(self, expr: Expr, outer_names: set[str], locals_here: set[str]) -> set[str]:
        assigned: set[str] = set()
        if isinstance(expr, CallExpr):
            muts = self._may_mutate.get(expr.name, [])
            for i, arg in enumerate(expr.args):
                if i < len(muts) and muts[i] != 0 and isinstance(arg, Ident):
                    if arg.name in outer_names and arg.name not in locals_here:
                        assigned.add(arg.name)
                assigned |= self._assigned_vars_expr(arg, outer_names, locals_here)
        elif isinstance(expr, UnaryOp):
            assigned |= self._assigned_vars_expr(expr.operand, outer_names, locals_here)
        elif isinstance(expr, BinaryOp):
            assigned |= self._assigned_vars_expr(expr.left, outer_names, locals_here)
            assigned |= self._assigned_vars_expr(expr.right, outer_names, locals_here)
        elif isinstance(expr, FieldAccess):
            assigned |= self._assigned_vars_expr(expr.obj, outer_names, locals_here)
        elif isinstance(expr, IndexExpr):
            assigned |= self._assigned_vars_expr(expr.obj, outer_names, locals_here)
            assigned |= self._assigned_vars_expr(expr.index, outer_names, locals_here)
        elif isinstance(expr, StructLit):
            for _, fexpr in expr.fields:
                assigned |= self._assigned_vars_expr(fexpr, outer_names, locals_here)
        return assigned

    def _assigned_vars(self, stmts, outer_names: set[str], local_names: set[str]) -> set[str]:
        assigned: set[str] = set()
        locals_here = set(local_names)
        for stmt in stmts:
            if isinstance(stmt, LetStmt):
                assigned |= self._assigned_vars_expr(stmt.value, outer_names, locals_here)
                locals_here.add(stmt.name)
            elif isinstance(stmt, AssignStmt):
                assigned |= self._assigned_vars_expr(stmt.value, outer_names, locals_here)
                if stmt.name in outer_names and stmt.name not in locals_here:
                    assigned.add(stmt.name)
            elif isinstance(stmt, FieldAssignStmt):
                assigned |= self._assigned_vars_expr(stmt.value, outer_names, locals_here)
                if stmt.obj_name in outer_names and stmt.obj_name not in locals_here:
                    assigned.add(stmt.obj_name)
            elif isinstance(stmt, IndexAssignStmt):
                assigned |= self._assigned_vars_expr(stmt.index, outer_names, locals_here)
                assigned |= self._assigned_vars_expr(stmt.value, outer_names, locals_here)
                root = stmt.target.name if isinstance(stmt.target, Ident) else stmt.target.obj.name
                if root in outer_names and root not in locals_here:
                    assigned.add(root)
            elif isinstance(stmt, ReturnStmt):
                assigned |= self._assigned_vars_expr(stmt.expr, outer_names, locals_here)
            elif isinstance(stmt, ExprStmt):
                assigned |= self._assigned_vars_expr(stmt.expr, outer_names, locals_here)
            elif isinstance(stmt, IfStmt):
                assigned |= self._assigned_vars_expr(stmt.cond, outer_names, locals_here)
                assigned |= self._assigned_vars(stmt.then_body, outer_names, locals_here)
                if isinstance(stmt.else_body, IfStmt):
                    assigned |= self._assigned_vars((stmt.else_body,), outer_names, locals_here)
                elif stmt.else_body is not None:
                    assigned |= self._assigned_vars(stmt.else_body, outer_names, locals_here)
            elif isinstance(stmt, MatchStmt):
                assigned |= self._assigned_vars_expr(stmt.expr, outer_names, locals_here)
                assigned |= self._assigned_vars(stmt.ok_body, outer_names, locals_here | {stmt.ok_param})
                assigned |= self._assigned_vars(stmt.err_body, outer_names, locals_here | {stmt.err_param})
            elif isinstance(stmt, WhileStmt):
                assigned |= self._assigned_vars_expr(stmt.cond, outer_names, locals_here)
                assigned |= self._assigned_vars(stmt.body, outer_names, locals_here)
        return assigned

    def _havoc_vars(self, names: list[str], register: bool = True) -> None:
        for name in names:
            for scope in reversed(self.env):
                if name in scope:
                    self.fresh_counter += 1
                    scope[name] = self.fresh_sym_like(
                        scope[name],
                        f"{name}#{self.fresh_counter}",
                        register_name=name if register else None,
                    )
                    break

    def check_stmt(self, stmt: Stmt):
        if isinstance(stmt, LetStmt):
            self.env[-1][stmt.name] = self.eval_expr(stmt.value)
        elif isinstance(stmt, AssignStmt):
            value_sym = self.eval_expr(stmt.value)
            for scope in reversed(self.env):
                if stmt.name in scope:
                    scope[stmt.name] = value_sym
                    return
            raise AssertionError(f"unbound identifier {stmt.name} in assign")
        elif isinstance(stmt, FieldAssignStmt):
            value_sym = self.eval_expr(stmt.value)
            for scope in reversed(self.env):
                if stmt.obj_name in scope:
                    cur = scope[stmt.obj_name]
                    assert isinstance(cur, SymStruct)
                    scope[stmt.obj_name] = cur.with_field(stmt.field, value_sym)
                    return
            raise AssertionError(f"unbound identifier {stmt.obj_name} in field assign")
        elif isinstance(stmt, IndexAssignStmt):
            idx_sym = self.eval_expr(stmt.index)
            assert isinstance(idx_sym, SymInt)
            val_sym = self.eval_expr(stmt.value)
            if isinstance(stmt.target, Ident):
                root_name = stmt.target.name
                field_name = None
            else:
                assert isinstance(stmt.target, FieldAccess) and isinstance(stmt.target.obj, Ident)
                root_name = stmt.target.obj.name
                field_name = stmt.target.field
            for scope in reversed(self.env):
                if root_name in scope:
                    root_sym = scope[root_name]
                    if field_name is not None:
                        assert isinstance(root_sym, SymStruct)
                        sl = root_sym.get_field(field_name)
                    else:
                        sl = root_sym
                    assert isinstance(sl, SymSlice)
                    if self.check_obligations:
                        self.prove_unsat(
                            z3.Or(idx_sym.value < 0, idx_sym.value >= sl.length),
                            stmt.span,
                            f"slice index out of bounds in {expr_to_string(stmt.target)}[{expr_to_string(stmt.index)}]",
                        )
                    if sl.elem_type == "str":
                        assert isinstance(val_sym, SymStr) and sl.str_id_array is not None
                        new_arr = z3.Store(sl.array, idx_sym.value, val_sym.length)
                        new_id_arr = z3.Store(sl.str_id_array, idx_sym.value, val_sym.sym_id)
                        new_sl = SymSlice("str", sl.length, new_arr, new_id_arr)
                    else:
                        new_arr = z3.Store(sl.array, idx_sym.value, val_sym.value)  # type: ignore[union-attr]
                        new_sl = SymSlice(sl.elem_type, sl.length, new_arr)
                    if field_name is not None:
                        assert isinstance(root_sym, SymStruct)
                        scope[root_name] = root_sym.with_field(field_name, new_sl)
                    else:
                        scope[root_name] = new_sl
                    return
            raise AssertionError(f"unbound identifier {root_name} in index assign")
        elif isinstance(stmt, ReturnStmt):
            self.check_return(stmt)
        elif isinstance(stmt, ExprStmt):
            self.eval_expr(stmt.expr)
        elif isinstance(stmt, IfStmt):
            self.check_if(stmt)
        elif isinstance(stmt, WhileStmt):
            self.check_while(stmt)
        elif isinstance(stmt, MatchStmt):
            self.check_match(stmt)
        else:
            raise AssertionError(f"unknown statement {stmt!r}")

    def check_if(self, stmt: IfStmt):
        cond = self.eval_expr(stmt.cond)
        assert isinstance(cond, SymBool)
        pre_env = self.snapshot_env()

        self.solver.push()
        self.solver.add(cond.value)
        self._guard_facts.append([])
        try:
            self.check_block(stmt.then_body)
            then_returns = self.block_returns(stmt.then_body)
            then_env = self.snapshot_env()
        finally:
            then_facts = self._guard_facts.pop()
            self.solver.pop()
        if not then_returns:
            for fact in then_facts:
                self.add_fact(z3.Implies(cond.value, fact))

        self.restore_env(pre_env)
        if stmt.else_body is not None:
            self.solver.push()
            self.solver.add(z3.Not(cond.value))
            self._guard_facts.append([])
            try:
                if isinstance(stmt.else_body, IfStmt):
                    self.check_stmt(stmt.else_body)
                    else_returns = self.stmt_returns(stmt.else_body)
                else:
                    self.check_block(stmt.else_body)
                    else_returns = self.block_returns(stmt.else_body)
                else_env = self.snapshot_env()
            finally:
                else_facts = self._guard_facts.pop()
                self.solver.pop()
            if not else_returns:
                for fact in else_facts:
                    self.add_fact(z3.Implies(z3.Not(cond.value), fact))
        else:
            else_returns = False
            else_env = pre_env

        if then_returns and not else_returns:
            self.restore_env(else_env)
            self.add_fact(z3.Not(cond.value))
        elif else_returns and not then_returns:
            self.restore_env(then_env)
            self.add_fact(cond.value)
        elif not then_returns and not else_returns:
            self.merge_env(cond.value, then_env, else_env)

    def check_while(self, stmt: WhileStmt):
        for inv in stmt.invariants:
            inv_sym = self.eval_spec_expr(inv)
            assert isinstance(inv_sym, SymBool)
            self.prove_unsat(
                z3.Not(inv_sym.value),
                inv.span,
                f"loop invariant base case failed: {expr_to_string(inv)}",
            )

        outer_names = {name for scope in self.env for name in scope}
        modified = sorted(
            self._assigned_vars(stmt.body, outer_names, set())
            | self._assigned_vars_expr(stmt.cond, outer_names, set())
        )

        pre_env = self.snapshot_env()
        saved_display = list(self.display_vars)
        saved_seen = set(self._display_seen)
        self.solver.push()
        self._guard_facts.append([])
        try:
            self._havoc_vars(modified, register=True)
            for inv in stmt.invariants:
                inv_sym = self.eval_spec_expr(inv)
                assert isinstance(inv_sym, SymBool)
                self.solver.add(inv_sym.value)

            cond = self.eval_expr(stmt.cond)
            assert isinstance(cond, SymBool)
            self.solver.add(cond.value)

            old_dec = self.eval_spec_expr(stmt.decreases)
            assert isinstance(old_dec, SymInt)
            self.prove_unsat(
                old_dec.value < 0,
                stmt.decreases.span,
                f"loop decreases measure may be negative: {expr_to_string(stmt.decreases)} >= 0",
            )

            self.check_block(stmt.body)
            if not self.block_returns(stmt.body):
                for inv in stmt.invariants:
                    post_inv = self.eval_spec_expr(inv)
                    assert isinstance(post_inv, SymBool)
                    self.prove_unsat(
                        z3.Not(post_inv.value),
                        inv.span,
                        f"loop invariant not preserved: {expr_to_string(inv)}",
                    )
                new_dec = self.eval_spec_expr(stmt.decreases)
                assert isinstance(new_dec, SymInt)
                self.prove_unsat(
                    z3.Not(z3.And(new_dec.value >= 0, new_dec.value < old_dec.value)),
                    stmt.decreases.span,
                    f"loop decreases measure not strictly decreasing: {expr_to_string(stmt.decreases)}",
                )
        finally:
            self._guard_facts.pop()
            self.solver.pop()
            self.restore_env(pre_env)
            self.display_vars = saved_display
            self._display_seen = saved_seen

        self._havoc_vars(modified, register=True)
        for inv in stmt.invariants:
            inv_sym = self.eval_spec_expr(inv)
            assert isinstance(inv_sym, SymBool)
            self.add_fact(inv_sym.value)
        prev_while_post = self._in_while_post
        self._in_while_post = True
        try:
            post_cond = self.eval_spec_expr(stmt.cond)
        finally:
            self._in_while_post = prev_while_post
        assert isinstance(post_cond, SymBool)
        self.add_fact(z3.Not(post_cond.value))

    def check_match(self, stmt: MatchStmt):
        scrutinee = self.eval_expr(stmt.expr)
        assert isinstance(scrutinee, SymToolResult)
        self.fresh_counter += 1
        ok_cond = z3.Bool(f"match_ok#{self.fresh_counter}")
        pre_env = self.snapshot_env()

        self.solver.push()
        self.solver.add(ok_cond)
        self._guard_facts.append([])
        self.env.append({stmt.ok_param: scrutinee.ok})
        try:
            for inner in stmt.ok_body:
                self.check_stmt(inner)
                if self.stmt_returns(inner):
                    break
            ok_returns = self.block_returns(stmt.ok_body)
            self.env.pop()
            ok_env = self.snapshot_env()
        finally:
            ok_facts = self._guard_facts.pop()
            self.solver.pop()
        if not ok_returns:
            for fact in ok_facts:
                self.add_fact(z3.Implies(ok_cond, fact))

        self.restore_env(pre_env)
        self.solver.push()
        self.solver.add(z3.Not(ok_cond))
        self._guard_facts.append([])
        self.env.append({stmt.err_param: scrutinee.err})
        try:
            for inner in stmt.err_body:
                self.check_stmt(inner)
                if self.stmt_returns(inner):
                    break
            err_returns = self.block_returns(stmt.err_body)
            self.env.pop()
            err_env = self.snapshot_env()
        finally:
            err_facts = self._guard_facts.pop()
            self.solver.pop()
        if not err_returns:
            for fact in err_facts:
                self.add_fact(z3.Implies(z3.Not(ok_cond), fact))

        if ok_returns and not err_returns:
            self.restore_env(err_env)
            self.add_fact(z3.Not(ok_cond))
        elif err_returns and not ok_returns:
            self.restore_env(ok_env)
            self.add_fact(ok_cond)
        elif not ok_returns and not err_returns:
            self.merge_env(ok_cond, ok_env, err_env)

    def check_return(self, stmt: ReturnStmt):
        function = self.functions[self.current_function]
        result_sym = self.eval_expr(stmt.expr)
        ensures = [c for c in function.contracts if c.kind == "ensures"]
        if ensures:
            # Ensures clauses refer to parameter values at function entry.
            param_syms = {
                param.name: self.entry_param_syms[param.name] for param in function.params
            }
            translated = self.translate_contracts(function, ensures, param_syms, result_sym)
            description = f"{function.name} ensures " + " && ".join(
                expr_to_string(clause.expr) for clause in ensures
            )
            self.prove_unsat(z3.Not(z3.And(translated)), stmt.span, description)

    # Expressions

    def eval_expr(self, expr: Expr) -> Sym:
        if isinstance(expr, IntLit):
            return SymInt(z3.IntVal(expr.value))
        if isinstance(expr, FloatLit):
            return SymFloat(z3.RealVal(str(expr.value)))
        if isinstance(expr, BoolLit):
            return SymBool(z3.BoolVal(expr.value))
        if isinstance(expr, StrLit):
            return SymStr(z3.IntVal(len(expr.value.encode("utf-8"))), self.literal_str_id(expr.value))
        if isinstance(expr, Ident):
            if expr.name == "result":
                assert self.result_sym is not None
                return self.result_sym
            return self.lookup(expr.name)
        if isinstance(expr, UnaryOp):
            return self.eval_unary(expr)
        if isinstance(expr, BinaryOp):
            return self.eval_binary(expr)
        if isinstance(expr, FieldAccess):
            obj = self.eval_expr(expr.obj)
            if isinstance(obj, SymTensor):
                return SymInt(obj.get_dim_field(expr.field))
            if isinstance(obj, SymWeights):
                return SymInt(obj.size)
            if isinstance(obj, SymSlice):
                return SymInt(obj.length)
            if isinstance(obj, SymStruct):
                return obj.get_field(expr.field)
            raise AssertionError(f"field access on {obj!r}")
        if isinstance(expr, StructLit):
            val_by_name = {fname: self.eval_expr(fexpr) for fname, fexpr in expr.fields}
            decl = self.structs[expr.name]
            return SymStruct(expr.name, tuple((f.name, val_by_name[f.name]) for f in decl.fields))
        if isinstance(expr, IndexExpr):
            obj = self.eval_expr(expr.obj)
            idx = self.eval_expr(expr.index)
            assert isinstance(obj, SymSlice) and isinstance(idx, SymInt)
            if self.check_obligations:
                self.prove_unsat(
                    z3.Or(idx.value < 0, idx.value >= obj.length),
                    expr.span,
                    f"slice index out of bounds in {expr_to_string(expr)}",
                )
            raw = z3.Select(obj.array, idx.value)
            if obj.elem_type == "str":
                assert obj.str_id_array is not None
                length = z3.If(raw < 0, z3.IntVal(0), z3.If(raw > INT64_MAX, z3.IntVal(INT64_MAX), raw))
                return SymStr(length, z3.Select(obj.str_id_array, idx.value))
            if obj.elem_type == "int":
                self.add_fact(raw >= INT64_MIN, raw <= INT64_MAX)
                return SymInt(raw)
            if obj.elem_type == "f32":
                return SymFloat(raw)
            return SymBool(raw)
        if isinstance(expr, CallExpr):
            return self.eval_call(expr)
        raise AssertionError(f"unknown expression {expr!r}")

    def eval_unary(self, expr: UnaryOp) -> Sym:
        operand = self.eval_expr(expr.operand)
        if expr.op == "!":
            assert isinstance(operand, SymBool)
            return SymBool(z3.Not(operand.value))
        if isinstance(operand, SymInt):
            result = -operand.value
            self.check_overflow(expr.span, expr, result)
            return SymInt(result)
        assert isinstance(operand, SymFloat)
        return SymFloat(-operand.value)

    def eval_binary(self, expr: BinaryOp) -> Sym:
        op = expr.op
        if op in ("&&", "||"):
            left = self.eval_expr(expr.left)
            assert isinstance(left, SymBool)
            guard = left.value if op == "&&" else z3.Not(left.value)
            if self.solver is not None:
                self.solver.push()
                self.solver.add(guard)
                self._guard_facts.append([])
                try:
                    right = self.eval_expr(expr.right)
                finally:
                    recorded = self._guard_facts.pop()
                    self.solver.pop()
                for fact in recorded:
                    self.add_fact(z3.Implies(guard, fact))
            else:
                right = self.eval_expr(expr.right)
            assert isinstance(right, SymBool)
            return SymBool(z3.And(left.value, right.value) if op == "&&" else z3.Or(left.value, right.value))

        left = self.eval_expr(expr.left)
        right = self.eval_expr(expr.right)

        if op in ("==", "!="):
            if self.in_contract and (isinstance(left, SymFloat) or isinstance(right, SymFloat)):
                raise VerificationError(
                    expr.span,
                    expr_to_string(expr),
                    "f32 comparisons are forbidden inside contracts (Kerb contracts prove exact integer/bool/shape/bounds/sandbox properties, not IEEE-754 floating-point equalities)",
                )
            if isinstance(left, SymFloat) or isinstance(right, SymFloat):
                # f32 is modelled as exact reals; in code (not contracts) a
                # float comparison must be treated as unknown (audit finding
                # 4) so neither branch is provable from the real model.
                self.fresh_counter += 1
                return SymBool(z3.Bool(f"f32cmp#{self.fresh_counter}"))
            return SymBool(self.eval_equality(left, right, op))

        if op in ("<", "<=", ">", ">="):
            if self.in_contract and (isinstance(left, SymFloat) or isinstance(right, SymFloat)):
                raise VerificationError(
                    expr.span,
                    expr_to_string(expr),
                    "f32 comparisons are forbidden inside contracts (Kerb contracts prove exact integer/bool/shape/bounds/sandbox properties, not IEEE-754 floating-point equalities)",
                )
            if isinstance(left, SymFloat) or isinstance(right, SymFloat):
                self.fresh_counter += 1
                return SymBool(z3.Bool(f"f32cmp#{self.fresh_counter}"))
            lv, rv = self.scalar_value(left), self.scalar_value(right)
            if op == "<":
                return SymBool(lv < rv)
            if op == "<=":
                return SymBool(lv <= rv)
            if op == ">":
                return SymBool(lv > rv)
            return SymBool(lv >= rv)

        if isinstance(left, SymFloat):
            assert isinstance(right, SymFloat)
            if op == "+":
                return SymFloat(left.value + right.value)
            if op == "-":
                return SymFloat(left.value - right.value)
            if op == "*":
                return SymFloat(left.value * right.value)
            if op == "/":
                if self.check_obligations:
                    self.prove_unsat(
                        right.value == z3.RealVal("0.0"),
                        expr.span,
                        f"division by zero in {expr_to_string(expr)}",
                    )
                return SymFloat(left.value / right.value)
            raise AssertionError(op)

        assert isinstance(left, SymInt) and isinstance(right, SymInt)
        lv, rv = left.value, right.value
        if op == "+":
            result = lv + rv
            self.check_overflow(expr.span, expr, result)
            return SymInt(result)
        if op == "-":
            result = lv - rv
            self.check_overflow(expr.span, expr, result)
            return SymInt(result)
        if op == "*":
            result = lv * rv
            self.check_overflow(expr.span, expr, result)
            return SymInt(result)
        if op == "/":
            if self.check_obligations:
                self.prove_unsat(rv == 0, expr.span, f"division by zero in {expr_to_string(expr)}")
            result = trunc_div(lv, rv)
            self.check_overflow(
                expr.span, expr, result, extra_condition=z3.And(lv == INT64_MIN, rv == -1)
            )
            return SymInt(result)
        if op == "%":
            if self.check_obligations:
                self.prove_unsat(rv == 0, expr.span, f"division by zero in {expr_to_string(expr)}")
            result = lv - trunc_div(lv, rv) * rv
            if self.check_obligations:
                self.prove_unsat(
                    z3.And(lv == INT64_MIN, rv == -1),
                    expr.span,
                    f"int64 overflow in {expr_to_string(expr)}",
                )
            return SymInt(result)
        raise AssertionError(op)

    def scalar_value(self, sym: Sym):
        if isinstance(sym, SymStr):
            return sym.length
        return sym.value

    def eval_equality(self, left: Sym, right: Sym, op: str):
        if isinstance(left, SymStr) and isinstance(right, SymStr):
            equal = z3.And(left.length == right.length, left.sym_id == right.sym_id)
            return equal if op == "==" else z3.Not(equal)
        lv = left.length if isinstance(left, SymStr) else left.value
        rv = right.length if isinstance(right, SymStr) else right.value
        return lv == rv if op == "==" else lv != rv

    def eval_call(self, expr: CallExpr) -> Sym:
        if expr.name in ("path_safe", "cmd_allowed"):
            args = [self.eval_expr(arg) for arg in expr.args]
            fn = self.path_safe_fn if expr.name == "path_safe" else self.cmd_allowed_fn
            pred = fn(args[0].sym_id, args[1].sym_id)
            if expr.name == "path_safe":
                self._sandbox_path_guards.append((pred, args[1].sym_id, args[0].sym_id))
            else:
                self._sandbox_cmd_guards.append((pred, args[1].sym_id, args[0].sym_id))
            return SymBool(pred)
        if expr.name == "argv_allowed":
            args = [self.eval_expr(arg) for arg in expr.args]
            prog_sym, argv_sym, allowed_sym = args[0], args[1], args[2]
            assert isinstance(prog_sym, SymStr) and isinstance(argv_sym, SymSlice) and isinstance(allowed_sym, SymStr)
            assert argv_sym.str_id_array is not None
            pred = self.argv_allowed_fn(prog_sym.sym_id, argv_sym.length, argv_sym.str_id_array, allowed_sym.sym_id)
            self._sandbox_argv_guards.append(
                (pred, prog_sym.sym_id, argv_sym.length, argv_sym.str_id_array, allowed_sym.sym_id)
            )
            return SymBool(pred)
        if expr.name == "str_len":
            arg = self.eval_expr(expr.args[0])
            assert isinstance(arg, SymStr)
            return SymInt(arg.length)
        if expr.name == "arg_count":
            return SymInt(self._get_argc())

        decl = self.functions[expr.name]
        arg_syms = [self.eval_expr(arg) for arg in expr.args]
        if decl.is_spec:
            return self.eval_spec_fn(decl, arg_syms, expr.span)
        param_syms = {param.name: sym for param, sym in zip(decl.params, arg_syms)}

        if self.sandbox and self.check_obligations:
            policy = self.sandbox_policy

            def policy_cond(key_id, values: tuple[str, ...]):
                if policy is None:
                    return z3.BoolVal(True)
                if not values:
                    return z3.BoolVal(False)
                return z3.Or([key_id == self.literal_str_id(v) for v in values])

            def path_guard_cond(target_id):
                if not self._sandbox_path_guards:
                    return z3.BoolVal(False)
                return z3.Or([
                    z3.And(p, target_id == tid, policy_cond(root_id, policy.roots if policy else ()))
                    for p, tid, root_id in self._sandbox_path_guards
                ])

            if expr.name in (
                "fs_read", "fs_write", "fs_append", "weights_open",
                "fs_unlink", "fs_mkdir", "fs_mkdtemp", "fs_rmdir_tree",
                "fs_realpath", "fs_is_dir", "fs_is_symlink", "fs_list_dir",
            ):
                self.prove_unsat(
                    z3.Not(path_guard_cond(arg_syms[0].sym_id)),
                    expr.span,
                    f"--sandbox: '{expr.name}' requires a proven path_safe(...) guard"
                    + (" under the host --policy allowlist" if policy is not None else ""),
                )
            elif expr.name in ("fs_copy", "fs_rename"):
                self.prove_unsat(
                    z3.Not(z3.And(path_guard_cond(arg_syms[0].sym_id), path_guard_cond(arg_syms[1].sym_id))),
                    expr.span,
                    f"--sandbox: '{expr.name}' requires proven path_safe(...) guards for both paths"
                    + (" under the host --policy allowlist" if policy is not None else ""),
                )
            elif expr.name in ("env_get", "fs_cwd"):
                self.prove_unsat(
                    z3.BoolVal(True),
                    expr.span,
                    f"--sandbox: '{expr.name}' is forbidden under host sandbox policy",
                )
            elif expr.name in ("exec_cmd", "exec_cmd_status"):
                self.prove_unsat(
                    z3.BoolVal(True),
                    expr.span,
                    f"--sandbox: legacy shell execution '{expr.name}' is forbidden; use shell-less exec_argv with argv_allowed",
                )
            elif expr.name in ("exec_argv", "exec_argv_status"):
                prog_sym, argv_sym = arg_syms[0], arg_syms[1]
                assert isinstance(prog_sym, SymStr) and isinstance(argv_sym, SymSlice) and argv_sym.str_id_array is not None
                cond = (
                    z3.Or([
                        z3.And(
                            p,
                            prog_sym.sym_id == pid,
                            argv_sym.length == alen,
                            argv_sym.str_id_array == aarr,
                            policy_cond(allowed_id, policy.argvs if policy else ()),
                        )
                        for p, pid, alen, aarr, allowed_id in self._sandbox_argv_guards
                    ])
                    if self._sandbox_argv_guards
                    else z3.BoolVal(False)
                )
                if expr.name == "exec_argv_status":
                    out_sym, err_sym = arg_syms[2], arg_syms[3]
                    cond = z3.And(
                        cond,
                        z3.Implies(out_sym.length != 0, path_guard_cond(out_sym.sym_id)),
                        z3.Implies(err_sym.length != 0, path_guard_cond(err_sym.sym_id)),
                    )
                self.prove_unsat(
                    z3.Not(cond),
                    expr.span,
                    f"--sandbox: '{expr.name}' requires a proven argv_allowed(...) guard"
                    + (" under the host --policy allowlist" if policy is not None else ""),
                )

        callee_decs = [c for c in decl.contracts if c.kind == "decreases"]
        if (
            callee_decs
            and self.entry_decreases_sym is not None
            and self.check_obligations
            and self._same_scc(self.current_function, decl.name)
        ):
            new_dec = self.translate_contracts(decl, callee_decs, param_syms, None)[0]
            self.prove_unsat(
                z3.Not(z3.And(new_dec >= 0, new_dec < self.entry_decreases_sym)),
                expr.span,
                f"recursive call to '{expr.name}' must satisfy 0 <= decreases < entry_decreases",
            )

        requires = [c for c in decl.contracts if c.kind == "requires"]
        if requires and self.check_obligations:
            # Builtin contract expressions are written in mathematical integers
            # (some intentionally include wide products); report a failed
            # precondition rather than an internal overflow diagnostic.
            translated = self.translate_contracts(
                decl, requires, param_syms, None, check_safety=decl.name not in BUILTINS
            )
            description = f"{expr.name} requires " + " && ".join(
                expr_to_string(clause.expr) for clause in requires
            )
            self.prove_unsat(z3.Not(z3.And(translated)), expr.span, description)

        if not self.in_contract:
            # The callee may write slice elements through a whole-struct
            # argument; havoc those fields (preserving .len) in the caller.
            muts = self._may_mutate.get(expr.name)
            if muts:
                for i, arg in enumerate(expr.args):
                    if i < len(muts) and muts[i] and isinstance(arg, Ident):
                        for scope in reversed(self.env):
                            if arg.name in scope:
                                if isinstance(scope[arg.name], SymStruct):
                                    scope[arg.name] = self._havoc_slice_fields(
                                        scope[arg.name], muts[i]
                                    )
                                break

        if expr.name in ("slice_zeros_int", "slice_zeros_f32", "slice_zeros_bool", "slice_zeros_str"):
            n_sym = arg_syms[0]
            assert isinstance(n_sym, SymInt)
            if expr.name == "slice_zeros_int":
                return SymSlice("int", n_sym.value, z3.K(z3.IntSort(), z3.IntVal(0)))
            if expr.name == "slice_zeros_f32":
                return SymSlice("f32", n_sym.value, z3.K(z3.IntSort(), z3.RealVal("0.0")))
            if expr.name == "slice_zeros_bool":
                return SymSlice("bool", n_sym.value, z3.K(z3.IntSort(), z3.BoolVal(False)))
            return SymSlice(
                "str",
                n_sym.value,
                z3.K(z3.IntSort(), z3.IntVal(0)),
                z3.K(z3.IntSort(), self.literal_str_id("")),
            )

        if expr.name == "str_byte_at":
            s_sym, i_sym = arg_syms[0], arg_syms[1]
            assert isinstance(s_sym, SymStr) and isinstance(i_sym, SymInt)
            raw = self.str_byte_at_fn(s_sym.sym_id, i_sym.value)
            val = z3.If(raw < 0, z3.IntVal(0), z3.If(raw > 255, z3.IntVal(255), raw))
            return SymInt(val)

        if expr.name == "str_slice":
            s_sym, start_sym, end_sym = arg_syms[0], arg_syms[1], arg_syms[2]
            assert isinstance(s_sym, SymStr) and isinstance(start_sym, SymInt) and isinstance(end_sym, SymInt)
            fresh_id = self.fresh_str_id("str_slice")
            sym_id = z3.If(
                z3.And(start_sym.value == 0, end_sym.value == s_sym.length),
                s_sym.sym_id,
                fresh_id,
            )
            return SymStr(end_sym.value - start_sym.value, sym_id)

        if expr.name == "str_concat":
            a_sym, b_sym = arg_syms[0], arg_syms[1]
            assert isinstance(a_sym, SymStr) and isinstance(b_sym, SymStr)
            total_len = a_sym.length + b_sym.length
            if self.check_obligations:
                self.check_overflow(expr.span, expr, total_len)
            return SymStr(total_len, self.fresh_str_id("str_concat"))

        if expr.name == "int_to_str":
            self.fresh_counter += 1
            length = self.fresh_int(f"int_to_str#{self.fresh_counter}.len")
            self.add_fact(length > 0, length <= 20)
            return SymStr(length, self.fresh_str_id("int_to_str"))

        if expr.name == "arg_at":
            idx_sym = arg_syms[0]
            assert isinstance(idx_sym, SymInt)
            raw_len = self.arg_at_len_fn(idx_sym.value)
            length = z3.If(raw_len < 0, z3.IntVal(0), z3.If(raw_len > INT64_MAX, z3.IntVal(INT64_MAX), raw_len))
            return SymStr(length, self.arg_at_id_fn(idx_sym.value))

        result_sym = self.next_fresh_sym(decl.return_type, expr.name)
        ensures = [c for c in decl.contracts if c.kind == "ensures"]
        if ensures and not self._in_while_post:
            for condition in self.translate_contracts(decl, ensures, param_syms, result_sym):
                self.add_fact(condition)
        return result_sym

    def _eval_expr_with_env(self, expr: Expr, env: dict[str, Sym]) -> Sym:
        saved_env = self.env
        self.env = [env]
        try:
            return self.eval_expr(expr)
        finally:
            self.env = saved_env

    def _eval_spec_seq(self, stmts, env: dict[str, Sym], cont, depth: int) -> Sym:
        if depth > 64:
            raise AssertionError("spec fn unfolding depth exceeded")
        if not stmts:
            assert cont, "spec fn path fell through without returning"
            next_stmts, next_env = cont[0]
            return self._eval_spec_seq(next_stmts, next_env, cont[1:], depth)
        stmt = stmts[0]
        rest = stmts[1:]
        if isinstance(stmt, LetStmt):
            val = self._eval_expr_with_env(stmt.value, env)
            next_env = dict(env)
            next_env[stmt.name] = val
            return self._eval_spec_seq(rest, next_env, cont, depth)
        if isinstance(stmt, ReturnStmt):
            return self._eval_expr_with_env(stmt.expr, env)
        if isinstance(stmt, IfStmt):
            cond = self._eval_expr_with_env(stmt.cond, env)
            assert isinstance(cond, SymBool)
            rest_cont = ((rest, env),) + cont
            if self.solver is not None and self.check_obligations:
                self.solver.push()
                self.solver.add(cond.value)
                self._guard_facts.append([])
                try:
                    then_val = self._eval_spec_seq(stmt.then_body, env, rest_cont, depth + 1)
                finally:
                    self._guard_facts.pop()
                    self.solver.pop()
                self.solver.push()
                self.solver.add(z3.Not(cond.value))
                self._guard_facts.append([])
                try:
                    if isinstance(stmt.else_body, IfStmt):
                        else_val = self._eval_spec_seq((stmt.else_body,), env, rest_cont, depth + 1)
                    elif stmt.else_body is not None:
                        else_val = self._eval_spec_seq(stmt.else_body, env, rest_cont, depth + 1)
                    else:
                        else_val = self._eval_spec_seq(rest, env, cont, depth + 1)
                finally:
                    self._guard_facts.pop()
                    self.solver.pop()
            else:
                then_val = self._eval_spec_seq(stmt.then_body, env, rest_cont, depth + 1)
                if isinstance(stmt.else_body, IfStmt):
                    else_val = self._eval_spec_seq((stmt.else_body,), env, rest_cont, depth + 1)
                elif stmt.else_body is not None:
                    else_val = self._eval_spec_seq(stmt.else_body, env, rest_cont, depth + 1)
                else:
                    else_val = self._eval_spec_seq(rest, env, cont, depth + 1)
            return self.ite_sym(cond.value, then_val, else_val)
        raise AssertionError(f"unsupported statement in spec fn: {stmt!r}")

    def eval_spec_fn(self, decl: FunctionDecl, arg_syms: list[Sym], call_span: Span) -> Sym:
        outer_in_contract = self.in_contract
        outer_result = self.result_sym
        self.in_contract = True
        self.result_sym = None
        local_env = {param.name: sym for param, sym in zip(decl.params, arg_syms)}
        try:
            return self._eval_spec_seq(decl.body, local_env, (), 0)
        finally:
            self.in_contract = outer_in_contract
            self.result_sym = outer_result


_proof_worker_state: dict = {}


def _proof_worker_init(program, kwargs, mem_limit_mb: int) -> None:
    v = Verifier(program, **kwargs)
    v._compute_sccs()
    v._compute_may_mutate()
    if v.dual_solver:
        v.cvc5_bin = v._resolve_cvc5_bin()
        v._probe_cvc5_sanity(v.cvc5_bin)
    _proof_worker_state["v"] = v
    _proof_worker_state["fns"] = {f.name: f for f in program.functions}
    # Apply the address-space cap only after the worker is fully built, so
    # an OOM surfaces inside a proof task (converted to a Stage 3 failure)
    # instead of killing the pool initializer and hanging the parent.
    if mem_limit_mb and mem_limit_mb > 0:
        try:
            import resource

            limit = int(mem_limit_mb) << 20
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        except (ImportError, OSError, ValueError):
            pass


def _proof_worker(name: str):
    v = _proof_worker_state["v"]
    fn = _proof_worker_state["fns"][name]
    t0 = time.perf_counter()
    try:
        v.verify_function(fn)
        return (name, time.perf_counter() - t0, None)
    except MemoryError:
        err = (
            fn.span.file,
            fn.span.line,
            fn.span.col,
            "<parallel-proof>",
            "parallel proof worker out of memory",
            {},
            True,
            "Z3",
            None,
        )
        return (name, time.perf_counter() - t0, err)
    except VerificationError as e:
        err = (
            e.span.file,
            e.span.line,
            e.span.col,
            fn.name,
            e.description,
            dict(e.counterexample),
            e.timed_out,
            getattr(e, "solver_label", "Z3"),
            getattr(e, "extra_note", None),
        )
        return (name, time.perf_counter() - t0, err)


def verify(
    program: Program,
    timeout_ms: int = 5000,
    dual_solver: bool = False,
    allow_tool_overrides: bool = False,
    sandbox: bool = False,
    sandbox_policy: SandboxPolicy | None = None,
    use_cache: bool = False,
    cache_stats: dict[str, int] | None = None,
    version: str = "3.0.1",
    jobs: int = 1,
    proof_timings: dict[str, float] | None = None,
    mem_limit_mb: int = 0,
) -> None:
    Verifier(
        program,
        timeout_ms=timeout_ms,
        dual_solver=dual_solver,
        allow_tool_overrides=allow_tool_overrides,
        sandbox=sandbox,
        sandbox_policy=sandbox_policy,
        use_cache=use_cache,
        cache_stats=cache_stats,
        version=version,
        jobs=jobs,
        proof_timings=proof_timings,
        mem_limit_mb=mem_limit_mb,
    ).verify_program()


def verify_file(
    path: str | Path,
    timeout_ms: int = 5000,
    dual_solver: bool = False,
    allow_tool_overrides: bool = False,
) -> None:
    program = parse_file(path)
    typecheck(program)
    verify(program, timeout_ms=timeout_ms, dual_solver=dual_solver, allow_tool_overrides=allow_tool_overrides)
