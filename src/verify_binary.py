import struct
from dataclasses import dataclass
from pathlib import Path

import angr
import angr.claripy as claripy

from .ast_nodes import (
    BinaryOp,
    BoolLit,
    CallExpr,
    Expr,
    FieldAccess,
    FloatLit,
    FunctionDecl,
    Ident,
    IntLit,
    Program,
    ScalarType,
    Span,
    StrLit,
    TensorType,
    ToolResultType,
    Type,
    UnaryOp,
    WeightsType,
)

LE = "Iend_LE"
SENTINEL = 0xDEAD0000
SCRATCH_BASE = 0x70000000
MAX_STEPS = 20000
GP_REGS = ["rdi", "rsi", "rdx", "rcx", "r8", "r9"]
SSE_REGS = [f"xmm{i}" for i in range(8)]
ALL_GP = GP_REGS + ["rax", "rbx", "rbp", "r10", "r11", "r12", "r13", "r14", "r15"]

KERNEL_HOOKS = [
    "kerb_weights_open",
    "kerb_weights_slice_f32",
    "kerb_weights_dequant_q4",
    "kerb_matmul_f32",
    "kerb_tensor_add_f32",
    "kerb_relu_f32",
    "kerb_softmax_f32",
    "kerb_tensor_print_f32",
    "kerb_fs_read",
    "kerb_fs_write",
    "kerb_exec_cmd",
    "kerb_print",
    "kerb_path_safe",
    "kerb_cmd_allowed",
]


class BinaryVerificationError(Exception):
    def __init__(self, binary: str, function: str, detail: str):
        self.binary = binary
        self.function = function
        self.detail = detail
        super().__init__(
            f"[BINARY VERIFY FAILED] {binary}: {function}\n"
            f"  Stage 6 (angr): {detail}\n"
            "Binary deleted. Build aborted. No binary emitted."
        )


@dataclass(frozen=True)
class BinInt:
    value: claripy.ast.bv.BV


@dataclass(frozen=True)
class BinBool:
    value: claripy.ast.bv.BV


@dataclass(frozen=True)
class BinFloat:
    value: claripy.ast.bv.BV


@dataclass(frozen=True)
class BinStr:
    data: claripy.ast.bv.BV
    length: claripy.ast.bv.BV


@dataclass(frozen=True)
class BinWeights:
    id: claripy.ast.bv.BV
    size: claripy.ast.bv.BV


@dataclass(frozen=True)
class BinTensor:
    id: claripy.ast.bv.BV
    rows: claripy.ast.bv.BV
    cols: claripy.ast.bv.BV


@dataclass(frozen=True)
class BinToolResult:
    is_ok: claripy.ast.bv.BV
    value: "BinSym"
    err: BinStr


BinSym = BinInt | BinBool | BinFloat | BinStr | BinWeights | BinTensor | BinToolResult


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _size_align(type_: Type) -> tuple[int, int]:
    if isinstance(type_, ScalarType):
        return {"int": (8, 8), "bool": (1, 1), "f32": (4, 4), "str": (16, 8)}[type_.name]
    if isinstance(type_, WeightsType):
        return (16, 8)
    if isinstance(type_, TensorType):
        return (24, 8)
    inner_size, inner_align = _size_align(type_.inner)
    value_off = _align_up(1, inner_align)
    err_off = _align_up(value_off + inner_size, 8)
    return (_align_up(err_off + 16, 8), 8)


def _tool_offsets(type_: ToolResultType) -> tuple[int, int, int]:
    inner_size, inner_align = _size_align(type_.inner)
    value_off = _align_up(1, inner_align)
    err_off = _align_up(value_off + inner_size, 8)
    return (value_off, err_off, _align_up(err_off + 16, 8))


def _is_memory_class(type_: Type) -> bool:
    return _size_align(type_)[0] > 16


def _c_name(name: str) -> str:
    return "kerb_main" if name == "main" else name


class BinaryVerifier:
    def __init__(self, binary_path: Path, program: Program):
        self.binary_path = binary_path
        self.program = program
        self.project = None
        self.current_function = ""
        self.predicate_cache: dict[tuple, object] = {}
        self.literal_addrs: dict[str, int] = {}
        self.hook_counter = 0
        self.scratch_counter = 0

    def fail(self, function: str, detail: str):
        raise BinaryVerificationError(str(self.binary_path), function, detail)

    # Symbolic value construction

    def fresh_bv(self, state, prefix: str, bits: int = 64):
        self.hook_counter += 1
        return state.solver.BVS(f"{prefix}_{self.hook_counter}", bits)

    def scratch_addr(self, state, size: int = 64) -> int:
        addr = SCRATCH_BASE + self.scratch_counter * 0x1000
        self.scratch_counter += 1
        state.memory.store(addr, b"\x00" * size)
        return addr

    def fresh_sym(self, state, type_: Type, prefix: str) -> BinSym:
        if isinstance(type_, ScalarType):
            if type_.name == "int":
                return BinInt(self.fresh_bv(state, prefix))
            if type_.name == "bool":
                var = self.fresh_bv(state, prefix)
                state.solver.add(var.ULE(1))
                return BinBool(var)
            if type_.name == "f32":
                return BinFloat(self.fresh_bv(state, prefix, 32))
            data = claripy.BVV(self.scratch_addr(state), 64)
            length = self.fresh_bv(state, f"{prefix}_len")
            state.solver.add(length.SGE(0))
            return BinStr(data, length)
        if isinstance(type_, WeightsType):
            weight_id = self.fresh_bv(state, f"{prefix}_id")
            size = self.fresh_bv(state, f"{prefix}_size")
            state.solver.add(weight_id.ULE(63), size.SGE(0))
            return BinWeights(weight_id, size)
        if isinstance(type_, TensorType):
            tensor_id = self.fresh_bv(state, f"{prefix}_id")
            rows = self.fresh_bv(state, f"{prefix}_rows")
            cols = self.fresh_bv(state, f"{prefix}_cols")
            state.solver.add(tensor_id.ULE(1023), rows.SGT(0), cols.SGT(0))
            return BinTensor(tensor_id, rows, cols)
        is_ok = self.fresh_bv(state, f"{prefix}_isok", 8)
        value = self.fresh_sym(state, type_.inner, f"{prefix}_ok")
        err_data = claripy.BVV(self.scratch_addr(state), 64)
        err_len = self.fresh_bv(state, f"{prefix}_errlen")
        state.solver.add(err_len.SGE(0))
        return BinToolResult(is_ok, value, BinStr(err_data, err_len))

    # Memory layout read/write

    def store_bv(self, state, addr: int, value, bits: int):
        state.memory.store(addr, value, endness=LE)

    def load64(self, state, addr: int):
        return state.memory.load(addr, 8, endness=LE)

    def write_value(self, state, type_: Type, sym: BinSym, addr: int):
        if isinstance(type_, ScalarType):
            if type_.name == "bool":
                state.memory.store(addr, claripy.Extract(7, 0, sym.value), endness=LE)
            elif type_.name == "f32":
                state.memory.store(addr, sym.value, endness=LE)
            elif type_.name == "int":
                self.store_bv(state, addr, sym.value, 64)
            else:
                self.store_bv(state, addr, sym.data, 64)
                self.store_bv(state, addr + 8, sym.length, 64)
            return
        if isinstance(type_, WeightsType):
            self.store_bv(state, addr, sym.id, 64)
            self.store_bv(state, addr + 8, sym.size, 64)
            return
        if isinstance(type_, TensorType):
            self.store_bv(state, addr, sym.id, 64)
            self.store_bv(state, addr + 8, sym.rows, 64)
            self.store_bv(state, addr + 16, sym.cols, 64)
            return
        value_off, err_off, _ = _tool_offsets(type_)
        state.memory.store(addr, sym.is_ok, endness=LE)
        self.write_value(state, type_.inner, sym.value, addr + value_off)
        self.write_value(state, STR_TYPE, sym.err, addr + err_off)

    def read_value(self, state, type_: Type, addr: int) -> BinSym:
        if isinstance(type_, ScalarType):
            if type_.name == "bool":
                byte = state.memory.load(addr, 1, endness=LE)
                return BinBool(byte.zero_extend(56))
            if type_.name == "f32":
                return BinFloat(state.memory.load(addr, 4, endness=LE))
            if type_.name == "int":
                return BinInt(self.load64(state, addr))
            return BinStr(self.load64(state, addr), self.load64(state, addr + 8))
        if isinstance(type_, WeightsType):
            return BinWeights(self.load64(state, addr), self.load64(state, addr + 8))
        if isinstance(type_, TensorType):
            return BinTensor(
                self.load64(state, addr),
                self.load64(state, addr + 8),
                self.load64(state, addr + 16),
            )
        value_off, err_off, _ = _tool_offsets(type_)
        return BinToolResult(
            state.memory.load(addr, 1, endness=LE),
            self.read_value(state, type_.inner, addr + value_off),
            self.read_value(state, STR_TYPE, addr + err_off),
        )

    # Kernel hooks

    def install_hooks(self):
        main_object = self.project.loader.main_object
        for name in KERNEL_HOOKS:
            symbol = main_object.get_symbol(name)
            if symbol is None:
                continue
            self.project.hook(symbol.rebased_addr, self.make_hook(name))

    def make_hook(self, kind: str):
        verifier = self

        class KernelHook(angr.SimProcedure):
            def run(self):
                return verifier.run_kernel_hook(kind, self.state)

        return KernelHook()

    def hook_fresh_id(self, state, prefix: str, maximum: int):
        var = self.fresh_bv(state, prefix)
        state.solver.add(var.ULE(maximum))
        return var

    def run_kernel_hook(self, kind: str, state):
        regs = [getattr(state.regs, reg) for reg in GP_REGS]
        zero64 = claripy.BVV(0, 64)

        def assume(*conditions):
            for condition in conditions:
                state.solver.add(condition)

        if kind == "kerb_print":
            return claripy.BVV(0, 64)

        if kind in ("kerb_path_safe", "kerb_cmd_allowed"):
            pred = "path_safe" if kind == "kerb_path_safe" else "cmd_allowed"
            return self._predicate_var(state, pred, regs[0], regs[1], regs[2], regs[3])

        if kind == "kerb_tensor_print_f32":
            # KerbTensor is passed by stack contents (SysV MEMORY class);
            # the hook reads the struct from the stack slot and returns 0.
            stack_rsp = state.solver.eval(state.regs.rsp)
            self.read_value(state, TENSOR_F32, stack_rsp + 8)
            return claripy.BVV(0, 64)

        hidden = state.solver.eval(regs[0])
        if kind == "kerb_weights_open":
            assume(regs[2].SGT(0))
            sym = BinToolResult(
                self.fresh_bv(state, "open_isok", 8),
                BinWeights(
                    self.hook_fresh_id(state, "open_id", 63),
                    self._fresh_nonneg(state, "open_size"),
                ),
                BinStr(claripy.BVV(self.scratch_addr(state), 64), self._fresh_nonneg(state, "open_errlen")),
            )
            self.write_value(state, TOOL_WEIGHTS, sym, hidden)
            return zero64
        if kind in ("kerb_weights_slice_f32", "kerb_weights_dequant_q4"):
            w_id, w_size, offset, rows, cols = regs[1], regs[2], regs[3], regs[4], regs[5]
            assume(offset.SGE(0), rows.SGT(0), cols.SGT(0))
            elem_bytes = 4 if kind.endswith("slice_f32") else None
            if elem_bytes is not None:
                total = offset.zero_extend(64) + rows.zero_extend(64) * cols.zero_extend(64) * 4
                assume(total.ULE(w_size.zero_extend(64)))
            else:
                total = offset.zero_extend(64) + rows.zero_extend(64) * cols.zero_extend(64) / 2
                assume(total.ULE(w_size.zero_extend(64)))
                assume((rows * cols) & 1 == 0)
            result = BinTensor(self.hook_fresh_id(state, "slice_id", 1023), rows, cols)
            return self._write_memory_return(state, TENSOR_F32, result, hidden)
        if kind == "kerb_matmul_f32":
            stack_rsp = state.solver.eval(state.regs.rsp)
            a = self.read_value(state, TENSOR_F32, stack_rsp + 8)
            b = self.read_value(state, TENSOR_F32, stack_rsp + 8 + 24)
            assume(a.cols == b.rows)
            result = BinTensor(self.hook_fresh_id(state, "matmul_id", 1023), a.rows, b.cols)
            return self._write_memory_return(state, TENSOR_F32, result, hidden)
        if kind == "kerb_tensor_add_f32":
            stack_rsp = state.solver.eval(state.regs.rsp)
            a = self.read_value(state, TENSOR_F32, stack_rsp + 8)
            b = self.read_value(state, TENSOR_F32, stack_rsp + 8 + 24)
            assume(a.rows == b.rows, a.cols == b.cols)
            result = BinTensor(self.hook_fresh_id(state, "add_id", 1023), a.rows, a.cols)
            return self._write_memory_return(state, TENSOR_F32, result, hidden)
        if kind in ("kerb_relu_f32", "kerb_softmax_f32"):
            stack_rsp = state.solver.eval(state.regs.rsp)
            x = self.read_value(state, TENSOR_F32, stack_rsp + 8)
            result = BinTensor(self.hook_fresh_id(state, "act_id", 1023), x.rows, x.cols)
            return self._write_memory_return(state, TENSOR_F32, result, hidden)
        if kind in ("kerb_fs_read", "kerb_exec_cmd"):
            assume(regs[2].SGT(0))
            sym = BinToolResult(
                self.fresh_bv(state, "tool_isok", 8),
                BinStr(
                    claripy.BVV(self.scratch_addr(state), 64),
                    self._fresh_nonneg(state, "tool_len"),
                ),
                BinStr(claripy.BVV(self.scratch_addr(state), 64), self._fresh_nonneg(state, "tool_errlen")),
            )
            self.write_value(state, TOOL_STR, sym, hidden)
            return zero64
        if kind == "kerb_fs_write":
            assume(regs[2].SGT(0))
            sym = BinToolResult(
                self.fresh_bv(state, "write_isok", 8),
                BinBool(self.fresh_bv(state, "write_value")),
                BinStr(claripy.BVV(self.scratch_addr(state), 64), self._fresh_nonneg(state, "write_errlen")),
            )
            self.write_value(state, TOOL_BOOL, sym, hidden)
            return zero64
        raise AssertionError(kind)

    def _predicate_var(self, state, pred: str, d0, l0, d1, l1):
        """Return a cached 0/1 symbolic Bool keyed by predicate name and both (data, len) identities."""
        key = (pred, str(d0), str(l0), str(d1), str(l1))
        if key not in self.predicate_cache:
            name = f"bin_{pred}_{len(self.predicate_cache)}"
            var = state.solver.BVS(name, 64) if state is not None else claripy.BVS(name, 64)
            self.predicate_cache[key] = var
        var = self.predicate_cache[key]
        if state is not None:
            state.solver.add(var.ULE(1))
        return var

    def _fresh_nonneg(self, state, prefix: str):
        var = self.fresh_bv(state, prefix)
        state.solver.add(var.SGE(0))
        return var

    def _write_memory_return(self, state, type_: Type, sym: BinSym, hidden: int):
        self.write_value(state, type_, sym, hidden)
        return claripy.BVV(0, 64)

    # Binary-level contract expression evaluation

    def eval_binary_expr(self, expr: Expr, env: dict[str, BinSym], result_sym, function: str, state=None) -> BinSym:
        if isinstance(expr, IntLit):
            return BinInt(claripy.BVV(expr.value % (1 << 64), 64))
        if isinstance(expr, FloatLit):
            bits = struct.unpack("<I", struct.pack("<f", expr.value))[0]
            return BinFloat(claripy.BVV(bits, 32))
        if isinstance(expr, BoolLit):
            return BinBool(claripy.BVV(1 if expr.value else 0, 64))
        if isinstance(expr, StrLit):
            if state is not None:
                if expr.value not in self.literal_addrs:
                    self.literal_addrs[expr.value] = self.scratch_addr(state)
                data = claripy.BVV(self.literal_addrs[expr.value], 64)
            else:
                data = claripy.BVV(0, 64)
            return BinStr(data, claripy.BVV(len(expr.value.encode("utf-8")), 64))
        if isinstance(expr, Ident):
            if expr.name == "result":
                if result_sym is None:
                    self.fail(function, "'result' used outside ensures in binary verification")
                return result_sym
            return env[expr.name]
        if isinstance(expr, UnaryOp):
            operand = self.eval_binary_expr(expr.operand, env, result_sym, function, state)
            if expr.op == "!":
                return BinBool(claripy.If(operand.value == 0, claripy.BVV(1, 64), claripy.BVV(0, 64)))
            if isinstance(operand, BinFloat):
                return BinFloat(-operand.value)
            return BinInt(-operand.value)
        if isinstance(expr, FieldAccess):
            obj = self.eval_binary_expr(expr.obj, env, result_sym, function, state)
            if isinstance(obj, BinTensor):
                return BinInt(obj.rows if expr.field == "rows" else obj.cols)
            if isinstance(obj, BinWeights):
                return BinInt(obj.size)
            self.fail(function, f"field '.{expr.field}' in contract cannot be evaluated at binary level")
        if isinstance(expr, CallExpr):
            if expr.name == "str_len":
                arg = self.eval_binary_expr(expr.args[0], env, result_sym, function, state)
                return BinInt(arg.length)
            if expr.name in ("path_safe", "cmd_allowed"):
                args = [self.eval_binary_expr(arg, env, result_sym, function, state) for arg in expr.args]
                return BinBool(
                    self._predicate_var(
                        state, expr.name, args[0].data, args[0].length, args[1].data, args[1].length
                    )
                )
            self.fail(function, f"call '{expr.name}' in contract cannot be evaluated at binary level")
        if isinstance(expr, BinaryOp):
            return self.eval_binary_op(expr, env, result_sym, function, state)
        raise AssertionError(expr)

    def _bool_to_bv(self, condition):
        return claripy.If(condition, claripy.BVV(1, 64), claripy.BVV(0, 64))

    def _scalar_bv(self, sym: BinSym):
        if isinstance(sym, BinStr):
            return sym.length
        return sym.value

    def eval_binary_op(self, expr: BinaryOp, env, result_sym, function: str, state=None) -> BinSym:
        left = self.eval_binary_expr(expr.left, env, result_sym, function, state)
        right = self.eval_binary_expr(expr.right, env, result_sym, function, state)
        op = expr.op
        if op in ("&&", "||"):
            lv = left.value != 0
            rv = right.value != 0
            return BinBool(self._bool_to_bv(claripy.And(lv, rv) if op == "&&" else claripy.Or(lv, rv)))
        if op in ("==", "!="):
            lv, rv = self._scalar_bv(left), self._scalar_bv(right)
            condition = (lv == rv) if op == "==" else (lv != rv)
            return BinBool(self._bool_to_bv(condition))
        if op in ("<", "<=", ">", ">="):
            if isinstance(left, BinFloat):
                self.fail(function, "f32 relational contract cannot be evaluated at binary level")
            lv, rv = left.value, right.value
            condition = {
                "<": lv.SLT(rv),
                "<=": lv.SLE(rv),
                ">": lv.SGT(rv),
                ">=": lv.SGE(rv),
            }[op]
            return BinBool(self._bool_to_bv(condition))
        if isinstance(left, BinFloat):
            if op == "+":
                return BinFloat(left.value + right.value)
            if op == "-":
                return BinFloat(left.value - right.value)
            if op == "*":
                return BinFloat(left.value * right.value)
            if op == "/":
                return BinFloat(left.value / right.value)
            self.fail(function, f"operator '{op}' on f32 cannot be evaluated at binary level")
        lv, rv = left.value, right.value
        if op == "+":
            return BinInt(lv + rv)
        if op == "-":
            return BinInt(lv - rv)
        if op == "*":
            return BinInt(lv * rv)
        if op == "/":
            return BinInt(lv.SDiv(rv))
        if op == "%":
            return BinInt(lv - lv.SDiv(rv) * rv)
        raise AssertionError(op)

    def condition_of(self, sym: BinSym, function: str):
        if isinstance(sym, BinBool):
            return sym.value != 0
        self.fail(function, "contract clause does not evaluate to bool at binary level")

    # Function entry setup and exploration

    def verify_function(self, function: FunctionDecl):
        self.current_function = function.name
        main_object = self.project.loader.main_object
        symbol = main_object.get_symbol(_c_name(function.name))
        if symbol is None:
            self.fail(function.name, f"symbol '{_c_name(function.name)}' not found in binary")
        self.scratch_counter = 0
        self.predicate_cache = {}
        self.literal_addrs = {}
        state = self.project.factory.blank_state(addr=symbol.rebased_addr)
        for reg in ALL_GP:
            setattr(state.regs, reg, claripy.BVV(0, 64))
        for reg in SSE_REGS:
            setattr(state.regs, reg, claripy.BVV(0, 128))
        blank_rsp = state.solver.eval(state.regs.rsp)
        entry_rsp = ((blank_rsp - 0x4000) & ~0xF) + 8
        state.regs.rsp = entry_rsp
        state.memory.store(entry_rsp, struct.pack("<Q", SENTINEL))
        # Caller-frame objects (hidden return slot, MEMORY-class argument
        # copies) live above the entry RSP; stack-passed arguments occupy
        # entry_rsp+8 upward, struct copies descend from the arena top.
        down_cursor = [entry_rsp + 0x2000]
        stack_arg_cursor = [entry_rsp + 8]

        def alloc_down(size: int) -> int:
            size = _align_up(size, 16)
            down_cursor[0] -= size
            return down_cursor[0]

        gp_index = [0]
        sse_index = [0]
        return_slot = None
        if _is_memory_class(function.return_type):
            return_slot = alloc_down(_size_align(function.return_type)[0])
            state.memory.store(return_slot, b"\x00" * _size_align(function.return_type)[0])

        def alloc_stack(size: int) -> int:
            addr = stack_arg_cursor[0]
            stack_arg_cursor[0] += _align_up(size, 8)
            return addr

        def next_gp(value):
            if gp_index[0] < len(GP_REGS):
                setattr(state.regs, GP_REGS[gp_index[0]], value)
                gp_index[0] += 1
            else:
                state.memory.store(alloc_stack(8), value, endness=LE)

        def next_sse(value32):
            if sse_index[0] < len(SSE_REGS):
                setattr(state.regs, SSE_REGS[sse_index[0]], value32.zero_extend(96))
                sse_index[0] += 1
            else:
                state.memory.store(stack_arg_cursor[0], value32, endness=LE)
                stack_arg_cursor[0] += 8

        if return_slot is not None:
            next_gp(claripy.BVV(return_slot, 64))

        env: dict[str, BinSym] = {}
        for param in function.params:
            sym = self.fresh_sym(state, param.type, f"{function.name}_{param.name}")
            env[param.name] = sym
            self.place_arg(state, param.type, sym, next_gp, next_sse, alloc_down, alloc_stack)

        for clause in function.contracts:
            if clause.kind == "requires":
                condition = self.condition_of(
                    self.eval_binary_expr(clause.expr, env, None, function.name, state), function.name
                )
                state.solver.add(condition)
        if not state.solver.satisfiable():
            self.fail(function.name, "requires clauses are unsatisfiable at binary level")

        simgr = self.project.factory.simgr(state)
        simgr.explore(find=SENTINEL, num_find=10000, n=MAX_STEPS)
        if simgr.errored:
            self.fail(function.name, f"symbolic execution error: {simgr.errored[0].error!r}")
        if simgr.active:
            self.fail(function.name, f"symbolic execution exceeded step budget ({MAX_STEPS})")
        if not simgr.found:
            self.fail(function.name, "no return path reached the function return")

        ensures = [c for c in function.contracts if c.kind == "ensures"]
        if ensures:
            for found_state in simgr.found:
                result_sym = self.read_return(found_state, function.return_type, return_slot)
                for clause in ensures:
                    condition = self.condition_of(
                        self.eval_binary_expr(clause.expr, env, result_sym, function.name, found_state),
                        function.name,
                    )
                    if found_state.solver.satisfiable(extra_constraints=[claripy.Not(condition)]):
                        values = self.counterexample_values(found_state, function, env)
                        detail = "ensures violated on return"
                        if values:
                            detail += ": " + ", ".join(f"{k}={v}" for k, v in values.items())
                        self.fail(function.name, detail)

    def counterexample_values(self, state, function: FunctionDecl, env: dict[str, BinSym]):
        values = {}
        for param in function.params:
            sym = env[param.name]
            if isinstance(sym, BinInt):
                values[param.name] = state.solver.eval(sym.value, cast_to=int)
            elif isinstance(sym, BinBool):
                values[param.name] = bool(state.solver.eval(sym.value))
            elif isinstance(sym, BinTensor):
                values[f"{param.name}.rows"] = state.solver.eval(sym.rows, cast_to=int)
                values[f"{param.name}.cols"] = state.solver.eval(sym.cols, cast_to=int)
            elif isinstance(sym, BinWeights):
                values[f"{param.name}.size"] = state.solver.eval(sym.size, cast_to=int)
            elif isinstance(sym, BinStr):
                values[f"{param.name}.len"] = state.solver.eval(sym.length, cast_to=int)
        return values

    def place_arg(self, state, type_: Type, sym: BinSym, next_gp, next_sse, alloc_down, alloc_stack):
        if _is_memory_class(type_):
            # SysV MEMORY-class arguments are passed by stack contents in
            # the stack argument area, not by pointer (only returns use
            # a hidden pointer).
            slot = alloc_stack(_align_up(_size_align(type_)[0], 8))
            self.write_value(state, type_, sym, slot)
            return
        if isinstance(type_, ScalarType):
            if type_.name == "f32":
                next_sse(sym.value)
            elif type_.name == "bool":
                next_gp(sym.value)
            elif type_.name == "int":
                next_gp(sym.value)
            else:
                next_gp(sym.data)
                next_gp(sym.length)
            return
        if isinstance(type_, WeightsType):
            next_gp(sym.id)
            next_gp(sym.size)
            return
        if isinstance(type_, ToolResultType):
            # The only register-class ToolResult in practice is
            # ToolResult<int64_t> (16 bytes): eightbyte 0 carries is_ok
            # in its low byte, eightbyte 1 carries the value.
            if not (isinstance(type_.inner, ScalarType) and type_.inner.name == "int"):
                self.fail(self.current_function, f"unsupported register-class ToolResult argument {type_!r}")
            next_gp(sym.is_ok.zero_extend(56))
            next_gp(sym.value.value)
            return
        raise AssertionError(type_)

    def read_return(self, state, type_: Type, return_slot) -> BinSym:
        if return_slot is not None:
            return self.read_value(state, type_, return_slot)
        if isinstance(type_, ScalarType):
            if type_.name == "int":
                return BinInt(state.regs.rax)
            if type_.name == "bool":
                return BinBool(state.regs.rax)
            if type_.name == "f32":
                return BinFloat(claripy.Extract(31, 0, state.regs.xmm0))
            return BinStr(state.regs.rax, state.regs.rdx)
        if isinstance(type_, WeightsType):
            return BinWeights(state.regs.rax, state.regs.rdx)
        if isinstance(type_, ToolResultType):
            is_ok = claripy.Extract(7, 0, state.regs.rax)
            return BinToolResult(is_ok, BinInt(state.regs.rdx), BinStr(claripy.BVV(0, 64), claripy.BVV(0, 64)))
        raise AssertionError(type_)

    def confirm(self):
        self.project = angr.Project(str(self.binary_path), auto_load_libs=False)
        if self.project.arch.name not in ("AMD64", "x86_64"):
            self.fail("<module>", f"expected x86-64 ELF, got arch {self.project.arch.name}")
        self.install_hooks()
        for function in self.program.functions:
            self.verify_function(function)


_SPAN = Span("<verify_binary>", 1, 1)
STR_TYPE = ScalarType("str", _SPAN)
TENSOR_F32 = TensorType("f32", (), _SPAN)
TOOL_WEIGHTS = ToolResultType(WeightsType(_SPAN), _SPAN)
TOOL_STR = ToolResultType(STR_TYPE, _SPAN)
TOOL_BOOL = ToolResultType(ScalarType("bool", _SPAN), _SPAN)


def confirm_binary(binary_path: str | Path, program: Program) -> None:
    binary_path = Path(binary_path)
    verifier = BinaryVerifier(binary_path, program)
    try:
        verifier.confirm()
    except BinaryVerificationError:
        binary_path.unlink(missing_ok=True)
        raise
    except Exception as error:
        binary_path.unlink(missing_ok=True)
        raise BinaryVerificationError(
            str(binary_path), "<module>", f"angr verification failed: {error!r}"
        ) from error


verify_binary = confirm_binary
