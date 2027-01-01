import struct
import time
from dataclasses import dataclass
from pathlib import Path

import angr
import angr.claripy as claripy

from .ast_nodes import (
    AssignStmt,
    BinaryOp,
    BoolLit,
    CallExpr,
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

LE = "Iend_LE"
SENTINEL = 0xDEAD0000
LOOP_STEP_DONE = 0xDEAD0008
SCRATCH_BASE = 0x70000000
SLICE_BASE = 0x500000000000
SLICE_STRIDE = 0x100000000
SLICE_MID_OFFSET = 0x80000000
MAX_SLICE_SLOTS = 65536
MAX_STEPS = 20000
GP_REGS = ["rdi", "rsi", "rdx", "rcx", "r8", "r9"]
SSE_REGS = [f"xmm{i}" for i in range(8)]
ALL_GP = GP_REGS + ["rax", "rbx", "rbp", "r10", "r11", "r12", "r13", "r14", "r15"]

KERNEL_HOOKS = [
    "kerb_weights_open",
    "kerb_weights_slice_f32",
    "kerb_weights_slice_f32_3d",
    "kerb_weights_slice_f32_4d",
    "kerb_weights_dequant_q4",
    "kerb_matmul_f32",
    "kerb_matmul_batched_4d_f32",
    "kerb_transpose_4d_last2_f32",
    "kerb_scale_4d_f32",
    "kerb_softmax_4d_f32",
    "kerb_tensor_add_f32",
    "kerb_relu_f32",
    "kerb_softmax_f32",
    "kerb_tensor_print_f32",
    "kerb_tensor_print_4d_f32",
    "kerb_fs_read",
    "kerb_fs_write",
    "kerb_fs_append",
    "kerb_exec_cmd",
    "kerb_print",
    "kerb_path_safe",
    "kerb_cmd_allowed",
    "kerb_loop_cutpoint",
    "kerb_slice_zeros_int",
    "kerb_slice_zeros_f32",
    "kerb_slice_zeros_bool",
    "kerb_slice_zeros_str",
    "kerb_slice_clone_i64",
    "kerb_slice_clone_f32",
    "kerb_slice_clone_bool",
    "kerb_slice_clone_str",
    "kerb_slice_get_int",
    "kerb_slice_set_int",
    "kerb_slice_get_f32",
    "kerb_slice_set_f32",
    "kerb_slice_get_bool",
    "kerb_slice_set_bool",
    "kerb_slice_get_str",
    "kerb_slice_set_str",
    "kerb_init_args",
    "kerb_arg_count",
    "kerb_arg_at",
    "kerb_str_concat",
    "kerb_int_to_str",
    "kerb_env_get",
    "kerb_str_byte_at",
    "kerb_str_slice",
    "kerb_exec_cmd_status",
    "kerb_exec_argv",
    "kerb_argv_allowed",
    "kerb_getpid",
    "kerb_gen_str_equal",
    "kerb_exec_argv_status",
    "kerb_fs_unlink",
    "kerb_fs_mkdir",
    "kerb_fs_mkdtemp",
    "kerb_fs_rmdir_tree",
    "kerb_fs_realpath",
    "kerb_fs_cwd",
    "kerb_fs_is_dir",
    "kerb_fs_is_symlink",
    "kerb_fs_list_dir",
    "kerb_fs_copy",
    "kerb_fs_rename",
]


@dataclass(frozen=True)
class LoopInfo:
    loop_id: int
    stmt: WhileStmt
    cutpoint_vars: tuple[tuple[str, Type], ...]
    modified: frozenset[str]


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
    rank: claripy.ast.bv.BV
    dims: tuple[claripy.ast.bv.BV, ...]

    @property
    def rows(self) -> claripy.ast.bv.BV:
        if not self.rank.symbolic:
            r = self.rank.concrete_value
            if r in (2, 3, 4):
                return self.dims[r - 2]
        return claripy.If(
            self.rank == 2,
            self.dims[0],
            claripy.If(self.rank == 3, self.dims[1], self.dims[2]),
        )

    @property
    def cols(self) -> claripy.ast.bv.BV:
        if not self.rank.symbolic:
            r = self.rank.concrete_value
            if r in (2, 3, 4):
                return self.dims[r - 1]
        return claripy.If(
            self.rank == 2,
            self.dims[1],
            claripy.If(self.rank == 3, self.dims[2], self.dims[3]),
        )

    def get_dim_field(self, field: str) -> claripy.ast.bv.BV:
        if field == "rows":
            return self.rows
        if field == "cols":
            return self.cols
        if field.startswith("dim") and field[3:].isdigit():
            return self.dims[int(field[3:])]
        raise AssertionError(f"unknown tensor field {field}")


@dataclass(frozen=True)
class BinSlice:
    id: claripy.ast.bv.BV
    length: claripy.ast.bv.BV


@dataclass(frozen=True)
class BinStruct:
    type_name: str
    fields: tuple[tuple[str, "BinSym"], ...]

    def get_field(self, name: str) -> "BinSym":
        for fname, sym in self.fields:
            if fname == name:
                return sym
        raise AssertionError(f"missing field {name} on {self.type_name}")


@dataclass(frozen=True)
class BinToolResult:
    is_ok: claripy.ast.bv.BV
    value: "BinSym"
    err: BinStr


BinSym = (
    BinInt | BinBool | BinFloat | BinStr | BinWeights | BinTensor | BinSlice | BinStruct | BinToolResult
)


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _struct_layout(name: str, structs: dict[str, StructDecl]) -> tuple[int, int, tuple[tuple[str, Type, int], ...]]:
    decl = structs[name]
    if not decl.fields:
        return (1, 1, ())
    cursor = 0
    max_align = 1
    offsets = []
    for field in decl.fields:
        fsize, falign = _size_align(field.type, structs)
        off = _align_up(cursor, falign)
        offsets.append((field.name, field.type, off))
        cursor = off + fsize
        max_align = max(max_align, falign)
    return (_align_up(cursor, max_align), max_align, tuple(offsets))


def _size_align(type_: Type, structs: dict[str, StructDecl] | None = None) -> tuple[int, int]:
    if isinstance(type_, ScalarType):
        return {"int": (8, 8), "bool": (1, 1), "f32": (4, 4), "str": (16, 8)}[type_.name]
    if isinstance(type_, (WeightsType, SliceType)):
        return (16, 8)
    if isinstance(type_, TensorType):
        return (48, 8)
    if isinstance(type_, StructType):
        assert structs is not None
        size, align, _ = _struct_layout(type_.name, structs)
        return (size, align)
    inner_size, inner_align = _size_align(type_.inner, structs)
    value_off = _align_up(1, inner_align)
    err_off = _align_up(value_off + inner_size, 8)
    return (_align_up(err_off + 16, 8), 8)


def _tool_offsets(type_: ToolResultType, structs: dict[str, StructDecl] | None = None) -> tuple[int, int, int]:
    inner_size, inner_align = _size_align(type_.inner, structs)
    value_off = _align_up(1, inner_align)
    err_off = _align_up(value_off + inner_size, 8)
    return (value_off, err_off, _align_up(err_off + 16, 8))


def _is_memory_class(type_: Type, structs: dict[str, StructDecl] | None = None) -> bool:
    return _size_align(type_, structs)[0] > 16


_C_COLLISION_NAMES = frozenset({
    "auto", "break", "case", "char", "const", "continue", "default", "do",
    "double", "else", "enum", "extern", "float", "for", "goto", "if",
    "inline", "int", "long", "register", "restrict", "return", "short",
    "signed", "sizeof", "static", "struct", "switch", "typedef", "union",
    "unsigned", "void", "volatile", "while", "_Bool", "_Complex", "_Imaginary",
    "bool", "true", "false", "int64_t", "uint64_t", "size_t",
    "printf", "malloc", "free", "memcpy", "memcmp", "memset", "strcmp",
    "strncmp", "strlen", "fopen", "fclose", "exit", "abort", "system",
    "getenv", "popen", "pclose", "atoi", "abs", "div", "open", "close",
    "read", "write", "stat", "unlink", "mkdir", "rename",
})


def _c_name(name: str) -> str:
    if name == "main":
        return "kerb_main"
    if (
        name in _C_COLLISION_NAMES
        or name.startswith("kerb_")
        or name.startswith("Kerb")
        or name.startswith("g_kerb_")
    ):
        return f"kerb_u_{name}"
    return name


class BinaryVerifier:
    def __init__(self, binary_path: Path, program: Program, timings: dict[str, float] | None = None):
        self.timings = timings
        self.timing_current = ""
        self.binary_path = binary_path
        self.program = program
        self.project = None
        self.current_function = ""
        self.predicate_cache: dict[tuple, object] = {}
        self.argv_predicate_cache: dict[tuple, object] = {}
        self.byte_cache: dict[tuple, object] = {}
        self.literal_addrs: dict[str, int] = {}
        self.hook_counter = 0
        self.scratch_counter = 0
        self.argc_bv = None
        self.slice_table_addr: int | None = None
        self.slice_next_slot = 1
        self.slice_regions: dict[int, tuple[str, object]] = {}
        self._in_hook = False
        self.loop_infos: dict[int, LoopInfo] = {}
        self.current_base_env: dict[str, BinSym] = {}
        self.functions: dict[str, FunctionDecl] = {f.name: f for f in program.functions}
        self.structs: dict[str, StructDecl] = {s.name: s for s in program.structs}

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

    def alloc_slice_backing(self, state, elem_name: str, length_bv):
        elem_sz = {"int": 8, "f32": 4, "bool": 1, "str": 16}.get(elem_name, 8)
        state.solver.add(length_bv.SGE(0), length_bv.SLE(((1 << 63) - 1) // elem_sz))
        slot = self.slice_next_slot
        self.slice_next_slot = (slot % (MAX_SLICE_SLOTS - 2)) + 1
        buf_addr = SLICE_BASE + slot * SLICE_STRIDE + SLICE_MID_OFFSET
        self.slice_regions[buf_addr] = (elem_name, length_bv)
        if self.slice_table_addr is not None:
            state.memory.store(self.slice_table_addr + slot * 8, claripy.BVV(buf_addr, 64), endness=LE)
        return claripy.BVV(slot, 64)

    def _slice_slot_info(self, state, addr_expr):
        if addr_expr is None or not self.slice_regions:
            return None
        hi_limit = SLICE_BASE + MAX_SLICE_SLOTS * SLICE_STRIDE
        if isinstance(addr_expr, int) or getattr(addr_expr, "op", None) == "BVV":
            c = addr_expr if isinstance(addr_expr, int) else addr_expr.args[0]
            if not (SLICE_BASE <= c < hi_limit):
                return None
            slot = (c - SLICE_BASE) // SLICE_STRIDE
            base = SLICE_BASE + slot * SLICE_STRIDE + SLICE_MID_OFFSET
            info = self.slice_regions.get(base)
            return (base, info) if info is not None else None
        stack = [addr_expr]
        seen = set()
        while stack:
            node = stack.pop()
            nid = id(node)
            if nid in seen:
                continue
            seen.add(nid)
            op = getattr(node, "op", None)
            if op == "BVV":
                c = node.args[0]
                if isinstance(c, int) and SLICE_BASE <= c < hi_limit:
                    slot = (c - SLICE_BASE) // SLICE_STRIDE
                    base = SLICE_BASE + slot * SLICE_STRIDE + SLICE_MID_OFFSET
                    info = self.slice_regions.get(base)
                    if info is not None and state.solver.satisfiable(
                        extra_constraints=[addr_expr.UGE(base - 0x40000000), addr_expr.ULT(base + 0x40000000)]
                    ):
                        return base, info
            elif op == "If":
                for child in node.args[1:]:
                    if hasattr(child, "op"):
                        stack.append(child)
            else:
                for child in getattr(node, "args", ()):
                    if hasattr(child, "op"):
                        stack.append(child)
        return None

    def _on_slice_mem_before(self, state, is_write: bool):
        if self._in_hook:
            return
        if self.project is not None and not self.project.loader.main_object.contains_addr(state.addr):
            return
        addr = state.inspect.attrs.mem_write_address if is_write else state.inspect.attrs.mem_read_address
        found = self._slice_slot_info(state, addr)
        if found is None:
            return
        base, (elem_name, length_bv) = found
        elem_sz = {"int": 8, "f32": 4, "bool": 1, "str": 16}.get(elem_name, 8)
        is_concrete = isinstance(addr, int) or getattr(addr, "op", None) == "BVV"
        addr_bv = claripy.BVV(addr, 64) if isinstance(addr, int) else addr
        byte_off = (addr_bv - base).sign_extend(64)
        max_bytes = length_bv.zero_extend(64) * elem_sz
        raw_sz = state.inspect.attrs.mem_write_length if is_write else state.inspect.attrs.mem_read_length
        if raw_sz is None:
            sz_bv = claripy.BVV(elem_sz, 128)
        elif isinstance(raw_sz, int):
            sz_bv = claripy.BVV(raw_sz, 128)
        elif raw_sz.size() == 128:
            sz_bv = raw_sz
        elif raw_sz.size() < 128:
            sz_bv = raw_sz.zero_extend(128 - raw_sz.size())
        else:
            sz_bv = raw_sz[127:0]
        if state.solver.satisfiable(
            extra_constraints=[claripy.Or(byte_off.SLT(0), byte_off.SGE(max_bytes), sz_bv.SLE(0), (byte_off + sz_bv).SGT(max_bytes))]
        ):
            self.fail(self.current_function, f"slice access out of bounds in binary ({elem_name})")
        if not is_concrete:
            dummy_off = 0x7FFFF000
            if elem_name == "str" and not state.solver.satisfiable(extra_constraints=[((addr_bv - base) & 15) != 8]):
                dummy_off = 0x7FFFF008
            if is_write:
                state.inspect.attrs.mem_write_address = claripy.BVV(base + dummy_off, 64)
            else:
                state.inspect.attrs.mem_read_address = claripy.BVV(base + dummy_off, 64)

    def _on_slice_mem_read_after(self, state):
        if self._in_hook:
            return
        addr = state.inspect.attrs.mem_read_address
        found = self._slice_slot_info(state, addr)
        if found is None:
            return
        base, (elem_name, _) = found
        expr = state.inspect.attrs.mem_read_expr
        if expr is None or isinstance(expr, int):
            return
        addr_bv = claripy.BVV(addr, 64) if isinstance(addr, int) else addr
        c_addr = addr if isinstance(addr, int) else (addr.args[0] if getattr(addr, "op", None) == "BVV" else None)
        if c_addr in (base + 0x7FFFF000, base + 0x7FFFF008):
            expr = self.fresh_bv(state, f"slice_{elem_name}", expr.size())
            state.inspect.attrs.mem_read_expr = expr
        if elem_name == "bool":
            state.solver.add(expr.ULE(1))
        elif elem_name == "str":
            if expr.size() == 128:
                state.solver.add(claripy.Extract(63, 0, expr).ULT(SLICE_BASE), claripy.Extract(63, 0, expr) != 0)
                state.solver.add(claripy.Extract(127, 64, expr).SGE(0))
            elif c_addr == base + 0x7FFFF008 or not state.solver.satisfiable(extra_constraints=[((addr_bv - base) & 15) != 8]):
                state.solver.add(expr.SGE(0))
            elif c_addr == base + 0x7FFFF000 or not state.solver.satisfiable(extra_constraints=[((addr_bv - base) & 15) != 0]):
                state.solver.add(expr.ULT(SLICE_BASE), expr != 0)

    def fresh_sym(self, state, type_: Type, prefix: str, dim_bvs: dict[str, claripy.ast.bv.BV] | None = None) -> BinSym:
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
            rank_val = len(type_.dims) if type_.dims else 2
            rank_bv = claripy.BVV(rank_val, 64)
            dims: list[claripy.ast.bv.BV] = []
            state.solver.add(tensor_id.ULE(1023))
            for i in range(4):
                if i < rank_val:
                    dim_node = type_.dims[i] if i < len(type_.dims) else None
                    if isinstance(dim_node, IntLit):
                        d = claripy.BVV(dim_node.value, 64)
                    elif isinstance(dim_node, Ident) and dim_bvs is not None and dim_node.name in dim_bvs:
                        d = dim_bvs[dim_node.name]
                    else:
                        suffix = ("rows" if i == 0 else "cols") if rank_val == 2 else f"dim{i}"
                        d = self.fresh_bv(state, f"{prefix}_{suffix}")
                        state.solver.add(d.SGT(0))
                        if isinstance(dim_node, Ident) and dim_bvs is not None:
                            dim_bvs[dim_node.name] = d
                    dims.append(d)
                else:
                    dims.append(claripy.BVV(0, 64))
            return BinTensor(tensor_id, rank_bv, tuple(dims))
        if isinstance(type_, SliceType):
            length = self.fresh_bv(state, f"{prefix}_len")
            state.solver.add(length.SGE(0))
            elem_name = type_.elem.name if isinstance(type_.elem, ScalarType) else "int"
            slice_id = self.alloc_slice_backing(state, elem_name, length)
            return BinSlice(slice_id, length)
        if isinstance(type_, StructType):
            decl = self.structs[type_.name]
            fields = tuple(
                (f.name, self.fresh_sym(state, f.type, f"{prefix}_{f.name}"))
                for f in decl.fields
            )
            return BinStruct(type_.name, fields)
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
        if isinstance(type_, SliceType):
            self.store_bv(state, addr, sym.id, 64)
            self.store_bv(state, addr + 8, sym.length, 64)
            return
        if isinstance(type_, TensorType):
            self.store_bv(state, addr, sym.id, 64)
            self.store_bv(state, addr + 8, sym.rank, 64)
            for idx in range(4):
                self.store_bv(state, addr + 16 + idx * 8, sym.dims[idx], 64)
            return
        if isinstance(type_, StructType):
            _, _, offsets = _struct_layout(type_.name, self.structs)
            assert isinstance(sym, BinStruct)
            for fname, ftype, foff in offsets:
                self.write_value(state, ftype, sym.get_field(fname), addr + foff)
            return
        value_off, err_off, _ = _tool_offsets(type_, self.structs)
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
        if isinstance(type_, SliceType):
            return BinSlice(self.load64(state, addr), self.load64(state, addr + 8))
        if isinstance(type_, TensorType):
            return BinTensor(
                self.load64(state, addr),
                self.load64(state, addr + 8),
                tuple(self.load64(state, addr + 16 + idx * 8) for idx in range(4)),
            )
        if isinstance(type_, StructType):
            _, _, offsets = _struct_layout(type_.name, self.structs)
            fields = tuple(
                (fname, self.read_value(state, ftype, addr + foff))
                for fname, ftype, foff in offsets
            )
            return BinStruct(type_.name, fields)
        value_off, err_off, _ = _tool_offsets(type_, self.structs)
        return BinToolResult(
            state.memory.load(addr, 1, endness=LE),
            self.read_value(state, type_.inner, addr + value_off),
            self.read_value(state, STR_TYPE, addr + err_off),
        )

    # SysV register-class struct (<= 16 bytes) eightbyte packing/unpacking

    def _collect_struct_leaves(self, type_: Type, base_off: int) -> list[tuple[Type, int]]:
        if isinstance(type_, StructType):
            _, _, offsets = _struct_layout(type_.name, self.structs)
            leaves: list[tuple[Type, int]] = []
            for _, ftype, foff in offsets:
                leaves.extend(self._collect_struct_leaves(ftype, base_off + foff))
            return leaves
        if isinstance(type_, ToolResultType):
            value_off, err_off, _ = _tool_offsets(type_, self.structs)
            return (
                [(ScalarType("bool", _SPAN), base_off)]
                + self._collect_struct_leaves(type_.inner, base_off + value_off)
                + self._collect_struct_leaves(STR_TYPE, base_off + err_off)
            )
        return [(type_, base_off)]

    def _eightbyte_classes(self, type_: StructType) -> list[str]:
        total_size, _, _ = _struct_layout(type_.name, self.structs)
        num_eb = 1 if total_size <= 8 else 2
        leaves = self._collect_struct_leaves(type_, 0)
        classes: list[str] = []
        for eb in range(num_eb):
            lo, hi = eb * 8, (eb + 1) * 8
            overlapping = []
            for ltype, loff in leaves:
                lsize, _ = _size_align(ltype, self.structs)
                if loff < hi and loff + lsize > lo:
                    overlapping.append(ltype)
            if overlapping and all(isinstance(t, ScalarType) and t.name == "f32" for t in overlapping):
                classes.append("SSE")
            else:
                classes.append("INTEGER")
        return classes

    def _write_bytes_buf(self, buf: list, offset: int, type_: Type, sym: BinSym) -> None:
        def write_le(off: int, val, nbytes: int):
            for i in range(nbytes):
                buf[off + i] = claripy.Extract(8 * (i + 1) - 1, 8 * i, val)

        if isinstance(type_, ScalarType):
            if type_.name == "bool":
                buf[offset] = claripy.Extract(7, 0, sym.value)
            elif type_.name == "f32":
                write_le(offset, sym.value, 4)
            elif type_.name == "int":
                write_le(offset, sym.value, 8)
            else:
                write_le(offset, sym.data, 8)
                write_le(offset + 8, sym.length, 8)
            return
        if isinstance(type_, (WeightsType, SliceType)):
            write_le(offset, sym.id, 8)
            write_le(offset + 8, sym.size if isinstance(type_, WeightsType) else sym.length, 8)
            return
        if isinstance(type_, StructType):
            _, _, offsets = _struct_layout(type_.name, self.structs)
            assert isinstance(sym, BinStruct)
            for fname, ftype, foff in offsets:
                self._write_bytes_buf(buf, offset + foff, ftype, sym.get_field(fname))
            return
        if isinstance(type_, ToolResultType):
            value_off, err_off, _ = _tool_offsets(type_, self.structs)
            buf[offset] = claripy.Extract(7, 0, sym.is_ok)
            self._write_bytes_buf(buf, offset + value_off, type_.inner, sym.value)
            self._write_bytes_buf(buf, offset + err_off, STR_TYPE, sym.err)
            return
        raise AssertionError(type_)

    def _read_bytes_buf(self, buf: list, offset: int, type_: Type) -> BinSym:
        def read_le(off: int, nbytes: int):
            return claripy.Concat(*reversed(buf[off : off + nbytes]))

        if isinstance(type_, ScalarType):
            if type_.name == "bool":
                return BinBool(buf[offset].zero_extend(56))
            if type_.name == "f32":
                return BinFloat(read_le(offset, 4))
            if type_.name == "int":
                return BinInt(read_le(offset, 8))
            return BinStr(read_le(offset, 8), read_le(offset + 8, 8))
        if isinstance(type_, WeightsType):
            return BinWeights(read_le(offset, 8), read_le(offset + 8, 8))
        if isinstance(type_, SliceType):
            return BinSlice(read_le(offset, 8), read_le(offset + 8, 8))
        if isinstance(type_, StructType):
            _, _, offsets = _struct_layout(type_.name, self.structs)
            fields = tuple(
                (fname, self._read_bytes_buf(buf, offset + foff, ftype))
                for fname, ftype, foff in offsets
            )
            return BinStruct(type_.name, fields)
        if isinstance(type_, ToolResultType):
            value_off, err_off, _ = _tool_offsets(type_, self.structs)
            return BinToolResult(
                buf[offset],
                self._read_bytes_buf(buf, offset + value_off, type_.inner),
                self._read_bytes_buf(buf, offset + err_off, STR_TYPE),  # type: ignore[arg-type]
            )
        raise AssertionError(type_)

    def _pack_struct_eightbytes(self, type_: StructType, sym: BinStruct) -> list[tuple[str, claripy.ast.bv.BV]]:
        classes = self._eightbyte_classes(type_)
        buf = [claripy.BVV(0, 8) for _ in range(len(classes) * 8)]
        self._write_bytes_buf(buf, 0, type_, sym)
        return [
            (cls, claripy.Concat(*reversed(buf[eb * 8 : (eb + 1) * 8])))
            for eb, cls in enumerate(classes)
        ]

    def _unpack_struct_eightbytes(self, type_: StructType, ebs: list[claripy.ast.bv.BV]) -> BinStruct:
        buf: list = []
        for eb in ebs:
            for i in range(8):
                buf.append(claripy.Extract(8 * (i + 1) - 1, 8 * i, eb))
        result = self._read_bytes_buf(buf, 0, type_)
        assert isinstance(result, BinStruct)
        return result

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
                if kind == "kerb_loop_cutpoint":
                    return verifier.handle_loop_cutpoint(self, self.state)
                return verifier.run_kernel_hook(kind, self.state)

        return KernelHook()

    def _infer_ast_type(self, expr: Expr, env_types: list[dict[str, Type]]) -> Type:
        if isinstance(expr, IntLit):
            return ScalarType("int", expr.span)
        if isinstance(expr, FloatLit):
            return ScalarType("f32", expr.span)
        if isinstance(expr, BoolLit):
            return ScalarType("bool", expr.span)
        if isinstance(expr, StrLit):
            return ScalarType("str", expr.span)
        if isinstance(expr, Ident):
            for scope in reversed(env_types):
                if expr.name in scope:
                    return scope[expr.name]
            raise AssertionError(f"unbound ident {expr.name}")
        if isinstance(expr, UnaryOp):
            if expr.op == "!":
                return ScalarType("bool", expr.span)
            return self._infer_ast_type(expr.operand, env_types)
        if isinstance(expr, BinaryOp):
            if expr.op in ("&&", "||", "<", "<=", ">", ">=", "==", "!="):
                return ScalarType("bool", expr.span)
            return self._infer_ast_type(expr.left, env_types)
        if isinstance(expr, FieldAccess):
            obj_type = self._infer_ast_type(expr.obj, env_types)
            if isinstance(obj_type, StructType):
                for f in self.structs[obj_type.name].fields:
                    if f.name == expr.field:
                        return f.type
                raise AssertionError(expr.field)
            return ScalarType("int", expr.span)
        if isinstance(expr, StructLit):
            return StructType(expr.name, expr.span)
        if isinstance(expr, IndexExpr):
            obj_type = self._infer_ast_type(expr.obj, env_types)
            assert isinstance(obj_type, SliceType)
            return obj_type.elem
        if isinstance(expr, CallExpr):
            if expr.name == "str_len":
                return ScalarType("int", expr.span)
            from .typecheck import BUILTINS

            if expr.name in BUILTINS:
                return BUILTINS[expr.name].return_type
            return self.functions[expr.name].return_type
        raise AssertionError(expr)

    def _assigned_vars(self, stmts, outer_names: set[str], local_names: set[str]) -> set[str]:
        assigned: set[str] = set()
        locals_here = set(local_names)
        for stmt in stmts:
            if isinstance(stmt, LetStmt):
                locals_here.add(stmt.name)
            elif isinstance(stmt, AssignStmt):
                if stmt.name in outer_names and stmt.name not in locals_here:
                    assigned.add(stmt.name)
            elif isinstance(stmt, FieldAssignStmt):
                if stmt.obj_name in outer_names and stmt.obj_name not in locals_here:
                    assigned.add(stmt.obj_name)
            elif isinstance(stmt, IndexAssignStmt):
                root = stmt.target.name if isinstance(stmt.target, Ident) else stmt.target.obj.name
                if root in outer_names and root not in locals_here:
                    assigned.add(root)
            elif isinstance(stmt, IfStmt):
                assigned |= self._assigned_vars(stmt.then_body, outer_names, locals_here)
                if isinstance(stmt.else_body, IfStmt):
                    assigned |= self._assigned_vars((stmt.else_body,), outer_names, locals_here)
                elif stmt.else_body is not None:
                    assigned |= self._assigned_vars(stmt.else_body, outer_names, locals_here)
            elif isinstance(stmt, MatchStmt):
                assigned |= self._assigned_vars(stmt.ok_body, outer_names, locals_here | {stmt.ok_param})
                assigned |= self._assigned_vars(stmt.err_body, outer_names, locals_here | {stmt.err_param})
            elif isinstance(stmt, WhileStmt):
                assigned |= self._assigned_vars(stmt.body, outer_names, locals_here)
        return assigned

    def collect_loop_infos(self, function: FunctionDecl) -> dict[int, LoopInfo]:
        infos: dict[int, LoopInfo] = {}
        env_types: list[dict[str, Type]] = [{p.name: p.type for p in function.params}, {}]

        def walk_block(stmts):
            env_types.append({})
            try:
                for s in stmts:
                    walk_stmt(s)
            finally:
                env_types.pop()

        def walk_stmt(stmt):
            if isinstance(stmt, LetStmt):
                val_type = stmt.type if stmt.type is not None else self._infer_ast_type(stmt.value, env_types)
                env_types[-1][stmt.name] = val_type
            elif isinstance(stmt, IfStmt):
                walk_block(stmt.then_body)
                if isinstance(stmt.else_body, IfStmt):
                    walk_stmt(stmt.else_body)
                elif stmt.else_body is not None:
                    walk_block(stmt.else_body)
            elif isinstance(stmt, MatchStmt):
                scrutinee_type = self._infer_ast_type(stmt.expr, env_types)
                assert isinstance(scrutinee_type, ToolResultType)
                env_types.append({stmt.ok_param: scrutinee_type.inner})
                for inner in stmt.ok_body:
                    walk_stmt(inner)
                env_types.pop()
                env_types.append({stmt.err_param: STR_TYPE})
                for inner in stmt.err_body:
                    walk_stmt(inner)
                env_types.pop()
            elif isinstance(stmt, WhileStmt):
                loop_id = len(infos)
                locals_map: dict[str, Type] = {}
                for scope in env_types[1:]:
                    locals_map.update(scope)
                cp_names = sorted(locals_map.keys())
                modified = self._assigned_vars(stmt.body, set(cp_names), set())
                infos[loop_id] = LoopInfo(
                    loop_id,
                    stmt,
                    tuple((name, locals_map[name]) for name in cp_names),
                    frozenset(modified),
                )
                walk_block(stmt.body)

        for stmt in function.body:
            walk_stmt(stmt)
        return infos

    def make_user_hook(self, callee: FunctionDecl):
        verifier = self

        class UserCallHook(angr.SimProcedure):
            def run(self):
                return verifier.run_user_hook(callee, self.state)

        return UserCallHook()

    def run_user_hook(self, callee: FunctionDecl, state):
        stack_rsp = state.solver.eval(state.regs.rsp, cast_to=int)
        gp_idx = [0]
        sse_idx = [0]
        stack_off = [8]

        def next_gp():
            if gp_idx[0] < len(GP_REGS):
                val = getattr(state.regs, GP_REGS[gp_idx[0]])
                gp_idx[0] += 1
                return val
            val = self.load64(state, stack_rsp + stack_off[0])
            stack_off[0] += 8
            return val

        def next_pair_gp():
            if gp_idx[0] + 2 <= len(GP_REGS):
                a = getattr(state.regs, GP_REGS[gp_idx[0]])
                b = getattr(state.regs, GP_REGS[gp_idx[0] + 1])
                gp_idx[0] += 2
                return a, b
            a = self.load64(state, stack_rsp + stack_off[0])
            b = self.load64(state, stack_rsp + stack_off[0] + 8)
            stack_off[0] += 16
            return a, b

        def next_sse(bits: int = 32):
            if sse_idx[0] < len(SSE_REGS):
                val = claripy.Extract(bits - 1, 0, getattr(state.regs, SSE_REGS[sse_idx[0]]))
                sse_idx[0] += 1
                return val
            val = state.memory.load(stack_rsp + stack_off[0], bits // 8, endness=LE)
            stack_off[0] += 8
            return val

        hidden = None
        if _is_memory_class(callee.return_type, self.structs):
            hidden = state.solver.eval(next_gp(), cast_to=int)

        callee_env: dict[str, BinSym] = {}
        for param in callee.params:
            t = param.type
            if _is_memory_class(t, self.structs):
                sym = self.read_value(state, t, stack_rsp + stack_off[0])
                stack_off[0] += _align_up(_size_align(t, self.structs)[0], 8)
            elif isinstance(t, StructType):
                classes = self._eightbyte_classes(t)
                need_gp = sum(1 for c in classes if c == "INTEGER")
                need_sse = sum(1 for c in classes if c != "INTEGER")
                if gp_idx[0] + need_gp <= len(GP_REGS) and sse_idx[0] + need_sse <= len(SSE_REGS):
                    ebs = [
                        next_gp() if cls == "INTEGER" else next_sse(64)
                        for cls in classes
                    ]
                    sym = self._unpack_struct_eightbytes(t, ebs)
                else:
                    sym = self.read_value(state, t, stack_rsp + stack_off[0])
                    stack_off[0] += _align_up(_size_align(t, self.structs)[0], 8)
            elif isinstance(t, ScalarType):
                if t.name == "f32":
                    sym = BinFloat(next_sse(32))
                elif t.name == "bool":
                    sym = BinBool(next_gp() & 1)
                elif t.name == "int":
                    sym = BinInt(next_gp())
                else:
                    d0, l0 = next_pair_gp()
                    sym = BinStr(d0, l0)
            elif isinstance(t, WeightsType):
                w0, w1 = next_pair_gp()
                sym = BinWeights(w0, w1)
            elif isinstance(t, SliceType):
                s0, s1 = next_pair_gp()
                sym = BinSlice(s0, s1)
            elif isinstance(t, ToolResultType):
                r0, r1 = next_pair_gp()
                sym = BinToolResult(
                    claripy.Extract(7, 0, r0),
                    BinInt(r1),
                    BinStr(claripy.BVV(0, 64), claripy.BVV(0, 64)),
                )
            else:
                raise AssertionError(t)
            callee_env[param.name] = sym

        for clause in callee.contracts:
            if clause.kind == "requires":
                cond = self.condition_of(
                    self.eval_binary_expr(clause.expr, callee_env, None, callee.name, state),
                    callee.name,
                )
                if state.solver.satisfiable(extra_constraints=[claripy.Not(cond)]):
                    self.fail(
                        self.current_function,
                        f"call to '{callee.name}' violates requires at binary level",
                    )

        result_sym = self.fresh_sym(state, callee.return_type, f"call_{callee.name}")
        for clause in callee.contracts:
            if clause.kind == "ensures":
                cond = self.condition_of(
                    self.eval_binary_expr(clause.expr, callee_env, result_sym, callee.name, state),
                    callee.name,
                )
                state.solver.add(cond)

        if hidden is not None:
            self.write_value(state, callee.return_type, result_sym, hidden)
            return claripy.BVV(0, 64)
        rt = callee.return_type
        if isinstance(rt, ScalarType):
            if rt.name == "int":
                return result_sym.value
            if rt.name == "bool":
                return result_sym.value
            if rt.name == "f32":
                state.regs.xmm0 = result_sym.value.zero_extend(96)
                return claripy.BVV(0, 64)
            state.regs.rdx = result_sym.length
            return result_sym.data
        if isinstance(rt, WeightsType):
            state.regs.rdx = result_sym.size
            return result_sym.id
        if isinstance(rt, SliceType):
            state.regs.rdx = result_sym.length
            return result_sym.id
        if isinstance(rt, StructType):
            assert isinstance(result_sym, BinStruct)
            gp_rets = []
            sse_rets = []
            for cls, bv in self._pack_struct_eightbytes(rt, result_sym):
                if cls == "INTEGER":
                    gp_rets.append(bv)
                else:
                    sse_rets.append(bv)
            if len(gp_rets) > 1:
                state.regs.rdx = gp_rets[1]
            if len(sse_rets) > 0:
                state.regs.xmm0 = sse_rets[0].zero_extend(64)
            if len(sse_rets) > 1:
                state.regs.xmm1 = sse_rets[1].zero_extend(64)
            return gp_rets[0] if gp_rets else claripy.BVV(0, 64)
        if isinstance(rt, ToolResultType):
            state.regs.rdx = result_sym.value.value
            return result_sym.is_ok.zero_extend(56)
        raise AssertionError(rt)

    def handle_loop_cutpoint(self, proc, state):
        phase = state.solver.eval(state.regs.rdi, cast_to=int)
        loop_id = state.solver.eval(state.regs.rsi, cast_to=int)
        ptrs_addr = state.solver.eval(state.regs.rdx, cast_to=int)
        count = state.solver.eval(state.regs.rcx, cast_to=int)
        info = self.loop_infos[loop_id]
        base_env = self.current_base_env
        loops = dict(state.globals.get("loops", {}))

        if phase == 0:
            if loop_id not in loops:
                ptrs = [
                    state.solver.eval(self.load64(state, ptrs_addr + i * 8), cast_to=int)
                    for i in range(count)
                ]
                entry_env = dict(base_env)
                for (name, type_), addr in zip(info.cutpoint_vars, ptrs):
                    entry_env[name] = self.read_value(state, type_, addr)
                for inv in info.stmt.invariants:
                    cond = self.condition_of(
                        self.eval_binary_expr(inv, entry_env, None, self.current_function, state),
                        self.current_function,
                    )
                    if state.solver.satisfiable(extra_constraints=[claripy.Not(cond)]):
                        self.fail(self.current_function, "loop invariant base case violated at binary level")

                havoc_env = dict(entry_env)
                for (name, type_), addr in zip(info.cutpoint_vars, ptrs):
                    if name in info.modified:
                        fresh = self.fresh_sym(state, type_, f"loop{loop_id}_{name}")
                        self.write_value(state, type_, fresh, addr)
                        havoc_env[name] = fresh
                for inv in info.stmt.invariants:
                    cond = self.condition_of(
                        self.eval_binary_expr(inv, havoc_env, None, self.current_function, state),
                        self.current_function,
                    )
                    state.solver.add(cond)
                if not state.solver.satisfiable():
                    self.fail(self.current_function, "loop invariant unsatisfiable at binary level")
                loops[loop_id] = {"ptrs": ptrs, "old_dec": None}
                state.globals["loops"] = loops
                return claripy.BVV(0, 64)

            entry = dict(loops[loop_id])
            ptrs = entry["ptrs"]
            old_dec = entry["old_dec"]
            post_env = dict(base_env)
            for (name, type_), addr in zip(info.cutpoint_vars, ptrs):
                post_env[name] = self.read_value(state, type_, addr)
            for inv in info.stmt.invariants:
                cond = self.condition_of(
                    self.eval_binary_expr(inv, post_env, None, self.current_function, state),
                    self.current_function,
                )
                if state.solver.satisfiable(extra_constraints=[claripy.Not(cond)]):
                    self.fail(self.current_function, "loop invariant not preserved at binary level")
            new_dec = self.eval_binary_expr(
                info.stmt.decreases, post_env, None, self.current_function, state
            ).value
            dec_ok = claripy.And(new_dec.SGE(0), new_dec.SLT(old_dec))
            if state.solver.satisfiable(extra_constraints=[claripy.Not(dec_ok)]):
                self.fail(
                    self.current_function,
                    "loop decreases measure not strictly decreasing at binary level",
                )
            proc.jump(LOOP_STEP_DONE)
            return None

        if phase == 1:
            entry = dict(loops[loop_id])
            ptrs = entry["ptrs"]
            body_env = dict(base_env)
            for (name, type_), addr in zip(info.cutpoint_vars, ptrs):
                body_env[name] = self.read_value(state, type_, addr)
            old_dec = self.eval_binary_expr(
                info.stmt.decreases, body_env, None, self.current_function, state
            ).value
            if state.solver.satisfiable(extra_constraints=[old_dec.SLT(0)]):
                self.fail(self.current_function, "loop decreases measure may be negative at binary level")
            entry["old_dec"] = old_dec
            loops[loop_id] = entry
            state.globals["loops"] = loops
            return claripy.BVV(0, 64)

        if phase == 2:
            loops.pop(loop_id, None)
            state.globals["loops"] = loops
            return claripy.BVV(0, 64)

        raise AssertionError(f"unknown cutpoint phase {phase}")

    def _argc_bv(self, state):
        if self.argc_bv is None:
            if state is not None:
                var = state.solver.BVS("bin_argc", 64)
                state.solver.add(var.SGE(0))
            else:
                var = claripy.BVS("bin_argc", 64)
            self.argc_bv = var
        elif state is not None:
            state.solver.add(self.argc_bv.SGE(0))
        return self.argc_bv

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

        if kind in ("kerb_print", "kerb_init_args"):
            return claripy.BVV(0, 64)

        if kind == "kerb_arg_count":
            return self._argc_bv(state)

        if kind == "kerb_arg_at":
            argc = self._argc_bv(state)
            assume(regs[0].SGE(0), regs[0].SLT(argc))
            state.regs.rdx = self._fresh_nonneg(state, "arg_len")
            return claripy.BVV(self.scratch_addr(state), 64)

        if kind == "kerb_str_concat":
            assume(regs[1].SGE(0), regs[3].SGE(0))
            total = regs[1] + regs[3]
            assume(total.SGE(0))
            state.regs.rdx = total
            return claripy.BVV(self.scratch_addr(state), 64)

        if kind == "kerb_int_to_str":
            length = self.fresh_bv(state, "itos_len")
            assume(length.SGT(0), length.SLE(20))
            state.regs.rdx = length
            return claripy.BVV(self.scratch_addr(state), 64)

        if kind in ("kerb_path_safe", "kerb_cmd_allowed"):
            pred = "path_safe" if kind == "kerb_path_safe" else "cmd_allowed"
            return self._predicate_var(state, pred, regs[0], regs[1], regs[2], regs[3])

        if kind == "kerb_argv_allowed":
            return self._argv_predicate_var(state, regs[0], regs[1], regs[2], regs[3], regs[4], regs[5])

        if kind == "kerb_str_byte_at":
            assume(regs[2].SGE(0), regs[2].SLT(regs[1]))
            return self._str_byte_var(state, regs[0], regs[1], regs[2])

        if kind == "kerb_str_slice":
            assume(regs[2].SGE(0), regs[3].SGE(regs[2]), regs[3].SLE(regs[1]))
            state.regs.rdx = regs[3] - regs[2]
            return claripy.BVV(self.scratch_addr(state), 64)

        if kind == "kerb_exec_cmd_status":
            assume(regs[1].SGT(0))
            return self.fresh_bv(state, "cmd_status")

        if kind == "kerb_exec_argv_status":
            assume(regs[1].SGT(0))
            return self.fresh_bv(state, "argv_status")

        if kind in ("kerb_fs_unlink", "kerb_fs_mkdir", "kerb_fs_rmdir_tree"):
            assume(regs[1].SGT(0))
            return self.fresh_bv(state, "fs_status")

        if kind in ("kerb_fs_copy", "kerb_fs_rename"):
            assume(regs[1].SGT(0), regs[3].SGT(0))
            return self.fresh_bv(state, "fs_status2")

        if kind in ("kerb_fs_is_dir", "kerb_fs_is_symlink"):
            assume(regs[1].SGT(0))
            b = self.fresh_bv(state, "fs_bool")
            assume(b.ULE(1))
            return b

        if kind in ("kerb_fs_mkdtemp", "kerb_fs_realpath", "kerb_fs_cwd"):
            if kind != "kerb_fs_cwd":
                assume(regs[1].SGT(0))
            state.regs.rdx = self._fresh_nonneg(state, "fs_str_len")
            return claripy.BVV(self.scratch_addr(state), 64)

        if kind == "kerb_getpid":
            pid = self.fresh_bv(state, "getpid")
            assume(pid.SGT(0))
            return pid

        if kind == "kerb_gen_str_equal":
            a_data, a_len, b_data, b_len = regs[0], regs[1], regs[2], regs[3]
            assume(a_len.SGE(0), b_len.SGE(0))
            eq_sym = self.fresh_bv(state, "str_eq")
            assume(eq_sym.ULE(1))
            eq_val = claripy.If(
                a_len != b_len,
                zero64,
                claripy.If(
                    a_len == 0,
                    claripy.BVV(1, 64),
                    claripy.If(a_data == b_data, claripy.BVV(1, 64), eq_sym),
                ),
            )
            return eq_val

        if kind in ("kerb_slice_clone_i64", "kerb_slice_clone_f32", "kerb_slice_clone_bool", "kerb_slice_clone_str"):
            elem_map = {"i64": "int", "f32": "f32", "bool": "bool", "str": "str"}
            elem_name = elem_map[kind.rsplit("_", 1)[-1]]
            assume(regs[1].SGE(0))
            new_id = self.alloc_slice_backing(state, elem_name, regs[1])
            state.regs.rdx = regs[1]
            elem_sz = {"int": 8, "f32": 4, "bool": 1, "str": 16}[elem_name]
            dst_slot = state.solver.eval(new_id, cast_to=int)
            copied = False
            if self.slice_table_addr is not None and not regs[0].symbolic and not regs[1].symbolic:
                src_slot = state.solver.eval(regs[0], cast_to=int)
                src_len = state.solver.eval(regs[1], cast_to=int)
                if 0 < src_slot < MAX_SLICE_SLOTS and 0 < src_len <= 64:
                    self._in_hook = True
                    try:
                        src_ptr = self.load64(state, self.slice_table_addr + src_slot * 8)
                        dst_ptr = self.load64(state, self.slice_table_addr + dst_slot * 8)
                        data = state.memory.load(src_ptr, src_len * elem_sz)
                        state.memory.store(dst_ptr, data)
                    finally:
                        self._in_hook = False
                    copied = True
            if not copied and self.slice_table_addr is not None and 0 < dst_slot < MAX_SLICE_SLOTS:
                is_empty_slice = not regs[1].symbolic and state.solver.eval(regs[1], cast_to=int) <= 0
                if not is_empty_slice:
                    dst_ptr = self.load64(state, self.slice_table_addr + dst_slot * 8)
                    sym_bytes = 64 * elem_sz
                    self._in_hook = True
                    try:
                        state.memory.store(dst_ptr, self.fresh_bv(state, f"slice_clone_{elem_name}", sym_bytes * 8))
                    finally:
                        self._in_hook = False
            return new_id

        if kind in ("kerb_slice_zeros_int", "kerb_slice_zeros_f32", "kerb_slice_zeros_bool", "kerb_slice_zeros_str"):
            assume(regs[0].SGE(0))
            state.regs.rdx = regs[0]
            elem_name = kind.rsplit("_", 1)[-1]
            new_id = self.alloc_slice_backing(state, elem_name, regs[0])
            if self.slice_table_addr is not None and not regs[0].symbolic:
                n_val = state.solver.eval(regs[0], cast_to=int)
                elem_sz = {"int": 8, "f32": 4, "bool": 1, "str": 16}[elem_name]
                if 0 < n_val <= 64:
                    self._in_hook = True
                    try:
                        dst_slot = state.solver.eval(new_id, cast_to=int)
                        dst_ptr = self.load64(state, self.slice_table_addr + dst_slot * 8)
                        state.memory.store(dst_ptr, claripy.BVV(0, n_val * elem_sz * 8))
                    finally:
                        self._in_hook = False
            return new_id

        if kind == "kerb_slice_get_str":
            assume(regs[2].SGE(0), regs[2].SLT(regs[1]))
            state.regs.rdx = self._fresh_nonneg(state, "slice_str_len")
            return claripy.BVV(self.scratch_addr(state), 64)

        if kind in ("kerb_slice_get_int", "kerb_slice_get_bool", "kerb_slice_get_f32"):
            assume(regs[2].SGE(0), regs[2].SLT(regs[1]))
            if kind == "kerb_slice_get_f32":
                state.regs.xmm0 = self.fresh_bv(state, "slice_elem", 32).zero_extend(96)
                return zero64
            val = self.fresh_bv(state, "slice_elem")
            if kind == "kerb_slice_get_bool":
                assume(val.ULE(1))
            return val

        if kind in ("kerb_slice_set_int", "kerb_slice_set_bool", "kerb_slice_set_f32", "kerb_slice_set_str"):
            assume(regs[2].SGE(0), regs[2].SLT(regs[1]))
            return zero64

        if kind in ("kerb_tensor_print_f32", "kerb_tensor_print_4d_f32"):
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
            result = BinTensor(
                self.hook_fresh_id(state, "slice_id", 1023),
                claripy.BVV(2, 64),
                (rows, cols, zero64, zero64),
            )
            return self._write_memory_return(state, TENSOR_F32, result, hidden)
        if kind == "kerb_weights_slice_f32_3d":
            w_size, offset, d0, d1 = regs[2], regs[3], regs[4], regs[5]
            stack_rsp = state.solver.eval(state.regs.rsp)
            d2 = self.load64(state, stack_rsp + 8)
            assume(offset.SGE(0), d0.SGT(0), d1.SGT(0), d2.SGT(0))
            total = offset.zero_extend(256) + d0.zero_extend(256) * d1.zero_extend(256) * d2.zero_extend(256) * 4
            assume(total.ULE(w_size.zero_extend(256)))
            result = BinTensor(
                self.hook_fresh_id(state, "slice3d_id", 1023),
                claripy.BVV(3, 64),
                (d0, d1, d2, zero64),
            )
            return self._write_memory_return(state, TENSOR_F32, result, hidden)
        if kind == "kerb_weights_slice_f32_4d":
            w_size, offset, b, h = regs[2], regs[3], regs[4], regs[5]
            stack_rsp = state.solver.eval(state.regs.rsp)
            t = self.load64(state, stack_rsp + 8)
            d = self.load64(state, stack_rsp + 16)
            assume(offset.SGE(0), b.SGT(0), h.SGT(0), t.SGT(0), d.SGT(0))
            total = (
                offset.zero_extend(256)
                + b.zero_extend(256) * h.zero_extend(256) * t.zero_extend(256) * d.zero_extend(256) * 4
            )
            assume(total.ULE(w_size.zero_extend(256)))
            result = BinTensor(
                self.hook_fresh_id(state, "slice4d_id", 1023),
                claripy.BVV(4, 64),
                (b, h, t, d),
            )
            return self._write_memory_return(state, TENSOR_F32, result, hidden)
        if kind == "kerb_matmul_f32":
            stack_rsp = state.solver.eval(state.regs.rsp)
            a = self.read_value(state, TENSOR_F32, stack_rsp + 8)
            b = self.read_value(state, TENSOR_F32, stack_rsp + 8 + 48)
            assume(a.cols == b.rows)
            result = BinTensor(
                self.hook_fresh_id(state, "matmul_id", 1023),
                claripy.BVV(2, 64),
                (a.rows, b.cols, zero64, zero64),
            )
            return self._write_memory_return(state, TENSOR_F32, result, hidden)
        if kind == "kerb_matmul_batched_4d_f32":
            stack_rsp = state.solver.eval(state.regs.rsp)
            a = self.read_value(state, TENSOR_F32, stack_rsp + 8)
            b = self.read_value(state, TENSOR_F32, stack_rsp + 8 + 48)
            assume(a.dims[0] == b.dims[0], a.dims[1] == b.dims[1], a.dims[3] == b.dims[2])
            result = BinTensor(
                self.hook_fresh_id(state, "bmm4d_id", 1023),
                claripy.BVV(4, 64),
                (a.dims[0], a.dims[1], a.dims[2], b.dims[3]),
            )
            return self._write_memory_return(state, TENSOR_F32, result, hidden)
        if kind == "kerb_transpose_4d_last2_f32":
            stack_rsp = state.solver.eval(state.regs.rsp)
            x = self.read_value(state, TENSOR_F32, stack_rsp + 8)
            result = BinTensor(
                self.hook_fresh_id(state, "t4d_id", 1023),
                claripy.BVV(4, 64),
                (x.dims[0], x.dims[1], x.dims[3], x.dims[2]),
            )
            return self._write_memory_return(state, TENSOR_F32, result, hidden)
        if kind in ("kerb_scale_4d_f32", "kerb_softmax_4d_f32"):
            stack_rsp = state.solver.eval(state.regs.rsp)
            x = self.read_value(state, TENSOR_F32, stack_rsp + 8)
            result = BinTensor(
                self.hook_fresh_id(state, "act4d_id", 1023),
                claripy.BVV(4, 64),
                x.dims,
            )
            return self._write_memory_return(state, TENSOR_F32, result, hidden)
        if kind == "kerb_tensor_add_f32":
            stack_rsp = state.solver.eval(state.regs.rsp)
            a = self.read_value(state, TENSOR_F32, stack_rsp + 8)
            b = self.read_value(state, TENSOR_F32, stack_rsp + 8 + 48)
            assume(a.rows == b.rows, a.cols == b.cols)
            result = BinTensor(
                self.hook_fresh_id(state, "add_id", 1023),
                claripy.BVV(2, 64),
                (a.rows, a.cols, zero64, zero64),
            )
            return self._write_memory_return(state, TENSOR_F32, result, hidden)
        if kind in ("kerb_relu_f32", "kerb_softmax_f32"):
            stack_rsp = state.solver.eval(state.regs.rsp)
            x = self.read_value(state, TENSOR_F32, stack_rsp + 8)
            result = BinTensor(
                self.hook_fresh_id(state, "act_id", 1023),
                claripy.BVV(2, 64),
                (x.rows, x.cols, zero64, zero64),
            )
            return self._write_memory_return(state, TENSOR_F32, result, hidden)
        if kind in ("kerb_fs_read", "kerb_fs_list_dir", "kerb_exec_cmd", "kerb_env_get", "kerb_exec_argv"):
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
        if kind in ("kerb_fs_write", "kerb_fs_append"):
            assume(regs[2].SGT(0))
            sym = BinToolResult(
                self.fresh_bv(state, "write_isok", 8),
                BinBool(self.fresh_bv(state, "write_value")),
                BinStr(claripy.BVV(self.scratch_addr(state), 64), self._fresh_nonneg(state, "write_errlen")),
            )
            self.write_value(state, TOOL_BOOL, sym, hidden)
            return zero64
        raise AssertionError(kind)

    def _str_byte_var(self, state, data, length, idx):
        key = (str(data), str(length), str(idx))
        if key not in self.byte_cache:
            name = f"bin_byte_{len(self.byte_cache)}"
            var = state.solver.BVS(name, 64) if state is not None else claripy.BVS(name, 64)
            self.byte_cache[key] = (data, length, idx, var)
        _, _, _, var = self.byte_cache[key]
        if state is not None:
            state.solver.add(var.SGE(0), var.SLE(255))
            for other_key, (odata, olength, oidx, ovar) in self.byte_cache.items():
                if other_key != key:
                    state.solver.add(
                        claripy.Or(
                            claripy.Not(claripy.And(data == odata, length == olength, idx == oidx)),
                            var == ovar,
                        )
                    )
        return var

    def _predicate_var(self, state, pred: str, d0, l0, d1, l1):
        """Return a cached 0/1 symbolic Bool keyed by predicate name and both (data, len) identities."""
        key = (pred, str(d0), str(l0), str(d1), str(l1))
        if key not in self.predicate_cache:
            name = f"bin_{pred}_{len(self.predicate_cache)}"
            var = state.solver.BVS(name, 64) if state is not None else claripy.BVS(name, 64)
            self.predicate_cache[key] = (pred, d0, l0, d1, l1, var)
        _, _, _, _, _, var = self.predicate_cache[key]
        if state is not None:
            state.solver.add(var.ULE(1))
            for other_key, (opred, od0, ol0, od1, ol1, ovar) in self.predicate_cache.items():
                if other_key != key and opred == pred:
                    state.solver.add(
                        claripy.Or(
                            claripy.Not(claripy.And(d0 == od0, l0 == ol0, d1 == od1, l1 == ol1)),
                            var == ovar,
                        )
                    )
        return var

    def _argv_predicate_var(self, state, pd, pl, aid, alen, ad, al):
        key = (str(pd), str(pl), str(aid), str(alen), str(ad), str(al))
        if key not in self.argv_predicate_cache:
            name = f"bin_argv_allowed_{len(self.argv_predicate_cache)}"
            var = state.solver.BVS(name, 64) if state is not None else claripy.BVS(name, 64)
            self.argv_predicate_cache[key] = (pd, pl, aid, alen, ad, al, var)
        _, _, _, _, _, _, var = self.argv_predicate_cache[key]
        if state is not None:
            state.solver.add(var.ULE(1))
            for other_key, (opd, opl, oaid, oalen, oad, oal, ovar) in self.argv_predicate_cache.items():
                if other_key != key:
                    state.solver.add(
                        claripy.Or(
                            claripy.Not(claripy.And(pd == opd, pl == opl, aid == oaid, alen == oalen, ad == oad, al == oal)),
                            var == ovar,
                        )
                    )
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
                return BinInt(obj.get_dim_field(expr.field))
            if isinstance(obj, BinWeights):
                return BinInt(obj.size)
            if isinstance(obj, BinSlice):
                return BinInt(obj.length)
            if isinstance(obj, BinStruct):
                return obj.get_field(expr.field)
            self.fail(function, f"field '.{expr.field}' in contract cannot be evaluated at binary level")
        if isinstance(expr, StructLit):
            val_by_name = {
                fname: self.eval_binary_expr(fexpr, env, result_sym, function, state)
                for fname, fexpr in expr.fields
            }
            decl = self.structs[expr.name]
            return BinStruct(expr.name, tuple((f.name, val_by_name[f.name]) for f in decl.fields))
        if isinstance(expr, CallExpr):
            if expr.name == "str_len":
                arg = self.eval_binary_expr(expr.args[0], env, result_sym, function, state)
                return BinInt(arg.length)
            if expr.name == "str_byte_at":
                s_arg = self.eval_binary_expr(expr.args[0], env, result_sym, function, state)
                i_arg = self.eval_binary_expr(expr.args[1], env, result_sym, function, state)
                return BinInt(self._str_byte_var(state, s_arg.data, s_arg.length, i_arg.value))
            if expr.name == "str_slice":
                s_arg = self.eval_binary_expr(expr.args[0], env, result_sym, function, state)
                start_arg = self.eval_binary_expr(expr.args[1], env, result_sym, function, state)
                end_arg = self.eval_binary_expr(expr.args[2], env, result_sym, function, state)
                addr = (
                    claripy.BVV(self.scratch_addr(state), 64)
                    if state is not None
                    else claripy.BVV(0, 64)
                )
                return BinStr(addr, end_arg.value - start_arg.value)
            if expr.name == "arg_count":
                return BinInt(self._argc_bv(state))
            if expr.name in ("path_safe", "cmd_allowed"):
                args = [self.eval_binary_expr(arg, env, result_sym, function, state) for arg in expr.args]
                return BinBool(
                    self._predicate_var(
                        state, expr.name, args[0].data, args[0].length, args[1].data, args[1].length
                    )
                )
            if expr.name == "argv_allowed":
                args = [self.eval_binary_expr(arg, env, result_sym, function, state) for arg in expr.args]
                return BinBool(
                    self._argv_predicate_var(
                        state, args[0].data, args[0].length, args[1].id, args[1].length, args[2].data, args[2].length
                    )
                )
            spec_decl = self.functions.get(expr.name)
            if spec_decl is not None and spec_decl.is_spec:
                args = [self.eval_binary_expr(arg, env, result_sym, function, state) for arg in expr.args]
                return self.eval_binary_spec_fn(spec_decl, args, function, state)
            self.fail(function, f"call '{expr.name}' in contract cannot be evaluated at binary level")
        if isinstance(expr, BinaryOp):
            return self.eval_binary_op(expr, env, result_sym, function, state)
        raise AssertionError(expr)

    def _ite_bin_sym(self, cond, then_sym: BinSym, else_sym: BinSym) -> BinSym:
        if isinstance(then_sym, BinInt):
            assert isinstance(else_sym, BinInt)
            return BinInt(claripy.If(cond, then_sym.value, else_sym.value))
        if isinstance(then_sym, BinBool):
            assert isinstance(else_sym, BinBool)
            return BinBool(claripy.If(cond, then_sym.value, else_sym.value))
        if isinstance(then_sym, BinFloat):
            assert isinstance(else_sym, BinFloat)
            return BinFloat(claripy.If(cond, then_sym.value, else_sym.value))
        if isinstance(then_sym, BinStr):
            assert isinstance(else_sym, BinStr)
            return BinStr(
                claripy.If(cond, then_sym.data, else_sym.data),
                claripy.If(cond, then_sym.length, else_sym.length),
            )
        if isinstance(then_sym, BinWeights):
            assert isinstance(else_sym, BinWeights)
            return BinWeights(
                claripy.If(cond, then_sym.id, else_sym.id),
                claripy.If(cond, then_sym.size, else_sym.size),
            )
        if isinstance(then_sym, BinTensor):
            assert isinstance(else_sym, BinTensor)
            return BinTensor(
                claripy.If(cond, then_sym.id, else_sym.id),
                claripy.If(cond, then_sym.rank, else_sym.rank),
                tuple(claripy.If(cond, td, ed) for td, ed in zip(then_sym.dims, else_sym.dims)),
            )
        if isinstance(then_sym, BinSlice):
            assert isinstance(else_sym, BinSlice)
            return BinSlice(
                claripy.If(cond, then_sym.id, else_sym.id),
                claripy.If(cond, then_sym.length, else_sym.length),
            )
        if isinstance(then_sym, BinStruct):
            assert isinstance(else_sym, BinStruct)
            return BinStruct(
                then_sym.type_name,
                tuple(
                    (fname, self._ite_bin_sym(cond, ts, es))
                    for (fname, ts), (_, es) in zip(then_sym.fields, else_sym.fields)
                ),
            )
        if isinstance(then_sym, BinToolResult):
            assert isinstance(else_sym, BinToolResult)
            err = self._ite_bin_sym(cond, then_sym.err, else_sym.err)
            assert isinstance(err, BinStr)
            return BinToolResult(
                claripy.If(cond, then_sym.is_ok, else_sym.is_ok),
                self._ite_bin_sym(cond, then_sym.value, else_sym.value),
                err,
            )
        raise AssertionError(f"unknown BinSym {then_sym!r}")

    def _eval_binary_spec_seq(self, stmts, env: dict[str, BinSym], cont, function: str, state, depth: int) -> BinSym:
        if depth > 64:
            self.fail(function, "spec fn unfolding depth exceeded at binary level")
        if not stmts:
            if not cont:
                self.fail(function, "spec fn path fell through without returning at binary level")
            next_stmts, next_env = cont[0]
            return self._eval_binary_spec_seq(next_stmts, next_env, cont[1:], function, state, depth)
        stmt = stmts[0]
        rest = stmts[1:]
        if isinstance(stmt, LetStmt):
            val = self.eval_binary_expr(stmt.value, env, None, function, state)
            next_env = dict(env)
            next_env[stmt.name] = val
            return self._eval_binary_spec_seq(rest, next_env, cont, function, state, depth)
        if isinstance(stmt, ReturnStmt):
            return self.eval_binary_expr(stmt.expr, env, None, function, state)
        if isinstance(stmt, IfStmt):
            cond = self.condition_of(
                self.eval_binary_expr(stmt.cond, env, None, function, state), function
            )
            rest_cont = ((rest, env),) + cont
            then_val = self._eval_binary_spec_seq(stmt.then_body, env, rest_cont, function, state, depth + 1)
            if isinstance(stmt.else_body, IfStmt):
                else_val = self._eval_binary_spec_seq((stmt.else_body,), env, rest_cont, function, state, depth + 1)
            elif stmt.else_body is not None:
                else_val = self._eval_binary_spec_seq(stmt.else_body, env, rest_cont, function, state, depth + 1)
            else:
                else_val = self._eval_binary_spec_seq(rest, env, cont, function, state, depth + 1)
            return self._ite_bin_sym(cond, then_val, else_val)
        self.fail(function, f"unsupported statement in spec fn at binary level: {stmt!r}")

    def eval_binary_spec_fn(self, decl: FunctionDecl, arg_syms: list[BinSym], function: str, state=None) -> BinSym:
        local_env = {param.name: sym for param, sym in zip(decl.params, arg_syms)}
        return self._eval_binary_spec_seq(decl.body, local_env, (), function, state, 0)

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
        for other in self.program.functions:
            if other.is_spec:
                continue
            other_sym = main_object.get_symbol(_c_name(other.name))
            if other_sym is None:
                continue
            if other.name == function.name:
                if self.project.is_hooked(other_sym.rebased_addr):
                    self.project.unhook(other_sym.rebased_addr)
            else:
                if not self.project.is_hooked(other_sym.rebased_addr):
                    self.project.hook(other_sym.rebased_addr, self.make_user_hook(other))
        self.scratch_counter = 0
        self.argc_bv = None
        self.slice_next_slot = 1
        self.slice_regions = {}
        tbl_sym = self.project.loader.find_symbol("g_kerb_slice_ptrs")
        self.slice_table_addr = tbl_sym.rebased_addr if tbl_sym is not None else None
        self.predicate_cache = {}
        self.argv_predicate_cache = {}
        self.byte_cache = {}
        self.literal_addrs = {}
        self.loop_infos = self.collect_loop_infos(function)
        state = self.project.factory.blank_state(addr=symbol.rebased_addr)
        state.globals["loops"] = {}
        state.inspect.b("mem_read", when=angr.BP_BEFORE, action=lambda st: self._on_slice_mem_before(st, False))
        state.inspect.b("mem_write", when=angr.BP_BEFORE, action=lambda st: self._on_slice_mem_before(st, True))
        state.inspect.b("mem_read", when=angr.BP_AFTER, action=self._on_slice_mem_read_after)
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
        if _is_memory_class(function.return_type, self.structs):
            ret_size = _size_align(function.return_type, self.structs)[0]
            return_slot = alloc_down(ret_size)
            state.memory.store(return_slot, b"\x00" * ret_size)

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

        def next_pair_gp(v0, v1):
            if gp_index[0] + 2 <= len(GP_REGS):
                setattr(state.regs, GP_REGS[gp_index[0]], v0)
                setattr(state.regs, GP_REGS[gp_index[0] + 1], v1)
                gp_index[0] += 2
            else:
                addr = alloc_stack(16)
                state.memory.store(addr, v0, endness=LE)
                state.memory.store(addr + 8, v1, endness=LE)

        def next_sse(value, bits: int = 32):
            if sse_index[0] < len(SSE_REGS):
                setattr(state.regs, SSE_REGS[sse_index[0]], value.zero_extend(128 - bits))
                sse_index[0] += 1
            else:
                state.memory.store(stack_arg_cursor[0], value, endness=LE)
                stack_arg_cursor[0] += 8

        if return_slot is not None:
            next_gp(claripy.BVV(return_slot, 64))

        dim_bvs: dict[str, claripy.ast.bv.BV] = {}
        env: dict[str, BinSym] = {}
        for param in function.params:
            if not isinstance(param.type, TensorType):
                sym = self.fresh_sym(state, param.type, f"{function.name}_{param.name}", dim_bvs)
                env[param.name] = sym
                if isinstance(param.type, ScalarType) and param.type.name == "int":
                    assert isinstance(sym, BinInt)
                    dim_bvs[param.name] = sym.value
        for param in function.params:
            if isinstance(param.type, TensorType):
                env[param.name] = self.fresh_sym(state, param.type, f"{function.name}_{param.name}", dim_bvs)
        for param in function.params:
            self.place_arg(
                state,
                param.type,
                env[param.name],
                next_gp,
                next_sse,
                alloc_down,
                alloc_stack,
                next_pair_gp,
                gp_index,
                sse_index,
            )

        for clause in function.contracts:
            if clause.kind == "requires":
                condition = self.condition_of(
                    self.eval_binary_expr(clause.expr, env, None, function.name, state), function.name
                )
                state.solver.add(condition)
        if not state.solver.satisfiable():
            self.fail(function.name, "requires clauses are unsatisfiable at binary level")

        self.current_base_env = env
        simgr = self.project.factory.simgr(state)
        simgr.explore(find=SENTINEL, avoid=LOOP_STEP_DONE, num_find=10000, n=MAX_STEPS)
        if simgr.errored:
            err = simgr.errored[0].error
            if isinstance(err, BinaryVerificationError):
                raise err
            self.fail(function.name, f"symbolic execution error: {err!r}")
        if simgr.unconstrained:
            self.fail(
                function.name,
                f"symbolic execution hit unconstrained path ({len(simgr.unconstrained)} state(s))",
            )
        if simgr.deadended:
            bad = [
                s for s in simgr.deadended
                if s.solver.eval(s.regs.rip, cast_to=int) != SENTINEL
            ]
            if bad:
                self.fail(
                    function.name,
                    f"symbolic execution hit unexpected deadended path ({len(bad)} state(s))",
                )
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

        def record(prefix: str, sym: BinSym):
            if isinstance(sym, BinInt):
                values[prefix] = state.solver.eval(sym.value, cast_to=int)
            elif isinstance(sym, BinBool):
                values[prefix] = bool(state.solver.eval(sym.value))
            elif isinstance(sym, BinTensor):
                rank_val = state.solver.eval(sym.rank, cast_to=int)
                if rank_val == 2:
                    values[f"{prefix}.rows"] = state.solver.eval(sym.dims[0], cast_to=int)
                    values[f"{prefix}.cols"] = state.solver.eval(sym.dims[1], cast_to=int)
                else:
                    for i in range(min(max(rank_val, 0), 4)):
                        values[f"{prefix}.dim{i}"] = state.solver.eval(sym.dims[i], cast_to=int)
            elif isinstance(sym, BinWeights):
                values[f"{prefix}.size"] = state.solver.eval(sym.size, cast_to=int)
            elif isinstance(sym, BinSlice):
                values[f"{prefix}.len"] = state.solver.eval(sym.length, cast_to=int)
            elif isinstance(sym, BinStr):
                values[f"{prefix}.len"] = state.solver.eval(sym.length, cast_to=int)
            elif isinstance(sym, BinStruct):
                for fname, fsym in sym.fields:
                    record(f"{prefix}.{fname}", fsym)

        for param in function.params:
            record(param.name, env[param.name])
        return values

    def place_arg(
        self,
        state,
        type_: Type,
        sym: BinSym,
        next_gp,
        next_sse,
        alloc_down,
        alloc_stack,
        next_pair_gp,
        gp_index,
        sse_index,
    ):
        if _is_memory_class(type_, self.structs):
            # SysV MEMORY-class arguments are passed by stack contents in
            # the stack argument area, not by pointer (only returns use
            # a hidden pointer).
            slot = alloc_stack(_align_up(_size_align(type_, self.structs)[0], 8))
            self.write_value(state, type_, sym, slot)
            return
        if isinstance(type_, StructType):
            assert isinstance(sym, BinStruct)
            ebs = self._pack_struct_eightbytes(type_, sym)
            need_gp = sum(1 for cls, _ in ebs if cls == "INTEGER")
            need_sse = sum(1 for cls, _ in ebs if cls != "INTEGER")
            if gp_index[0] + need_gp <= len(GP_REGS) and sse_index[0] + need_sse <= len(SSE_REGS):
                for cls, bv in ebs:
                    if cls == "INTEGER":
                        next_gp(bv)
                    else:
                        next_sse(bv, 64)
            else:
                self.write_value(state, type_, sym, alloc_stack(_size_align(type_, self.structs)[0]))
            return
        if isinstance(type_, ScalarType):
            if type_.name == "f32":
                next_sse(sym.value)
            elif type_.name == "bool":
                next_gp(sym.value)
            elif type_.name == "int":
                next_gp(sym.value)
            else:
                next_pair_gp(sym.data, sym.length)
            return
        if isinstance(type_, WeightsType):
            next_pair_gp(sym.id, sym.size)
            return
        if isinstance(type_, SliceType):
            next_pair_gp(sym.id, sym.length)
            return
        if isinstance(type_, ToolResultType):
            # The only register-class ToolResult in practice is
            # ToolResult<int64_t> (16 bytes): eightbyte 0 carries is_ok
            # in its low byte, eightbyte 1 carries the value.
            if not (isinstance(type_.inner, ScalarType) and type_.inner.name == "int"):
                self.fail(self.current_function, f"unsupported register-class ToolResult argument {type_!r}")
            next_pair_gp(sym.is_ok.zero_extend(56), sym.value.value)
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
        if isinstance(type_, SliceType):
            return BinSlice(state.regs.rax, state.regs.rdx)
        if isinstance(type_, StructType):
            classes = self._eightbyte_classes(type_)
            gp_rets = [state.regs.rax, state.regs.rdx]
            sse_rets = [
                claripy.Extract(63, 0, state.regs.xmm0),
                claripy.Extract(63, 0, state.regs.xmm1),
            ]
            gp_i = 0
            sse_i = 0
            ebs = []
            for cls in classes:
                if cls == "INTEGER":
                    ebs.append(gp_rets[gp_i])
                    gp_i += 1
                else:
                    ebs.append(sse_rets[sse_i])
                    sse_i += 1
            return self._unpack_struct_eightbytes(type_, ebs)
        if isinstance(type_, ToolResultType):
            is_ok = claripy.Extract(7, 0, state.regs.rax)
            return BinToolResult(is_ok, BinInt(state.regs.rdx), BinStr(claripy.BVV(0, 64), claripy.BVV(0, 64)))
        raise AssertionError(type_)

    def confirm(self):
        with self.binary_path.open("rb") as fh:
            magic = fh.read(4)
        if magic != b"\x7fELF":
            self.fail(
                "<module>",
                f"unsupported non-ELF target binary (magic {magic!r}); "
                "Stage 6 angr binary confirmation currently supports x86-64 ELF only (fail-closed)",
            )
        self.project = angr.Project(str(self.binary_path), auto_load_libs=False)
        if self.project.arch.name not in ("AMD64", "x86_64"):
            self.fail("<module>", f"expected x86-64 ELF, got arch {self.project.arch.name}")
        self.install_hooks()
        for function in self.program.functions:
            if function.is_spec:
                continue
            self.timing_current = function.name
            _t0 = time.perf_counter()
            try:
                self.verify_function(function)
            finally:
                if self.timings is not None:
                    self.timings[function.name] = time.perf_counter() - _t0
            self.timing_current = ""


_SPAN = Span("<verify_binary>", 1, 1)
STR_TYPE = ScalarType("str", _SPAN)
TENSOR_F32 = TensorType("f32", (), _SPAN)
TOOL_WEIGHTS = ToolResultType(WeightsType(_SPAN), _SPAN)
TOOL_STR = ToolResultType(STR_TYPE, _SPAN)
TOOL_BOOL = ToolResultType(ScalarType("bool", _SPAN), _SPAN)


def confirm_binary(
    binary_path: str | Path, program: Program, timings: dict[str, float] | None = None
) -> None:
    binary_path = Path(binary_path)
    verifier = BinaryVerifier(binary_path, program, timings=timings)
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


if __name__ == "__main__":
    import argparse
    import hashlib
    import json
    import sys

    from .parser import ParseError, parse_file
    from .typecheck import TypeCheckError, typecheck

    ap = argparse.ArgumentParser(prog="verify_binary")
    ap.add_argument("binary")
    ap.add_argument("source")
    ap.add_argument("--json", action="store_true")
    ns = ap.parse_args()
    bin_path = Path(ns.binary)
    try:
        prog = parse_file(ns.source)
        typecheck(prog)
        confirm_binary(bin_path, prog)
        digest = hashlib.sha256(bin_path.read_bytes()).hexdigest()
        fn_count = sum(1 for f in prog.functions if not f.is_spec)
        handshake = f"KERB_STAGE6_VERIFIED:{digest}:{fn_count}"
        if ns.json:
            print(json.dumps({
                "status": "verified",
                "stage": 6,
                "file": ns.source,
                "line": None,
                "function": None,
                "violated_contract": None,
                "counter_example": None,
                "binary_path": ns.binary,
                "binary_sha256": digest,
                "verified_fn_count": fn_count,
                "handshake": handshake,
                "error": None,
            }))
        else:
            print(handshake)
    except (ParseError, TypeCheckError, BinaryVerificationError, OSError) as exc:
        bin_path.unlink(missing_ok=True)
        if ns.json:
            fn_name = getattr(exc, "function", None)
            print(json.dumps({
                "status": "failed",
                "stage": 6,
                "file": ns.source,
                "line": None,
                "function": fn_name,
                "violated_contract": getattr(exc, "detail", str(exc)),
                "counter_example": None,
                "binary_path": None,
                "error": str(exc),
            }))
        else:
            print(str(exc), file=sys.stderr)
        sys.exit(1)
