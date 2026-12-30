from dataclasses import dataclass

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
    Param,
    Program,
    ReturnStmt,
    ScalarType,
    SliceType,
    Span,
    StrLit,
    Stmt,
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
from .lexer import tokenize
from .parser import Parser


class TypeCheckError(Exception):
    def __init__(self, span: Span, message: str):
        self.span = span
        self.message = message
        super().__init__(f"{span.file}:{span.line}:{span.col}: error: {message}")


def format_type(type_: Type) -> str:
    if isinstance(type_, ScalarType):
        return type_.name
    if isinstance(type_, WeightsType):
        return "Weights"
    if isinstance(type_, SliceType):
        return f"Slice<{format_type(type_.elem)}>"
    if isinstance(type_, StructType):
        return type_.name
    if isinstance(type_, TensorType):
        dims = ", ".join(
            dim.name if isinstance(dim, Ident) else str(dim.value) for dim in type_.dims
        )
        return f"Tensor<{type_.dtype}, [{dims}]>"
    if isinstance(type_, ToolResultType):
        return f"ToolResult<{format_type(type_.inner)}>"
    raise AssertionError(f"unknown type {type_!r}")


def types_equal(left: Type, right: Type) -> bool:
    # Tensor dimensions are symbolic compile-time expressions proven in
    # Stage 3; Stage 2 equality covers dtype and rank only.
    if isinstance(left, ScalarType) and isinstance(right, ScalarType):
        return left.name == right.name
    if isinstance(left, WeightsType) and isinstance(right, WeightsType):
        return True
    if isinstance(left, SliceType) and isinstance(right, SliceType):
        return types_equal(left.elem, right.elem)
    if isinstance(left, StructType) and isinstance(right, StructType):
        return left.name == right.name
    if isinstance(left, TensorType) and isinstance(right, TensorType):
        return left.dtype == right.dtype and len(left.dims) == len(right.dims)
    if isinstance(left, ToolResultType) and isinstance(right, ToolResultType):
        return types_equal(left.inner, right.inner)
    return False


PURE_CONTRACT_BUILTINS = {
    "str_len",
    "str_byte_at",
    "str_slice",
    "path_safe",
    "cmd_allowed",
    "argv_allowed",
    "arg_count",
}


# Built-in registry (SPEC Section 6). Signatures and contract ASTs are exact;
# bodies are empty because built-ins are implemented by the kernel runtime.

def _builtin_span(name: str) -> Span:
    return Span(f"<builtin:{name}>", 1, 1)


def _scalar(name: str, builtin: str) -> ScalarType:
    return ScalarType(name, _builtin_span(builtin))


def _tensor(dtype: str, dims: tuple[str | int, ...], builtin: str) -> TensorType:
    span = _builtin_span(builtin)
    dim_nodes = tuple(
        Ident(dim, span) if isinstance(dim, str) else IntLit(dim, span) for dim in dims
    )
    return TensorType(dtype, dim_nodes, span)


def _weights(builtin: str) -> WeightsType:
    return WeightsType(_builtin_span(builtin))


def _slice(elem_name: str, builtin: str) -> SliceType:
    span = _builtin_span(builtin)
    return SliceType(ScalarType(elem_name, span), span)


def _tool(inner: Type, builtin: str) -> ToolResultType:
    return ToolResultType(inner, _builtin_span(builtin))


def _param(name: str, type_: Type, builtin: str) -> Param:
    return Param(name, type_, _builtin_span(builtin))


def _contract_expr(source: str, builtin: str) -> Expr:
    parser = Parser(tokenize(source, f"<builtin:{builtin}>"))
    expr = parser.parse_expr()
    if not parser.check("EOF"):
        raise AssertionError(f"extra tokens in built-in contract for {builtin}")
    return expr


def _builtin(name, params, return_type, contracts):
    span = _builtin_span(name)
    clauses = tuple(
        ContractClause(kind, _contract_expr(source, name), span)
        for kind, source in contracts
    )
    return FunctionDecl(name, tuple(params), return_type, clauses, (), span)


def _build_builtins() -> dict[str, FunctionDecl]:
    decls = [
        _builtin(
            "weights_open",
            [_param("path", _scalar("str", "weights_open"), "weights_open")],
            _tool(_weights("weights_open"), "weights_open"),
            [("requires", "str_len(path) > 0")],
        ),
        _builtin(
            "weights_slice_f32",
            [
                _param("w", _weights("weights_slice_f32"), "weights_slice_f32"),
                _param("offset", _scalar("int", "weights_slice_f32"), "weights_slice_f32"),
                _param("rows", _scalar("int", "weights_slice_f32"), "weights_slice_f32"),
                _param("cols", _scalar("int", "weights_slice_f32"), "weights_slice_f32"),
            ],
            _tensor("f32", ("rows", "cols"), "weights_slice_f32"),
            [
                ("requires", "offset >= 0"),
                ("requires", "offset % 4 == 0"),
                ("requires", "rows > 0 && cols > 0"),
                ("requires", "offset + (rows * cols * 4) <= w.size"),
                ("ensures", "result.rows == rows && result.cols == cols"),
            ],
        ),
        _builtin(
            "weights_slice_f32_3d",
            [
                _param("w", _weights("weights_slice_f32_3d"), "weights_slice_f32_3d"),
                _param("offset", _scalar("int", "weights_slice_f32_3d"), "weights_slice_f32_3d"),
                _param("d0", _scalar("int", "weights_slice_f32_3d"), "weights_slice_f32_3d"),
                _param("d1", _scalar("int", "weights_slice_f32_3d"), "weights_slice_f32_3d"),
                _param("d2", _scalar("int", "weights_slice_f32_3d"), "weights_slice_f32_3d"),
            ],
            _tensor("f32", ("d0", "d1", "d2"), "weights_slice_f32_3d"),
            [
                ("requires", "offset >= 0"),
                ("requires", "offset % 4 == 0"),
                ("requires", "d0 > 0 && d1 > 0 && d2 > 0"),
                ("requires", "offset + (d0 * d1 * d2 * 4) <= w.size"),
                ("ensures", "result.dim0 == d0 && result.dim1 == d1 && result.dim2 == d2"),
            ],
        ),
        _builtin(
            "weights_slice_f32_4d",
            [
                _param("w", _weights("weights_slice_f32_4d"), "weights_slice_f32_4d"),
                _param("offset", _scalar("int", "weights_slice_f32_4d"), "weights_slice_f32_4d"),
                _param("b", _scalar("int", "weights_slice_f32_4d"), "weights_slice_f32_4d"),
                _param("h", _scalar("int", "weights_slice_f32_4d"), "weights_slice_f32_4d"),
                _param("t", _scalar("int", "weights_slice_f32_4d"), "weights_slice_f32_4d"),
                _param("d", _scalar("int", "weights_slice_f32_4d"), "weights_slice_f32_4d"),
            ],
            _tensor("f32", ("b", "h", "t", "d"), "weights_slice_f32_4d"),
            [
                ("requires", "offset >= 0"),
                ("requires", "offset % 4 == 0"),
                ("requires", "b > 0 && h > 0 && t > 0 && d > 0"),
                ("requires", "offset + (b * h * t * d * 4) <= w.size"),
                ("ensures", "result.dim0 == b && result.dim1 == h && result.dim2 == t && result.dim3 == d"),
            ],
        ),
        _builtin(
            "weights_dequant_q4",
            [
                _param("w", _weights("weights_dequant_q4"), "weights_dequant_q4"),
                _param("offset", _scalar("int", "weights_dequant_q4"), "weights_dequant_q4"),
                _param("rows", _scalar("int", "weights_dequant_q4"), "weights_dequant_q4"),
                _param("cols", _scalar("int", "weights_dequant_q4"), "weights_dequant_q4"),
            ],
            _tensor("f32", ("rows", "cols"), "weights_dequant_q4"),
            [
                ("requires", "offset >= 0"),
                ("requires", "rows > 0 && cols > 0"),
                ("requires", "(rows * cols) % 2 == 0"),
                ("requires", "rows * cols <= 9223372036854775807"),
                ("requires", "offset + ((rows * cols) / 2) <= w.size"),
                ("ensures", "result.rows == rows && result.cols == cols"),
            ],
        ),
        _builtin(
            "matmul",
            [
                _param("a", _tensor("f32", ("M", "K"), "matmul"), "matmul"),
                _param("b", _tensor("f32", ("K", "N"), "matmul"), "matmul"),
            ],
            _tensor("f32", ("M", "N"), "matmul"),
            [
                ("requires", "a.cols == b.rows"),
                ("ensures", "result.rows == a.rows && result.cols == b.cols"),
            ],
        ),
        _builtin(
            "tensor_add",
            [
                _param("a", _tensor("f32", ("M", "N"), "tensor_add"), "tensor_add"),
                _param("b", _tensor("f32", ("M", "N"), "tensor_add"), "tensor_add"),
            ],
            _tensor("f32", ("M", "N"), "tensor_add"),
            [
                ("requires", "a.rows == b.rows && a.cols == b.cols"),
                ("ensures", "result.rows == a.rows && result.cols == a.cols"),
            ],
        ),
        _builtin(
            "relu",
            [_param("x", _tensor("f32", ("M", "N"), "relu"), "relu")],
            _tensor("f32", ("M", "N"), "relu"),
            [("ensures", "result.rows == x.rows && result.cols == x.cols")],
        ),
        _builtin(
            "softmax",
            [_param("x", _tensor("f32", ("M", "N"), "softmax"), "softmax")],
            _tensor("f32", ("M", "N"), "softmax"),
            [("ensures", "result.rows == x.rows && result.cols == x.cols")],
        ),
        _builtin(
            "tensor_print",
            [_param("t", _tensor("f32", ("M", "N"), "tensor_print"), "tensor_print")],
            _scalar("int", "tensor_print"),
            [("ensures", "result == 0")],
        ),
        _builtin(
            "matmul_batched_4d",
            [
                _param("a", _tensor("f32", ("B", "H", "M", "K"), "matmul_batched_4d"), "matmul_batched_4d"),
                _param("b", _tensor("f32", ("B", "H", "K", "N"), "matmul_batched_4d"), "matmul_batched_4d"),
            ],
            _tensor("f32", ("B", "H", "M", "N"), "matmul_batched_4d"),
            [
                ("requires", "a.dim0 == b.dim0 && a.dim1 == b.dim1 && a.cols == b.rows"),
                ("ensures", "result.dim0 == a.dim0 && result.dim1 == a.dim1 && result.rows == a.rows && result.cols == b.cols"),
            ],
        ),
        _builtin(
            "transpose_4d_last2",
            [_param("x", _tensor("f32", ("B", "H", "T", "D"), "transpose_4d_last2"), "transpose_4d_last2")],
            _tensor("f32", ("B", "H", "D", "T"), "transpose_4d_last2"),
            [
                ("ensures", "result.dim0 == x.dim0 && result.dim1 == x.dim1 && result.dim2 == x.dim3 && result.dim3 == x.dim2"),
            ],
        ),
        _builtin(
            "scale_4d",
            [
                _param("x", _tensor("f32", ("B", "H", "T", "D"), "scale_4d"), "scale_4d"),
                _param("factor", _scalar("f32", "scale_4d"), "scale_4d"),
            ],
            _tensor("f32", ("B", "H", "T", "D"), "scale_4d"),
            [
                ("ensures", "result.dim0 == x.dim0 && result.dim1 == x.dim1 && result.dim2 == x.dim2 && result.dim3 == x.dim3"),
            ],
        ),
        _builtin(
            "softmax_4d",
            [_param("x", _tensor("f32", ("B", "H", "T", "S"), "softmax_4d"), "softmax_4d")],
            _tensor("f32", ("B", "H", "T", "S"), "softmax_4d"),
            [
                ("ensures", "result.dim0 == x.dim0 && result.dim1 == x.dim1 && result.dim2 == x.dim2 && result.dim3 == x.dim3"),
            ],
        ),
        _builtin(
            "tensor_print_4d",
            [_param("t", _tensor("f32", ("B", "H", "T", "D"), "tensor_print_4d"), "tensor_print_4d")],
            _scalar("int", "tensor_print_4d"),
            [("ensures", "result == 0")],
        ),
        _builtin(
            "str_len",
            [_param("s", _scalar("str", "str_len"), "str_len")],
            _scalar("int", "str_len"),
            [("ensures", "result >= 0")],
        ),
        _builtin(
            "path_safe",
            [
                _param("root", _scalar("str", "path_safe"), "path_safe"),
                _param("target", _scalar("str", "path_safe"), "path_safe"),
            ],
            _scalar("bool", "path_safe"),
            [],
        ),
        _builtin(
            "cmd_allowed",
            [
                _param("prefix", _scalar("str", "cmd_allowed"), "cmd_allowed"),
                _param("cmd", _scalar("str", "cmd_allowed"), "cmd_allowed"),
            ],
            _scalar("bool", "cmd_allowed"),
            [],
        ),
        _builtin(
            "fs_read",
            [_param("path", _scalar("str", "fs_read"), "fs_read")],
            _tool(_scalar("str", "fs_read"), "fs_read"),
            [("requires", "str_len(path) > 0")],
        ),
        _builtin(
            "fs_write",
            [
                _param("path", _scalar("str", "fs_write"), "fs_write"),
                _param("content", _scalar("str", "fs_write"), "fs_write"),
            ],
            _tool(_scalar("bool", "fs_write"), "fs_write"),
            [("requires", "str_len(path) > 0")],
        ),
        _builtin(
            "fs_append",
            [
                _param("path", _scalar("str", "fs_append"), "fs_append"),
                _param("content", _scalar("str", "fs_append"), "fs_append"),
            ],
            _tool(_scalar("bool", "fs_append"), "fs_append"),
            [("requires", "str_len(path) > 0")],
        ),
        _builtin(
            "exec_cmd",
            [_param("cmd", _scalar("str", "exec_cmd"), "exec_cmd"),],
            _tool(_scalar("str", "exec_cmd"), "exec_cmd"),
            [("requires", "str_len(cmd) > 0")],
        ),
        _builtin(
            "print",
            [_param("msg", _scalar("str", "print"), "print"),],
            _scalar("int", "print"),
            [("ensures", "result == 0")],
        ),
        _builtin(
            "slice_zeros_int",
            [_param("n", _scalar("int", "slice_zeros_int"), "slice_zeros_int")],
            _slice("int", "slice_zeros_int"),
            [("requires", "n >= 0"), ("ensures", "result.len == n")],
        ),
        _builtin(
            "slice_zeros_f32",
            [_param("n", _scalar("int", "slice_zeros_f32"), "slice_zeros_f32")],
            _slice("f32", "slice_zeros_f32"),
            [("requires", "n >= 0"), ("ensures", "result.len == n")],
        ),
        _builtin(
            "slice_zeros_bool",
            [_param("n", _scalar("int", "slice_zeros_bool"), "slice_zeros_bool")],
            _slice("bool", "slice_zeros_bool"),
            [("requires", "n >= 0"), ("ensures", "result.len == n")],
        ),
        _builtin(
            "arg_count",
            [],
            _scalar("int", "arg_count"),
            [("ensures", "result >= 0")],
        ),
        _builtin(
            "arg_at",
            [_param("i", _scalar("int", "arg_at"), "arg_at")],
            _scalar("str", "arg_at"),
            [("requires", "i >= 0 && i < arg_count()"), ("ensures", "str_len(result) >= 0")],
        ),
        _builtin(
            "str_concat",
            [
                _param("a", _scalar("str", "str_concat"), "str_concat"),
                _param("b", _scalar("str", "str_concat"), "str_concat"),
            ],
            _scalar("str", "str_concat"),
            [("ensures", "str_len(result) == str_len(a) + str_len(b)")],
        ),
        _builtin(
            "int_to_str",
            [_param("n", _scalar("int", "int_to_str"), "int_to_str")],
            _scalar("str", "int_to_str"),
            [("ensures", "str_len(result) > 0")],
        ),
        _builtin(
            "env_get",
            [_param("name", _scalar("str", "env_get"), "env_get")],
            _tool(_scalar("str", "env_get"), "env_get"),
            [("requires", "str_len(name) > 0")],
        ),
        _builtin(
            "str_byte_at",
            [
                _param("s", _scalar("str", "str_byte_at"), "str_byte_at"),
                _param("i", _scalar("int", "str_byte_at"), "str_byte_at"),
            ],
            _scalar("int", "str_byte_at"),
            [
                ("requires", "i >= 0 && i < str_len(s)"),
                ("ensures", "result >= 0 && result <= 255"),
            ],
        ),
        _builtin(
            "str_slice",
            [
                _param("s", _scalar("str", "str_slice"), "str_slice"),
                _param("start", _scalar("int", "str_slice"), "str_slice"),
                _param("end", _scalar("int", "str_slice"), "str_slice"),
            ],
            _scalar("str", "str_slice"),
            [
                ("requires", "start >= 0 && end >= start && end <= str_len(s)"),
                ("ensures", "str_len(result) == end - start"),
            ],
        ),
        _builtin(
            "slice_zeros_str",
            [_param("n", _scalar("int", "slice_zeros_str"), "slice_zeros_str")],
            _slice("str", "slice_zeros_str"),
            [("requires", "n >= 0"), ("ensures", "result.len == n")],
        ),
        _builtin(
            "exec_cmd_status",
            [_param("cmd", _scalar("str", "exec_cmd_status"), "exec_cmd_status")],
            _scalar("int", "exec_cmd_status"),
            [("requires", "str_len(cmd) > 0")],
        ),
        _builtin(
            "exec_argv",
            [
                _param("prog", _scalar("str", "exec_argv"), "exec_argv"),
                _param("args", _slice("str", "exec_argv"), "exec_argv"),
            ],
            ToolResultType(_scalar("str", "exec_argv"), Span("<builtin:exec_argv>", 1, 1)),
            [("requires", "str_len(prog) > 0")],
        ),
        _builtin(
            "argv_allowed",
            [
                _param("prog", _scalar("str", "argv_allowed"), "argv_allowed"),
                _param("args", _slice("str", "argv_allowed"), "argv_allowed"),
                _param("allowed_prog", _scalar("str", "argv_allowed"), "argv_allowed"),
            ],
            _scalar("bool", "argv_allowed"),
            [],
        ),
        _builtin(
            "getpid",
            [],
            _scalar("int", "getpid"),
            [("ensures", "result > 0")],
        ),
        _builtin(
            "exec_argv_status",
            [
                _param("prog", _scalar("str", "exec_argv_status"), "exec_argv_status"),
                _param("args", _slice("str", "exec_argv_status"), "exec_argv_status"),
                _param("out_path", _scalar("str", "exec_argv_status"), "exec_argv_status"),
                _param("err_path", _scalar("str", "exec_argv_status"), "exec_argv_status"),
            ],
            _scalar("int", "exec_argv_status"),
            [("requires", "str_len(prog) > 0")],
        ),
        _builtin(
            "fs_unlink",
            [_param("path", _scalar("str", "fs_unlink"), "fs_unlink")],
            _scalar("int", "fs_unlink"),
            [("requires", "str_len(path) > 0")],
        ),
        _builtin(
            "fs_mkdir",
            [_param("path", _scalar("str", "fs_mkdir"), "fs_mkdir")],
            _scalar("int", "fs_mkdir"),
            [("requires", "str_len(path) > 0")],
        ),
        _builtin(
            "fs_mkdtemp",
            [_param("prefix", _scalar("str", "fs_mkdtemp"), "fs_mkdtemp")],
            _scalar("str", "fs_mkdtemp"),
            [("requires", "str_len(prefix) > 0")],
        ),
        _builtin(
            "fs_rmdir_tree",
            [_param("path", _scalar("str", "fs_rmdir_tree"), "fs_rmdir_tree")],
            _scalar("int", "fs_rmdir_tree"),
            [("requires", "str_len(path) > 0")],
        ),
        _builtin(
            "fs_realpath",
            [_param("path", _scalar("str", "fs_realpath"), "fs_realpath")],
            _scalar("str", "fs_realpath"),
            [("requires", "str_len(path) > 0")],
        ),
        _builtin(
            "fs_cwd",
            [],
            _scalar("str", "fs_cwd"),
            [],
        ),
        _builtin(
            "fs_is_dir",
            [_param("path", _scalar("str", "fs_is_dir"), "fs_is_dir")],
            _scalar("bool", "fs_is_dir"),
            [("requires", "str_len(path) > 0")],
        ),
        _builtin(
            "fs_is_symlink",
            [_param("path", _scalar("str", "fs_is_symlink"), "fs_is_symlink")],
            _scalar("bool", "fs_is_symlink"),
            [("requires", "str_len(path) > 0")],
        ),
        _builtin(
            "fs_list_dir",
            [_param("path", _scalar("str", "fs_list_dir"), "fs_list_dir")],
            ToolResultType(_scalar("str", "fs_list_dir"), Span("<builtin:fs_list_dir>", 1, 1)),
            [("requires", "str_len(path) > 0")],
        ),
        _builtin(
            "fs_copy",
            [
                _param("src", _scalar("str", "fs_copy"), "fs_copy"),
                _param("dst", _scalar("str", "fs_copy"), "fs_copy"),
            ],
            _scalar("int", "fs_copy"),
            [("requires", "str_len(src) > 0 && str_len(dst) > 0")],
        ),
        _builtin(
            "fs_rename",
            [
                _param("src", _scalar("str", "fs_rename"), "fs_rename"),
                _param("dst", _scalar("str", "fs_rename"), "fs_rename"),
            ],
            _scalar("int", "fs_rename"),
            [("requires", "str_len(src) > 0 && str_len(dst) > 0")],
        ),
    ]
    return {decl.name: decl for decl in decls}


BUILTINS: dict[str, FunctionDecl] = _build_builtins()


@dataclass
class Binding:
    name: str
    type: Type
    span: Span
    pending_toolresult: bool
    mutable: bool = False
    is_param: bool = False


class Scope:
    def __init__(self, parent: "Scope | None" = None):
        self.parent = parent
        self.bindings: dict[str, Binding] = {}


INT = ScalarType("int", Span("<typecheck>", 1, 1))
FLOAT = ScalarType("f32", Span("<typecheck>", 1, 1))
BOOL = ScalarType("bool", Span("<typecheck>", 1, 1))
STR = ScalarType("str", Span("<typecheck>", 1, 1))


def _is_scalar(type_: Type, name: str) -> bool:
    return isinstance(type_, ScalarType) and type_.name == name


class TypeChecker:
    def __init__(self, program: Program, *, sandbox: bool = False):
        self.program = program
        self.sandbox = sandbox
        self.functions: dict[str, FunctionDecl] = dict(BUILTINS)
        self.structs: dict[str, StructDecl] = {}
        self.struct_fields: dict[str, dict[str, Type]] = {}
        self.scopes: list[Scope] = []
        self.symbolic_dims: set[str] = set()
        self.return_type: Type | None = None
        self.allow_result = False
        self.in_spec_fn = False
        self.in_contract = False

    def fail(self, span: Span, message: str):
        raise TypeCheckError(span, message)

    # Scope handling

    def push_scope(self) -> Scope:
        scope = Scope(self.scopes[-1] if self.scopes else None)
        self.scopes.append(scope)
        return scope

    def pop_scope(self, check_pending: bool = True):
        scope = self.scopes.pop()
        if check_pending:
            for binding in scope.bindings.values():
                if binding.pending_toolresult:
                    self.fail(
                        binding.span,
                        f"unhandled {format_type(binding.type)} value '{binding.name}': "
                        "ToolResult must be explicitly unwrapped with match "
                        "(or returned/passed onward as a ToolResult)",
                    )
        return scope

    def lookup(self, name: str) -> Binding | None:
        for scope in reversed(self.scopes):
            if name in scope.bindings:
                return scope.bindings[name]
        return None

    def define(
        self, name: str, type_: Type, span: Span, mutable: bool = False, is_param: bool = False
    ) -> Binding:
        scope = self.scopes[-1]
        if name in scope.bindings:
            self.fail(span, f"'{name}' is already defined in this scope (let bindings are immutable)")
        binding = Binding(
            name, type_, span, isinstance(type_, ToolResultType), mutable=mutable, is_param=is_param
        )
        scope.bindings[name] = binding
        return binding

    def int_dim_names_in_scope(self) -> set[str]:
        names = set()
        for scope in self.scopes:
            for binding in scope.bindings.values():
                if _is_scalar(binding.type, "int"):
                    names.add(binding.name)
        return names

    # Type validation

    def validate_type(
        self,
        type_: Type,
        *,
        introduce_dims: bool = False,
        non_int_names: set[str] | None = None,
    ):
        if isinstance(type_, ToolResultType):
            self.validate_type(type_.inner, introduce_dims=introduce_dims, non_int_names=non_int_names)
            return
        if isinstance(type_, SliceType):
            if not isinstance(type_.elem, ScalarType) or type_.elem.name not in ("int", "f32", "bool", "str"):
                self.fail(
                    type_.span,
                    f"Slice<T> only supports int, f32, bool, or str elements, got {format_type(type_)}",
                )
            return
        if isinstance(type_, StructType):
            if type_.name not in self.structs:
                self.fail(type_.span, f"unknown type '{type_.name}'")
            return
        if isinstance(type_, TensorType):
            if len(type_.dims) not in (2, 3, 4):
                self.fail(type_.span, f"Tensor type must have 2, 3, or 4 dimensions, got {format_type(type_)}")
            for dim in type_.dims:
                if isinstance(dim, IntLit):
                    if dim.value <= 0:
                        self.fail(dim.span, f"Tensor dimension must be positive, got {dim.value}")
                elif isinstance(dim, Ident):
                    if non_int_names and dim.name in non_int_names:
                        self.fail(dim.span, f"Tensor dimension '{dim.name}' must be an int or symbolic dimension")
                    if introduce_dims:
                        self.symbolic_dims.add(dim.name)
                    elif dim.name not in self.symbolic_dims and dim.name not in self.int_dim_names_in_scope():
                        binding = self.lookup(dim.name)
                        if binding is not None and not _is_scalar(binding.type, "int"):
                            self.fail(dim.span, f"Tensor dimension '{dim.name}' must be an int or symbolic dimension")
                        self.fail(
                            dim.span,
                            f"unbound Tensor dimension '{dim.name}': not a symbolic dimension "
                            "or int variable in scope",
                        )
                else:
                    self.fail(dim.span, "Tensor dimension must be an identifier or integer literal")

    # Entry point

    def check_program(self):
        for decl in self.program.structs:
            if decl.name in BUILTINS:
                self.fail(decl.span, f"struct '{decl.name}' redefines a built-in")
            if decl.name in self.structs:
                self.fail(decl.span, f"duplicate struct '{decl.name}'")
            self.structs[decl.name] = decl
            fields: dict[str, Type] = {}
            for field in decl.fields:
                if field.name in fields:
                    self.fail(field.span, f"duplicate field '{field.name}' in struct '{decl.name}'")
                fields[field.name] = field.type
            self.struct_fields[decl.name] = fields
        for decl in self.program.structs:
            for field in decl.fields:
                self.validate_type(field.type)
        self._check_struct_cycles()
        for function in self.program.functions:
            if function.name in BUILTINS:
                self.fail(function.span, f"function '{function.name}' redefines a built-in")
            if function.name in self.structs:
                self.fail(function.span, f"function '{function.name}' collides with struct name")
            if function.name in self.functions:
                self.fail(function.span, f"duplicate function '{function.name}'")
            self.functions[function.name] = function
        self._check_spec_recursion()
        for function in self.program.functions:
            self.check_function(function)
        self._check_fn_recursion()

    def _collect_stmt_calls(self, stmts) -> list[tuple[str, Span]]:
        calls: list[tuple[str, Span]] = []

        def visit_expr(expr: Expr):
            if isinstance(expr, CallExpr):
                calls.append((expr.name, expr.span))
                for arg in expr.args:
                    visit_expr(arg)
            elif isinstance(expr, UnaryOp):
                visit_expr(expr.operand)
            elif isinstance(expr, BinaryOp):
                visit_expr(expr.left)
                visit_expr(expr.right)
            elif isinstance(expr, FieldAccess):
                visit_expr(expr.obj)
            elif isinstance(expr, IndexExpr):
                visit_expr(expr.obj)
                visit_expr(expr.index)
            elif isinstance(expr, StructLit):
                for _, fval in expr.fields:
                    visit_expr(fval)

        for stmt in stmts:
            if isinstance(stmt, LetStmt):
                visit_expr(stmt.value)
            elif isinstance(stmt, ReturnStmt):
                visit_expr(stmt.expr)
            elif isinstance(stmt, IfStmt):
                visit_expr(stmt.cond)
                calls.extend(self._collect_stmt_calls(stmt.then_body))
                if isinstance(stmt.else_body, IfStmt):
                    calls.extend(self._collect_stmt_calls((stmt.else_body,)))
                elif stmt.else_body is not None:
                    calls.extend(self._collect_stmt_calls(stmt.else_body))
            elif isinstance(stmt, ExprStmt):
                visit_expr(stmt.expr)
            elif isinstance(stmt, AssignStmt):
                visit_expr(stmt.value)
            elif isinstance(stmt, FieldAssignStmt):
                visit_expr(stmt.value)
            elif isinstance(stmt, IndexAssignStmt):
                visit_expr(stmt.index)
                visit_expr(stmt.value)
            elif isinstance(stmt, WhileStmt):
                visit_expr(stmt.cond)
                calls.extend(self._collect_stmt_calls(stmt.body))
            elif isinstance(stmt, MatchStmt):
                visit_expr(stmt.expr)
                calls.extend(self._collect_stmt_calls(stmt.ok_body))
                calls.extend(self._collect_stmt_calls(stmt.err_body))
        return calls

    def _check_fn_recursion(self):
        runtime_fns = {f.name: f for f in self.program.functions if not f.is_spec}
        adj = {
            name: {callee for callee, _ in self._collect_stmt_calls(fn.body) if callee in runtime_fns}
            for name, fn in runtime_fns.items()
        }
        # Direct self-recursion always requires a decreases clause
        for name, fn in runtime_fns.items():
            has_dec = any(c.kind == "decreases" for c in fn.contracts)
            if name in adj[name] and not has_dec:
                self.fail(
                    fn.span,
                    f"recursive function '{name}' requires a 'decreases' clause to prove termination",
                )
        # Mutual recursion always requires a decreases clause (SCC-based, not gated on --sandbox).
        index_counter = [0]
        stack: list[str] = []
        on_stack: set[str] = set()
        index: dict[str, int] = {}
        low: dict[str, int] = {}
        recursive_set: set[str] = set()

        def strong(v: str):
            index[v] = low[v] = index_counter[0]
            index_counter[0] += 1
            stack.append(v)
            on_stack.add(v)
            for w in adj[v]:
                if w not in index:
                    strong(w)
                    low[v] = min(low[v], low[w])
                elif w in on_stack:
                    low[v] = min(low[v], index[w])
            if low[v] == index[v]:
                comp: list[str] = []
                while True:
                    w = stack.pop()
                    on_stack.remove(w)
                    comp.append(w)
                    if w == v:
                        break
                if len(comp) > 1:
                    recursive_set.update(comp)

        for name in runtime_fns:
            if name not in index:
                strong(name)
        for name in sorted(recursive_set):
            fn = runtime_fns[name]
            if not any(c.kind == "decreases" for c in fn.contracts):
                self.fail(
                    fn.span,
                    f"mutually recursive function '{name}' requires a 'decreases' clause",
                )

    def _check_spec_recursion(self):
        state: dict[str, int] = {}

        def dfs(name: str, call_span: Span):
            decl = self.functions.get(name)
            if decl is None or not decl.is_spec:
                return
            st = state.get(name, 0)
            if st == 1:
                self.fail(call_span, f"recursive spec fn call involving '{name}' (spec fns must be non-recursive)")
            if st == 2:
                return
            state[name] = 1
            for callee, span in self._collect_stmt_calls(decl.body):
                dfs(callee, span)
            state[name] = 2

        for function in self.program.functions:
            if function.is_spec:
                dfs(function.name, function.span)

    def _check_struct_cycles(self):
        state: dict[str, int] = {}

        def visit_type(t: Type, span: Span):
            if isinstance(t, StructType):
                dfs(t.name, span)
            elif isinstance(t, ToolResultType):
                visit_type(t.inner, span)

        def dfs(name: str, span: Span):
            st = state.get(name, 0)
            if st == 1:
                self.fail(span, f"cyclic struct definition involving '{name}'")
            if st == 2:
                return
            state[name] = 1
            for field in self.structs[name].fields:
                visit_type(field.type, field.span)
            state[name] = 2

        for decl in self.program.structs:
            dfs(decl.name, decl.span)

    def check_function(self, function: FunctionDecl):
        self.symbolic_dims = set()
        seen_params: dict[str, Param] = {}
        for param in function.params:
            if param.name in seen_params:
                self.fail(param.span, f"duplicate parameter '{param.name}'")
            non_int = {
                name for name, seen in seen_params.items() if not _is_scalar(seen.type, "int")
            }
            self.validate_type(param.type, introduce_dims=True, non_int_names=non_int)
            seen_params[param.name] = param

        self.push_scope()
        for param in function.params:
            self.define(param.name, param.type, param.span, is_param=True)
        # Return type is validated with parameters in scope; symbolic dims
        # collected from Tensor parameters are already registered.
        self.validate_type(function.return_type, introduce_dims=False)

        self.return_type = function.return_type
        self.in_spec_fn = False
        self.in_contract = False
        if sum(1 for c in function.contracts if c.kind == "decreases") > 1:
            self.fail(function.span, f"function '{function.name}' may have at most one 'decreases' clause")
        for clause in function.contracts:
            self.check_contract(clause, function)
        self.allow_result = False

        self.in_spec_fn = function.is_spec
        try:
            for stmt in function.body:
                self.check_stmt(stmt)
        finally:
            self.in_spec_fn = False

        self.return_type = None
        self.pop_scope()
        if not self.block_returns(function.body):
            self.fail(function.span, f"function '{function.name}' may finish without returning a value")

    def check_contract(self, clause, function: FunctionDecl):
        kind = clause.kind
        self.check_purity(clause.expr, kind)
        self.allow_result = kind == "ensures"
        self.in_contract = True
        try:
            expr_type = self.check_expr(clause.expr)
        finally:
            self.allow_result = False
            self.in_contract = False
        if kind == "decreases":
            if not _is_scalar(expr_type, "int"):
                self.fail(clause.expr.span, f"'decreases' clause must have type int, got {format_type(expr_type)}")
            return
        if not _is_scalar(expr_type, "bool"):
            self.fail(clause.expr.span, f"'{kind}' clause must have type bool, got {format_type(expr_type)}")

    def _pure_helper_expr(self, expr: Expr, visiting: set[str]) -> bool:
        if isinstance(expr, (IntLit, FloatLit, BoolLit, StrLit, Ident)):
            return True
        if isinstance(expr, CallExpr):
            if expr.name in PURE_CONTRACT_BUILTINS:
                pass
            else:
                decl = self.functions.get(expr.name)
                if decl is None:
                    return False
                if decl.is_spec:
                    pass
                elif decl.name in visiting or not self._pure_helper_decl(decl, visiting):
                    return False
            return all(self._pure_helper_expr(arg, visiting) for arg in expr.args)
        if isinstance(expr, UnaryOp):
            return self._pure_helper_expr(expr.operand, visiting)
        if isinstance(expr, BinaryOp):
            return self._pure_helper_expr(expr.left, visiting) and self._pure_helper_expr(expr.right, visiting)
        if isinstance(expr, FieldAccess):
            return self._pure_helper_expr(expr.obj, visiting)
        if isinstance(expr, IndexExpr):
            return self._pure_helper_expr(expr.obj, visiting) and self._pure_helper_expr(expr.index, visiting)
        if isinstance(expr, StructLit):
            return all(self._pure_helper_expr(v, visiting) for _, v in expr.fields)
        return False

    def _pure_helper_stmts(self, stmts, visiting: set[str]) -> bool:
        for stmt in stmts:
            if isinstance(stmt, LetStmt):
                if stmt.mutable or not self._pure_helper_expr(stmt.value, visiting):
                    return False
            elif isinstance(stmt, ReturnStmt):
                if not self._pure_helper_expr(stmt.expr, visiting):
                    return False
            elif isinstance(stmt, IfStmt):
                if not self._pure_helper_expr(stmt.cond, visiting):
                    return False
                if not self._pure_helper_stmts(stmt.then_body, visiting):
                    return False
                if isinstance(stmt.else_body, IfStmt):
                    if not self._pure_helper_stmts((stmt.else_body,), visiting):
                        return False
                elif stmt.else_body is not None:
                    if not self._pure_helper_stmts(stmt.else_body, visiting):
                        return False
            else:
                return False
        return True

    def _pure_helper_decl(self, decl: FunctionDecl, visiting: set[str]) -> bool:
        if decl.name in BUILTINS or not decl.body or decl.contracts:
            return False
        if decl.name in visiting:
            return False
        visiting.add(decl.name)
        try:
            return self._pure_helper_stmts(decl.body, visiting)
        finally:
            visiting.remove(decl.name)

    def _is_pure_while_helper(self, name: str) -> bool:
        decl = self.functions.get(name)
        if decl is None or decl.is_spec or decl.name in BUILTINS or not decl.body or decl.contracts:
            return False
        return self._pure_helper_decl(decl, set())

    def check_purity(self, expr: Expr, kind: str, allow_pure_helpers: bool = False):
        if isinstance(expr, CallExpr):
            decl = self.functions.get(expr.name)
            is_spec_call = decl is not None and decl.is_spec
            allowed = expr.name in PURE_CONTRACT_BUILTINS or is_spec_call
            if not allowed and allow_pure_helpers:
                allowed = self._is_pure_while_helper(expr.name)
            if not allowed:
                allowed_note = (
                    "str_len, str_byte_at, str_slice, path_safe, cmd_allowed, argv_allowed, arg_count, and spec fns"
                )
                if allow_pure_helpers:
                    allowed_note += " (plus side-effect-free helper fns)"
                self.fail(
                    expr.span,
                    f"impure call '{expr.name}' in '{kind}' contract: only pure expressions, {allowed_note} are permitted in contracts",
                )
            for arg in expr.args:
                self.check_purity(arg, kind, allow_pure_helpers)
        elif isinstance(expr, UnaryOp):
            self.check_purity(expr.operand, kind, allow_pure_helpers)
        elif isinstance(expr, BinaryOp):
            self.check_purity(expr.left, kind, allow_pure_helpers)
            self.check_purity(expr.right, kind, allow_pure_helpers)
        elif isinstance(expr, FieldAccess):
            self.check_purity(expr.obj, kind, allow_pure_helpers)
        elif isinstance(expr, IndexExpr):
            self.fail(
                expr.span,
                f"slice indexing is not permitted in '{kind}' contract (use .len and struct fields)",
            )
        elif isinstance(expr, StructLit):
            for _, fval in expr.fields:
                self.check_purity(fval, kind, allow_pure_helpers)

    # Statements

    def check_block(self, statements: tuple[Stmt, ...]):
        self.push_scope()
        for stmt in statements:
            self.check_stmt(stmt)
        self.pop_scope()

    def check_stmt(self, stmt: Stmt):
        if self.in_spec_fn:
            if isinstance(stmt, LetStmt) and stmt.mutable:
                self.fail(stmt.span, "'let mut' is not permitted in spec fn")
            elif isinstance(stmt, (AssignStmt, FieldAssignStmt, IndexAssignStmt)):
                self.fail(stmt.span, "mutation is not permitted in spec fn")
            elif isinstance(stmt, WhileStmt):
                self.fail(stmt.span, "'while' loop is not permitted in spec fn")
            elif isinstance(stmt, MatchStmt):
                self.fail(stmt.span, "'match' statement is not permitted in spec fn")
            elif isinstance(stmt, ExprStmt):
                self.fail(stmt.span, "expression statement is not permitted in spec fn")
        if isinstance(stmt, LetStmt):
            self.check_let(stmt)
        elif isinstance(stmt, AssignStmt):
            self.check_assign(stmt)
        elif isinstance(stmt, FieldAssignStmt):
            self.check_field_assign(stmt)
        elif isinstance(stmt, IndexAssignStmt):
            self.check_index_assign(stmt)
        elif isinstance(stmt, ReturnStmt):
            expected = self.return_type
            assert expected is not None
            mode = "allow" if isinstance(expected, ToolResultType) else "defer"
            value_type = self.check_expr(stmt.expr, toolresult=mode)
            if not types_equal(value_type, expected):
                self.fail(
                    stmt.expr.span,
                    f"return type mismatch: expected {format_type(expected)}, got {format_type(value_type)}",
                )
        elif isinstance(stmt, IfStmt):
            cond_type = self.check_expr(stmt.cond, toolresult="defer")
            if not _is_scalar(cond_type, "bool"):
                self.fail(stmt.cond.span, f"'if' condition must be bool, got {format_type(cond_type)}")
            self.check_block(stmt.then_body)
            if isinstance(stmt.else_body, IfStmt):
                self.check_stmt(stmt.else_body)
            elif stmt.else_body is not None:
                self.check_block(stmt.else_body)
        elif isinstance(stmt, WhileStmt):
            self.check_while(stmt)
        elif isinstance(stmt, MatchStmt):
            self.check_match(stmt)
        elif isinstance(stmt, ExprStmt):
            self.check_expr(stmt.expr)
        else:
            raise AssertionError(f"unknown statement {stmt!r}")

    def check_let(self, stmt: LetStmt):
        value_type = self.check_expr(stmt.value, toolresult="allow")
        if stmt.type is not None:
            self.validate_type(stmt.type)
            if not types_equal(value_type, stmt.type):
                self.fail(
                    stmt.value.span,
                    f"type mismatch for '{stmt.name}': expected {format_type(stmt.type)}, "
                    f"got {format_type(value_type)}",
                )
            binding_type = stmt.type
        else:
            binding_type = value_type
        self.define(stmt.name, binding_type, stmt.span, mutable=stmt.mutable)

    def check_assign(self, stmt: AssignStmt):
        binding = self.lookup(stmt.name)
        if binding is None:
            self.fail(stmt.span, f"undefined identifier '{stmt.name}'")
        if not binding.mutable:
            self.fail(
                stmt.span,
                f"cannot assign to immutable variable '{stmt.name}' (declare with 'let mut')",
            )
        if binding.pending_toolresult:
            self.fail(
                stmt.span,
                f"cannot overwrite unhandled {format_type(binding.type)} variable '{stmt.name}'",
            )
        mode = "allow" if isinstance(binding.type, ToolResultType) else "defer"
        value_type = self.check_expr(stmt.value, toolresult=mode)
        if not types_equal(value_type, binding.type):
            self.fail(
                stmt.value.span,
                f"type mismatch in assignment to '{stmt.name}': expected {format_type(binding.type)}, "
                f"got {format_type(value_type)}",
            )
        if isinstance(binding.type, ToolResultType):
            binding.pending_toolresult = True

    def check_field_assign(self, stmt: FieldAssignStmt):
        binding = self.lookup(stmt.obj_name)
        if binding is None:
            self.fail(stmt.span, f"undefined identifier '{stmt.obj_name}'")
        if not binding.mutable:
            self.fail(
                stmt.span,
                f"cannot assign to field of immutable variable '{stmt.obj_name}' (declare with 'let mut')",
            )
        if not isinstance(binding.type, StructType):
            self.fail(
                stmt.span,
                f"field '.{stmt.field}' is not mutable or not defined on {format_type(binding.type)}",
            )
        fields = self.struct_fields[binding.type.name]
        if stmt.field not in fields:
            self.fail(
                stmt.span,
                f"struct '{binding.type.name}' has no field '{stmt.field}'",
            )
        expected = fields[stmt.field]
        if isinstance(expected, ToolResultType):
            self.fail(
                stmt.span,
                f"cannot overwrite unhandled {format_type(expected)} field '{stmt.obj_name}.{stmt.field}'",
            )
        mode = "defer"
        value_type = self.check_expr(stmt.value, toolresult=mode)
        if not types_equal(value_type, expected):
            self.fail(
                stmt.value.span,
                f"type mismatch in assignment to '{stmt.obj_name}.{stmt.field}': "
                f"expected {format_type(expected)}, got {format_type(value_type)}",
            )

    def check_index_assign(self, stmt: IndexAssignStmt):
        if isinstance(stmt.target, Ident):
            root_name = stmt.target.name
            binding = self.lookup(root_name)
            if binding is None:
                self.fail(stmt.target.span, f"undefined identifier '{root_name}'")
            if not binding.mutable and not binding.is_param:
                self.fail(
                    stmt.span,
                    f"cannot assign to element of immutable slice '{root_name}' (declare with 'let mut')",
                )
            target_type = binding.type
        elif isinstance(stmt.target, FieldAccess) and isinstance(stmt.target.obj, Ident):
            root_name = stmt.target.obj.name
            binding = self.lookup(root_name)
            if binding is None:
                self.fail(stmt.target.obj.span, f"undefined identifier '{root_name}'")
            if not binding.mutable and not binding.is_param:
                self.fail(
                    stmt.span,
                    f"cannot assign to slice element of immutable variable '{root_name}' (declare with 'let mut')",
                )
            if not isinstance(binding.type, StructType):
                self.fail(
                    stmt.target.span,
                    f"field '.{stmt.target.field}' is not defined on {format_type(binding.type)}",
                )
            fields = self.struct_fields[binding.type.name]
            if stmt.target.field not in fields:
                self.fail(
                    stmt.target.span,
                    f"struct '{binding.type.name}' has no field '{stmt.target.field}'",
                )
            target_type = fields[stmt.target.field]
        else:
            raise AssertionError(stmt.target)

        if not isinstance(target_type, SliceType):
            self.fail(stmt.target.span, f"indexing requires Slice<T>, got {format_type(target_type)}")
        idx_type = self.check_expr(stmt.index, toolresult="defer")
        if not _is_scalar(idx_type, "int"):
            self.fail(stmt.index.span, f"slice index must be int, got {format_type(idx_type)}")
        val_type = self.check_expr(stmt.value, toolresult="defer")
        if not types_equal(val_type, target_type.elem):
            self.fail(
                stmt.value.span,
                f"type mismatch in slice element assignment: expected {format_type(target_type.elem)}, "
                f"got {format_type(val_type)}",
            )

    def check_while(self, stmt: WhileStmt):
        self.check_purity(stmt.cond, "while condition", allow_pure_helpers=True)
        cond_type = self.check_expr(stmt.cond, toolresult="defer")
        if not _is_scalar(cond_type, "bool"):
            self.fail(stmt.cond.span, f"'while' condition must be bool, got {format_type(cond_type)}")
        for inv in stmt.invariants:
            self.check_purity(inv, "invariant")
            self.in_contract = True
            try:
                inv_type = self.check_expr(inv, toolresult="defer")
            finally:
                self.in_contract = False
            if not _is_scalar(inv_type, "bool"):
                self.fail(inv.span, f"'invariant' clause must have type bool, got {format_type(inv_type)}")
        self.check_purity(stmt.decreases, "decreases")
        self.in_contract = True
        try:
            dec_type = self.check_expr(stmt.decreases, toolresult="defer")
        finally:
            self.in_contract = False
        if not _is_scalar(dec_type, "int"):
            self.fail(
                stmt.decreases.span,
                f"'decreases' clause must have type int, got {format_type(dec_type)}",
            )
        self.check_block(stmt.body)

    def check_match(self, stmt: MatchStmt):
        scrutinee_type = self.check_expr(stmt.expr, toolresult="allow")
        if not isinstance(scrutinee_type, ToolResultType):
            self.fail(
                stmt.expr.span,
                f"'match' requires a ToolResult value, got {format_type(scrutinee_type)}",
            )
        self.push_scope()
        self.define(stmt.ok_param, scrutinee_type.inner, stmt.span)
        for inner in stmt.ok_body:
            self.check_stmt(inner)
        self.pop_scope()

        self.push_scope()
        self.define(stmt.err_param, STR, stmt.span)
        for inner in stmt.err_body:
            self.check_stmt(inner)
        self.pop_scope()

    # Exhaustive returns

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

    # Expressions

    def _type_contains_toolresult(self, type_: Type, visited: set[str] | None = None) -> bool:
        if isinstance(type_, ToolResultType):
            return True
        if isinstance(type_, SliceType):
            return self._type_contains_toolresult(type_.elem, visited)
        if isinstance(type_, StructType):
            seen = set() if visited is None else visited
            if type_.name in seen:
                return False
            seen.add(type_.name)
            fields = self.struct_fields.get(type_.name, {})
            return any(self._type_contains_toolresult(ft, seen) for ft in fields.values())
        return False

    def check_expr(self, expr: Expr, toolresult: str = "forbid") -> Type:
        result = self.check_expr_inner(expr, toolresult)
        if toolresult == "forbid" and self._type_contains_toolresult(result):
            self.fail(
                expr.span,
                f"unhandled {format_type(result)} value: ToolResult must be explicitly "
                "unwrapped with match (or returned/passed onward as a ToolResult)",
            )
        return result

    def check_expr_inner(self, expr: Expr, toolresult: str) -> Type:
        if isinstance(expr, IntLit):
            return INT
        if isinstance(expr, FloatLit):
            return FLOAT
        if isinstance(expr, BoolLit):
            return BOOL
        if isinstance(expr, StrLit):
            return STR
        if isinstance(expr, Ident):
            return self.check_ident(expr, toolresult == "allow")
        if isinstance(expr, UnaryOp):
            return self.check_unary(expr)
        if isinstance(expr, BinaryOp):
            return self.check_binary(expr)
        if isinstance(expr, FieldAccess):
            return self.check_field(expr)
        if isinstance(expr, StructLit):
            return self.check_struct_lit(expr)
        if isinstance(expr, IndexExpr):
            return self.check_index(expr)
        if isinstance(expr, CallExpr):
            return self.check_call(expr)
        raise AssertionError(f"unknown expression {expr!r}")

    def check_ident(self, expr: Ident, allow_toolresult: bool) -> Type:
        if expr.name == "result":
            if not self.allow_result:
                self.fail(expr.span, "'result' is only available in 'ensures' clauses")
            assert self.return_type is not None
            return self.return_type
        binding = self.lookup(expr.name)
        if binding is None:
            self.fail(expr.span, f"undefined identifier '{expr.name}'")
        if allow_toolresult and binding.pending_toolresult:
            binding.pending_toolresult = False
        return binding.type

    def check_unary(self, expr: UnaryOp) -> Type:
        operand_type = self.check_expr(expr.operand, toolresult="defer")
        if expr.op == "!":
            if not _is_scalar(operand_type, "bool"):
                self.fail(expr.span, f"operator '!' requires bool, got {format_type(operand_type)}")
            return BOOL
        if expr.op == "-":
            if _is_scalar(operand_type, "int"):
                return INT
            if _is_scalar(operand_type, "f32"):
                return FLOAT
            self.fail(expr.span, f"operator '-' requires int or f32, got {format_type(operand_type)}")
        raise AssertionError(expr.op)

    def check_binary(self, expr: BinaryOp) -> Type:
        left = self.check_expr(expr.left, toolresult="defer")
        right = self.check_expr(expr.right, toolresult="defer")
        op = expr.op

        def mismatch(expected: str) -> None:
            self.fail(
                expr.span,
                f"operator '{op}' requires {expected}, got {format_type(left)} and {format_type(right)}",
            )

        if op in ("&&", "||"):
            if _is_scalar(left, "bool") and _is_scalar(right, "bool"):
                return BOOL
            mismatch("bool operands")
        if op in ("+", "-", "*", "/"):
            if types_equal(left, right) and (_is_scalar(left, "int") or _is_scalar(left, "f32")):
                return left
            mismatch("matching int or f32 operands")
        if op == "%":
            if _is_scalar(left, "int") and _is_scalar(right, "int"):
                return INT
            mismatch("int operands")
        if op in ("<", "<=", ">", ">="):
            if types_equal(left, right) and (_is_scalar(left, "int") or _is_scalar(left, "f32")):
                return BOOL
            mismatch("matching int or f32 operands")
        if op in ("==", "!="):
            if types_equal(left, right) and isinstance(left, ScalarType):
                return BOOL
            mismatch("matching scalar operands")
        raise AssertionError(op)

    def check_field(self, expr: FieldAccess) -> Type:
        obj_type = self.check_expr(expr.obj, toolresult="defer")
        if isinstance(obj_type, TensorType):
            rank = len(obj_type.dims)
            if expr.field in ("rows", "cols", "dim0", "dim1"):
                return INT
            if expr.field == "dim2" and rank >= 3:
                return INT
            if expr.field == "dim3" and rank >= 4:
                return INT
        if isinstance(obj_type, WeightsType) and expr.field == "size":
            return INT
        if isinstance(obj_type, SliceType) and expr.field == "len":
            return INT
        if isinstance(obj_type, StructType):
            fields = self.struct_fields[obj_type.name]
            if expr.field in fields:
                return fields[expr.field]
            self.fail(
                expr.span,
                f"struct '{obj_type.name}' has no field '{expr.field}'",
            )
        self.fail(
            expr.span,
            f"field '.{expr.field}' is not defined on {format_type(obj_type)}",
        )
        raise AssertionError("unreachable")

    def check_struct_lit(self, expr: StructLit) -> Type:
        decl = self.structs.get(expr.name)
        if decl is None:
            self.fail(expr.span, f"unknown struct '{expr.name}'")
        expected_fields = self.struct_fields[expr.name]
        seen: set[str] = set()
        for fname, fval in expr.fields:
            if fname in seen:
                self.fail(fval.span, f"duplicate field '{fname}' in '{expr.name}' literal")
            if fname not in expected_fields:
                self.fail(fval.span, f"struct '{expr.name}' has no field '{fname}'")
            seen.add(fname)
            expected = expected_fields[fname]
            mode = "allow" if isinstance(expected, ToolResultType) else "defer"
            val_type = self.check_expr(fval, toolresult=mode)
            if not types_equal(val_type, expected):
                self.fail(
                    fval.span,
                    f"type mismatch for field '{expr.name}.{fname}': expected {format_type(expected)}, "
                    f"got {format_type(val_type)}",
                )
        for field in decl.fields:
            if field.name not in seen:
                self.fail(expr.span, f"missing field '{field.name}' in '{expr.name}' literal")
        return StructType(expr.name, expr.span)

    def check_index(self, expr: IndexExpr) -> Type:
        if self.in_spec_fn:
            self.fail(expr.span, "slice indexing is not permitted in spec fn")
        obj_type = self.check_expr(expr.obj, toolresult="defer")
        if not isinstance(obj_type, SliceType):
            self.fail(expr.span, f"indexing requires Slice<T>, got {format_type(obj_type)}")
        idx_type = self.check_expr(expr.index, toolresult="defer")
        if not _is_scalar(idx_type, "int"):
            self.fail(expr.index.span, f"slice index must be int, got {format_type(idx_type)}")
        return obj_type.elem

    def check_call(self, expr: CallExpr) -> Type:
        decl = self.functions.get(expr.name)
        if decl is None:
            self.fail(expr.span, f"call to undefined function '{expr.name}'")
        pure_builtin = expr.name in (
            "str_len",
            "str_byte_at",
            "str_slice",
            "path_safe",
            "cmd_allowed",
            "argv_allowed",
            "arg_count",
        )
        if decl.is_spec and not (self.in_contract or self.in_spec_fn):
            self.fail(
                expr.span,
                f"cannot call spec fn '{expr.name}' from runtime executable code "
                "(callable only in requires, ensures, invariant, decreases, and other spec fns)",
            )
        if self.in_spec_fn and not decl.is_spec and not pure_builtin:
            self.fail(
                expr.span,
                f"impure or runtime call '{expr.name}' in spec fn body: "
                "only pure built-ins and other spec fns are permitted",
            )
        if len(expr.args) != len(decl.params):
            self.fail(
                expr.span,
                f"function '{expr.name}' expects {len(decl.params)} argument(s), got {len(expr.args)}",
            )
        for arg, param in zip(expr.args, decl.params):
            mode = "allow" if isinstance(param.type, ToolResultType) else "defer"
            arg_type = self.check_expr(arg, toolresult=mode)
            if not types_equal(arg_type, param.type):
                self.fail(
                    arg.span,
                    f"argument type mismatch in call to '{expr.name}': expected "
                    f"{format_type(param.type)}, got {format_type(arg_type)}",
                )
        return decl.return_type


def typecheck(program: Program, *, sandbox: bool = False) -> None:
    TypeChecker(program, sandbox=sandbox).check_program()
