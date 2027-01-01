import math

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
from .typecheck import BUILTINS

BUILTIN_CALLS = {
    "weights_open": "kerb_weights_open",
    "weights_slice_f32": "kerb_weights_slice_f32",
    "weights_slice_f32_3d": "kerb_weights_slice_f32_3d",
    "weights_slice_f32_4d": "kerb_weights_slice_f32_4d",
    "weights_dequant_q4": "kerb_weights_dequant_q4",
    "matmul": "kerb_matmul_f32",
    "matmul_batched_4d": "kerb_matmul_batched_4d_f32",
    "transpose_4d_last2": "kerb_transpose_4d_last2_f32",
    "scale_4d": "kerb_scale_4d_f32",
    "softmax_4d": "kerb_softmax_4d_f32",
    "tensor_add": "kerb_tensor_add_f32",
    "relu": "kerb_relu_f32",
    "softmax": "kerb_softmax_f32",
    "tensor_print": "kerb_tensor_print_f32",
    "tensor_print_4d": "kerb_tensor_print_4d_f32",
    "fs_read": "kerb_fs_read",
    "fs_write": "kerb_fs_write",
    "fs_append": "kerb_fs_append",
    "exec_cmd": "kerb_exec_cmd",
    "print": "kerb_print",
    "path_safe": "kerb_path_safe",
    "cmd_allowed": "kerb_cmd_allowed",
    "slice_zeros_int": "kerb_slice_zeros_int",
    "slice_zeros_f32": "kerb_slice_zeros_f32",
    "slice_zeros_bool": "kerb_slice_zeros_bool",
    "slice_zeros_str": "kerb_slice_zeros_str",
    "arg_count": "kerb_arg_count",
    "arg_at": "kerb_arg_at",
    "str_concat": "kerb_str_concat",
    "int_to_str": "kerb_int_to_str",
    "env_get": "kerb_env_get",
    "str_byte_at": "kerb_str_byte_at",
    "str_slice": "kerb_str_slice",
    "exec_cmd_status": "kerb_exec_cmd_status",
    "exec_argv": "kerb_exec_argv",
    "argv_allowed": "kerb_argv_allowed",
    "getpid": "kerb_getpid",
    "exec_argv_status": "kerb_exec_argv_status",
    "fs_unlink": "kerb_fs_unlink",
    "fs_mkdir": "kerb_fs_mkdir",
    "fs_mkdtemp": "kerb_fs_mkdtemp",
    "fs_rmdir_tree": "kerb_fs_rmdir_tree",
    "fs_realpath": "kerb_fs_realpath",
    "fs_cwd": "kerb_fs_cwd",
    "fs_is_dir": "kerb_fs_is_dir",
    "fs_is_symlink": "kerb_fs_is_symlink",
    "fs_list_dir": "kerb_fs_list_dir",
    "fs_copy": "kerb_fs_copy",
    "fs_rename": "kerb_fs_rename",
}

EFFECTFUL_BUILTINS = {
    "fs_read", "fs_write", "fs_append", "fs_unlink", "fs_mkdir", "fs_mkdtemp",
    "fs_rmdir_tree", "fs_copy", "fs_rename", "exec_cmd", "exec_cmd_status",
    "exec_argv", "exec_argv_status", "print", "tensor_print", "tensor_print_4d",
    "weights_open",
}

SLICE_CLONE_CALLS = {
    "int": "kerb_slice_clone_i64",
    "f32": "kerb_slice_clone_f32",
    "bool": "kerb_slice_clone_bool",
    "str": "kerb_slice_clone_str",
}

HEADER_TOOL_RESULTS = {"KerbToolResultStr", "KerbToolResultBool", "KerbToolResultWeights"}


def _inner_tag(type_: Type) -> str:
    if isinstance(type_, ScalarType):
        return {"int": "Int64", "f32": "F32", "bool": "Bool", "str": "Str"}[type_.name]
    if isinstance(type_, WeightsType):
        return "Weights"
    if isinstance(type_, SliceType):
        return "Slice" + _inner_tag(type_.elem)
    if isinstance(type_, StructType):
        return "Struct" + type_.name
    if isinstance(type_, TensorType):
        return "Tensor" + type_.dtype.upper()
    return "ToolResult" + _inner_tag(type_.inner)


def _tool_result_name(type_: ToolResultType) -> str:
    return "KerbToolResult" + _inner_tag(type_.inner)


def _tool_result_depth(type_: Type) -> int:
    if isinstance(type_, ToolResultType):
        return 1 + _tool_result_depth(type_.inner)
    return 0


def _c_string_literal(value: str) -> str:
    parts = ['"']
    for byte in value.encode("utf-8"):
        if byte == 34:
            parts.append('\\"')
        elif byte == 92:
            parts.append("\\\\")
        elif byte == 10:
            parts.append("\\n")
        elif byte == 9:
            parts.append("\\t")
        elif 32 <= byte < 127:
            ch = chr(byte)
            if ch == '?':
                parts.append('\\?')
            else:
                parts.append(ch)
        else:
            parts.append(f"\\{byte:03o}")
    parts.append('"')
    return "".join(parts)


class CodeGen:
    def __init__(self, program: Program, sandbox_policy=None):
        self.program = program
        self.sandbox_policy = sandbox_policy
        self._contains_slice_cache: dict[str, bool] = {}
        self.functions: dict[str, FunctionDecl] = dict(BUILTINS)
        for function in program.functions:
            self.functions[function.name] = function
        self.structs: dict[str, StructDecl] = {s.name: s for s in program.structs}
        self.struct_fields: dict[str, dict[str, Type]] = {
            s.name: {f.name: f.type for f in s.fields} for s in program.structs
        }
        self.tool_results: dict[str, ToolResultType] = {}
        self.need_str_equal = False
        self.match_counter = 0
        self.loop_counter = 0
        self.env: list[dict[str, Type]] = []
        self.cenv: list[dict[str, str]] = []
        self.used_cnames: set[str] = set()
        self.temp_counter = 0
        self.prelude: list[str] = []

    # Types

    def c_type(self, type_: Type) -> str:
        if isinstance(type_, ScalarType):
            return {"int": "int64_t", "f32": "float", "bool": "bool", "str": "KerbStr"}[type_.name]
        if isinstance(type_, WeightsType):
            return "KerbWeights"
        if isinstance(type_, SliceType):
            return "KerbSlice"
        if isinstance(type_, StructType):
            return f"KerbStruct_{type_.name}"
        if isinstance(type_, TensorType):
            return "KerbTensor"
        name = _tool_result_name(type_)
        self.tool_results[name] = type_
        if isinstance(type_.inner, ToolResultType):
            self.c_type(type_.inner)
        return name

    def scalar(self, name: str, expr: Expr) -> ScalarType:
        return ScalarType(name, expr.span)

    def lookup(self, name: str) -> Type:
        for scope in reversed(self.env):
            if name in scope:
                return scope[name]
        raise AssertionError(f"unbound identifier {name} in codegen (typecheck should have rejected)")

    def alloc_cname(self, name: str) -> str:
        base = f"kv_{name}"
        candidate = base
        idx = 0
        while candidate in self.used_cnames:
            idx += 1
            candidate = f"{base}_{idx}"
        self.used_cnames.add(candidate)
        return candidate

    def lookup_cname(self, name: str) -> str:
        for scope in reversed(self.cenv):
            if name in scope:
                return scope[name]
        raise AssertionError(f"unbound identifier {name} in codegen")

    @staticmethod
    def field_cname(name: str) -> str:
        return "kf_" + name

    def infer(self, expr: Expr) -> Type:
        if isinstance(expr, IntLit):
            return self.scalar("int", expr)
        if isinstance(expr, FloatLit):
            return self.scalar("f32", expr)
        if isinstance(expr, BoolLit):
            return self.scalar("bool", expr)
        if isinstance(expr, StrLit):
            return self.scalar("str", expr)
        if isinstance(expr, Ident):
            return self.lookup(expr.name)
        if isinstance(expr, UnaryOp):
            if expr.op == "!":
                return self.scalar("bool", expr)
            return self.infer(expr.operand)
        if isinstance(expr, BinaryOp):
            if expr.op in ("&&", "||", "<", "<=", ">", ">=", "==", "!="):
                return self.scalar("bool", expr)
            return self.infer(expr.left)
        if isinstance(expr, FieldAccess):
            obj_type = self.infer(expr.obj)
            if isinstance(obj_type, StructType):
                return self.struct_fields[obj_type.name][expr.field]
            return self.scalar("int", expr)
        if isinstance(expr, StructLit):
            return StructType(expr.name, expr.span)
        if isinstance(expr, IndexExpr):
            obj_type = self.infer(expr.obj)
            assert isinstance(obj_type, SliceType)
            return obj_type.elem
        if isinstance(expr, CallExpr):
            if expr.name == "str_len":
                return self.scalar("int", expr)
            return self.functions[expr.name].return_type
        raise AssertionError(f"unknown expression {expr!r}")

    # Whole program

    def generate(self) -> str:
        runtime_fns = [function for function in self.program.functions if not function.is_spec]
        bodies = [self.gen_function(function) for function in runtime_fns]
        return self.assemble(bodies, runtime_fns)

    def assemble(self, bodies: list[str], runtime_fns: list[FunctionDecl] | None = None) -> str:
        if runtime_fns is None:
            runtime_fns = [function for function in self.program.functions if not function.is_spec]
        lines = [
            "/* Generated by kerbc (Stage 4). Do not edit. */",
            "#include <stdbool.h>",
            "#include <stdint.h>",
            '#include "kerb_kernels.h"',
            "#include <string.h>",
            "#include <math.h>",
            "",
        ]
        for decl in self._ordered_structs():
            if decl.fields:
                field_defs = " ".join(f"{self.c_type(f.type)} {self.field_cname(f.name)};" for f in decl.fields)
            else:
                field_defs = "uint8_t _empty;"
            lines.append(f"typedef struct {{ {field_defs} }} KerbStruct_{decl.name};")
        if self.program.structs:
            lines.append("")
        emitted = []
        for name, type_ in self.tool_results.items():
            if name not in HEADER_TOOL_RESULTS:
                emitted.append((name, type_))
        for name, type_ in sorted(emitted, key=lambda item: (_tool_result_depth(item[1]), item[0])):
            lines.append(
                "typedef struct { bool is_ok; "
                f"{self.c_type(type_.inner)} value; KerbStr err; }} {name};"
            )
        if emitted:
            lines.append("")
        clone_helpers_emitted = False
        for decl in self._ordered_structs():
            if not self._struct_contains_slice(decl.name):
                continue
            lines.append(f"__attribute__((unused)) static KerbStruct_{decl.name} kerb_clone_{decl.name}(KerbStruct_{decl.name} x) {{")
            lines.append(f"    KerbStruct_{decl.name} r = x;")
            for f in decl.fields:
                clone_expr = self._clone_call_for_type(f.type, f"x.{self.field_cname(f.name)}")
                if clone_expr != f"x.{self.field_cname(f.name)}":
                    lines.append(f"    r.{self.field_cname(f.name)} = {clone_expr};")
            lines.append("    return r;")
            lines.append("}")
            clone_helpers_emitted = True
        if clone_helpers_emitted:
            lines.append("")
        tr_clone_helpers_emitted = False
        for name, type_ in sorted(emitted, key=lambda item: (_tool_result_depth(item[1]), item[0])):
            if not self._type_contains_slice(type_.inner):
                continue
            lines.append(f"__attribute__((unused)) static {name} kerb_clone_{name}({name} x) {{")
            lines.append("    if (!x.is_ok) {")
            lines.append("        return x;")
            lines.append("    }")
            lines.append(f"    {name} r = x;")
            clone_expr = self._clone_call_for_type(type_.inner, "x.value")
            if clone_expr != "x.value":
                lines.append(f"    r.value = {clone_expr};")
            lines.append("    return r;")
            lines.append("}")
            tr_clone_helpers_emitted = True
        if tr_clone_helpers_emitted:
            lines.append("")
        if self.need_str_equal:
            lines += [
                "static bool kerb_gen_str_equal(KerbStr a, KerbStr b) {",
                "    if (a.len != b.len) {",
                "        return false;",
                "    }",
                "    if (a.len == 0) {",
                "        return true;",
                "    }",
                "    return memcmp(a.data, b.data, (size_t)a.len) == 0;",
                "}",
                "",
            ]
        for function in runtime_fns:
            lines.append(f"{self.signature(function)};")
        if runtime_fns:
            lines.append("")
        for body in bodies:
            lines.append(body)
            lines.append("")
        mains = [f for f in runtime_fns if f.name == "main" and not f.params]
        if mains:
            lines.append("int main(int argc, char **argv) {")
            if self.sandbox_policy is not None:
                roots, allow_cmds = self.sandbox_policy

                def _str_array(name: str, values) -> str:
                    items = ", ".join(_c_string_literal(v) for v in values) or '""'
                    return f"static const char *const {name}[] = {{ {items} }};"

                lines.append(f"    {_str_array('kerb_policy_roots', roots)}")
                cmd_inits: list[str] = []
                for idx, cmd in enumerate(allow_cmds):
                    sub_name = f"kerb_policy_subs_{idx}"
                    flg_name = f"kerb_policy_flags_{idx}"
                    lines.append(f"    {_str_array(sub_name, cmd.subcommands)}")
                    lines.append(f"    {_str_array(flg_name, cmd.flags)}")
                    allow_p = "true" if cmd.allow_path_args else "false"
                    cmd_inits.append(
                        f"{{ {_c_string_literal(cmd.prog)}, "
                        f"{sub_name if cmd.subcommands else 'NULL'}, {len(cmd.subcommands)}, "
                        f"{flg_name if cmd.flags else 'NULL'}, {len(cmd.flags)}, {allow_p} }}"
                    )
                if cmd_inits:
                    lines.append(f"    static const KerbPolicyCmd kerb_policy_cmds[] = {{ {', '.join(cmd_inits)} }};")
                    lines.append(f"    kerb_set_sandbox_policy(kerb_policy_roots, {len(roots)}, kerb_policy_cmds, {len(allow_cmds)});")
                else:
                    lines.append("    static const KerbPolicyCmd kerb_policy_cmds[] = { { NULL, NULL, 0, NULL, 0, false } };")
                    lines.append(f"    kerb_set_sandbox_policy(kerb_policy_roots, {len(roots)}, kerb_policy_cmds, 0);")
            lines += [
                "    kerb_init_args(argc, argv);",
                "    return (int)kerb_main();",
                "}",
            ]
        return "\n".join(lines).rstrip("\n") + "\n"

    def _ordered_structs(self) -> list[StructDecl]:
        ordered: list[StructDecl] = []
        visited: set[str] = set()

        def visit_type(t: Type):
            if isinstance(t, StructType):
                visit_struct(t.name)
            elif isinstance(t, ToolResultType):
                visit_type(t.inner)

        def visit_struct(name: str):
            if name in visited:
                return
            visited.add(name)
            decl = self.structs[name]
            for f in decl.fields:
                visit_type(f.type)
            ordered.append(decl)

        for decl in self.program.structs:
            visit_struct(decl.name)
        return ordered

    _C_KEYWORDS = {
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
    }

    def c_function_name(self, name: str) -> str:
        if name == "main":
            return "kerb_main"
        if (
            name in self._C_KEYWORDS
            or name.startswith("kerb_")
            or name.startswith("Kerb")
            or name.startswith("g_kerb_")
        ):
            return "kerb_u_" + name
        return name

    def signature(self, function: FunctionDecl) -> str:
        params = ", ".join(
            f"{self.c_type(param.type)} kv_{param.name}" for param in function.params
        ) or "void"
        return (
            f"__attribute__((noinline, used)) {self.c_type(function.return_type)} "
            f"{self.c_function_name(function.name)}({params})"
        )

    def _struct_contains_slice(self, name: str) -> bool:
        if name in self._contains_slice_cache:
            return self._contains_slice_cache[name]
        self._contains_slice_cache[name] = False
        result = any(self._type_contains_slice(f.type) for f in self.structs[name].fields)
        self._contains_slice_cache[name] = result
        return result

    def _type_contains_slice(self, type_: Type) -> bool:
        if isinstance(type_, SliceType):
            return True
        if isinstance(type_, StructType):
            return self._struct_contains_slice(type_.name)
        if isinstance(type_, ToolResultType):
            return self._type_contains_slice(type_.inner)
        return False

    def _clone_call_for_type(self, type_: Type, value_c: str) -> str:
        if isinstance(type_, SliceType) and isinstance(type_.elem, ScalarType):
            return f"{SLICE_CLONE_CALLS[type_.elem.name]}({value_c})"
        if isinstance(type_, StructType) and self._struct_contains_slice(type_.name):
            return f"kerb_clone_{type_.name}({value_c})"
        if isinstance(type_, ToolResultType) and self._type_contains_slice(type_.inner):
            return f"kerb_clone_{self.c_type(type_)}({value_c})"
        return value_c

    def _copy_clone_expr(self, value_type: Type, value_expr: Expr, value_c: str) -> str:
        # Value-copy boundary: freshly constructed StructLit values already
        # had their slice fields cloned during construction, and call
        # results are fresh values produced behind the callee boundary.
        if isinstance(value_expr, StructLit):
            return value_c
        if not isinstance(value_expr, (Ident, FieldAccess)):
            return value_c
        return self._clone_call_for_type(value_type, value_c)

    def _slice_clone_expr(self, value_type: Type, value_expr: Expr, value_c: str) -> str:
        return self._copy_clone_expr(value_type, value_expr, value_c)

    def _param_needs_slice_clone(self, name: str, stmts) -> bool:
        def expr_passes_to_user_fn(expr: Expr) -> bool:
            if isinstance(expr, CallExpr):
                if expr.name not in BUILTINS:
                    for arg in expr.args:
                        if isinstance(arg, Ident) and arg.name == name:
                            return True
                return any(expr_passes_to_user_fn(a) for a in expr.args)
            if isinstance(expr, BinaryOp):
                return expr_passes_to_user_fn(expr.left) or expr_passes_to_user_fn(expr.right)
            if isinstance(expr, UnaryOp):
                return expr_passes_to_user_fn(expr.operand)
            if isinstance(expr, IndexExpr):
                return expr_passes_to_user_fn(expr.obj) or expr_passes_to_user_fn(expr.index)
            if isinstance(expr, FieldAccess):
                return expr_passes_to_user_fn(expr.obj)
            if isinstance(expr, StructLit):
                return any(expr_passes_to_user_fn(fe) for _, fe in expr.fields)
            return False

        for stmt in stmts:
            if isinstance(stmt, IndexAssignStmt):
                if isinstance(stmt.target, Ident) and stmt.target.name == name:
                    return True
                if expr_passes_to_user_fn(stmt.index) or expr_passes_to_user_fn(stmt.value):
                    return True
            elif isinstance(stmt, AssignStmt):
                if stmt.name == name or expr_passes_to_user_fn(stmt.value):
                    return True
            elif isinstance(stmt, FieldAssignStmt):
                if expr_passes_to_user_fn(stmt.value):
                    return True
            elif isinstance(stmt, LetStmt):
                if expr_passes_to_user_fn(stmt.value):
                    return True
            elif isinstance(stmt, ReturnStmt):
                if isinstance(stmt.expr, Ident) and stmt.expr.name == name:
                    return True
                if expr_passes_to_user_fn(stmt.expr):
                    return True
            elif isinstance(stmt, ExprStmt):
                if expr_passes_to_user_fn(stmt.expr):
                    return True
            elif isinstance(stmt, IfStmt):
                if expr_passes_to_user_fn(stmt.cond):
                    return True
                if self._param_needs_slice_clone(name, stmt.then_body):
                    return True
                if isinstance(stmt.else_body, IfStmt) and self._param_needs_slice_clone(name, (stmt.else_body,)):
                    return True
                if isinstance(stmt.else_body, tuple) and self._param_needs_slice_clone(name, stmt.else_body):
                    return True
            elif isinstance(stmt, WhileStmt):
                if expr_passes_to_user_fn(stmt.cond) or self._param_needs_slice_clone(name, stmt.body):
                    return True
            elif isinstance(stmt, MatchStmt):
                if expr_passes_to_user_fn(stmt.expr):
                    return True
                if self._param_needs_slice_clone(name, stmt.ok_body) or self._param_needs_slice_clone(name, stmt.err_body):
                    return True
        return False

    def gen_function(self, function: FunctionDecl) -> str:
        lines = [f"{self.signature(function)} {{"]
        self.loop_counter = 0
        self.temp_counter = 0
        self.prelude = []
        self.env = [{param.name: param.type for param in function.params}, {}]
        self.cenv = [{param.name: f"kv_{param.name}" for param in function.params}, {}]
        self.used_cnames = {f"kv_{param.name}" for param in function.params}
        for param in function.params:
            cname = f"kv_{param.name}"
            lines.append(f"    (void){cname};")
            if (
                isinstance(param.type, SliceType)
                and isinstance(param.type.elem, ScalarType)
                and self._param_needs_slice_clone(param.name, function.body)
            ):
                clone_fn = SLICE_CLONE_CALLS[param.type.elem.name]
                lines.append(f"    {cname} = {clone_fn}({cname});")
        for stmt in function.body:
            lines.extend(self.gen_stmt(stmt, 1))
        self.env = []
        self.cenv = []
        lines.append("}")
        return "\n".join(lines)

    # Statements

    def gen_block(self, statements, indent: int) -> list[str]:
        self.env.append({})
        self.cenv.append({})
        try:
            lines: list[str] = []
            for stmt in statements:
                lines.extend(self.gen_stmt(stmt, indent))
            return lines
        finally:
            self.cenv.pop()
            self.env.pop()

    def gen_stmt(self, stmt: Stmt, indent: int) -> list[str]:
        self.prelude = []
        lines = self._gen_stmt_body(stmt, indent)
        prelude, self.prelude = self.prelude, []
        return prelude + lines

    def _gen_stmt_body(self, stmt: Stmt, indent: int) -> list[str]:
        pad = "    " * indent
        if isinstance(stmt, LetStmt):
            value_type = stmt.type if stmt.type is not None else self.infer(stmt.value)
            value = self._slice_clone_expr(value_type, stmt.value, self.seq_expr(stmt.value, indent))
            cname = self.alloc_cname(stmt.name)
            lines = [f"{pad}{self.c_type(value_type)} {cname} = {value};", f"{pad}(void){cname};"]
            self.env[-1][stmt.name] = value_type
            self.cenv[-1][stmt.name] = cname
            return lines
        if isinstance(stmt, AssignStmt):
            target_type = self.lookup(stmt.name)
            target_c = self.lookup_cname(stmt.name)
            val_c = self.seq_expr(stmt.value, indent)
            if not (isinstance(stmt.value, Ident) and stmt.value.name == stmt.name):
                val_c = self._slice_clone_expr(target_type, stmt.value, val_c)
            return [f"{pad}{target_c} = {val_c};"]
        if isinstance(stmt, FieldAssignStmt):
            obj_type = self.lookup(stmt.obj_name)
            assert isinstance(obj_type, StructType)
            field_type = self.struct_fields[obj_type.name][stmt.field]
            value_c = self._copy_clone_expr(field_type, stmt.value, self.seq_expr(stmt.value, indent))
            return [f"{pad}{self.lookup_cname(stmt.obj_name)}.{self.field_cname(stmt.field)} = {value_c};"]
        if isinstance(stmt, IndexAssignStmt):
            target_type = self.infer(stmt.target)
            assert isinstance(target_type, SliceType) and isinstance(target_type.elem, ScalarType)
            target_c = self._snap(
                stmt.target,
                self.seq_expr(stmt.target, indent),
                indent,
                later_effect=self._has_effect(stmt.index) or self._has_effect(stmt.value),
            )
            index_c = self._snap(
                stmt.index,
                self.seq_expr(stmt.index, indent),
                indent,
                later_effect=self._has_effect(stmt.value),
            )
            value_c = self.seq_expr(stmt.value, indent)
            return [
                f"{pad}kerb_slice_set_{target_type.elem.name}_unchecked("
                f"{target_c}, {index_c}, {value_c});"
            ]
        if isinstance(stmt, ReturnStmt):
            ret_type = self.infer(stmt.expr)
            ret_c = self._slice_clone_expr(ret_type, stmt.expr, self.seq_expr(stmt.expr, indent))
            return [f"{pad}return {ret_c};"]
        if isinstance(stmt, ExprStmt):
            return [f"{pad}(void)({self.seq_expr(stmt.expr, indent)});"]
        if isinstance(stmt, IfStmt):
            return self.gen_if(stmt, indent, "if")
        if isinstance(stmt, WhileStmt):
            return self.gen_while(stmt, indent)
        if isinstance(stmt, MatchStmt):
            return self.gen_match(stmt, indent)
        raise AssertionError(f"unknown statement {stmt!r}")

    def gen_while(self, stmt: WhileStmt, indent: int) -> list[str]:
        pad = "    " * indent
        loop_id = self.loop_counter
        self.loop_counter += 1
        locals_map: dict[str, Type] = {}
        for scope in self.env[1:]:
            locals_map.update(scope)
        c_locals: dict[str, str] = {}
        for scope in self.cenv[1:]:
            c_locals.update(scope)
        cp_names = sorted(locals_map.keys())
        cp_cnames = [c_locals[n] for n in cp_names]
        lines: list[str] = []
        if cp_names:
            ptrs = ", ".join(f"(void *)&{cname}" for cname in cp_cnames)
            lines.append(f"{pad}void *__kerb_cp_{loop_id}[] = {{ {ptrs} }};")
            cp_arg = f"__kerb_cp_{loop_id}"
            cp_count = len(cp_names)
        else:
            cp_arg = "(void **)0"
            cp_count = 0
        lines.append(
            f"{pad}while (kerb_loop_cutpoint(0, {loop_id}, {cp_arg}, {cp_count}), "
            f"({self.gen_expr(stmt.cond)})) {{"
        )
        lines.append(f"{pad}    kerb_loop_cutpoint(1, {loop_id}, {cp_arg}, {cp_count});")
        lines.extend(self.gen_block(stmt.body, indent + 1))
        lines.append(f"{pad}}}")
        lines.append(f"{pad}kerb_loop_cutpoint(2, {loop_id}, (void **)0, 0);")
        return lines

    def gen_if(self, stmt: IfStmt, indent: int, leader: str) -> list[str]:
        pad = "    " * indent
        if leader == "if":
            cond_s = self.seq_expr(stmt.cond, indent)
            prelude, self.prelude = self.prelude, []
        else:
            cond_s = self.gen_expr(stmt.cond)
            prelude = []
        lines = prelude + [f"{pad}{leader} ({cond_s}) {{"]
        lines.extend(self.gen_block(stmt.then_body, indent + 1))
        if isinstance(stmt.else_body, IfStmt):
            else_lines = self.gen_if(stmt.else_body, indent, "} else if")
            lines.extend(else_lines)
        elif stmt.else_body is not None:
            lines.append(f"{pad}}} else {{")
            lines.extend(self.gen_block(stmt.else_body, indent + 1))
            lines.append(f"{pad}}}")
        else:
            lines.append(f"{pad}}}")
        return lines

    def gen_match(self, stmt: MatchStmt, indent: int) -> list[str]:
        pad = "    " * indent
        scrutinee_type = self.infer(stmt.expr)
        assert isinstance(scrutinee_type, ToolResultType)
        temp = f"__kerb_match_{self.match_counter}"
        self.match_counter += 1
        scrut_c = self.seq_expr(stmt.expr, indent)
        prelude, self.prelude = self.prelude, []
        lines = prelude + [f"{pad}{self.c_type(scrutinee_type)} {temp} = {scrut_c};"]
        lines.append(f"{pad}if ({temp}.is_ok) {{")
        ok_c = self.alloc_cname(stmt.ok_param)
        self.env.append({stmt.ok_param: scrutinee_type.inner})
        self.cenv.append({stmt.ok_param: ok_c})
        try:
            ok_init = f"{temp}.value"
            if self._type_contains_slice(scrutinee_type.inner):
                ok_init = self._clone_call_for_type(scrutinee_type.inner, ok_init)
            lines.append(
                f"{pad}    {self.c_type(scrutinee_type.inner)} {ok_c} = {ok_init};"
            )
            lines.append(f"{pad}    (void){ok_c};")
            for inner in stmt.ok_body:
                lines.extend(self.gen_stmt(inner, indent + 1))
        finally:
            self.cenv.pop()
            self.env.pop()
        lines.append(f"{pad}}} else {{")
        err_type = self.scalar("str", stmt.expr)
        err_c = self.alloc_cname(stmt.err_param)
        self.env.append({stmt.err_param: err_type})
        self.cenv.append({stmt.err_param: err_c})
        try:
            lines.append(f"{pad}    KerbStr {err_c} = {temp}.err;")
            lines.append(f"{pad}    (void){err_c};")
            for inner in stmt.err_body:
                lines.extend(self.gen_stmt(inner, indent + 1))
        finally:
            self.cenv.pop()
            self.env.pop()
        lines.append(f"{pad}}}")
        return lines

    # Expressions

    def gen_expr(self, expr: Expr) -> str:
        if isinstance(expr, IntLit):
            return str(expr.value)
        if isinstance(expr, FloatLit):
            if math.isnan(expr.value):
                return "(0.0f / 0.0f)"
            if math.isinf(expr.value):
                return "(INFINITY)" if expr.value > 0 else "(-INFINITY)"
            return f"{expr.value!r}f"
        if isinstance(expr, BoolLit):
            return "true" if expr.value else "false"
        if isinstance(expr, StrLit):
            return f"(KerbStr){{{_c_string_literal(expr.value)}, {len(expr.value.encode('utf-8'))}}}"
        if isinstance(expr, Ident):
            return self.lookup_cname(expr.name)
        if isinstance(expr, UnaryOp):
            return f"({expr.op}({self.gen_expr(expr.operand)}))"
        if isinstance(expr, BinaryOp):
            return self.gen_binary(expr)
        if isinstance(expr, FieldAccess):
            return self._field_access_str(expr, self.gen_expr(expr.obj))
        if isinstance(expr, StructLit):
            decl = self.structs[expr.name]
            by_name = dict(expr.fields)
            vals = {
                f.name: self._slice_clone_expr(f.type, by_name[f.name], self.gen_expr(by_name[f.name]))
                for f in decl.fields
            }
            return self._struct_lit_str(expr, vals)
        if isinstance(expr, IndexExpr):
            return self._index_str(expr, self.gen_expr(expr.obj), self.gen_expr(expr.index))
        if isinstance(expr, CallExpr):
            return self.gen_call(expr)
        raise AssertionError(f"unknown expression {expr!r}")

    def _field_access_str(self, expr: FieldAccess, obj_s: str) -> str:
        obj_type = self.infer(expr.obj)
        if isinstance(obj_type, TensorType):
            rank = len(obj_type.dims)
            dim_index = {
                "dim0": 0,
                "dim1": 1,
                "dim2": 2,
                "dim3": 3,
                "rows": rank - 2,
                "cols": rank - 1,
            }[expr.field]
            return f"(({obj_s}).dims[{dim_index}])"
        if isinstance(obj_type, (SliceType, WeightsType, ToolResultType)):
            return f"(({obj_s}).{expr.field})"
        return f"(({obj_s}).{self.field_cname(expr.field)})"

    def _struct_lit_str(self, expr: StructLit, vals: dict[str, str]) -> str:
        decl = self.structs[expr.name]
        if decl.fields:
            inits = ", ".join(
                f".{self.field_cname(f.name)} = {vals[f.name]}" for f in decl.fields
            )
        else:
            inits = "._empty = 0"
        return f"(KerbStruct_{expr.name}){{ {inits} }}"

    def _index_str(self, expr: IndexExpr, obj_s: str, index_s: str) -> str:
        obj_type = self.infer(expr.obj)
        assert isinstance(obj_type, SliceType) and isinstance(obj_type.elem, ScalarType)
        return f"kerb_slice_get_{obj_type.elem.name}_unchecked({obj_s}, {index_s})"

    def _binary_str(self, expr: BinaryOp, left: str, right: str) -> str:
        if expr.op in ("==", "!="):
            left_type = self.infer(expr.left)
            if isinstance(left_type, ScalarType) and left_type.name == "str":
                self.need_str_equal = True
                call = f"kerb_gen_str_equal({left}, {right})"
                return call if expr.op == "==" else f"(!({call}))"
        return f"({left} {expr.op} {right})"

    def gen_call(self, expr: CallExpr) -> str:
        if expr.name == "str_len":
            return f"(({self.gen_expr(expr.args[0])}).len)"
        is_user = expr.name not in BUILTINS
        c_name = BUILTIN_CALLS.get(expr.name, self.c_function_name(expr.name))
        parts: list[str] = []
        seen_slice_idents: set[str] = set()
        for arg in expr.args:
            arg_c = self.gen_expr(arg)
            if is_user and isinstance(arg, FieldAccess):
                arg_c = self._slice_clone_expr(self.infer(arg), arg, arg_c)
            elif is_user and isinstance(arg, Ident):
                arg_type = self.infer(arg)
                if self._type_contains_slice(arg_type):
                    if arg.name in seen_slice_idents:
                        arg_c = self._clone_call_for_type(arg_type, arg_c)
                    else:
                        seen_slice_idents.add(arg.name)
            parts.append(arg_c)
        return f"{c_name}({', '.join(parts)})"

    def gen_binary(self, expr: BinaryOp) -> str:
        return self._binary_str(expr, self.gen_expr(expr.left), self.gen_expr(expr.right))

    # Sequenced evaluation (audit finding 1): in statement contexts, every
    # call is stored in a fresh temporary in left-to-right source order
    # before the containing statement, so GCC cannot reorder side effects.
    # Short-circuit RHS operands and while/else-if conditions stay inline
    # (C guarantees &&/|| sequencing; while conditions re-evaluate).

    def _emit_temp(self, type_: Type, inline_c: str, indent: int) -> str:
        tname = self.alloc_cname(f"__t{self.temp_counter}")
        self.temp_counter += 1
        pad = "    " * indent
        self.prelude.append(f"{pad}{self.c_type(type_)} {tname} = {inline_c};")
        return tname

    def seq_expr(self, expr: Expr, indent: int) -> str:
        if isinstance(expr, CallExpr):
            return self.seq_call(expr, indent)
        if isinstance(expr, BinaryOp):
            return self.seq_binary(expr, indent)
        if isinstance(expr, StructLit):
            decl = self.structs[expr.name]
            field_types = {f.name: f.type for f in decl.fields}
            vals: dict[str, str] = {}
            written = list(expr.fields)
            for i, (fname, fexpr) in enumerate(written):
                later = any(self._has_effect(fe) for _, fe in written[i + 1:])
                fv = self._snap(fexpr, self.seq_expr(fexpr, indent), indent, later_effect=later)
                vals[fname] = self._slice_clone_expr(field_types[fname], fexpr, fv)
            return self._struct_lit_str(expr, vals)
        if isinstance(expr, IndexExpr):
            obj_s = self._snap(
                expr.obj,
                self.seq_expr(expr.obj, indent),
                indent,
                later_effect=self._has_effect(expr.index),
            )
            return self._index_str(expr, obj_s, self.seq_expr(expr.index, indent))
        if isinstance(expr, FieldAccess):
            return self._field_access_str(expr, self.seq_expr(expr.obj, indent))
        if isinstance(expr, UnaryOp):
            return f"({expr.op}({self.seq_expr(expr.operand, indent)}))"
        return self.gen_expr(expr)

    def _is_effectful_call(self, expr: CallExpr) -> bool:
        return expr.name not in BUILTINS or expr.name in EFFECTFUL_BUILTINS

    def _has_effect(self, expr: Expr) -> bool:
        if isinstance(expr, CallExpr):
            if self._is_effectful_call(expr):
                return True
            return any(self._has_effect(a) for a in expr.args)
        if isinstance(expr, BinaryOp):
            return self._has_effect(expr.left) or self._has_effect(expr.right)
        if isinstance(expr, UnaryOp):
            return self._has_effect(expr.operand)
        if isinstance(expr, IndexExpr):
            return self._has_effect(expr.obj) or self._has_effect(expr.index)
        if isinstance(expr, FieldAccess):
            return self._has_effect(expr.obj)
        if isinstance(expr, StructLit):
            return any(self._has_effect(fe) for _, fe in expr.fields)
        return False

    def seq_binary(self, expr: BinaryOp, indent: int) -> str:
        left = self._snap(
            expr.left,
            self.seq_expr(expr.left, indent),
            indent,
            later_effect=self._has_effect(expr.right),
        )
        if expr.op in ("&&", "||"):
            right = self.gen_expr(expr.right)
        else:
            right = self.seq_expr(expr.right, indent)
        return self._binary_str(expr, left, right)

    def _snap(self, expr: Expr, s: str, indent: int, *, later_effect: bool = False) -> str:
        if not later_effect:
            return s
        if isinstance(expr, (Ident, IntLit, FloatLit, BoolLit, StrLit)):
            return s
        if isinstance(expr, CallExpr) and self._is_effectful_call(expr):
            return s
        return self._emit_temp(self.infer(expr), s, indent)

    def seq_call(self, expr: CallExpr, indent: int) -> str:
        if expr.name == "str_len":
            return f"(({self.seq_expr(expr.args[0], indent)}).len)"
        is_user = expr.name not in BUILTINS
        c_name = BUILTIN_CALLS.get(expr.name, self.c_function_name(expr.name))
        parts: list[str] = []
        seen_slice_idents: set[str] = set()
        for i, arg in enumerate(expr.args):
            later = any(self._has_effect(a) for a in expr.args[i + 1:])
            arg_c = self._snap(arg, self.seq_expr(arg, indent), indent, later_effect=later)
            if is_user and isinstance(arg, FieldAccess):
                arg_c = self._slice_clone_expr(self.infer(arg), arg, arg_c)
            elif is_user and isinstance(arg, Ident):
                arg_type = self.infer(arg)
                if self._type_contains_slice(arg_type):
                    if arg.name in seen_slice_idents:
                        arg_c = self._clone_call_for_type(arg_type, arg_c)
                    else:
                        seen_slice_idents.add(arg.name)
            parts.append(arg_c)
        inline = f"{c_name}({', '.join(parts)})"
        if self._is_effectful_call(expr):
            return self._emit_temp(self.infer(expr), inline, indent)
        return inline


def generate_c(program: Program, sandbox_policy=None) -> str:
    return CodeGen(program, sandbox_policy).generate()
