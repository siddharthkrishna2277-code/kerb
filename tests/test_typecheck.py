from pathlib import Path

import pytest

from src.parser import parse, parse_file
from src.typecheck import BUILTINS, TypeCheckError, format_type, typecheck

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


def check(source, filename="test.krb"):
    typecheck(parse(source, filename=filename))


def check_error(source, substring, filename="test.krb"):
    with pytest.raises(TypeCheckError) as excinfo:
        check(source, filename)
    assert substring in str(excinfo.value)
    assert str(excinfo.value).startswith(f"{filename}:")
    return excinfo.value


# Built-in registry


def test_builtin_registry_has_exact_names():
    assert set(BUILTINS) == {
        "weights_open", "weights_slice_f32", "weights_slice_f32_3d",
        "weights_slice_f32_4d", "weights_dequant_q4", "matmul",
        "matmul_batched_4d", "transpose_4d_last2", "scale_4d", "softmax_4d",
        "tensor_add", "relu", "softmax", "tensor_print", "tensor_print_4d",
        "str_len", "fs_read", "fs_write", "fs_append", "exec_cmd", "print",
        "path_safe", "cmd_allowed", "slice_zeros_int", "slice_zeros_f32",
        "slice_zeros_bool", "slice_zeros_str", "arg_count", "arg_at",
        "str_concat", "int_to_str", "env_get", "str_byte_at", "str_slice",
        "exec_cmd_status", "exec_argv", "argv_allowed", "getpid",
        "exec_argv_status", "fs_unlink", "fs_mkdir", "fs_mkdtemp",
        "fs_rmdir_tree", "fs_realpath", "fs_cwd", "fs_is_dir",
        "fs_is_symlink", "fs_list_dir", "fs_copy", "fs_rename",
    }


def test_builtin_registry_signatures_exact():
    expected = {
        "weights_open": (["str"], "ToolResult<Weights>"),
        "weights_slice_f32": (["Weights", "int", "int", "int"], "Tensor<f32, [rows, cols]>"),
        "weights_slice_f32_3d": (["Weights", "int", "int", "int", "int"], "Tensor<f32, [d0, d1, d2]>"),
        "weights_slice_f32_4d": (["Weights", "int", "int", "int", "int", "int"], "Tensor<f32, [b, h, t, d]>"),
        "weights_dequant_q4": (["Weights", "int", "int", "int"], "Tensor<f32, [rows, cols]>"),
        "matmul": (["Tensor<f32, [M, K]>", "Tensor<f32, [K, N]>"], "Tensor<f32, [M, N]>"),
        "matmul_batched_4d": (["Tensor<f32, [B, H, M, K]>", "Tensor<f32, [B, H, K, N]>"], "Tensor<f32, [B, H, M, N]>"),
        "transpose_4d_last2": (["Tensor<f32, [B, H, T, D]>"], "Tensor<f32, [B, H, D, T]>"),
        "scale_4d": (["Tensor<f32, [B, H, T, D]>", "f32"], "Tensor<f32, [B, H, T, D]>"),
        "softmax_4d": (["Tensor<f32, [B, H, T, S]>"], "Tensor<f32, [B, H, T, S]>"),
        "tensor_add": (["Tensor<f32, [M, N]>", "Tensor<f32, [M, N]>"], "Tensor<f32, [M, N]>"),
        "relu": (["Tensor<f32, [M, N]>"], "Tensor<f32, [M, N]>"),
        "softmax": (["Tensor<f32, [M, N]>"], "Tensor<f32, [M, N]>"),
        "tensor_print": (["Tensor<f32, [M, N]>"], "int"),
        "tensor_print_4d": (["Tensor<f32, [B, H, T, D]>"], "int"),
        "str_len": (["str"], "int"),
        "fs_read": (["str"], "ToolResult<str>"),
        "fs_write": (["str", "str"], "ToolResult<bool>"),
        "fs_append": (["str", "str"], "ToolResult<bool>"),
        "exec_cmd": (["str"], "ToolResult<str>"),
        "print": (["str"], "int"),
        "path_safe": (["str", "str"], "bool"),
        "cmd_allowed": (["str", "str"], "bool"),
        "slice_zeros_int": (["int"], "Slice<int>"),
        "slice_zeros_f32": (["int"], "Slice<f32>"),
        "slice_zeros_bool": (["int"], "Slice<bool>"),
        "slice_zeros_str": (["int"], "Slice<str>"),
        "arg_count": ([], "int"),
        "arg_at": (["int"], "str"),
        "str_concat": (["str", "str"], "str"),
        "int_to_str": (["int"], "str"),
        "env_get": (["str"], "ToolResult<str>"),
        "str_byte_at": (["str", "int"], "int"),
        "str_slice": (["str", "int", "int"], "str"),
        "exec_cmd_status": (["str"], "int"),
        "exec_argv": (["str", "Slice<str>"], "ToolResult<str>"),
        "argv_allowed": (["str", "Slice<str>", "str"], "bool"),
    }
    for name, (param_types, return_type) in expected.items():
        decl = BUILTINS[name]
        assert [format_type(p.type) for p in decl.params] == param_types, name
        assert format_type(decl.return_type) == return_type, name


def test_builtin_registry_param_names_and_contracts():
    assert [p.name for p in BUILTINS["weights_slice_f32"].params] == ["w", "offset", "rows", "cols"]
    assert [p.name for p in BUILTINS["matmul"].params] == ["a", "b"]
    assert [p.name for p in BUILTINS["fs_write"].params] == ["path", "content"]
    assert [c.kind for c in BUILTINS["matmul"].contracts] == ["requires", "ensures"]
    assert [c.kind for c in BUILTINS["weights_slice_f32"].contracts] == [
        "requires", "requires", "requires", "requires", "ensures",
    ]
    assert [c.kind for c in BUILTINS["weights_dequant_q4"].contracts] == [
        "requires", "requires", "requires", "requires", "requires", "ensures",
    ]
    assert [c.kind for c in BUILTINS["tensor_print"].contracts] == ["ensures"]
    assert BUILTINS["path_safe"].contracts == ()
    assert BUILTINS["cmd_allowed"].contracts == ()
    assert [c.kind for c in BUILTINS["str_len"].contracts] == ["ensures"]
    assert [c.kind for c in BUILTINS["print"].contracts] == ["ensures"]

    def call_names(expr):
        names = []
        if hasattr(expr, "name") and expr.__class__.__name__ == "CallExpr":
            names.append(expr.name)
        for attr in ("left", "right", "operand", "obj", "expr"):
            child = getattr(expr, attr, None)
            if child is not None and hasattr(child, "span"):
                names.extend(call_names(child))
        for arg in getattr(expr, "args", ()):
            names.extend(call_names(arg))
        return names

    for decl in BUILTINS.values():
        for clause in decl.contracts:
            assert set(call_names(clause.expr)) <= {"str_len", "arg_count"}


# Valid programs


def test_examples_pass_typecheck():
    # broken_shape.krb is a Phase 3 (Z3) shape failure; at Stage 2 its
    # scalar/dtype types are consistent, so it must pass typechecking.
    for name in ("linear_layer.krb", "broken_shape.krb", "safe_file_tool.krb"):
        typecheck(parse_file(EXAMPLES / name))


def test_valid_scalar_program_and_forward_reference():
    check(
        "fn f(x int) int { return g(x) }\n"
        "fn g(y int) int { return y * 2 }"
    )


def test_valid_annotated_and_inferred_lets():
    check("fn f() int { let a int = 1\n let b = a + 2\n return b }")


def test_valid_f32_bool_and_str_operations():
    check("fn f(x f32) f32 { return x * 2.0 - 1.5 }")
    check("fn f(x f32, y f32) bool { return x < y }")
    check("fn f(a bool, b bool) bool { return a && !b || a }")
    check('fn f(s str) bool { return s == "x" }')
    check("fn f(x int) int { return -x }")
    check("fn f(x f32) f32 { return -x }")


def test_valid_contracts_with_str_len_fields_and_result():
    check(
        "fn f(path str, x Tensor<f32, [M, K]>) int\n"
        "    requires str_len(path) > 0\n"
        "    requires x.cols > 0\n"
        "    ensures result >= x.rows\n"
        "{ return x.cols }"
    )


def test_valid_symbolic_dims_in_return_and_let_annotation():
    check(
        "fn f(n int, w Weights) Tensor<f32, [n, 2]> { return weights_slice_f32(w, 0, n, 2) }"
    )
    check(
        "fn f(y Tensor<f32, [M, N]>) int { let x Tensor<f32, [M, N]> = relu(y)\n return x.rows }"
    )
    # Direct int-parameter dimension in a let annotation:
    check(
        "fn f(n int, y Tensor<f32, [M, N]>) int { let x Tensor<f32, [n, N]> = y\n return x.cols }"
    )


def test_valid_all_tensor_builtins():
    check("fn f(w Weights) Tensor<f32, [2, 3]> { return weights_slice_f32(w, 0, 2, 3) }")
    check("fn f(w Weights) Tensor<f32, [2, 3]> { return weights_dequant_q4(w, 0, 2, 3) }")
    check(
        "fn f(a Tensor<f32, [M, K]>, b Tensor<f32, [K, N]>) Tensor<f32, [M, N]> { return matmul(a, b) }"
    )
    check(
        "fn f(a Tensor<f32, [M, N]>, b Tensor<f32, [M, N]>) Tensor<f32, [M, N]> { return tensor_add(a, b) }"
    )
    check("fn f(x Tensor<f32, [M, N]>) Tensor<f32, [M, N]> { return relu(x) }")
    check("fn f(x Tensor<f32, [M, N]>) Tensor<f32, [M, N]> { return softmax(x) }")
    # Dtype/rank are checked; exact symbolic shapes are Stage 3 (Z3):
    check(
        "fn f(a Tensor<f32, [M, K]>, b Tensor<f32, [P, Q]>) Tensor<f32, [M, Q]> { return matmul(a, b) }"
    )


def test_valid_tool_builtins_and_matched_results():
    check('fn f(path str) int { let r = weights_open(path)\n match r { ok(w) => { return w.size } err(m) => { return str_len(m) } } }')
    check('fn f(path str) int { let r = fs_read(path)\n match r { ok(s) => { return str_len(s) } err(m) => { return 0 } } }')
    check('fn f(path str) ToolResult<bool> { return fs_write(path, "x") }')
    check('fn f(cmd str) int { let r = exec_cmd(cmd)\n match r { ok(s) => { return str_len(s) } err(m) => { return str_len(m) } } }')
    check('fn f() int { print("hi")\n return 0 }')
    check('fn f() int { match fs_read("x") { ok(s) => { return str_len(s) } err(m) => { return 0 } } }')


def test_valid_toolresult_transfer_and_passthrough():
    check(
        'fn f() int { let a = fs_read("x")\n let b = a\n match b { ok(s) => { return str_len(s) } err(m) => { return 0 } } }'
    )
    check(
        'fn f() ToolResult<str> { let r = fs_read("x")\n return r }'
    )
    check(
        "fn sink(r ToolResult<str>) int { match r { ok(s) => { return str_len(s) } err(m) => { return 0 } } }\n"
        'fn f() int { return sink(fs_read("x")) }'
    )
    check(
        "fn f(r ToolResult<int>) int { match r { ok(v) => { return v } err(m) => { return 0 } } }"
    )


def test_valid_lexical_scoping_and_shadowing_in_inner_block():
    check(
        "fn f(x int) int { let y = 1\n if x > 0 { let y = 2\n return y }\n return y }"
    )
    check(
        "fn f(x int) int { let y = 1\n if x > 0 { let z = y + 1\n return z }\n return y }"
    )


def test_valid_exhaustive_if_else_and_match_returns():
    check("fn f(x int) int { if x > 0 { return 1 } else if x == 0 { return 0 } else { return -1 } }")
    check(
        "fn f() int { match fs_read(\"x\") { ok(s) => { return str_len(s) } err(m) => { return 0 } } }"
    )


def test_valid_weights_and_tensor_fields():
    check("fn f(w Weights, x Tensor<f32, [M, K]>) int { return w.size + x.rows + x.cols }")


# Scope and immutability failures


@pytest.mark.parametrize(
    "source,substring",
    [
        ("fn f() int { let x = 1\n let x = 2\n return x }", "already defined"),
        ("fn f(x int, x int) int { return x }", "duplicate parameter"),
        ("fn f(x int) int { let x = 1\n return x }", "already defined"),
        ("fn f() int { return 1 }\nfn f() int { return 2 }", "duplicate function"),
        ('fn print(msg str) int { return 0 }', "redefines a built-in"),
        ("fn f() int { if true { let y = 1 }\n return y }", "undefined identifier 'y'"),
        ("fn f() int { return y\n let y = 1 }", "undefined identifier 'y'"),
        (
            'fn f() int { match fs_read("x") { ok(v) => { return str_len(v) } err(e) => { return str_len(e) } }\n return v }',
            "undefined identifier 'v'",
        ),
        (
            'fn f() int { let r = fs_read("x")\n match r { ok(v) => { let z = v\n return 0 } err(e) => { return 1 } }\n return z }',
            "undefined identifier 'z'",
        ),
    ],
)
def test_scope_failures(source, substring):
    check_error(source, substring)


# Expression / type failures


@pytest.mark.parametrize(
    "source,substring",
    [
        ("fn f() int { return missing }", "undefined identifier 'missing'"),
        ("fn f() int { return nosuch(1) }", "call to undefined function 'nosuch'"),
        ("fn f(x int) int { return x(1) }", "call to undefined function 'x'"),
        ("fn f(x int) int { return g(x) }\nfn g(a int, b int) int { return a }", "expects 2 argument(s), got 1"),
        ("fn f(x int) int { return g(x, x) }\nfn g(a int) int { return a }", "expects 1 argument(s), got 2"),
        ('fn f() int { return "s" }', "return type mismatch"),
        ("fn f() int { return 1.5 }", "expected int, got f32"),
        ("fn f() f32 { return 1 }", "expected f32, got int"),
        ("fn f() int { let x str = 1\n return 0 }", "type mismatch for 'x'"),
        ("fn f() int { return 1 + 2.0 }", "matching int or f32 operands"),
        ("fn f() f32 { return 1 + 2.0 }", "matching int or f32 operands"),
        ("fn f(x f32) f32 { return x % 2.0 }", "int operands"),
        ("fn f(a bool) bool { return a && 1 }", "bool operands"),
        ("fn f(a bool) bool { return a || \"s\" }", "bool operands"),
        ("fn f() bool { return !1 }", "operator '!' requires bool"),
        ("fn f() bool { return -true }", "operator '-' requires int or f32"),
        ('fn f() bool { return 1 < "s" }', "matching int or f32 operands"),
        ("fn f() bool { return true < false }", "matching int or f32 operands"),
        ("fn f() bool { return 1 == true }", "matching scalar operands"),
        ("fn f(a Tensor<f32, [M, N]>, b Tensor<f32, [M, N]>) bool { return a == b }", "matching scalar operands"),
        ("fn f(x int) int { return x.rows }", "field '.rows' is not defined on int"),
        ("fn f(w Weights) int { return w.rows }", "field '.rows' is not defined on Weights"),
        ("fn f(x Tensor<f32, [M, N]>) int { return x.size }", "field '.size' is not defined on Tensor<f32, [M, N]>"),
        ("fn f(s str) int { return s.size }", "field '.size' is not defined on str"),
        ('fn f() int { if 1 { return 1 }\n return 0 }', "'if' condition must be bool"),
        ('fn f() int { if "x" { return 1 }\n return 0 }', "'if' condition must be bool"),
        ("fn f(x int) int { match x { ok(v) => { return v } err(e) => { return 0 } } }", "'match' requires a ToolResult"),
        ("fn f(x Tensor<f32, [M, N]>) int { match x { ok(v) => { return 0 } err(e) => { return 0 } } }", "'match' requires a ToolResult"),
        ("fn f(a Tensor<i8, [M, N]>) Tensor<f32, [M, N]> { return relu(a) }", "argument type mismatch in call to 'relu'"),
        ("fn f(a Tensor<q4, [M, N]>) Tensor<f32, [M, N]> { return softmax(a) }", "argument type mismatch in call to 'softmax'"),
        ("fn f(w Weights) int { return str_len(w) }", "argument type mismatch in call to 'str_len'"),
        ("fn f(x int) int { return fs_read(x) }", "argument type mismatch in call to 'fs_read'"),
        ("fn f() ToolResult<bool> { return fs_read(\"x\") }", "return type mismatch"),
        ("fn f() int { let x Tensor<f32, [1, 2]> = 1\n return 0 }", "type mismatch for 'x'"),
    ],
)
def test_type_mismatch_failures(source, substring):
    check_error(source, substring)


def test_err_binder_is_str_and_ok_binder_has_inner_type():
    check_error(
        'fn f() int { match fs_read("x") { ok(s) => { return s + 1 } err(e) => { return 0 } } }',
        "operator '+' requires matching int or f32 operands",
    )
    check_error(
        'fn f() int { match fs_read("x") { ok(s) => { return 0 } err(e) => { return e + 1 } } }',
        "matching int or f32 operands",
    )


# Tensor type / dimension failures


@pytest.mark.parametrize(
    "source,substring",
    [
        ("fn f(x Tensor<f32, [M]>) int { return 0 }", "must have 2, 3, or 4 dimensions"),
        ("fn f(x Tensor<f32, [A, B, C, D, E]>) int { return 0 }", "must have 2, 3, or 4 dimensions"),
        ("fn f(x Tensor<f32, [M, N]>) int { return x.dim2 }", "field '.dim2' is not defined"),
        ("fn f(x Tensor<f32, [A, B, C]>) int { return x.dim3 }", "field '.dim3' is not defined"),
        ("fn f(x Tensor<f32, [0, N]>) int { return 0 }", "must be positive"),
        ("fn f() Tensor<f32, [Z, N]> { return g() }\nfn g() Tensor<f32, [1, 1]> { return relu(g2()) }\nfn g2() Tensor<f32, [1, 1]> { return relu(g) }", "unbound Tensor dimension 'Z'"),
        ("fn f(s str) Tensor<f32, [s, N]> { return g() }\nfn g() Tensor<f32, [1, 1]> { return g() }", "Tensor dimension 's' must be an int"),
        ("fn f(y Tensor<f32, [M, N]>) int { let x Tensor<f32, [Q, N]> = relu(y)\n return 0 }", "unbound Tensor dimension 'Q'"),
        ("fn f(s str) int { let x Tensor<f32, [s, N]> = g()\n return 0 }\nfn g() Tensor<f32, [1, 1]> { return g() }", "Tensor dimension 's' must be an int"),
    ],
)
def test_tensor_dimension_failures(source, substring):
    check_error(source, substring)


# Contract failures


@pytest.mark.parametrize(
    "call",
    [
        'fs_read(path)',
        'fs_write(path, path)',
        'exec_cmd(path)',
        'print(path)',
        'weights_open(path)',
        'relu(x)',
        'g(x)',
    ],
)
def test_impure_contract_calls_rejected(call):
    prefix = "fn g(v int) int { return v }\n" if call.startswith("g(") else ""
    if call == "relu(x)":
        source = (
            "fn f(path str, x Tensor<f32, [M, N]>) int\n"
            f"    requires {call}.rows > 0\n"
            "{ return 0 }"
        )
    elif call.startswith("g("):
        source = prefix + "fn f(x int) int\n    requires g(x) > 0\n{ return 0 }"
    elif call == "fs_write(path, path)":
        source = f"fn f(path str) int\n    requires {call} == 0\n{{ return 0 }}"
    elif call in ("fs_read(path)", "weights_open(path)", "exec_cmd(path)"):
        source = f"fn f(path str) int\n    requires {call}.rows > 0\n{{ return 0 }}"
    else:
        source = f"fn f(path str) int\n    requires {call} == 0\n{{ return 0 }}"
    check_error(source, "impure call")


def test_impure_contract_nested_and_in_ensures():
    check_error(
        'fn f(path str) int\n    requires str_len(path) > 0 && exec_cmd(path).size > 0\n{ return 0 }',
        "impure call 'exec_cmd'",
    )
    check_error(
        'fn f(path str) int\n    ensures print(path) == 0\n{ return 0 }',
        "impure call 'print' in 'ensures' contract",
    )


def test_contract_type_and_result_failures():
    check_error("fn f(x int) int\n    requires x\n{ return x }", "'requires' clause must have type bool")
    check_error("fn f(x int) int\n    ensures result + 1\n{ return x }", "'ensures' clause must have type bool")
    check_error("fn f(x int) int\n    requires result > 0\n{ return x }", "'result' is only available in 'ensures'")
    check_error("fn f(x int) int { return result }", "'result' is only available in 'ensures'")
    check_error(
        "fn f(x int) int\n    ensures result.rows == x\n{ return x }",
        "field '.rows' is not defined on int",
    )
    check_error(
        "fn f(x int) int\n    requires y > 0\n{ return x }",
        "undefined identifier 'y'",
    )
    check_error(
        "fn f(x int) int\n    requires str_len(x) > 0\n{ return x }",
        "argument type mismatch in call to 'str_len'",
    )


def test_impure_contract_error_position_exact():
    message = check_error(
        'fn f(path str) int\n    requires print(path) == 0\n{ return 0 }',
        "impure call 'print'",
        filename="bad.krb",
    )
    assert str(message).startswith("bad.krb:2:14: error:")


# Unhandled ToolResult failures


@pytest.mark.parametrize(
    "source,substring",
    [
        ('fn f() int { fs_read("x")\n return 0 }', "unhandled ToolResult<str>"),
        ('fn f() int { let r = fs_read("x")\n return 0 }', "unhandled ToolResult<str> value 'r'"),
        ('fn f() int { let r = fs_read("x")\n r\n return 0 }', "unhandled ToolResult<str>"),
        ('fn f(r ToolResult<int>) int { return 0 }', "unhandled ToolResult<int> value 'r'"),
        ('fn f() int { if true { let r = fs_read("x") }\n return 0 }', "unhandled ToolResult<str> value 'r'"),
        ('fn f() int { let r = fs_read("x")\n if r { return 1 }\n return 0 }', "'if' condition must be bool, got ToolResult<str>"),
        ('fn f() int { print(fs_read("x"))\n return 0 }', "argument type mismatch in call to 'print'"),
        ('fn f(r ToolResult<int>) int { return r.rows }', "field '.rows' is not defined on ToolResult<int>"),
    ],
)
def test_unhandled_toolresult_failures(source, substring):
    check_error(source, substring)


# Exhaustive return failures


@pytest.mark.parametrize(
    "source",
    [
        "fn f() int { }",
        "fn f() int { let x = 1 }",
        "fn f(x int) int { if x > 0 { return 1 } }",
        "fn f(x int) int { if x > 0 { return 1 } else { let y = 2 } }",
        "fn f(x int) int { if x > 0 { let y = 1 } else { return 0 } }",
        'fn f() int { match fs_read("x") { ok(s) => { return str_len(s) } err(e) => { let y = 1 } } }',
        'fn f() int { match fs_read("x") { ok(s) => { let y = 1 } err(e) => { return 0 } } }',
        "fn f(x int) int { if x > 0 { if x > 1 { return 2 } else { return 1 } } }",
    ],
)
def test_missing_return_path_failures(source):
    check_error(source, "may finish without returning")


def test_error_format_includes_file_line_col():
    message = check_error(
        "fn f() int {\n    return missing\n}",
        "undefined identifier 'missing'",
        filename="pos.krb",
    )
    assert str(message).startswith("pos.krb:2:12: error:")
    assert message.span.line == 2
    assert message.span.col == 12


# Sandbox predicates (v1.1)


def test_sandbox_predicates_valid_in_contracts_and_conditions():
    check(
        "fn f(root str, target str) int\n"
        "    requires path_safe(root, target)\n"
        "    ensures result == 0\n"
        "{ if path_safe(root, target) { return 0 } else { return 1 } }"
    )
    check(
        "fn f(prefix str, cmd str) bool\n"
        "    requires cmd_allowed(prefix, cmd)\n"
        "{ return cmd_allowed(prefix, cmd) }"
    )
    check("fn f(a str, b str) bool { return path_safe(a, b) && cmd_allowed(a, b) }")


def test_sandbox_predicate_argument_types_enforced():
    check_error("fn f(a int, b str) bool { return path_safe(a, b) }", "argument type mismatch in call to 'path_safe'")
    check_error("fn f(a str) bool { return cmd_allowed(a) }", "expects 2 argument(s), got 1")
    check_error("fn f(a str, b str) int { return path_safe(a, b) }", "return type mismatch")


# Mutability & verified while loops (v1.2)


def test_mut_reassignment_and_while_valid():
    check(
        "fn f(n int) int {\n"
        "    let mut i = 0\n"
        "    while i < n\n"
        "        invariant i >= 0\n"
        "        decreases n - i\n"
        "    {\n"
        "        i = i + 1\n"
        "    }\n"
        "    return i\n"
        "}"
    )


def test_immutable_reassignment_rejected_at_stage2():
    check_error(
        "fn f() int { let x = 1\n x = 2\n return x }",
        "cannot assign to immutable variable 'x'",
    )
    check_error(
        "fn f(x int) int { x = 2\n return x }",
        "cannot assign to immutable variable 'x'",
    )


def test_assign_type_mismatch_and_undefined_rejected():
    check_error(
        "fn f() int { let mut x = 1\n x = true\n return x }",
        "type mismatch in assignment to 'x'",
    )
    check_error(
        "fn f() int { y = 1\n return 0 }",
        "undefined identifier 'y'",
    )


def test_while_clause_types_and_purity_enforced():
    check_error(
        "fn f() int { while 1 invariant true decreases 0 { return 0 } return 0 }",
        "'while' condition must be bool",
    )
    check_error(
        "fn f() int { while false invariant 1 decreases 0 { return 0 } return 0 }",
        "'invariant' clause must have type bool",
    )
    check_error(
        "fn f() int { while false invariant true decreases true { return 0 } return 0 }",
        "'decreases' clause must have type int",
    )
    check_error(
        "fn f() int { while false invariant print(\"x\") == 0 decreases 0 { return 0 } return 0 }",
        "impure call 'print' in 'invariant' contract",
    )
    check_error(
        "fn f() int { while false invariant true decreases print(\"x\") { return 0 } return 0 }",
        "impure call 'print' in 'decreases' contract",
    )


def test_while_does_not_satisfy_exhaustive_return():
    check_error(
        "fn f(n int) int {\n"
        "    while n > 0 invariant n >= 0 decreases n { return 0 }\n"
        "}",
        "may finish without returning a value",
    )


# Structs & verified slices (v1.3)


def test_struct_and_slice_typecheck_and_contracts_valid():
    check(
        "struct Box {\n"
        "    count int\n"
        "    buf Slice<int>\n"
        "}\n"
        "fn f(b Box) int\n"
        "    requires b.count >= 0 && b.buf.len >= 0\n"
        "    ensures result >= 0\n"
        "{\n"
        "    let mut m = Box { count: b.count, buf: slice_zeros_int(2) }\n"
        "    m.count = m.count + 1\n"
        "    m.buf[0] = 5\n"
        "    return m.count\n"
        "}"
    )


def test_struct_and_slice_errors_rejected_at_stage2():
    check_error("fn f(x int) int { return x.weight }", "field '.weight' is not defined on int")
    check_error("struct A { a A }\nfn f() int { return 0 }", "cyclic struct definition")
    check_error(
        "struct P { x int }\nfn f() P { return P { x: 1, y: 2 } }",
        "struct 'P' has no field 'y'",
    )
    check_error(
        "struct P { x int, y int }\nfn f() P { return P { x: 1 } }",
        "missing field 'y' in 'P' literal",
    )
    check_error(
        "fn f(s Slice<Weights>) int { return s.len }",
        "Slice<T> only supports int, f32, bool, or str",
    )
    check_error(
        "fn f(s Slice<int>) int requires s[0] == 0 { return 0 }",
        "slice indexing is not permitted in 'requires' contract",
    )


def test_immutable_field_and_slice_mutation_rejected_at_stage2():
    check_error(
        "struct P { x int }\nfn f() int { let p = P { x: 1 }\n p.x = 2\n return p.x }",
        "cannot assign to field of immutable variable 'p'",
    )
    check_error(
        "struct P { x int }\nfn f(p P) int { p.x = 2\n return p.x }",
        "cannot assign to field of immutable variable 'p'",
    )
    check_error(
        "fn f() int { let s = slice_zeros_int(2)\n s[0] = 1\n return s[0] }",
        "cannot assign to element of immutable slice 's'",
    )
    check_error(
        "struct B { s Slice<int> }\nfn f() int { let b = B { s: slice_zeros_int(2) }\n b.s[0] = 1\n return 0 }",
        "cannot assign to slice element of immutable variable 'b'",
    )


# Everyday stdlib & arg_count purity (v1.4)


def test_arg_count_pure_and_stdlib_types_enforced():
    check(
        "fn get_opt(i int) str requires i >= 0 && i < arg_count() {\n"
        "    return arg_at(i)\n"
        "}"
    )
    check(
        "fn fmt(n int, tag str) str {\n"
        "    return str_concat(tag, int_to_str(n))\n"
        "}"
    )
    check_error(
        "fn f() int requires str_len(arg_at(0)) >= 0 { return 0 }",
        "impure call 'arg_at' in 'requires' contract",
    )
    check_error(
        "fn f() int { let r = env_get(\"HOME\")\n return 0 }",
        "unhandled ToolResult<str>",
    )


# 3D/4D batched tensors (v1.5)


def test_3d_and_4d_tensor_dims_and_rank_checks():
    check(
        "fn dims_check(\n"
        "    t3 Tensor<f32, [D0, D1, D2]>,\n"
        "    t4 Tensor<f32, [B, H, T, D]>\n"
        ") int\n"
        "    requires t3.dim0 > 0 && t3.dim2 == t4.dim3\n"
        "    requires t4.rows == t4.dim2 && t4.cols == t4.dim3\n"
        "{\n"
        "    return t3.dim1 + t4.dim0 + t4.dim1\n"
        "}"
    )
    check(
        "fn attn_ops(q Tensor<f32, [B, H, T, D]>, k Tensor<f32, [B, H, T, D]>) Tensor<f32, [B, H, T, T]> {\n"
        "    let kt = transpose_4d_last2(k)\n"
        "    return softmax_4d(scale_4d(matmul_batched_4d(q, kt), 0.25))\n"
        "}"
    )
    check_error(
        "fn bad_3d_to_4d(x Tensor<f32, [A, B, C]>) int { return tensor_print_4d(x) }",
        "argument type mismatch in call to 'tensor_print_4d'",
    )


# Self-hosting compiler primitives (v1.6)


def test_v16_slice_str_and_pure_compiler_primitives():
    check(
        "fn slice_one(s str, i int) str\n"
        "    requires i >= 0 && i < str_len(s)\n"
        "    requires str_byte_at(s, i) >= 0\n"
        "    ensures  str_len(result) == 1\n"
        "{\n"
        "    let mut arr = slice_zeros_str(2)\n"
        "    arr[0] = str_slice(s, i, i + 1)\n"
        "    return arr[0]\n"
        "}"
    )
    check_error(
        "fn impure_exec() int requires exec_cmd_status(\"true\") == 0 { return 0 }",
        "impure call 'exec_cmd_status' in 'requires' contract",
    )
