from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from src.ast_nodes import (
    AssignStmt,
    BinaryOp,
    BoolLit,
    CallExpr,
    ExprStmt,
    FieldAccess,
    FieldAssignStmt,
    FloatLit,
    Ident,
    IfStmt,
    ImportDecl,
    IndexAssignStmt,
    IndexExpr,
    IntLit,
    LetStmt,
    MatchStmt,
    ReturnStmt,
    ScalarType,
    SliceType,
    StrLit,
    StructDecl,
    StructLit,
    StructType,
    TensorType,
    ToolResultType,
    UnaryOp,
    WeightsType,
    WhileStmt,
)
from src.lexer import LexError, tokenize
from src.parser import ParseError, parse, parse_file

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


def kinds_values(source, filename="<test>"):
    return [(token.kind, token.value) for token in tokenize(source, filename)]


def first_function(source, filename="<test>"):
    program = parse(source, filename)
    assert len(program.functions) == 1
    return program.functions[0]


def returned_expr(source):
    function = first_function(source)
    stmt = function.body[-1]
    assert isinstance(stmt, ReturnStmt)
    return stmt.expr


# Lexer


def test_lexer_keywords_and_identifiers():
    assert kinds_values("fn let if else return requires ensures result match ok err")[:11] == [
        ("FN", "fn"),
        ("LET", "let"),
        ("IF", "if"),
        ("ELSE", "else"),
        ("RETURN", "return"),
        ("REQUIRES", "requires"),
        ("ENSURES", "ensures"),
        ("RESULT", "result"),
        ("MATCH", "match"),
        ("OK", "ok"),
        ("ERR", "err"),
    ]
    assert kinds_values("fnord _x Tensor Weights ToolResult int f32 bool str true false i8 q4") == [
        ("IDENT", "fnord"),
        ("IDENT", "_x"),
        ("TENSOR", "Tensor"),
        ("WEIGHTS", "Weights"),
        ("TOOL_RESULT", "ToolResult"),
        ("INT", "int"),
        ("F32", "f32"),
        ("BOOL", "bool"),
        ("STR", "str"),
        ("TRUE", "true"),
        ("FALSE", "false"),
        ("IDENT", "i8"),
        ("IDENT", "q4"),
        ("EOF", ""),
    ]


def test_lexer_all_operators_and_delimiters():
    source = "== != <= >= && || => ( ) { } [ ] , < > = + - * / % ! ."
    expected = [
        "==", "!=", "<=", ">=", "&&", "||", "=>", "(", ")", "{", "}",
        "[", "]", ",", "<", ">", "=", "+", "-", "*", "/", "%", "!", ".",
    ]
    tokens = tokenize(source)
    assert [token.kind for token in tokens[:-1]] == expected
    assert [token.value for token in tokens[:-1]] == expected


def test_lexer_literals_and_string_escapes():
    tokens = tokenize(r'42 3.5 "a\nb\t\"q\"\\" true false')
    assert [(t.kind, t.value) for t in tokens[:-1]] == [
        ("INT_LIT", "42"),
        ("FLOAT_LIT", "3.5"),
        ("STR_LIT", 'a\nb\t"q"\\'),
        ("TRUE", "true"),
        ("FALSE", "false"),
    ]


def test_lexer_comments_are_skipped_and_positions_tracked():
    tokens = tokenize("// heading\nfn   f() int {\n    // inner\n    return 0\n}\n// trailing")
    by_value = {t.value: t for t in tokens if t.value not in ("",)}
    assert (by_value["fn"].span.line, by_value["fn"].span.col) == (2, 1)
    assert (by_value["return"].span.line, by_value["return"].span.col) == (4, 5)
    assert (by_value["0"].span.line, by_value["0"].span.col) == (4, 12)
    assert tokens[-1].kind == "EOF"
    assert tokens[-1].span.line == 6


def test_lexer_eof_span_for_empty_source():
    tokens = tokenize("")
    assert len(tokens) == 1
    assert tokens[0].kind == "EOF"
    assert (tokens[0].span.file, tokens[0].span.line, tokens[0].span.col) == ("<input>", 1, 1)


def test_lexer_float_requires_digit_after_dot():
    assert [(t.kind, t.value) for t in tokenize("1.5 x.cols")[:-1]] == [
        ("FLOAT_LIT", "1.5"),
        ("IDENT", "x"),
        (".", "."),
        ("IDENT", "cols"),
    ]


@pytest.mark.parametrize(
    "source",
    [
        '"unterminated',
        '"bad\\xescape"',
        '"newline\ninside"',
        "@",
        "a & b",
        "a | b",
        "# comment",
    ],
)
def test_lexer_rejects_invalid_input(source):
    with pytest.raises(LexError) as excinfo:
        tokenize(source, filename="bad.kerb")
    assert "bad.kerb:" in str(excinfo.value)


def test_lexer_error_reports_exact_position():
    with pytest.raises(LexError) as excinfo:
        tokenize("fn f() int {\n  @\n}", filename="pos.kerb")
    assert str(excinfo.value).startswith("pos.kerb:2:3: error:")
    assert excinfo.value.span.line == 2
    assert excinfo.value.span.col == 3


# Parser: literals, precedence, postfix


def test_parser_literals_and_negative_via_unary():
    expr = returned_expr("fn f() int { return -42 }")
    assert isinstance(expr, UnaryOp)
    assert expr.op == "-"
    assert isinstance(expr.operand, IntLit)
    assert expr.operand.value == 42

    assert returned_expr("fn f() f32 { return 1.5 }").value == 1.5
    assert isinstance(returned_expr("fn f() f32 { return 1.5 }"), FloatLit)
    assert returned_expr("fn f() bool { return true }").value is True
    assert isinstance(returned_expr("fn f() bool { return false }"), BoolLit)
    assert returned_expr('fn f() str { return "hi" }').value == "hi"
    assert isinstance(returned_expr('fn f() str { return "hi" }'), StrLit)


def test_parser_precedence_multiplicative_over_additive():
    expr = returned_expr("fn f() int { return 1 + 2 * 3 }")
    assert isinstance(expr, BinaryOp) and expr.op == "+"
    assert expr.left.value == 1
    assert isinstance(expr.right, BinaryOp) and expr.right.op == "*"
    assert expr.right.left.value == 2
    assert expr.right.right.value == 3


def test_parser_precedence_relational_over_equality_and_logic_levels():
    expr = returned_expr("fn f(a int, b int, c int, d int) bool { return a < b == c <= d }")
    assert expr.op == "=="
    assert expr.left.op == "<"
    assert expr.right.op == "<="

    expr = returned_expr("fn f(a bool, b bool, c bool) bool { return a || b && c }")
    assert expr.op == "||"
    assert expr.left.name == "a"
    assert expr.right.op == "&&"

    expr = returned_expr("fn f(a bool, b bool, c bool) bool { return a && b || c }")
    assert expr.op == "||"
    assert expr.left.op == "&&"
    assert expr.right.name == "c"


def test_parser_binary_operators_are_left_associative():
    expr = returned_expr("fn f() int { return 10 - 3 - 2 }")
    assert expr.op == "-"
    assert isinstance(expr.left, BinaryOp) and expr.left.op == "-"
    assert expr.right.value == 2
    assert expr.left.left.value == 10
    assert expr.left.right.value == 3

    expr = returned_expr("fn f() int { return 20 / 5 / 2 }")
    assert expr.op == "/"
    assert isinstance(expr.left, BinaryOp) and expr.left.op == "/"


def test_parser_unary_binds_tighter_than_multiplicative():
    expr = returned_expr("fn f(x int, y int) int { return -x * y }")
    assert expr.op == "*"
    assert isinstance(expr.left, UnaryOp) and expr.left.op == "-"
    assert expr.left.operand.name == "x"
    assert expr.right.name == "y"

    expr = returned_expr("fn f(a bool, b bool) bool { return !a && b }")
    assert expr.op == "&&"
    assert isinstance(expr.left, UnaryOp) and expr.left.op == "!"


def test_parser_grouping_overrides_precedence():
    expr = returned_expr("fn f() int { return (1 + 2) * 3 }")
    assert expr.op == "*"
    assert isinstance(expr.left, BinaryOp) and expr.left.op == "+"
    assert expr.right.value == 3


def test_parser_postfix_field_access_and_calls():
    expr = returned_expr("fn f(x Tensor<f32, [M, K]>) int { return x.cols * 4 }")
    assert expr.op == "*"
    assert isinstance(expr.left, FieldAccess)
    assert expr.left.field == "cols"
    assert expr.left.obj.name == "x"
    assert expr.right.value == 4

    expr = returned_expr("fn f(x Tensor<f32, [M, K]>) Tensor<f32, [M, K]> { return relu(x) }")
    assert isinstance(expr, CallExpr)
    assert expr.name == "relu"
    assert expr.args[0].name == "x"

    expr = returned_expr("fn f(x Tensor<f32, [M, K]>) int { return relu(x).rows }")
    assert isinstance(expr, FieldAccess) and expr.field == "rows"
    assert isinstance(expr.obj, CallExpr) and expr.obj.name == "relu"

    expr = returned_expr("fn f(w Weights) int { return w.size }")
    assert isinstance(expr, FieldAccess) and expr.field == "size"
    assert expr.obj.name == "w"


def test_parser_call_arguments_and_zero_arg_call():
    expr = returned_expr("fn f() int { return g(1, x + 2) }")
    assert expr.name == "g"
    assert [type(arg).__name__ for arg in expr.args] == ["IntLit", "BinaryOp"]

    expr = returned_expr("fn f() int { return g() }")
    assert expr.args == ()


def test_parser_int64_literal_bounds():
    assert returned_expr("fn f() int { return 9223372036854775807 }").value == 2**63 - 1
    for source in (
        "fn f() int { return 9223372036854775808 }",
        "fn f() int { return -9223372036854775808 }",
        "fn f() int { return 99999999999999999999999 }",
    ):
        with pytest.raises(ParseError) as excinfo:
            parse(source, filename="bounds.kerb")
        assert "out of range" in str(excinfo.value)
        assert str(excinfo.value).startswith("bounds.kerb:")


# Parser: declarations, types, contracts


def test_parser_function_params_return_type_and_spans():
    function = first_function(
        "fn add(a int, b int) int\n    requires a >= 0\n    ensures result >= a\n{\n    return a + b\n}\n",
        filename="add.kerb",
    )
    assert function.name == "add"
    assert [p.name for p in function.params] == ["a", "b"]
    assert all(isinstance(p.type, ScalarType) and p.type.name == "int" for p in function.params)
    assert isinstance(function.return_type, ScalarType)
    assert function.return_type.name == "int"
    assert function.span.file == "add.kerb"
    assert (function.span.line, function.span.col) == (1, 1)
    assert function.params[1].span.col == 15
    assert [c.kind for c in function.contracts] == ["requires", "ensures"]
    assert function.contracts[1].expr.left.name == "result"


def test_parser_all_scalar_and_weights_types():
    function = first_function(
        "fn f(a int, b f32, c bool, d str, e Weights) Weights { return e }"
    )
    assert [p.type.name for p in function.params[:4]] == ["int", "f32", "bool", "str"]
    assert isinstance(function.params[4].type, WeightsType)
    assert isinstance(function.return_type, WeightsType)


def test_parser_symbolic_and_literal_tensor_dims():
    function = first_function(
        "fn f(x Tensor<f32, [M, K]>, y Tensor<i8, [3, N]>, z Tensor<q4, [rows, 8]>) int { return 0 }"
    )
    tensor = function.params[0].type
    assert isinstance(tensor, TensorType)
    assert tensor.dtype == "f32"
    assert [dim.name for dim in tensor.dims] == ["M", "K"]
    assert all(isinstance(dim, Ident) for dim in tensor.dims)

    literal = function.params[1].type
    assert literal.dtype == "i8"
    assert isinstance(literal.dims[0], IntLit) and literal.dims[0].value == 3
    assert isinstance(literal.dims[1], Ident) and literal.dims[1].name == "N"

    q4 = function.params[2].type
    assert q4.dtype == "q4"
    assert q4.dims[0].name == "rows"
    assert q4.dims[1].value == 8


def test_parser_tool_result_types_nested():
    function = first_function("fn f() ToolResult<bool> { return g() }")
    assert isinstance(function.return_type, ToolResultType)
    assert isinstance(function.return_type.inner, ScalarType)
    assert function.return_type.inner.name == "bool"

    function = first_function("fn f(r ToolResult<Tensor<f32, [M, N]>>) int { return 0 }")
    result = function.params[0].type
    assert isinstance(result, ToolResultType)
    assert isinstance(result.inner, TensorType)
    assert [dim.name for dim in result.inner.dims] == ["M", "N"]


def test_parser_contracts_with_calls_fields_and_result():
    function = first_function(
        "fn f(path str, x Tensor<f32, [M, K]>) int\n"
        "    requires str_len(path) > 0\n"
        "    ensures result == x.rows && result == x.cols\n"
        "{ return 0 }"
    )
    assert [c.kind for c in function.contracts] == ["requires", "ensures"]
    call = function.contracts[0].expr.left
    assert isinstance(call, CallExpr) and call.name == "str_len"
    assert call.args[0].name == "path"
    ensures = function.contracts[1].expr
    assert ensures.op == "&&"
    assert ensures.left.op == "=="
    assert ensures.left.left.name == "result"
    assert isinstance(ensures.left.right, FieldAccess)
    assert ensures.left.right.obj.name == "x" and ensures.left.right.field == "rows"


def test_parser_empty_and_comment_only_programs():
    assert parse("").functions == ()
    assert parse("// only a comment\n").functions == ()
    program = parse("fn f() int { return 0 } fn g() int { return 1 }")
    assert [fn.name for fn in program.functions] == ["f", "g"]


# Parser: statements


def test_parser_let_with_and_without_type_annotation():
    function = first_function(
        "fn f() int { let a = 1\n let b int = 2\n let c Tensor<f32, [M, N]> = g()\n return a }"
    )
    lets = function.body[:3]
    assert all(isinstance(stmt, LetStmt) for stmt in lets)
    assert lets[0].name == "a" and lets[0].type is None and lets[0].value.value == 1
    assert isinstance(lets[1].type, ScalarType) and lets[1].type.name == "int"
    assert isinstance(lets[2].type, TensorType)


def test_parser_expr_statement():
    function = first_function('fn f() int { print("hi")\n return 0 }')
    stmt = function.body[0]
    assert isinstance(stmt, ExprStmt)
    assert isinstance(stmt.expr, CallExpr) and stmt.expr.name == "print"
    assert stmt.expr.args[0].value == "hi"


def test_parser_nested_if_else_if_else():
    function = first_function(
        "fn f(x int) int {\n"
        "    if x > 2 {\n"
        "        if x > 10 {\n"
        "            return 3\n"
        "        } else {\n"
        "            return 2\n"
        "        }\n"
        "    } else if x > 0 {\n"
        "        return 1\n"
        "    } else {\n"
        "        return 0\n"
        "    }\n"
        "}"
    )
    outer = function.body[0]
    assert isinstance(outer, IfStmt)
    assert outer.cond.op == ">"
    inner = outer.then_body[0]
    assert isinstance(inner, IfStmt)
    assert isinstance(inner.else_body, tuple)
    assert isinstance(inner.else_body[0], ReturnStmt)
    assert isinstance(outer.else_body, IfStmt)
    assert outer.else_body.cond.left.name == "x"
    assert isinstance(outer.else_body.else_body, tuple)
    assert outer.else_body.else_body[0].expr.value == 0


def test_parser_if_without_else():
    function = first_function("fn f(x int) int { if x > 0 { return 1 }\n return 0 }")
    stmt = function.body[0]
    assert isinstance(stmt, IfStmt)
    assert stmt.else_body is None


def test_parser_match_ok_err_arms():
    function = first_function(
        "fn f() int {\n"
        "    let res = g()\n"
        "    match res {\n"
        "        ok(value) => {\n"
        '            print("done")\n'
        "            return value\n"
        "        }\n"
        "        err(message) => {\n"
        "            return 1\n"
        "        }\n"
        "    }\n"
        "}"
    )
    match_stmt = function.body[1]
    assert isinstance(match_stmt, MatchStmt)
    assert match_stmt.expr.name == "res"
    assert match_stmt.ok_param == "value"
    assert match_stmt.err_param == "message"
    assert isinstance(match_stmt.ok_body[0], ExprStmt)
    assert isinstance(match_stmt.ok_body[1], ReturnStmt)
    assert match_stmt.ok_body[1].expr.name == "value"
    assert match_stmt.err_body[0].expr.value == 1


# Reference examples (Phase 1 gate)


@pytest.mark.parametrize(
    "path,expected_functions",
    [
        ("linear_layer.kerb", ["linear_relu"]),
        ("broken_shape.kerb", ["broken_linear"]),
        ("safe_file_tool.kerb", ["write_generated_code", "main"]),
    ],
)
def test_reference_examples_parse(path, expected_functions):
    program = parse_file(EXAMPLES / path)
    assert [fn.name for fn in program.functions] == expected_functions
    for function in program.functions:
        assert function.span.file.endswith(path)
        assert function.body


def test_linear_layer_example_structure():
    program = parse_file(EXAMPLES / "linear_layer.kerb")
    function = program.functions[0]
    assert [p.name for p in function.params] == ["x", "w", "offset", "out_dim"]
    assert isinstance(function.params[0].type, TensorType)
    assert isinstance(function.params[1].type, WeightsType)
    assert isinstance(function.return_type, TensorType)
    assert [dim.name for dim in function.return_type.dims] == ["M", "out_dim"]
    assert [c.kind for c in function.contracts] == [
        "requires", "requires", "requires", "ensures",
    ]
    assert isinstance(function.body[0], LetStmt)
    assert function.body[0].name == "w_mat"
    call = function.body[0].value
    assert isinstance(call, CallExpr) and call.name == "weights_slice_f32"
    assert isinstance(function.body[1].value, CallExpr)
    assert function.body[1].value.name == "matmul"
    ret = function.body[2]
    assert isinstance(ret, ReturnStmt)
    assert isinstance(ret.expr, CallExpr) and ret.expr.name == "relu"


def test_safe_file_tool_example_structure():
    program = parse_file(EXAMPLES / "safe_file_tool.kerb")
    writer, main = program.functions
    assert isinstance(writer.return_type, ToolResultType)
    assert [c.kind for c in writer.contracts] == ["requires", "requires", "requires"]

    match_stmt = main.body[1]
    assert isinstance(match_stmt, MatchStmt)
    assert match_stmt.ok_param == "saved"
    assert match_stmt.err_param == "msg"
    assert match_stmt.ok_body[-1].expr.value == 0
    assert match_stmt.err_body[-1].expr.value == 1


# AST properties


def test_ast_nodes_are_immutable():
    function = first_function("fn f() int { return 0 }")
    with pytest.raises(FrozenInstanceError):
        function.name = "other"
    with pytest.raises(FrozenInstanceError):
        function.span.line = 99


def test_ast_node_types_are_tuples_for_collections():
    program = parse("fn f(a int) int { return a }")
    function = program.functions[0]
    assert isinstance(program.functions, tuple)
    assert isinstance(function.params, tuple)
    assert isinstance(function.contracts, tuple)
    assert isinstance(function.body, tuple)


# Malformed programs


@pytest.mark.parametrize(
    "source",
    [
        "f() int { return 0 }",
        "fn () int { return 0 }",
        "fn f() { return 0 }",
        "fn f(a int b int) int { return 0 }",
        "fn f(a int, ) int { return 0 }",
        "fn f(a int) int return 0",
        "fn f() int { return 0",
        "fn f() int { let = 1 }",
        "fn f() int { let x 1 }",
        "fn f() int { let x = }",
        "fn f() int { return }",
        "fn f() int { return 1 + }",
        "fn f() int { return (1 }",
        "fn f() int { return x.123 }",
        "fn f() int { else { return 1 } }",
        "fn f() int { let x = 1 } extra",
        "let x = 1",
        "fn f(x Tensor<bool, [M, N]>) int { return 0 }",
        "fn f(x Tensor<f32 [M, N]>) int { return 0 }",
        "fn f(x Tensor<f32, M, N>) int { return 0 }",
        "fn f(x Tensor<f32, [M, N>) int { return 0 }",
        "fn f() ToolResult<> { return g() }",
        "fn f() int { match g() { ok(v) { return 1 } err(e) => { return 2 } } }",
        "fn f() int { match g() { err(e) => { return 2 } ok(v) => { return 1 } } }",
        "fn f() int { match g() { ok(v) => { return 1 } } }",
        "fn f() int { match g() { ok(v) => { return 1 } err(e) => { return 2 } }",
        "fn f() int { if true return 1 }",
        "fn f() int { return g(1, }",
        "fn f() int requires { return 0 }",
        "fn f() int { return @ }",
    ],
)
def test_parser_rejects_malformed_programs(source):
    with pytest.raises((ParseError, LexError)) as excinfo:
        parse(source, filename="bad.kerb")
    message = str(excinfo.value)
    assert message.startswith("bad.kerb:")
    assert ": error:" in message


def test_parser_error_message_names_expected_token():
    with pytest.raises(ParseError) as excinfo:
        parse("fn f(a int b int) int { return 0 }", filename="err.kerb")
    assert "expected ')'" in str(excinfo.value)

    with pytest.raises(ParseError) as excinfo:
        parse("fn f() int { let x 1 }", filename="err.kerb")
    assert "expected '='" in str(excinfo.value)

    with pytest.raises(ParseError) as excinfo:
        parse("fn f() int { return 0", filename="err.kerb")
    assert "expected statement or '}'" in str(excinfo.value)


def test_parser_error_position_is_exact_for_bad_field():
    source = "fn f(x int) int {\n    return x.123\n}"
    with pytest.raises(ParseError) as excinfo:
        parse(source, filename="field.kerb")
    assert str(excinfo.value).startswith("field.kerb:2:14: error:")
    assert "expected field name" in str(excinfo.value)


# v1.2: let mut, AssignStmt, WhileStmt


def test_lex_and_parse_mut_assign_and_while():
    tokens = kinds_values("let mut x = 0 while x < 10 invariant x >= 0 invariant x <= 10 decreases 10 - x { x = x + 1 }")
    kinds = [kind for kind, _ in tokens]
    assert "MUT" in kinds
    assert "WHILE" in kinds
    assert kinds.count("INVARIANT") == 2
    assert "DECREASES" in kinds

    fn = first_function(
        "fn f(n int) int {\n"
        "    let mut i = 0\n"
        "    let mut acc int = 0\n"
        "    while i < n\n"
        "        invariant i >= 0\n"
        "        invariant acc >= 0\n"
        "        decreases n - i\n"
        "    {\n"
        "        acc = acc + i\n"
        "        i = i + 1\n"
        "    }\n"
        "    return acc\n"
        "}"
    )
    assert isinstance(fn.body[0], LetStmt)
    assert fn.body[0].mutable is True
    assert isinstance(fn.body[1], LetStmt)
    assert fn.body[1].mutable is True
    assert isinstance(fn.body[2], WhileStmt)
    loop = fn.body[2]
    assert len(loop.invariants) == 2
    assert isinstance(loop.body[0], AssignStmt)
    assert loop.body[0].name == "acc"


def test_parser_rejects_while_missing_invariant_or_decreases():
    with pytest.raises(ParseError) as exc1:
        parse("fn f(n int) int { while n > 0 decreases n { return 0 } return 0 }")
    assert "invariant" in str(exc1.value)

    with pytest.raises(ParseError) as exc2:
        parse("fn f(n int) int { while n > 0 invariant n >= 0 { return 0 } return 0 }")
    assert "decreases" in str(exc2.value)

    with pytest.raises(ParseError) as exc3:
        parse("fn f() int { 1 = 2 return 0 }")
    assert "assignment target" in str(exc3.value)

    with pytest.raises(ParseError) as exc4:
        parse("fn f() int { result = 2 return 0 }")
    assert "assignment target" in str(exc4.value)


def test_parses_v12_examples():
    for name in ("multi_layer_mlp.kerb", "retry_agent.kerb"):
        program = parse_file(EXAMPLES / name)
        assert len(program.functions) >= 2


# v1.3: struct, Slice<T>, indexing, field/index assignment


def test_parse_struct_slice_and_mutations():
    source = (
        "struct Pair {\n"
        "    a int\n"
        "    buf Slice<f32>\n"
        "}\n"
        "fn f(p Pair) Pair {\n"
        "    let mut q Pair = Pair { a: p.a, buf: slice_zeros_f32(2) }\n"
        "    q.a = 7\n"
        "    q.buf[0] = 1.5\n"
        "    let mut s = slice_zeros_int(3)\n"
        "    s[1] = q.a\n"
        "    let v = s[1]\n"
        "    return q\n"
        "}\n"
    )
    program = parse(source)
    assert len(program.structs) == 1
    st = program.structs[0]
    assert isinstance(st, StructDecl) and st.name == "Pair"
    assert isinstance(st.fields[1].type, SliceType)
    fn = program.functions[0]
    assert isinstance(fn.params[0].type, StructType)
    assert isinstance(fn.body[0], LetStmt)
    assert isinstance(fn.body[0].value, StructLit)
    assert isinstance(fn.body[1], FieldAssignStmt)
    assert isinstance(fn.body[2], IndexAssignStmt)
    assert isinstance(fn.body[4], IndexAssignStmt)
    assert isinstance(fn.body[5].value, IndexExpr)


def test_parses_v13_examples():
    for name in ("verified_ledger.kerb", "kv_cache_step.kerb"):
        program = parse_file(EXAMPLES / name)
        assert len(program.structs) >= 1
        assert len(program.functions) >= 2


# v1.4: multi-file imports


def test_parse_imports_and_diamond_dedup(tmp_path):
    shared = tmp_path / "shared.kerb"
    shared.write_text("struct Box { v int }\nfn id_box(b Box) Box { return b }\n", encoding="utf-8")
    mod_a = tmp_path / "a.kerb"
    mod_a.write_text('import "shared.kerb"\nfn from_a(b Box) int { return b.v }\nfn main() int { return 99 }\n', encoding="utf-8")
    mod_b = tmp_path / "b.kerb"
    mod_b.write_text('import "shared.kerb"\nfn from_b(b Box) int { return b.v }\n', encoding="utf-8")
    entry = tmp_path / "entry.kerb"
    entry.write_text('import "a.kerb"\nimport "b.kerb"\nfn main() int { return from_a(id_box(Box { v: 1 })) }\n', encoding="utf-8")

    program = parse_file(entry)
    assert len(program.imports) == 2
    assert isinstance(program.imports[0], ImportDecl)
    assert [s.name for s in program.structs] == ["Box"]
    assert [f.name for f in program.functions] == ["id_box", "from_a", "from_b", "main"]

    cli_prog = parse_file(EXAMPLES / "cli_tool.kerb")
    assert len(cli_prog.imports) == 1
    assert any(f.name == "clamp_int" for f in cli_prog.functions)


def test_parse_file_rejects_missing_circular_and_duplicate_imports(tmp_path):
    missing = tmp_path / "missing_entry.kerb"
    missing.write_text('import "nope.kerb"\nfn main() int { return 0 }\n', encoding="utf-8")
    with pytest.raises(ParseError) as exc1:
        parse_file(missing)
    assert "imported file not found" in str(exc1.value)

    cyc_a = tmp_path / "cyc_a.kerb"
    cyc_b = tmp_path / "cyc_b.kerb"
    cyc_a.write_text('import "cyc_b.kerb"\nfn fa() int { return 0 }\n', encoding="utf-8")
    cyc_b.write_text('import "cyc_a.kerb"\nfn fb() int { return 0 }\n', encoding="utf-8")
    with pytest.raises(ParseError) as exc2:
        parse_file(cyc_a)
    assert "circular import detected" in str(exc2.value)
    assert "cyc_a.kerb" in str(exc2.value) and "cyc_b.kerb" in str(exc2.value)

    dup1 = tmp_path / "dup1.kerb"
    dup2 = tmp_path / "dup2.kerb"
    dup_entry = tmp_path / "dup_entry.kerb"
    dup1.write_text("fn clash() int { return 1 }\n", encoding="utf-8")
    dup2.write_text("fn clash() int { return 2 }\n", encoding="utf-8")
    dup_entry.write_text('import "dup1.kerb"\nimport "dup2.kerb"\nfn main() int { return 0 }\n', encoding="utf-8")
    with pytest.raises(ParseError) as exc3:
        parse_file(dup_entry)
    assert "duplicate function 'clash'" in str(exc3.value)


def test_parse_3d_and_4d_tensor_types():
    prog = parse(
        "fn attn(a Tensor<f32, [2, H, T, D]>, b Tensor<f32, [D0, D1, D2]>) Tensor<f32, [2, H, T, D]> {\n"
        "    return a\n"
        "}"
    )
    fn = prog.functions[0]
    assert isinstance(fn.params[0].type, TensorType)
    assert len(fn.params[0].type.dims) == 4
    assert [d.value if isinstance(d, IntLit) else d.name for d in fn.params[0].type.dims] == [2, "H", "T", "D"]
    assert isinstance(fn.params[1].type, TensorType)
    assert [d.name for d in fn.params[1].type.dims] == ["D0", "D1", "D2"]
