import math
import struct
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
    FieldDecl,
    FloatLit,
    FunctionDecl,
    Ident,
    IfStmt,
    ImportDecl,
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
from .lexer import Token, tokenize

INT64_MAX = 2**63 - 1
SCALAR_TOKEN_NAMES = {"INT": "int", "F32": "f32", "BOOL": "bool", "STR": "str"}
TYPE_STARTS = set(SCALAR_TOKEN_NAMES) | {"WEIGHTS", "TENSOR", "TOOL_RESULT", "SLICE", "IDENT"}


class ParseError(Exception):
    def __init__(self, span: Span, message: str):
        self.span = span
        self.message = message
        super().__init__(f"{span.file}:{span.line}:{span.col}: error: {message}")


class Parser:
    def __init__(self, tokens: list[Token]):
        self.tokens = tokens
        self.pos = 0
        self.allow_struct_lit = True

    def peek(self) -> Token:
        return self.tokens[self.pos]

    def advance(self) -> Token:
        token = self.tokens[self.pos]
        if token.kind != "EOF":
            self.pos += 1
        return token

    def check(self, kind: str) -> bool:
        return self.peek().kind == kind

    def match(self, kind: str) -> Token | None:
        if self.check(kind):
            return self.advance()
        return None

    def describe(self, token: Token) -> str:
        if token.kind == "EOF":
            return "end of file"
        return repr(token.value)

    def fail(self, expected: str, token: Token | None = None) -> ParseError:
        token = self.peek() if token is None else token
        return ParseError(token.span, f"expected {expected}, found {self.describe(token)}")

    def expect(self, kind: str, expected: str | None = None) -> Token:
        if self.check(kind):
            return self.advance()
        raise self.fail(expected if expected is not None else repr(kind))

    # Program and declarations

    def parse_program(self) -> Program:
        start = self.peek().span
        imports = []
        while self.check("IMPORT"):
            imports.append(self.parse_import_decl())
        structs = []
        functions = []
        while not self.check("EOF"):
            if self.check("STRUCT"):
                structs.append(self.parse_struct_decl())
            elif self.check("SPEC"):
                functions.append(self.parse_spec_function_decl())
            else:
                functions.append(self.parse_function_decl())
        return Program(tuple(functions), start, structs=tuple(structs), imports=tuple(imports))

    def parse_import_decl(self) -> ImportDecl:
        import_token = self.expect("IMPORT", "'import'")
        path_token = self.expect("STR_LIT", "module path string after 'import'")
        return ImportDecl(path_token.value, import_token.span)

    def parse_struct_decl(self) -> StructDecl:
        struct_token = self.expect("STRUCT", "'struct'")
        name_token = self.expect("IDENT", "struct name")
        self.expect("{", "'{'")
        fields: list[FieldDecl] = []
        while not self.check("}"):
            if self.check("EOF"):
                raise self.fail("field declaration or '}'")
            field_token = self.expect("IDENT", "field name")
            field_type = self.parse_type()
            fields.append(FieldDecl(field_token.value, field_type, field_token.span))
            self.match(",")
        self.expect("}", "'}'")
        return StructDecl(name_token.value, tuple(fields), struct_token.span)

    def parse_spec_function_decl(self) -> FunctionDecl:
        spec_token = self.expect("SPEC", "'spec'")
        self.expect("FN", "'fn'")
        name_token = self.expect("IDENT", "spec function name")
        if name_token.value == "main":
            raise ParseError(name_token.span, "'spec fn' cannot be named 'main'")
        self.expect("(", "'('")
        params: list[Param] = []
        if not self.check(")"):
            params.append(self.parse_param())
            while self.match(","):
                params.append(self.parse_param())
        self.expect(")", "')'")
        return_type = self.parse_type()
        body = self.parse_block()
        return FunctionDecl(
            name_token.value,
            tuple(params),
            return_type,
            (),
            tuple(body),
            spec_token.span,
            is_spec=True,
        )

    def parse_function_decl(self) -> FunctionDecl:
        fn_token = self.expect("FN", "'fn'")
        name_token = self.expect("IDENT", "function name")
        self.expect("(", "'('")
        params: list[Param] = []
        if not self.check(")"):
            params.append(self.parse_param())
            while self.match(","):
                params.append(self.parse_param())
        self.expect(")", "')'")
        return_type = self.parse_type()
        contracts: list[ContractClause] = []
        while self.peek().kind in ("REQUIRES", "ENSURES", "DECREASES"):
            contracts.append(self.parse_contract_clause())
        body = self.parse_block()
        return FunctionDecl(
            name_token.value,
            tuple(params),
            return_type,
            tuple(contracts),
            tuple(body),
            fn_token.span,
        )

    def parse_param(self) -> Param:
        name_token = self.expect("IDENT", "parameter name")
        param_type = self.parse_type()
        return Param(name_token.value, param_type, name_token.span)

    def parse_header_expr(self) -> Expr:
        outer = self.allow_struct_lit
        self.allow_struct_lit = False
        try:
            return self.parse_expr()
        finally:
            self.allow_struct_lit = outer

    def parse_contract_clause(self) -> ContractClause:
        keyword = self.advance()
        kind = keyword.value
        expr = self.parse_header_expr()
        return ContractClause(kind, expr, keyword.span)

    def parse_type(self) -> Type:
        token = self.peek()
        if token.kind in SCALAR_TOKEN_NAMES:
            self.advance()
            return ScalarType(SCALAR_TOKEN_NAMES[token.kind], token.span)
        if token.kind == "WEIGHTS":
            self.advance()
            return WeightsType(token.span)
        if token.kind == "SLICE":
            self.advance()
            self.expect("<", "'<'")
            elem = self.parse_type()
            self.expect(">", "'>'")
            return SliceType(elem, token.span)
        if token.kind == "TENSOR":
            self.advance()
            self.expect("<", "'<'")
            dtype = self.parse_dtype()
            self.expect(",", "','")
            self.expect("[", "'['")
            dims = [self.parse_dim()]
            while self.match(","):
                dims.append(self.parse_dim())
            self.expect("]", "']'")
            self.expect(">", "'>'")
            return TensorType(dtype, tuple(dims), token.span)
        if token.kind == "TOOL_RESULT":
            self.advance()
            self.expect("<", "'<'")
            inner = self.parse_type()
            self.expect(">", "'>'")
            return ToolResultType(inner, token.span)
        if token.kind == "IDENT":
            self.advance()
            return StructType(token.value, token.span)
        raise self.fail("type")

    def parse_dtype(self) -> str:
        token = self.peek()
        if token.kind == "F32":
            self.advance()
            return "f32"
        if token.kind == "IDENT" and token.value in ("i8", "q4"):
            self.advance()
            return token.value
        raise self.fail("dtype ('f32', 'i8', or 'q4')")

    def parse_dim(self) -> Ident | IntLit:
        token = self.peek()
        if token.kind == "IDENT":
            self.advance()
            return Ident(token.value, token.span)
        if token.kind == "INT_LIT":
            return self.make_int_lit(self.advance())
        raise self.fail("dimension (identifier or integer literal)")

    # Statements

    def parse_block(self) -> list:
        self.expect("{", "'{'")
        statements = []
        while not self.check("}"):
            if self.check("EOF"):
                raise self.fail("statement or '}'")
            statements.append(self.parse_stmt())
        self.expect("}")
        return statements

    def parse_stmt(self):
        token = self.peek()
        if token.kind == "LET":
            return self.parse_let_stmt()
        if token.kind == "RETURN":
            return_token = self.advance()
            return ReturnStmt(self.parse_expr(), return_token.span)
        if token.kind == "IF":
            return self.parse_if_stmt()
        if token.kind == "WHILE":
            return self.parse_while_stmt()
        if token.kind == "MATCH":
            return self.parse_match_stmt()
        expr = self.parse_expr()
        if self.match("="):
            value = self.parse_expr()
            if isinstance(expr, Ident):
                if expr.name == "result":
                    raise ParseError(expr.span, "assignment target must be a variable identifier")
                return AssignStmt(expr.name, value, expr.span)
            if isinstance(expr, FieldAccess) and isinstance(expr.obj, Ident):
                if expr.obj.name == "result":
                    raise ParseError(expr.span, "cannot assign to field of 'result'")
                return FieldAssignStmt(expr.obj.name, expr.field, value, expr.span)
            if isinstance(expr, IndexExpr) and (
                isinstance(expr.obj, Ident)
                or (isinstance(expr.obj, FieldAccess) and isinstance(expr.obj.obj, Ident))
            ):
                return IndexAssignStmt(expr.obj, expr.index, value, expr.span)
            raise ParseError(expr.span, "assignment target must be a variable, field, or slice element")
        return ExprStmt(expr, expr.span)

    def parse_let_stmt(self) -> LetStmt:
        let_token = self.expect("LET", "'let'")
        mutable = self.match("MUT") is not None
        name_token = self.expect("IDENT", "identifier after 'let mut'" if mutable else "identifier after 'let'")
        var_type = self.parse_type() if self.peek().kind in TYPE_STARTS else None
        self.expect("=", "'='")
        value = self.parse_expr()
        return LetStmt(name_token.value, var_type, value, let_token.span, mutable=mutable)

    def parse_while_stmt(self) -> WhileStmt:
        while_token = self.expect("WHILE", "'while'")
        cond = self.parse_header_expr()
        if not self.check("INVARIANT"):
            raise self.fail("at least one 'invariant' clause in 'while' loop")
        invariants: list[Expr] = []
        while self.match("INVARIANT"):
            invariants.append(self.parse_header_expr())
        self.expect("DECREASES", "'decreases' clause in 'while' loop")
        decreases = self.parse_header_expr()
        body = self.parse_block()
        return WhileStmt(cond, tuple(invariants), decreases, tuple(body), while_token.span)

    def parse_if_stmt(self) -> IfStmt:
        if_token = self.expect("IF", "'if'")
        cond = self.parse_header_expr()
        then_body = self.parse_block()
        else_body = None
        if self.match("ELSE"):
            if self.check("IF"):
                else_body = self.parse_if_stmt()
            else:
                else_body = tuple(self.parse_block())
        return IfStmt(cond, tuple(then_body), else_body, if_token.span)

    def parse_match_stmt(self) -> MatchStmt:
        match_token = self.expect("MATCH", "'match'")
        expr = self.parse_header_expr()
        self.expect("{", "'{'")
        self.expect("OK", "'ok'")
        self.expect("(", "'('")
        ok_token = self.expect("IDENT", "identifier in 'ok(...)' arm")
        self.expect(")", "')'")
        self.expect("=>", "'=>'")
        ok_body = self.parse_block()
        self.expect("ERR", "'err'")
        self.expect("(", "'('")
        err_token = self.expect("IDENT", "identifier in 'err(...)' arm")
        self.expect(")", "')'")
        self.expect("=>", "'=>'")
        err_body = self.parse_block()
        self.expect("}", "'}'")
        return MatchStmt(
            expr,
            ok_token.value,
            tuple(ok_body),
            err_token.value,
            tuple(err_body),
            match_token.span,
        )

    # Expressions, lowest to highest precedence

    def parse_expr(self) -> Expr:
        return self.parse_or()

    def parse_binary_level(self, parse_next, operators: tuple[str, ...]) -> Expr:
        left = parse_next()
        while self.peek().kind in operators:
            op_token = self.advance()
            right = parse_next()
            left = BinaryOp(left, op_token.value, right, left.span)
        return left

    def parse_or(self) -> Expr:
        return self.parse_binary_level(self.parse_and, ("||",))

    def parse_and(self) -> Expr:
        return self.parse_binary_level(self.parse_equality, ("&&",))

    def parse_equality(self) -> Expr:
        return self.parse_binary_level(self.parse_relational, ("==", "!="))

    def parse_relational(self) -> Expr:
        return self.parse_binary_level(self.parse_additive, ("<", "<=", ">", ">="))

    def parse_additive(self) -> Expr:
        return self.parse_binary_level(self.parse_multiplicative, ("+", "-"))

    def parse_multiplicative(self) -> Expr:
        return self.parse_binary_level(self.parse_unary, ("*", "/", "%"))

    def parse_unary(self) -> Expr:
        token = self.peek()
        if token.kind in ("!", "-"):
            self.advance()
            return UnaryOp(token.value, self.parse_unary(), token.span)
        return self.parse_postfix()

    def parse_postfix(self) -> Expr:
        expr = self.parse_primary()
        while True:
            if self.check("."):
                self.advance()
                field_token = self.peek()
                if field_token.kind != "IDENT":
                    raise self.fail("field name", field_token)
                self.advance()
                expr = FieldAccess(expr, field_token.value, expr.span)
                continue
            if self.check("["):
                self.advance()
                outer = self.allow_struct_lit
                self.allow_struct_lit = True
                try:
                    index = self.parse_expr()
                finally:
                    self.allow_struct_lit = outer
                self.expect("]", "']'")
                expr = IndexExpr(expr, index, expr.span)
                continue
            if self.check("("):
                if not isinstance(expr, Ident):
                    raise self.fail("field name or '['")
                self.advance()
                outer = self.allow_struct_lit
                self.allow_struct_lit = True
                args: list[Expr] = []
                try:
                    if not self.check(")"):
                        args.append(self.parse_expr())
                        while self.match(","):
                            args.append(self.parse_expr())
                finally:
                    self.allow_struct_lit = outer
                self.expect(")", "')'")
                expr = CallExpr(expr.name, tuple(args), expr.span)
                continue
            return expr

    def make_int_lit(self, token: Token) -> IntLit:
        value = int(token.value)
        if value > INT64_MAX:
            raise ParseError(
                token.span,
                f"integer literal {token.value} out of range for int64",
            )
        return IntLit(value, token.span)

    def parse_primary(self) -> Expr:
        token = self.peek()
        if token.kind == "INT_LIT":
            self.advance()
            return self.make_int_lit(token)
        if token.kind == "FLOAT_LIT":
            self.advance()
            val = float(token.value)
            if not math.isfinite(val):
                raise ParseError(token.span, f"float literal {token.value} out of range for f32")
            try:
                struct.pack("!f", val)
            except OverflowError as exc:
                raise ParseError(token.span, f"float literal {token.value} out of range for f32") from exc
            return FloatLit(val, token.span)
        if token.kind == "STR_LIT":
            self.advance()
            return StrLit(token.value, token.span)
        if token.kind == "TRUE":
            self.advance()
            return BoolLit(True, token.span)
        if token.kind == "FALSE":
            self.advance()
            return BoolLit(False, token.span)
        if token.kind == "RESULT":
            self.advance()
            return Ident("result", token.span)
        if token.kind == "IDENT":
            self.advance()
            if self.allow_struct_lit and self.check("{"):
                return self.parse_struct_lit(token)
            return Ident(token.value, token.span)
        if token.kind == "(":
            self.advance()
            outer = self.allow_struct_lit
            self.allow_struct_lit = True
            try:
                expr = self.parse_expr()
            finally:
                self.allow_struct_lit = outer
            self.expect(")", "')'")
            return expr
        raise self.fail("expression")

    def parse_struct_lit(self, name_token: Token) -> StructLit:
        self.expect("{", "'{'")
        fields: list[tuple[str, Expr]] = []
        if not self.check("}"):
            while True:
                field_tok = self.expect("IDENT", "field name in struct literal")
                self.expect(":", "':'")
                val = self.parse_expr()
                fields.append((field_tok.value, val))
                if not self.match(","):
                    break
                if self.check("}"):
                    break
        self.expect("}", "'}'")
        return StructLit(name_token.value, tuple(fields), name_token.span)


def parse(source: str, filename: str = "<input>") -> Program:
    return Parser(tokenize(source, filename)).parse_program()


def parse_file(path: str | Path) -> Program:
    entry_path = Path(path)
    visiting: list[Path] = []
    visited: set[Path] = set()
    verified_pkgs: dict = {}
    structs: list[StructDecl] = []
    functions: list[FunctionDecl] = []
    struct_sources: dict[str, Path] = {}
    fn_sources: dict[str, Path] = {}
    entry_program: Program | None = None

    def load(file_path: Path, import_span: Span | None, is_entry: bool) -> None:
        nonlocal entry_program
        canon = file_path.resolve()
        if canon in visiting:
            idx = visiting.index(canon)
            cycle = " -> ".join(str(p) for p in [*visiting[idx:], canon])
            span = import_span if import_span is not None else Span(str(file_path), 1, 1)
            raise ParseError(span, f"circular import detected: {cycle}")
        if canon in visited:
            return
        if not canon.is_file():
            if import_span is not None:
                raise ParseError(import_span, f"imported file not found: '{file_path}'")
            file_path.read_text(encoding="utf-8")
        source = canon.read_text(encoding="utf-8")
        prog = parse(source, filename=str(file_path))
        if is_entry:
            entry_program = prog
        visiting.append(canon)
        try:
            for imp in prog.imports:
                from .pkg import is_package_import, resolve_package_import

                if is_package_import(imp.path):
                    target = resolve_package_import(imp.path, canon, verified_pkgs)
                    load(target, imp.span, False)
                else:
                    from .pkg import find_project_root
                    imp_raw = Path(imp.path)
                    if imp_raw.is_absolute():
                        raise ParseError(imp.span, f"absolute import path is not permitted: '{imp.path}'")
                    project_root = find_project_root(entry_path) or entry_path.resolve().parent
                    target = (canon.parent / imp_raw).resolve()
                    try:
                        target.relative_to(project_root.resolve())
                    except ValueError as exc:
                        raise ParseError(
                            imp.span,
                            f"import '{imp.path}' escapes project root '{project_root}'",
                        ) from exc
                    load(target, imp.span, False)
        finally:
            visiting.pop()
        visited.add(canon)
        for st in prog.structs:
            prev = struct_sources.get(st.name)
            if prev is not None and prev != canon:
                raise ParseError(st.span, f"duplicate struct '{st.name}' (already defined in {prev})")
            struct_sources[st.name] = canon
            structs.append(st)
        for fn in prog.functions:
            if not is_entry and fn.name == "main":
                continue
            prev = fn_sources.get(fn.name)
            if prev is not None and prev != canon:
                raise ParseError(fn.span, f"duplicate function '{fn.name}' (already defined in {prev})")
            fn_sources[fn.name] = canon
            functions.append(fn)

    load(entry_path, None, True)
    assert entry_program is not None
    return Program(
        tuple(functions),
        entry_program.span,
        structs=tuple(structs),
        imports=entry_program.imports,
    )
