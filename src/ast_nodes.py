from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Span:
    file: str
    line: int
    col: int


# Types

@dataclass(frozen=True)
class ScalarType:
    name: str
    span: Span


@dataclass(frozen=True)
class TensorType:
    dtype: str
    dims: tuple[Ident | IntLit, ...]
    span: Span


@dataclass(frozen=True)
class WeightsType:
    span: Span


@dataclass(frozen=True)
class SliceType:
    elem: Type
    span: Span


@dataclass(frozen=True)
class StructType:
    name: str
    span: Span


@dataclass(frozen=True)
class ToolResultType:
    inner: Type
    span: Span


Type = ScalarType | TensorType | WeightsType | SliceType | StructType | ToolResultType


# Expressions

@dataclass(frozen=True)
class IntLit:
    value: int
    span: Span


@dataclass(frozen=True)
class FloatLit:
    value: float
    span: Span


@dataclass(frozen=True)
class BoolLit:
    value: bool
    span: Span


@dataclass(frozen=True)
class StrLit:
    value: str
    span: Span


@dataclass(frozen=True)
class Ident:
    name: str
    span: Span


@dataclass(frozen=True)
class UnaryOp:
    op: str
    operand: Expr
    span: Span


@dataclass(frozen=True)
class BinaryOp:
    left: Expr
    op: str
    right: Expr
    span: Span


@dataclass(frozen=True)
class CallExpr:
    name: str
    args: tuple[Expr, ...]
    span: Span


@dataclass(frozen=True)
class FieldAccess:
    obj: Expr
    field: str
    span: Span


@dataclass(frozen=True)
class StructLit:
    name: str
    fields: tuple[tuple[str, Expr], ...]
    span: Span


@dataclass(frozen=True)
class IndexExpr:
    obj: Expr
    index: Expr
    span: Span


Expr = (
    IntLit
    | FloatLit
    | BoolLit
    | StrLit
    | Ident
    | UnaryOp
    | BinaryOp
    | CallExpr
    | FieldAccess
    | StructLit
    | IndexExpr
)


# Declarations and statements

@dataclass(frozen=True)
class Param:
    name: str
    type: Type
    span: Span


@dataclass(frozen=True)
class ContractClause:
    kind: str
    expr: Expr
    span: Span


@dataclass(frozen=True)
class LetStmt:
    name: str
    type: Type | None
    value: Expr
    span: Span
    mutable: bool = False


@dataclass(frozen=True)
class AssignStmt:
    name: str
    value: Expr
    span: Span


@dataclass(frozen=True)
class FieldAssignStmt:
    obj_name: str
    field: str
    value: Expr
    span: Span


@dataclass(frozen=True)
class IndexAssignStmt:
    target: Expr
    index: Expr
    value: Expr
    span: Span


@dataclass(frozen=True)
class ReturnStmt:
    expr: Expr
    span: Span


@dataclass(frozen=True)
class IfStmt:
    cond: Expr
    then_body: tuple[Stmt, ...]
    else_body: tuple[Stmt, ...] | IfStmt | None
    span: Span


@dataclass(frozen=True)
class WhileStmt:
    cond: Expr
    invariants: tuple[Expr, ...]
    decreases: Expr
    body: tuple[Stmt, ...]
    span: Span


@dataclass(frozen=True)
class MatchStmt:
    expr: Expr
    ok_param: str
    ok_body: tuple[Stmt, ...]
    err_param: str
    err_body: tuple[Stmt, ...]
    span: Span


@dataclass(frozen=True)
class ExprStmt:
    expr: Expr
    span: Span


Stmt = (
    LetStmt
    | AssignStmt
    | FieldAssignStmt
    | IndexAssignStmt
    | ReturnStmt
    | IfStmt
    | WhileStmt
    | MatchStmt
    | ExprStmt
)


@dataclass(frozen=True)
class FieldDecl:
    name: str
    type: Type
    span: Span


@dataclass(frozen=True)
class StructDecl:
    name: str
    fields: tuple[FieldDecl, ...]
    span: Span


@dataclass(frozen=True)
class FunctionDecl:
    name: str
    params: tuple[Param, ...]
    return_type: Type
    contracts: tuple[ContractClause, ...]
    body: tuple[Stmt, ...]
    span: Span
    is_spec: bool = False


@dataclass(frozen=True)
class ImportDecl:
    path: str
    span: Span


@dataclass(frozen=True)
class Program:
    functions: tuple[FunctionDecl, ...]
    span: Span
    structs: tuple[StructDecl, ...] = ()
    imports: tuple[ImportDecl, ...] = ()
