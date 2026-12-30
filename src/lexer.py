from dataclasses import dataclass

from .ast_nodes import Span


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    span: Span


class LexError(Exception):
    def __init__(self, span: Span, message: str):
        self.span = span
        self.message = message
        super().__init__(f"{span.file}:{span.line}:{span.col}: error: {message}")


KEYWORDS = {
    "fn": "FN",
    "spec": "SPEC",
    "struct": "STRUCT",
    "import": "IMPORT",
    "let": "LET",
    "mut": "MUT",
    "if": "IF",
    "else": "ELSE",
    "while": "WHILE",
    "invariant": "INVARIANT",
    "decreases": "DECREASES",
    "return": "RETURN",
    "requires": "REQUIRES",
    "ensures": "ENSURES",
    "result": "RESULT",
    "true": "TRUE",
    "false": "FALSE",
    "match": "MATCH",
    "ok": "OK",
    "err": "ERR",
    "int": "INT",
    "f32": "F32",
    "bool": "BOOL",
    "str": "STR",
    "Tensor": "TENSOR",
    "Weights": "WEIGHTS",
    "ToolResult": "TOOL_RESULT",
    "Slice": "SLICE",
}

TWO_CHAR_TOKENS = {"==", "!=", "<=", ">=", "&&", "||", "=>"}
SINGLE_CHAR_TOKENS = set("(){}[],:<>=+-*/%!.")
ESCAPES = {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}


def _is_ident_start(ch: str) -> bool:
    return ch == "_" or "a" <= ch <= "z" or "A" <= ch <= "Z"


def _is_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def tokenize(source: str, filename: str = "<input>") -> list[Token]:
    tokens: list[Token] = []
    i = 0
    line = 1
    col = 1

    def span() -> Span:
        return Span(filename, line, col)

    def advance() -> str:
        nonlocal i, line, col
        ch = source[i]
        i += 1
        if ch == "\n":
            line += 1
            col = 1
        else:
            col += 1
        return ch

    while i < len(source):
        ch = source[i]

        if ch in " \t\r":
            advance()
            continue
        if ch == "\n":
            advance()
            continue

        start = span()

        if ch == "/" and i + 1 < len(source) and source[i + 1] == "/":
            while i < len(source) and source[i] != "\n":
                advance()
            continue

        if _is_ident_start(ch):
            text = ""
            while i < len(source) and (_is_ident_start(source[i]) or _is_digit(source[i])):
                text += advance()
            tokens.append(Token(KEYWORDS.get(text, "IDENT"), text, start))
            continue

        if _is_digit(ch):
            text = ""
            while i < len(source) and _is_digit(source[i]):
                text += advance()
            kind = "INT_LIT"
            if (
                i + 1 < len(source)
                and source[i] == "."
                and _is_digit(source[i + 1])
            ):
                kind = "FLOAT_LIT"
                text += advance()
                while i < len(source) and _is_digit(source[i]):
                    text += advance()
            tokens.append(Token(kind, text, start))
            continue

        if ch == '"':
            advance()
            value = ""
            closed = False
            while i < len(source):
                current = source[i]
                if current == '"':
                    advance()
                    closed = True
                    break
                if current in ("\n", "\r"):
                    break
                if current == "\\":
                    escape_span = span()
                    advance()
                    if i >= len(source) or source[i] in ("\n", "\r"):
                        break
                    esc = advance()
                    if esc not in ESCAPES:
                        raise LexError(escape_span, f"invalid escape '\\{esc}' in string literal")
                    value += ESCAPES[esc]
                    continue
                value += advance()
            if not closed:
                raise LexError(start, "unterminated string literal")
            tokens.append(Token("STR_LIT", value, start))
            continue

        two = source[i : i + 2]
        if two in TWO_CHAR_TOKENS:
            advance()
            advance()
            tokens.append(Token(two, two, start))
            continue

        if ch in SINGLE_CHAR_TOKENS:
            advance()
            tokens.append(Token(ch, ch, start))
            continue

        raise LexError(start, f"unexpected character {ch!r}")

    tokens.append(Token("EOF", "", span()))
    return tokens
