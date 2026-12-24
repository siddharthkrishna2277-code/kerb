# Kerb (`.kerb`) — v2.0 Language Specification

## 1. Overview

This document defines the lexical structure, grammar, static type system, contract verification semantics, and built-in primitives for **Kerb v2.0** — a fast, auditable, formally verified Go-lite language built for AI-assisted software development (any project), with first-class AI model (`Tensor`/`Weights`) and coding-agent sandbox primitives.

Kerb is self-hosted in `compiler/*.kerb` (`lexer.kerb`, `parser.kerb`, `typecheck.kerb`, `verifier.kerb`, `codegen_c.kerb`, `kerbc_main.kerb`; `kerbc.py` + `src/` remain as the Python bootstrap compiler): Stages 1–2 parse and statically type/purity check `.kerb` sources → Stage 3 emits SMT-LIB2 obligations to the native `z3` CLI (proving all contracts before any C exists) → Stage 4 streams deterministic C99 → Stage 5 compiles with `gcc`/`clang` alongside `runtime/kerb_kernels.c` → Stage 6 invokes external `angr` (`src/verify_binary.py`) to confirm the actual x86-64 ELF. No binary survives a failed gate at any stage.

---

## 2. Lexical Structure

### 2.1 File Format & Comments

* **Extension:** `.kerb` (UTF-8 encoded).
* **Line Comments:** `// ...` until newline. (No block comments in v1.0 to keep lexing unambiguous.)
* **Statement Termination:** Newline-delimited (Go-style). Semicolons are not required. Newlines are ignored inside `(...)` and `[...]` (e.g., multi-line parameter lists and tensor dimension lists) and between `requires`/`ensures` clauses and the following block, matching multi-line signatures such as `examples/linear_layer.kerb`.

### 2.2 Reserved Keywords

```text
fn       struct   import   let      mut      if       else     while
invariant decreases return requires ensures  result
true     false    match    ok       err
int      f32      bool     str
Tensor   Weights  ToolResult Slice
```

### 2.3 Literals & Identifiers

* **Identifiers:** `[a-zA-Z_][a-zA-Z0-9_]*`
* **Integer Literals:** `[0-9]+` — a signed 64-bit `int` literal; the literal's value must lie in `[-2^63, 2^63 - 1]` (a leading unary `-` is an operator, so `9223372036854775808` alone is out of range). Out-of-range literals are a compile-time error.
* **Float Literals:** `[0-9]+\.[0-9]+` (`f32`)
* **String Literals:** `"..."` with standard escapes (`\n`, `\t`, `\"`, `\\`)
* **Boolean Literals:** `true`, `false`

### 2.4 Operators & Precedence (Highest to Lowest)

1. **Postfix / Access:** `f(args...)`, `x.rows`, `x.cols`, `w.size`, `s.len`, `x.field`, `s[idx]`
2. **Unary:** `!`, `-`
3. **Multiplicative:** `*`, `/`, `%`
4. **Additive:** `+`, `-`
5. **Relational:** `<`, `<=`, `>`, `>=`
6. **Equality:** `==`, `!=`
7. **Logical AND:** `&&`
8. **Logical OR:** `||`

---

## 3. Formal Grammar (EBNF)

```ebnf
Program        ::= { ImportDecl } { StructDecl | FunctionDecl }

ImportDecl     ::= "import" StringLit
StructDecl     ::= "struct" Ident "{" { FieldDecl } "}"
FieldDecl      ::= Ident Type

FunctionDecl   ::= "fn" Ident "(" [ ParamList ] ")" Type
                   { ContractClause }
                   Block

ParamList      ::= Param { "," Param }
Param          ::= Ident Type

ContractClause ::= ("requires" | "ensures") Expr

Type           ::= "int"
                 | "f32"
                 | "bool"
                 | "str"
                 | "Weights"
                 | "Slice" "<" SliceElem ">"
                 | "Tensor" "<" DType "," "[" DimList "]" ">"
                 | "ToolResult" "<" Type ">"
                 | Ident

SliceElem      ::= "int" | "f32" | "bool"
DType          ::= "f32" | "i8" | "q4"
DimList        ::= DimExpr { "," DimExpr }
DimExpr        ::= Ident | IntLit

Block          ::= "{" { Stmt } "}"

Stmt           ::= LetStmt
                 | AssignStmt
                 | FieldAssignStmt
                 | IndexAssignStmt
                 | ReturnStmt
                 | IfStmt
                 | WhileStmt
                 | MatchStmt
                 | ExprStmt

LetStmt        ::= "let" [ "mut" ] Ident [ Type ] "=" Expr
AssignStmt     ::= Ident "=" Expr
FieldAssignStmt::= Ident "." Ident "=" Expr
IndexAssignStmt::= ( Ident | Ident "." Ident ) "[" Expr "]" "=" Expr
ReturnStmt     ::= "return" Expr
IfStmt         ::= "if" Expr Block [ "else" ( IfStmt | Block ) ]
WhileStmt      ::= "while" Expr
                   "invariant" Expr { "invariant" Expr }
                   "decreases" Expr
                   Block
MatchStmt      ::= "match" Expr "{"
                     "ok" "(" Ident ")" "=>" Block
                     "err" "(" Ident ")" "=>" Block
                   "}"
ExprStmt       ::= Expr

StructLit      ::= Ident "{" [ FieldInit { "," FieldInit } [ "," ] ] "}"
FieldInit      ::= Ident ":" Expr
IndexExpr      ::= Expr "[" Expr "]"
```

**Module resolution (`import`):**

* `import "rel/path.kerb"` resolves relative to the importing file's directory (canonicalized via absolute path) and loads transitively.
* Already-loaded canonical modules are deduplicated (diamond imports load once).
* Circular imports are rejected at Stage 1 with the exact import cycle; missing files are rejected at Stage 1; duplicate top-level `fn` or `struct` names across loaded modules are rejected (only the entry file may provide `main`).

---

## 4. Static Type System & Mutability

Kerb v1.2 has **no implicit type conversions** and **no `null` / `nil`**.

**Mutability rules (Stage 2):**

* Function parameters, plain `let` bindings, and `match` arm bindings (`ok(v)` / `err(e)`) are **immutable**. Reassigning any immutable binding (`x = expr`), mutating a field of an immutable binding (`x.field = expr`), or mutating an element of an immutable binding (`s[i] = expr` or `x.slice[i] = expr`) is a Stage 2 typecheck error.
* Only locals declared with `let mut` may be reassigned (`x = expr`), have fields mutated (`x.field = expr`), or have slice elements mutated (`s[i] = expr`, `x.slice[i] = expr`).
* The assigned expression must have exact type equality (`types_equal`) with the variable's declared or inferred type. If a `let mut` variable holds an unhandled `ToolResult<T>`, it must be unwrapped or passed onward before being overwritten.
* Every `while` loop must have a `bool` condition, at least one pure `bool` `invariant` clause, and one pure `int` `decreases` clause. Stage 2 exhaustive-return checking never assumes a `while` body executes, so a `return` inside a `while` loop alone does not satisfy the function's return requirement.

### 4.1 Scalar Types

| Type | Semantics | Z3 Mapping | C99 Mapping |
| :--- | :--- | :--- | :--- |
| `int` | Signed 64-bit integer; overflow is a proof failure, never wraparound (see below) | `z3.Int` constrained to `[-2^63, 2^63 - 1]` | `int64_t` (`<stdint.h>`) |
| `f32` | 32-bit IEEE 754 float | Opaque / Real approx. (bounds checked via int dims) | `float` |
| `bool` | Boolean (`true` / `false`) | `z3.Bool` | `bool` (`<stdbool.h>`) |
| `str` | Immutable UTF-8 string | Abstract `len >= 0` | `KerbStr { const char *data; int64_t len; }` |

**String equality:** `==` and `!=` **are** supported on `str` (both operands must have type `str`; Stage 2 enforces matching scalar types, Stage 4 compares contents byte-for-byte, and Stage 3 abstracts strings by length). Relational operators (`<`, `<=`, `>`, `>=`) are not supported on `str`.

**`int` overflow rule (normative):** Kerb `int` is exactly C99 `int64_t` — it is a bounded 64-bit type, not an unbounded integer. The Stage 3 Z3 verifier must prove, for every arithmetic operation (`+`, `-`, `*`, unary `-`, `/`, `%`, and every derived quantity such as `rows * cols * 4` or `offset + (rows * cols * 4)`), that the mathematical result stays inside `[-2^63, 2^63 - 1]`; the corner case `INT64_MIN / -1` is an overflow obligation too. If overflow cannot be proven (`sat`/`unknown`), the build aborts before code generation. Generated C99 therefore never relies on signed-overflow undefined behavior.

### 4.2 AI-Native & Tool Types

* **`Tensor<DType, [D...]>`**
  * Represents a 2D (`[R, C]`), 3D (`[D0, D1, D2]`), or 4D (`[B, H, T, D]`) numeric buffer (1D vectors are represented as `[1, N]` or `[N, 1]`).
  * Carries compile-time-accessible positive integer properties:
    * `.dim0`, `.dim1` (valid on 2D, 3D, and 4D tensors), `.dim2` (valid on 3D and 4D tensors), and `.dim3` (valid on 4D tensors) — all implicitly guaranteed `> 0`.
    * `.rows` (`dims[rank - 2]`) and `.cols` (`dims[rank - 1]`) for 2D and inner-matrix dimensions of 3D/4D tensors (`> 0`).
  * `DType` is one of `f32` (4 bytes/elem), `i8` (1 byte/elem), or `q4` (4-bit quantized, 0.5 bytes/elem, requires even element count).
  * C99 mapping: `KerbTensor { int64_t id; int64_t rank; int64_t dims[4]; }` (`48` bytes, `MEMORY`-class in Stage 6), a handle into the fixed arena in `runtime/kerb_kernels.c`.
  * **Stage split:** Stage 2 (`typecheck.py`) validates the `DType` and exact rank (2D vs. 3D vs. 4D); Stage 3 (`verifier.py` + Z3) proves all dimension equalities and shape compatibility — e.g., `examples/broken_shape.kerb` typechecks cleanly and aborts at Stage 3.
* **`Weights`**
  * Represents a read-only, memory-mapped (`mmap`) binary weight file.
  * Carries compile-time-accessible integer property: `.size` (total file size in bytes, guaranteed `>= 0`).
  * C99 mapping: `KerbWeights { int64_t id; int64_t size; }`.
* **`ToolResult<T>`**
  * Discriminated union: either `ok(value: T)` or `err(message: str)`.
  * Must be explicitly unwrapped using `match`—unhandled errors are a compile-time error.
  * C99 mapping: a tagged struct, e.g. `typedef struct { bool is_ok; T value; KerbStr err; } KerbToolResult_T;`, matched by the generated `if (res.is_ok) { ... } else { ... }`.

### 4.3 User-Defined `struct`s & Z3-Verified `Slice<T>`

* **`struct Name { field1 Type1 ... }`**
  * Product type with named, statically typed fields (no methods, no inheritance, no cyclic self-inclusion).
  * Constructed via `Name { field1: expr1, ... }` (all fields required, exact types).
  * Pure field reads (`s.field`) are permitted in expressions and contracts (`requires`/`ensures`/`invariant`/`decreases`). Field mutation (`s.field = expr`) requires `s` to be declared with `let mut`.
  * Z3 mapping: `SymStruct(type_name, fields)` preserving all per-field invariants and `int64_t` bounds.
  * C99 mapping: `typedef struct { ... } KerbStruct_<Name>;` emitted in dependency order; passed/returned in Stage 6 per System V AMD64 ABI (`<= 16` bytes in GP/SSE registers; `> 16` bytes as `MEMORY`-class stack contents + `sret` pointer).
* **`Slice<T>` (`T` in `{int, f32, bool, str}`)**
  * Bounds-checked, zero-initialized dynamic-length array handle with `.len` (`int`, implicitly `>= 0`).
  * Indexing `s[idx]` (read) and `s[idx] = val` (write; requires `let mut` root binding) are checked at compile time in Stage 3 with an automatic obligation `0 <= idx && idx < s.len` (plus `int64_t` overflow safety on `idx` and `val`). Out-of-bounds access fails at Stage 3 with a concrete counter-example.
  * Z3 mapping: `SymSlice(elem_type, len: z3.Int, arr: z3.Array, ...)` with `z3.Select`/`z3.Store` (`z3.K(IntSort(), zero)` for `slice_zeros_*`). For `Slice<str>`, Z3 maintains parallel `z3.Array` maps for element length (`>= 0`, initialized to `0` for `""`) and symbolic identity (`sym_id`, distinct across indices unless written from the same `SymStr`) so stored strings never falsely alias in `path_safe` / `cmd_allowed`.
  * C99 mapping: `KerbSlice { int64_t id; int64_t len; }` backed by the slice arena in `runtime/kerb_kernels.c` (`kerb_slice_zeros_*`, `kerb_slice_get_*`, `kerb_slice_set_*`).

---

## 5. Contract & Verification Semantics

### 5.1 Preconditions (`requires`) and Postconditions (`ensures`)

* A function may have zero or more `requires` clauses (logically conjoined with `&&`).
* A function may have zero or more `ensures` clauses (logically conjoined with `&&`).
* Inside `ensures`, the reserved identifier `result` refers to the function's return value.
* **Purity Rule:** Only pure expressions (arithmetic, comparisons, boolean logic, `str_len`, `str_byte_at`, `str_slice`, `path_safe`, `cmd_allowed`, `arg_count`, `.rows`, `.cols`, `.dim0`–`.dim3`, `.size`, `.len`, and struct field access `s.field`) are permitted inside `requires`, `ensures`, `invariant`, and `decreases`. Slice indexing `s[i]` is not permitted inside contract clauses.

### 5.2 Modular Verification Obligations

For every function `f`:

1. **Call-Site Obligation:** At every call `g(args...)` inside `f`, Z3 must prove that `f`'s `requires` + current `if`/`else` path conditions + prior `ensures` facts imply `g`'s `requires`.
2. **Return Obligation:** On every return path of `f`, Z3 must prove that `f`'s `requires` + path conditions + called functions' `ensures` imply `f`'s `ensures`.
3. **Division Safety:** For any `/` or `%` expression `a / b`, Z3 automatically enforces an implicit obligation `b != 0`.
4. **Overflow Safety:** For every arithmetic operation, Z3 must prove the result stays within the `int64_t` range `[-2^63, 2^63 - 1]` (Section 4.1), including derived byte counts such as `rows * cols * 4` and the `INT64_MIN / -1` corner case.
5. **Slice Bounds Safety:** On every `s[idx]` read or `s[idx] = val` write, Z3 automatically enforces `0 <= idx && idx < s.len`.
6. **Loop Verification (Hoare-Logic Induction & Termination):** For every `while cond invariant inv_1 ... decreases dec { body }`:
   * **Base case:** Z3 proves every `invariant` holds on loop entry under current path conditions.
   * **Havoc:** All `let mut` variables assigned anywhere inside `body` (including via `s.field = ...` or `s[i] = ...`) are replaced with fresh symbolic Z3 values obeying their type axioms (`int64_t` bounds, `rows > 0 && cols > 0`, `w.size >= 0`, `s.len >= 0` with fresh `sym_id`, `Slice` `len >= 0` + fresh `z3.Array`, and recursive `SymStruct` field axioms).
   * **Inductive step & termination:** Assuming `And(invariants)` and `cond`, Z3 proves `old_dec >= 0`, symbolically executes `body` (enforcing all call-site `requires`, slice bounds, division safety, overflow safety, and `f.ensures` on any early `return` inside `body`, with `z3.If` merging across `if`/`match` branches), and on every non-returning path reaching the end of `body` proves `And(invariants)` and `0 <= new_dec < old_dec`.
   * **Post-loop state:** Modified variables are havoced again and Z3 assumes `And(invariants) && !cond` for statements after the loop.

### 5.3 Hard Build Gates (Z3 → C99 → `angr`)

The build has three fail-closed gates; no binary survives a failure at any of them.

**Gate 1 — Source-level Z3 proof (Stage 3, before any C is generated):**

* **`unsat`:** Verification passes; C99 code generation may proceed.
* **`sat`:** Verification fails. `kerbc` prints the exact file, line number, violated contract, and Z3 counter-example model, then exits with status code `1`. No C file is generated.
* **`unknown`:** Solver timed out. `kerbc` prints a timeout diagnostic and exits with status code `1`.

**Gate 2 — Native C99 build (Stage 5):** `gcc`/`clang` compile `runtime/kerb_kernels.c` (Plane B) with `-std=c99 -O3 -mavx2 -mfma -Wall -Werror -c` and the generated C99 (Plane A) with `-std=c99 -O1 -fno-unroll-loops -Wall -Werror -c`, then link both object files with `-lm`. Any diagnostic fails the build and no binary is promoted.

**Gate 3 — Machine-code confirmation (Stage 6, `verify_binary.py` + `angr`):** Immediately after compilation, `angr` loads the actual x86-64 ELF and symbolically executes each compiled Kerb function's real instructions, with `kerb_kernels.c` calls hooked as contracts (so execution never stalls on AVX2 loops) and inputs constrained by each function's `requires`. For functions containing `while` loops, Stage 4 emits lightweight cut-point calls (`kerb_loop_cutpoint`) at loop headers, body entries, and exits, allowing Stage 6 to verify loops inductively (base case, havoc + invariant assumption, step invariant + `0 <= new_dec < old_dec`, and post-loop `invariant && !cond`) without path explosion. If the machine code violates an `ensures` or loop obligation, reaches a crash/invalid path, or cannot be fully confirmed within budget, `kerbc` **deletes the binary and aborts the build** with the failing function/path. Only a binary that passes all three gates is delivered. Two implementation rules make Stage 6 possible: Stage 4 marks every generated Kerb function (except C `main`) with `__attribute__((noinline, used))` so optimization passes cannot inline functions or emit `.constprop`/`.isra` clones that would break symbol lookup; and Stage 6 sets up entry states per the System V AMD64 ABI — MEMORY-class structs over 16 bytes (`KerbTensor`, `KerbToolResult_T`, and user `struct`s `> 16` bytes) are passed by stack contents and returned via a hidden `sret` pointer, register-class structs `<= 16` bytes (`KerbStr`, `KerbWeights`, `KerbSlice`, and small user `struct`s) are packed into GP/SSE eightbyte registers, while symbolic `KerbStr` data pointers are backed by concrete zeroed scratch memory so string arguments never fault on unconstrained pointers.

### 5.4 CLI Diagnostics (`--json`, `--freeze-contracts`)

`kerbc check` and `kerbc build` accept `--json`, which emits exactly one
JSON object to stdout on both success and failure with fields `status`
(`"verified"`/`"failed"`), `stage` (1–6, the failing stage or the last
completed stage), `file`, `line`, `function`, `violated_contract`,
`counter_example` (Z3 model values, or `null`), `binary_path` (output path
on successful build, else `null`), and `error` (human-readable message or
`null`). Exit codes are unchanged (`0` verified, `1` any failure).

Both commands also accept `--freeze-contracts <ref.kerb>`: the reference
file and the target file are parsed, and every function's `requires` and
`ensures` clauses are compared by normalized AST equality (spans ignored).
If any reference function is missing or had a contract clause removed,
weakened, or modified, the command aborts with exit code `1` **before**
typechecking, verification, code generation, or build (Stage 1 in `--json`
output). `--freeze-contracts` composes with `--json`.

---

## 6. Standard Built-in Primitives (v1.5)

All built-in primitives are implemented in `runtime/kerb_kernels.c`, carry built-in Z3 contracts enforced automatically at every call site in Stage 3, and are called directly from the generated C99 (Kerb code and kernels are both C — no glue layer). In Stage 6, `angr` hooks each kernel call as its contract instead of executing the kernel body.

### 6.1 Weights & Tensor Primitives

```go
// Opens and memory-maps a binary weight file (read-only).
fn weights_open(path str) ToolResult<Weights>
    requires str_len(path) > 0

// Creates a zero-copy 2D f32 Tensor view into a mapped Weights file.
fn weights_slice_f32(w Weights, offset int, rows int, cols int) Tensor<f32, [rows, cols]>
    requires offset >= 0
    requires rows > 0 && cols > 0
    requires offset + (rows * cols * 4) <= w.size
    ensures  result.rows == rows && result.cols == cols

// Creates a zero-copy 3D f32 Tensor view into a mapped Weights file.
fn weights_slice_f32_3d(w Weights, offset int, d0 int, d1 int, d2 int) Tensor<f32, [d0, d1, d2]>
    requires offset >= 0
    requires d0 > 0 && d1 > 0 && d2 > 0
    requires offset + (d0 * d1 * d2 * 4) <= w.size
    ensures  result.dim0 == d0 && result.dim1 == d1 && result.dim2 == d2

// Creates a zero-copy 4D f32 Tensor view into a mapped Weights file.
fn weights_slice_f32_4d(w Weights, offset int, b int, h int, t int, d int) Tensor<f32, [b, h, t, d]>
    requires offset >= 0
    requires b > 0 && h > 0 && t > 0 && d > 0
    requires offset + (b * h * t * d * 4) <= w.size
    ensures  result.dim0 == b && result.dim1 == h && result.dim2 == t && result.dim3 == d

// Dequantizes a 4-bit quantized weight slice into an f32 Tensor.
fn weights_dequant_q4(w Weights, offset int, rows int, cols int) Tensor<f32, [rows, cols]>
    requires offset >= 0
    requires rows > 0 && cols > 0
    requires (rows * cols) % 2 == 0
    requires rows * cols <= 9223372036854775807
    requires offset + ((rows * cols) / 2) <= w.size
    ensures  result.rows == rows && result.cols == cols

// AVX2-accelerated matrix multiplication: [M, K] * [K, N] -> [M, N].
fn matmul(a Tensor<f32, [M, K]>, b Tensor<f32, [K, N]>) Tensor<f32, [M, N]>
    requires a.cols == b.rows
    ensures  result.rows == a.rows && result.cols == b.cols

// Batched 4D AVX2/OpenMP matrix multiplication: [B, H, M, K] * [B, H, K, N] -> [B, H, M, N].
fn matmul_batched_4d(a Tensor<f32, [B, H, M, K]>, b Tensor<f32, [B, H, K, N]>) Tensor<f32, [B, H, M, N]>
    requires a.dim0 == b.dim0 && a.dim1 == b.dim1 && a.cols == b.rows
    ensures  result.dim0 == a.dim0 && result.dim1 == a.dim1 && result.rows == a.rows && result.cols == b.cols

// Transposes the last two dimensions of a 4D f32 tensor: [B, H, T, D] -> [B, H, D, T].
fn transpose_4d_last2(x Tensor<f32, [B, H, T, D]>) Tensor<f32, [B, H, D, T]>
    ensures result.dim0 == x.dim0 && result.dim1 == x.dim1 && result.dim2 == x.dim3 && result.dim3 == x.dim2

// Multiplies every element of a 4D f32 tensor by scalar factor.
fn scale_4d(x Tensor<f32, [B, H, T, D]>, factor f32) Tensor<f32, [B, H, T, D]>
    ensures result.dim0 == x.dim0 && result.dim1 == x.dim1 && result.dim2 == x.dim2 && result.dim3 == x.dim3

// Last-axis (row-wise) Softmax over a 4D f32 tensor [B, H, T, S].
fn softmax_4d(x Tensor<f32, [B, H, T, S]>) Tensor<f32, [B, H, T, S]>
    ensures result.dim0 == x.dim0 && result.dim1 == x.dim1 && result.dim2 == x.dim2 && result.dim3 == x.dim3

// Element-wise tensor addition.
fn tensor_add(a Tensor<f32, [M, N]>, b Tensor<f32, [M, N]>) Tensor<f32, [M, N]>
    requires a.rows == b.rows && a.cols == b.cols
    ensures  result.rows == a.rows && result.cols == a.cols

// Element-wise ReLU activation.
fn relu(x Tensor<f32, [M, N]>) Tensor<f32, [M, N]>
    ensures result.rows == x.rows && result.cols == x.cols

// Row-wise Softmax activation.
fn softmax(x Tensor<f32, [M, N]>) Tensor<f32, [M, N]>
    ensures result.rows == x.rows && result.cols == x.cols

// Prints an f32 tensor row-by-row to stdout (space-separated %.7g
// values, one row per line).
fn tensor_print(t Tensor<f32, [M, N]>) int
    ensures result == 0

// Prints a 4D f32 tensor slice-by-slice ([B, H] headers + [T, D] rows) to stdout.
fn tensor_print_4d(t Tensor<f32, [B, H, T, D]>) int
    ensures result == 0
```

### 6.2 AI Coding-Tool & OS Primitives

```go
fn str_len(s str) int
    ensures result >= 0

fn fs_read(path str) ToolResult<str>
    requires str_len(path) > 0

fn fs_write(path str, content str) ToolResult<bool>
    requires str_len(path) > 0

fn fs_append(path str, content str) ToolResult<bool>
    requires str_len(path) > 0

fn exec_cmd(cmd str) ToolResult<str>
    requires str_len(cmd) > 0

fn print(msg str) int
    ensures result == 0

// Pure sandbox predicate (usable in requires/ensures and if conditions):
// true only if both paths are non-empty and NUL-free, target has no ".."
// segments, and target is a safe relative path or starts with root on a
// '/' boundary. Modeled in Stage 3 as an uninterpreted pure predicate.
fn path_safe(root str, target str) bool

// Pure sandbox predicate: true only if cmd starts with prefix and
// contains no shell metacharacters (';', '|', backtick, "$(", "&&",
// newline). Modeled in Stage 3 as an uninterpreted pure predicate.
fn cmd_allowed(prefix str, cmd str) bool

// Zero-initialized slice constructors (Slice<int>, Slice<f32>, Slice<bool>).
fn slice_zeros_int(n int) Slice<int>
    requires n >= 0
    ensures  result.len == n

fn slice_zeros_f32(n int) Slice<f32>
    requires n >= 0
    ensures  result.len == n

fn slice_zeros_bool(n int) Slice<bool>
    requires n >= 0
    ensures  result.len == n
```

**Purity:** `path_safe` and `cmd_allowed` are pure predicates: they have no
I/O, no allocation, and no side effects, and are permitted inside
`requires`/`ensures` (Section 5.1) and in ordinary `if` conditions.

**Z3 symbolic semantics (Stage 3):** strings are modelled by length only
(`SymStr`), so both predicates are **uninterpreted pure functions**:
`path_safe(root_sym, target_sym) -> Bool` and
`cmd_allowed(prefix_sym, cmd_sym) -> Bool` over the abstract string values,
with a fresh `Bool` for each distinct argument pair and no axioms relating
them to the lengths. A sandboxed call such as
`fs_write(target, ...)` under a callee clause `requires path_safe(root,
target)` therefore proves only if the caller either (a) carries
`path_safe(root, target)` in its own `requires`, or (b) guards the call
with `if path_safe(root, target) { ... }` so the branch path condition
asserts the same predicate. Unguarded calls fail at Stage 3.

**C99 runtime rules (Stage 4/5):** `kerb_path_safe` returns `true` only if
`root.len > 0`, `target.len > 0`, neither contains a NUL byte, `target`
contains no `..` path segment (a `/`-separated component equal to `..`),
and `target` is either a safe relative path (not starting with `/`, hence
resolved under `root` when joined) or starts with `root` ending on a `/`
directory boundary. `kerb_cmd_allowed` returns `true` only if
`prefix.len > 0`, `cmd.len >= prefix.len`, `cmd` starts with `prefix`, and
`cmd` contains none of `;`, `|`, `` ` ``, `$(`, `&&`, or a newline.
Stage 6 hooks both kernels as their contracts (`ensures` are definitional:
the predicates are the contracts).

### 6.3 Everyday Stdlib & Self-Hosting Compiler Primitives (v1.4–v1.6)

```go
// Pure CLI argument count (process argc >= 0; usable in requires/ensures/invariant).
fn arg_count() int
    ensures result >= 0

// Returns CLI argument i as a string (requires 0 <= i < arg_count()).
// Modeled in Stage 3 with index-keyed symbolic identity so distinct indices do not alias.
fn arg_at(i int) str
    requires i >= 0 && i < arg_count()
    ensures  str_len(result) >= 0

// Concatenates two strings (enforces int64 overflow safety on str_len(a) + str_len(b)).
fn str_concat(a str, b str) str
    ensures str_len(result) == str_len(a) + str_len(b)

// Formats a 64-bit signed integer in decimal (always non-empty).
fn int_to_str(n int) str
    ensures str_len(result) > 0

// Reads an environment variable (requires non-empty name).
fn env_get(name str) ToolResult<str>
    requires str_len(name) > 0

// Pure byte inspection at index i (0..255; usable in contracts and while conditions).
fn str_byte_at(s str, i int) int
    requires i >= 0 && i < str_len(s)
    ensures  result >= 0 && result <= 255

// Pure substring view [start, end) into s (usable in contracts).
fn str_slice(s str, start int, end int) str
    requires start >= 0 && end >= start && end <= str_len(s)
    ensures  str_len(result) == end - start

// Allocates a zero-initialized Slice<str> of length n (each element starts as "" of length 0).
fn slice_zeros_str(n int) Slice<str>
    requires n >= 0
    ensures  result.len == n

// Runs a shell command and returns its exit status code (or -1 on spawn/signal failure).
fn exec_cmd_status(cmd str) int
    requires str_len(cmd) > 0
```

---

## 7. Reference Examples

### 7.1 Verified AI Linear Layer (`examples/linear_layer.kerb`)

```go
fn linear_relu(
    x Tensor<f32, [M, K]>,
    w Weights,
    offset int,
    out_dim int
) Tensor<f32, [M, out_dim]>
    requires offset >= 0
    requires out_dim > 0
    requires offset + (x.cols * out_dim * 4) <= w.size
    ensures  result.rows == x.rows && result.cols == out_dim
{
    let w_mat = weights_slice_f32(w, offset, x.cols, out_dim)
    let prod = matmul(x, w_mat)
    return relu(prod)
}
```

### 7.2 Failing Shape Proof (`examples/broken_shape.kerb`)

```go
fn broken_linear(
    x Tensor<f32, [M, K]>,
    w Weights,
    offset int,
    out_dim int
) Tensor<f32, [M, out_dim]>
    requires offset >= 0
    requires out_dim > 0
    requires offset + (out_dim * x.cols * 4) <= w.size
{
    // BUG: rows and cols are swapped. matmul requires x.cols == w_mat.rows.
    let w_mat = weights_slice_f32(w, offset, out_dim, x.cols)
    return matmul(x, w_mat)
}
```

**Expected `kerbc` Output:**

```text
[VERIFY FAILED] examples/broken_shape.kerb:12 in broken_linear
  Violated contract: matmul requires a.cols == b.rows
  Counter-example:
    x.cols  = 4
    out_dim = 8
Build aborted at Stage 3 (Z3). No C generated. No binary emitted.
```

### 7.3 Verified AI Agent File Tool (`examples/safe_file_tool.kerb`)

```go
fn write_generated_code(path str, code str, max_bytes int) ToolResult<bool>
    requires max_bytes > 0
    requires str_len(path) > 0
    requires str_len(code) <= max_bytes
{
    return fs_write(path, code)
}

fn main() int {
    let res = write_generated_code("hello.txt", "verified by kerb", 1024)
    match res {
        ok(saved) => {
            print("File written successfully.")
            return 0
        }
        err(msg) => {
            print(msg)
            return 1
        }
    }
}
```

### 7.4 Machine-Code Confirmation Failure (`angr`, Stage 6)

Stage 6 exists to catch a hypothetical codegen/compiler defect: source-level Z3 proof passed, C compiled, but the ELF's real instructions disagree with the contract. Example output:

```text
[BINARY VERIFY FAILED] build/safe_file_tool: write_generated_code
  Stage 6 (angr): path violates ensures (result mentions uninitialized err message)
  ...
Binary deleted. Build aborted. No binary emitted.
```

`kerbc build` then exits with status code `1`; the `-o` output path does not exist afterwards.

### 7.5 Verified Sandbox Agent (`examples/sandboxed_agent.kerb`, v1.1)

```go
fn write_in_sandbox(root str, target str, content str) ToolResult<bool>
    requires path_safe(root, target)
    requires str_len(root) > 0
    requires str_len(target) > 0
{
    return fs_write(target, content)
}

fn run_allowed(prefix str, cmd str) ToolResult<str>
    requires cmd_allowed(prefix, cmd)
    requires str_len(prefix) > 0
    requires str_len(cmd) > 0
{
    return exec_cmd(cmd)
}

fn main() int {
    let root = "workspace"
    let target = "workspace/out.txt"
    if path_safe(root, target) {
        let written = write_in_sandbox(root, target, "sandboxed hello")
        match written {
            ok(saved) => {
                if cmd_allowed("printf ", "printf 'sandbox ok'") {
                    let ran = run_allowed("printf ", "printf 'sandbox ok'")
                    match ran {
                        ok(out) => {
                            print(out)
                            return 0
                        }
                        err(msg) => {
                            print(msg)
                            return 2
                        }
                    }
                } else {
                    print("command not allowed")
                    return 4
                }
            }
            err(msg) => {
                print(msg)
                return 3
            }
        }
    } else {
        print("path not safe")
        return 1
    }
}
```

Removing either guard (or the callee's `requires path_safe(...)` /
`requires cmd_allowed(...)` clause) makes Stage 3 fail with a
counter-example model of the uninterpreted predicate; no C or binary is
emitted.

---

## 8. Self-Hosting Status (`v2.0.0`) & Post-`v2.0` Planned Features

With `v2.0.0`, Kerb achieves a fixed-point self-hosting bootstrap (`compiler/*.kerb`): native `kerbc` compiles itself (Stages 1–6) and emits byte-for-byte identical C99 across bootstrap generations while emitting SMT-LIB2 to the native `z3` CLI for Stage 3 and invoking external `verify_binary.py` (`angr`) for Stage 6.

### Post-`v2.0` Planned Extensions (`v2.1`–`v2.5`)

- **Dual-solver Stage 3 cross-checking (`v2.1.0`):** Optional `--dual-solver` execution checking every Stage 3 SMT-LIB2 obligation independently under both `z3` and `cvc5`, backed by an automated soundness-mutation suite (`tests/test_soundness_fuzz.py`) enforcing 0% false accepts.
- **Proven-unchecked bounds semantics (`v2.2.0`):** Preserve mandatory compile-time Z3 verification (`0 <= idx && idx < s.len`) on every `Slice<T>` access while allowing Stage 4 to emit zero-overhead unchecked inline accesses once bounds are statically proven.
- **`spec fn` pure reference functions (`v2.3.0`):** Side-effect-free `spec fn` declarations usable in contract clauses (`ensures result == ref_spec(...)`) to prove equivalence between optimized implementations and concise audit specifications.
- **Verified `kerb.toml` package imports (`v2.4.0`):** Package-qualified `import` resolution driven by a `kerb.toml` manifest and Git-tag/SHA-256 lockfile where `kerbc pkg install` runs full Z3 + `angr` verification on every dependency prior to linking.
- **Cross-platform OS targets & hardware-gated GPU backends (`v2.5.0`):** Portable `#ifdef _WIN32` / `#ifdef __APPLE__` / POSIX Plane B abstractions for Linux, macOS, and Windows, plus optional `dlopen` CUDA/ROCm compute backends gated on real NVIDIA/AMD hardware `< 1e-5` parity testing.