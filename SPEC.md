# Kerb (`.krb`) — v3.0.1 Language Specification

## 1. Overview

This document defines the lexical structure, grammar, static type system, contract verification semantics, and built-in primitives for **Kerb v3.0.1** — a fast, auditable, formally verified Go-lite language built for AI-assisted software development (any project), with first-class AI model (`Tensor`/`Weights`) and coding-agent sandbox primitives.

Kerb is self-hosted in `compiler/*.krb` (`lexer.krb`, `parser.krb`, `typecheck.krb`, `verifier.krb`, `codegen_c.krb`, `kerbc_main.krb`; `kerbc.py` + `src/` remain as the Python bootstrap compiler): Stages 1–2 parse and statically type/purity check `.krb` sources (including pure, non-recursive, ghost-only `spec fn` declarations) → Stage 3 emits portable `(set-logic ALL)` SMT-LIB2 obligations to native `z3` (and independently to `cvc5` when `--dual-solver` is enabled, unfolding `spec fn` calls symbolically and proving all contracts before any C exists) → Stage 4 erases `spec fn`s completely and streams deterministic C99 with zero-cost proven-unchecked slice accessors → Stage 5 compiles with `gcc`/`clang` alongside `runtime/kerb_kernels.c` → Stage 6 invokes external `angr` (`src/verify_binary.py`) to confirm the actual x86-64 ELF (evaluating `spec fn` bodies symbolically and verifying machine-level slice bounds checking). No binary survives a failed gate at any stage.

---

## 2. Lexical Structure

### 2.1 File Format & Comments

* **Extension:** `.krb` (UTF-8 encoded; `.kerb` is accepted as a backward-compatible legacy alias on the CLI).
* **Line Comments:** `// ...` until newline. (No block comments to keep lexing unambiguous.)
* **Statement Termination:** Newline-delimited (Go-style). Semicolons are not required. Newlines are ignored inside `(...)` and `[...]` (e.g., multi-line parameter lists and tensor dimension lists) and between `requires`/`ensures` clauses and the following block, matching multi-line signatures such as `examples/linear_layer.krb`.

### 2.2 Reserved Keywords

```text
fn       spec     struct   import   let      mut      if       else     while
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
Program        ::= { ImportDecl } { StructDecl | FunctionDecl | SpecFuncDecl }

ImportDecl     ::= "import" StringLit
StructDecl     ::= "struct" Ident "{" { FieldDecl } "}"
FieldDecl      ::= Ident Type

FunctionDecl   ::= "fn" Ident "(" [ ParamList ] ")" Type
                   { ContractClause }
                   Block

SpecFuncDecl   ::= "spec" "fn" Ident "(" [ ParamList ] ")" Type Block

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

SliceElem      ::= "int" | "f32" | "bool" | "str"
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

* `import "rel/path.krb"` resolves relative to the importing file's directory (canonicalized via absolute path) and loads transitively.
* Already-loaded canonical modules are deduplicated (diamond imports load once).
* Circular imports are rejected at Stage 1 with the exact import cycle; missing files are rejected at Stage 1; duplicate top-level `fn` or `struct` names across loaded modules are rejected (only the entry file may provide `main`).
* **Package imports (`kerb.toml` / `kerb.lock`, v2.4):** An import that does not end in `.krb`/`.kerb` and does not start with `./`, `../`, or `/` (e.g., `import "safe_math"` or `import "safe_math/ops"`) is resolved against the enclosing project's `kerb.toml` + `kerb.lock`. Before parsing any imported package, `kerbc` recomputes `tree_sha256` over sorted `kerb.toml` + `*.krb` files and fails closed with `[PKG ERROR]` (Stage 1, zero C/binary produced) if `kerb.lock` is missing, the package is unlocked, or the hash mismatches. No network access occurs during `check`, `build`, or `run`.

### 3.1 Package Manifest (`kerb.toml`), Lockfile (`kerb.lock`) & `kerbc pkg`

* **`kerb.toml`** (strict auditable TOML subset, no install hooks or scripts):
  * `[package]` requires `name` (`[a-z][a-z0-9_]*`), `version`, and relative `.krb` `entry`.
  * `[dependencies]` maps `[a-z][a-z0-9_]*` names to either `{ path = "..." }` or `{ git = "<url>", rev = "<40-hex-sha>" }` (floating branches/unpinned tags, duplicate names, dependency cycles, and shell metacharacters are rejected).
* **`kerb.lock`**: deterministic sorted `[[package]]` entries recording `name`, `version`, `source` (`path:...` or `git+<url>#<rev>`), `entry`, `tree_sha256`, `contracts_sha256` (canonical digest of exported `struct`s, `spec fn`s, and `fn` contracts), and `verified_by` (`z3` or `z3+cvc5` + `kerbc 3.0.1`).
* **`kerbc pkg` subcommands** (supporting `--json` and `--dual-solver`):
  * `kerbc pkg init <name>` — scaffolds `kerb.toml` and `src/main.krb` (fails if `kerb.toml` already exists).
  * `kerbc pkg install [--dual-solver] [--json]` — resolves deps (cloning pinned git deps into `.kerb/pkg/<name>@<rev>` with `core.hooksPath=/dev/null` and verifying `HEAD == rev`), runs Stage 1–3 verification on every `.krb` module in each dep, cleans up staged dirs and writes no `kerb.lock` on any failure.
  * `kerbc pkg verify [--dual-solver] [--json]` — checks `tree_sha256`, `contracts_sha256`, and re-runs Stage 1–3 verification for every locked dependency.
  * `kerbc pkg list [--json]` — displays locked dependencies, versions, sources, and SHA-256 hashes.

---

## 4. Static Type System & Mutability

Kerb v3.0.1 has **no implicit type conversions** and **no `null` / `nil`**.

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
  * `DType` is one of `f32` (4 bytes/elem, executed in Plane B runtime kernels), `i8` (1 byte/elem, reserved/parsed at the type level only — no `i8` runtime compute kernels yet), or `q4` (4-bit quantized, 0.5 bytes/elem, requires even element count, unpacked to `f32` by `weights_dequant_q4`).
  * C99 mapping: `KerbTensor { int64_t id; int64_t rank; int64_t dims[4]; }` (`48` bytes, `MEMORY`-class in Stage 6), a handle into the fixed arena in `runtime/kerb_kernels.c`.
  * **Stage split:** Stage 2 (`typecheck.py`) validates the `DType` and exact rank (2D vs. 3D vs. 4D); Stage 3 (`verifier.py` + Z3) proves all dimension equalities and shape compatibility — e.g., `examples/broken_shape.krb` typechecks cleanly and aborts at Stage 3.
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
  * C99 mapping: `KerbSlice { int64_t id; int64_t len; }` backed by the slice arena in `runtime/kerb_kernels.c` (`kerb_slice_zeros_*`, `kerb_slice_clone_*`, `kerb_slice_get_*`, `kerb_slice_set_*`). To match Z3's value-copied `z3.Array` semantics without sacrificing zero-copy hot loops, Stage 4 emits `kerb_slice_clone_*` when copying a `Slice<T>` binding/field or on entry to functions that mutate or forward a `Slice<T>` parameter; slice/string OOM or arena exhaustion fails closed via `abort()`.

---

## 5. Contract & Verification Semantics

### 5.1 Preconditions (`requires`) and Postconditions (`ensures`)

* A function may have zero or more `requires` clauses (logically conjoined with `&&`).
* A function may have zero or more `ensures` clauses (logically conjoined with `&&`).
* Inside `ensures`, the reserved identifier `result` refers to the function's return value.
* **Purity Rule:** Only pure expressions (arithmetic, comparisons, boolean logic, `str_len`, `str_byte_at`, `str_slice`, `path_safe`, `cmd_allowed`, `arg_count`, user-defined `spec fn` calls, `.rows`, `.cols`, `.dim0`–`.dim3`, `.size`, `.len`, and struct field access `s.field`) are permitted inside `requires`, `ensures`, `invariant`, and `decreases`. Slice indexing `s[i]` is not permitted inside contract clauses.

### 5.1.1 Pure Reference Specifications (`spec fn`)

`spec fn name(params...) ReturnType { body }` declares a **strictly pure, non-recursive, ghost-only** reference specification function (no `requires`/`ensures` clauses on `spec fn` itself; only `spec fn` cannot be named `main`):

* **Body purity (Stage 2):** Only immutable `let` bindings, `if`/`else` (`else if`) branching, `return` statements, literals, field accesses, struct literals, and calls to pure built-ins (`str_len`, `str_byte_at`, `str_slice`, `path_safe`, `cmd_allowed`, `arg_count`) or other `spec fn`s are allowed. I/O calls, runtime-only function calls, `let mut`, assignments, `while` loops, `match`, bare expression statements, and slice indexing `s[i]` are rejected at Stage 2. Every path must return a value.
* **No recursion (Stage 2):** Direct and mutual recursion among `spec fn`s is rejected at Stage 2 via DFS cycle detection so symbolic unfolding always terminates.
* **Ghost-only visibility (Stage 2):** `spec fn`s may only be called inside `requires`, `ensures`, `invariant`, `decreases`, and other `spec fn` bodies. Calling a `spec fn` from executable runtime code is a Stage 2 error.
* **Symbolic unfolding (Stage 3, `z3` + `cvc5`):** `spec fn`s are not verified standalone (since they carry no `requires`); instead, each call site unfolds/inlines the `spec fn` body into exact portable SMT-LIB2 `(set-logic ALL)` `ite` expressions under the caller's path conditions and `requires`, enforcing `int64_t` overflow and division-by-zero safety along taken branches.
* **Complete ghost erasure (Stage 4):** Stage 4 emits zero C99 declarations, signatures, or bodies for `spec fn`s — zero runtime overhead.
* **Symbolic binary confirmation (Stage 6, `angr`):** `eval_binary_expr` evaluates `spec fn` calls inside `requires`/`ensures` directly on symbolic `angr` values (inlining the pure AST body with `claripy.If`), confirming the compiled x86-64 ELF machine code satisfies `ensures result == ref_spec(...)`. The Stage 6 handshake counts only non-spec runtime functions.
* **Freeze protection:** `--freeze-contracts <ref.krb>` locks every `spec fn` signature and normalized body alongside `struct` definitions and `fn` contracts so agents cannot cheat equivalence proofs by editing the specification.

### 5.2 Modular Verification Obligations

For every function `f`:

1. **Call-Site Obligation:** At every call `g(args...)` inside `f`, Z3 must prove that `f`'s `requires` + current `if`/`else` path conditions + prior `ensures` facts imply `g`'s `requires`.
2. **Return Obligation:** On every return path of `f`, Z3 must prove that `f`'s `requires` + path conditions + called functions' `ensures` imply `f`'s `ensures`.
3. **Division Safety:** For any `/` or `%` expression `a / b`, Z3 automatically enforces an implicit obligation `b != 0` (`b != 0.0` for `f32` division). Because Stage 3 models `f32` as exact reals rather than IEEE-754 floats, `f32` equality and relational comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`) are **forbidden inside `requires`, `ensures`, and `invariant` contracts**.
4. **Overflow & Contract Safety:** For every arithmetic operation (including inside `requires`, `ensures`, and `invariant` contracts), Z3 must prove the result stays within the `int64_t` range `[-2^63, 2^63 - 1]` (Section 4.1), including derived byte counts such as `rows * cols * 4` and the `INT64_MIN / -1` corner case. Safety obligations (bounds, div-by-zero, overflow) are also enforced inside contract expressions themselves. `weights_slice_f32*` additionally require `offset % 4 == 0` (checked both in Stage 3 and at runtime before casting to `float *`).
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

**Gate 2 — Native C99 build (Stage 5):** system `cc` (tested with GCC 13.3.0; `clang` untested) compiles `runtime/kerb_kernels.c` (Plane B) with `-std=c99 -O3 -mavx2 -mfma -fopenmp -Wall -Werror -c` and the generated C99 (Plane A) with `-std=c99 -O1 -fno-unroll-loops -Wall -Werror -c`, then links both object files with `-fopenmp -lm`. Any diagnostic fails the build and no binary is promoted.

**Gate 3 — Machine-code confirmation (Stage 6, `verify_binary.py` + `angr`):** Immediately after compilation, `angr` loads the actual x86-64 ELF and symbolically executes each compiled Kerb function's real instructions, with `kerb_kernels.c` calls hooked as contracts (so execution never stalls on AVX2 loops) and inputs constrained by each function's `requires`. For functions containing `while` loops, Stage 4 emits lightweight cut-point calls (`kerb_loop_cutpoint`) at loop headers, body entries, and exits, allowing Stage 6 to verify loops inductively (base case, havoc + invariant assumption, step invariant + `0 <= new_dec < old_dec`, and post-loop `invariant && !cond`) without path explosion. If the machine code violates an `ensures` or loop obligation, reaches a crash/invalid path, or cannot be fully confirmed within budget, `kerbc` **deletes the binary and aborts the build** with the failing function/path. Only a binary that passes all three gates is delivered. Two implementation rules make Stage 6 possible: Stage 4 marks every generated Kerb function (except C `main`) with `__attribute__((noinline, used))` so optimization passes cannot inline functions or emit `.constprop`/`.isra` clones that would break symbol lookup; and Stage 6 sets up entry states per the System V AMD64 ABI — MEMORY-class structs over 16 bytes (`KerbTensor`, `KerbToolResult_T`, and user `struct`s `> 16` bytes) are passed by stack contents and returned via a hidden `sret` pointer, register-class structs `<= 16` bytes (`KerbStr`, `KerbWeights`, `KerbSlice`, and small user `struct`s) are packed into GP/SSE eightbyte registers, while symbolic `KerbStr` data pointers are backed by concrete zeroed scratch memory so string arguments never fault on unconstrained pointers.

### 5.4 CLI Diagnostics (`--json`, `--freeze-contracts`)

`kerbc check` and `kerbc build` accept `--json`, which emits exactly one
JSON object to stdout on both success and failure with fields `status`
(`"verified"`/`"failed"`), `stage` (1–6, the failing stage or the last
completed stage), `file`, `line`, `function`, `violated_contract`,
`counter_example` (Z3 model values, or `null`), `binary_path` (output path
on successful build, else `null`), and `error` (human-readable message or
`null`). Exit codes are unchanged (`0` verified, `1` any failure).

Both commands also accept `--freeze-contracts <ref.krb>`: the reference
file and the target file are parsed, and every `struct`, every `spec fn`
(signature and normalized body), and every function's `requires` and
`ensures` clauses are compared by normalized AST equality (spans ignored).
If any reference `struct`, `spec fn`, or function is missing or had a
specification body or contract clause removed, weakened, or modified, the
command aborts with exit code `1` **before** verification, code generation,
or build (Stage 1 in `--json` output). `--freeze-contracts` composes with
`--json` and `--dual-solver`.

---

## 6. Standard Built-in Primitives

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

**C99 runtime rules (Stage 4/5):** `kerb_path_safe(root, target)` rejects
empty inputs, embedded NUL bytes, and `..` segments; canonicalizes both
`root` and `target` via `realpath()` (resolving relative paths against CWD
and falling back to `realpath()` on the nearest existing parent directory
while rejecting dangling symlinks); and returns `true` only if the resolved
`target` equals canonical `root` or starts with canonical `root + "/"`
(blocking `/tmp/root2` prefix spoofing and relative/symlink escapes).
`kerb_cmd_allowed(prefix, cmd)` rejects empty inputs, embedded NUL bytes,
and shell metacharacters (`&`, `>`, `<`, `$`, `` ` ``, `;`, `|`, `\n`,
`\r`, `(`, `)`), and requires `cmd` to match `prefix` on a word boundary
(exact match or followed by `' '`). Stage 6 hooks both kernels as their
contracts (`ensures` are definitional: the predicates are the contracts).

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

### 7.1 Verified AI Linear Layer (`examples/linear_layer.krb`)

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

### 7.2 Failing Shape Proof (`examples/broken_shape.krb`)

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
[VERIFY FAILED] examples/broken_shape.krb:12 in broken_linear
  Violated contract: matmul requires a.cols == b.rows
  Counter-example:
    x.cols  = 4
    out_dim = 8
Build aborted at Stage 3 (Z3). No C generated. No binary emitted.
```

### 7.3 Verified AI Agent File Tool (`examples/safe_file_tool.krb`)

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

### 7.5 Verified Sandbox Agent (`examples/sandboxed_agent.krb`, v1.1)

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

## 8. Soundness & Policy Sandbox Closure (`v2.6.0`–`v2.6.3`), `v2.0`–`v2.5` Status & Known Limits

With **`v2.6.0`–`v2.6.3`**, Kerb closes all confirmed findings from the independent security audits in lockstep across `src/`, `compiler/*.krb`, and `runtime/kerb_kernels.{h,c}`:

* **Universal `Slice<T>`, struct-slice, & `ToolResult` isolation (zero aliasing or `Err`-clone holes):** Stage 4 emits `kerb_clone_<StructName>(x)` deep-cloners for every user `struct` containing `Slice<T>` fields and conditional `__attribute__((unused)) static <TRType> kerb_clone_<TRType>(<TRType> x)` helpers for every `ToolResult<T>` whose inner type contains a slice (returning `x` untouched when `!x.is_ok`, avoiding multiple evaluation and `Err`-path `SIGABRT` on uninitialized handles). Cloning is applied on `let`/`let mut`/assignment, field assignment (`box.v = a`), `match ok(v)` binding isolation, **`return`** (for slices, slice-containing structs, and `ToolResult`), **`StructLit` field initialization** (`Box { v: a }`), `FieldAccess` arguments passed to user-defined functions (`foo(box.v)`), **duplicate `Ident` arguments in the same user-function call** (`boom(b, b, c)` / `boom(s, s, c)`), and function entry for mutated/forwarded/returned `Slice<T>` parameters. Stage 3 performs per-parameter may-mutate bitmask analysis, havocs mutated `Slice<T>` fields of struct arguments after callee calls (preserving `.len`), and includes callee-mutated `Ident` arguments inside `while` loop conditions and bodies in `modified` (`_assigned_vars_expr` / `collect_assigned_expr`). Stage 6 (`src/verify_binary.py`) zero-fills concrete small `slice_zeros_*` backing buffers (`<= 64` elements) so proven bounds hold at machine-code level.
* **`--freeze-contracts` closure:** Both `kerbc.py` and `compiler/kerbc_main.krb` always compare exact clause count and normalized AST expressions for **both** `requires` and `ensures`, even when the frozen reference has `0` clauses of that kind — rejecting added `requires` clauses.
* **Host-enforced `--sandbox --policy <file.toml>` (deny-by-default allowlist):** Passing `--sandbox` to `check`/`build`/`run` **requires** `--policy <file.toml>` (fail closed exit `1` if missing or invalid). Legacy shell execution (`exec_cmd`/`exec_cmd_status`) and `env_get` are **forbidden** at Stage 3 under `--sandbox`; only shell-less `exec_argv(prog, args)` guarded by `argv_allowed` and `fs_read`/`fs_write`/`fs_append`/`weights_open` guarded by `path_safe` are permitted (negated or disjunctive guards fail closed). Stage 4 bakes the host TOML policy (`[sandbox]` `allowed_roots` and `[[sandbox.allow_cmd]]` with `prog`, `allowed_subcommands`, `allowed_flags`, `allow_path_args`) into static read-only `kerb_policy_roots[]` / `KerbPolicyCmd` tables via `kerb_set_sandbox_policy`. At runtime, `kerb_path_safe` collapses repeated slashes (`//`), resolves `..` and symlinks (`realpath` + `lstat` on POSIX; `CreateFileA(..., FILE_FLAG_BACKUP_SEMANTICS)` + `GetFinalPathNameByHandleA` + `FILE_ATTRIBUTE_REPARSE_POINT` rejection on `_WIN32`), and verifies containment in `kerb_policy_roots[]` (so `path_safe("/", "/etc/passwd")` returns `false`); policy checks execute before any heap allocation (`kerb_dup_cstr`), `kerb_env_get` fails closed, `kerb_fs_read`/`kerb_exec_cmd`/`kerb_exec_argv` intern successful I/O buffers via `kerb_intern_owned` (ASan+LSan+UBSan clean), and `kerb_argv_allowed` / `kerb_exec_argv` enforce exact `prog`, required non-empty `allowed_subcommands` (`seen_sub`), `allowed_flags`, reject leading `'`/`"` args, require `allow_path_args` + `kerb_policy_path_ok` on positional args, capture stdout via `pipe`/`fork`/`execvp` (`EINTR`-safe `waitpid`) on POSIX and `CreatePipe`/`CreateProcessA` with Win32 quoting on `_WIN32`.
* **Recursive termination (`decreases`):** `fn` declarations accept at most one `decreases <int expr>` clause (multiple `decreases` clauses are rejected). Both direct self-recursion and SCC-based mutual recursion **unconditionally** require `decreases`, and Stage 3 proves `entry_decreases >= 0` plus `0 <= callee_dec < entry_decreases` at intra-SCC recursive call sites.
* **`f32` exact real model (explicit):** Stage 3 models `f32` values as exact mathematical reals (`z3.Real`) for non-zero divisor checks — **not** bit-exact IEEE-754 floating-point rounding. Equality and relational comparisons on `f32` remain forbidden inside contracts.
* **Verification status & CI:** Linux x86-64 (`AVX2+FMA+OpenMP` and scalar no-OpenMP fallback, parity `< 1e-6`) is **locally verified**. `.github/workflows/ci.yml` runs the **full** `pytest tests/` suite on `ubuntu-latest`, plus `macos-latest` ARM64 (`NEON` + scalar) and `windows-latest` MinGW (`_WIN32` `AVX2+FMA` + scalar). Optional `dlopen` CUDA/ROCm GPU backends remain unimplemented and **hardware-gated**.

### 8.1 Two-Speed Pipeline & Proof Cache (`v3.0` Phase 1)

* **Out-of-repo proof cache layout:** Per-function Stage 3 receipts live strictly outside project checkouts at `$XDG_CACHE_HOME/kerb/v1` (default `$HOME/.cache/kerb/v1`) on Linux/macOS and `%LOCALAPPDATA%\kerb\cache\v1` on Windows. Repo-committed `.kerb/` directories are **never** read, loaded, or trusted. `KERB_CACHE_DIR` is honored **only** when `--allow-tool-overrides` is explicitly passed.
* **Integrity-checked, not tamper-proof:** receipts detect corruption and mismatches, but anyone who can write the cache directory can forge a correctly-keyed receipt because the proof key is a public SHA-256 over program data (no secret). `kerbc build`/`run` never read the cache, so release binaries are unaffected; CI and agent workflows that need writer-adversary resistance should use `kerbc build` or `check --no-cache`.
* **Plain UTF-8 JSON receipts & fail-closed validation:** Each entry `<cache_dir>/<64-hex>.json` is written atomically (temp file + rename) as plain UTF-8 JSON (`{"version", "key", "function", "solvers", "status": "verified"}`) — never code or pickles. On read, `kerbc` rejects symlinks, non-regular files, invalid/trailing JSON, and any mismatch on `key`, `status == "verified"`, `version`, `solvers`, or `function` (treating all anomalies as cache misses).
* **Canonical per-function SHA-256 key:** Hashes `kerbc` `VERSION`, active solvers (`["z3"]` or `["z3", "cvc5"]`), `--sandbox` flag, canonical `--policy` TOML allowlist hash, span-free normalized AST of function `f`, and transitive hashes of referenced `struct`s, `spec fn` definitions (signature + body), and each callee `g`'s parameter/return types, `requires`/`ensures`/`decreases` contracts, `may_mutate[g]` mask, and intra-SCC cycle status (excluding `g`'s body). Editing `f`'s body re-verifies only `f`; editing a contract/signature/`may_mutate`/`struct`/`spec fn` invalidates dependents.
* **Two-speed CLI enforcement:** `kerbc check` enables the proof cache by default (`--no-cache` disables it) and includes integer `cached_functions` and `checked_functions` fields in `kerbc check --json`. `kerbc build` and `kerbc run` **always** bypass the cache (`use_cache=False`) and run full Stage 3 + Stage 6 proofs. `kerbc cache status [--json] [--allow-tool-overrides]` and `kerbc cache clear [--json] [--allow-tool-overrides]` inspect and clear cached receipts.