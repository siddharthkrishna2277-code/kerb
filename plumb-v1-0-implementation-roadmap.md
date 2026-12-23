# Plumb (`.plmb`) — v1.0 Implementation Roadmap

## 1. Execution Rules & Constraints

This roadmap is designed for a solo developer (or AI coding agent) building **Plumb v1.0** on **Linux x86-64 (Intel Core i5-8250U, 12 GB RAM)**.

* **Zero Drift Policy:** Do not introduce LLVM-based toolchains, Rust, Go toolchains, or dynamic typing. Stick strictly to the finalized KISS stack: **Python 3 (`plumbc`) + `z3-solver` (MIT) + C99 via `gcc`/`clang` + `angr` (BSD-2-Clause) + `plumb_kernels.c` (MIT, C99/AVX2)**.
* **Hard Phase Gates:** Never start Phase $N+1$ until every automated test and verification gate in Phase $N$ passes with zero warnings.
* **RAM Budget:** Peak memory usage during any phase must remain under **2 GB** for compiler + Z3 + `angr` combined. In Stage 6, `angr` must hook `plumb_kernels.c` calls as contracts rather than symbolically executing AVX2 loops, so binary verification stays light.

---

## Phase 0: Environment & Toolchain Setup

**Goal:** Establish the repository layout, install `z3-solver` and `angr`, verify `gcc`/`clang` with AVX2, and prove the full native loop — trivial C99 $\to$ standalone ELF $\to$ loaded by `angr` — works on this machine.

### Deliverables

1. Initialize the directory structure defined in `ARCHITECTURE.md`:
   * `src/`, `runtime/`, `examples/`, `tests/`, `build/` (gitignored).
2. Create a Python virtual environment and install `z3-solver`, `angr`, and `pytest`:
   * `python3 -m venv .venv && source .venv/bin/activate`
   * `pip install z3-solver angr pytest`
3. Create `scripts/verify_toolchain.sh` to check:
   * `python3 --version` (Python 3)
   * `python3 -c "import z3; print(z3.get_version_string())"`
   * `python3 -c "import angr; print(angr.__version__)"`
   * `cc --version` (GCC or Clang with `-mavx2` support; the i5-8250U target is AVX2-capable)
   * A 1-line C99 "Hello World" compiles with `cc -O3 -mavx2 -Wall -Werror` into a standalone ELF, executes cleanly, and loads successfully in `angr` (`angr.Project(...)`).

### Phase 0 Gate (Must Pass)

* Running `bash scripts/verify_toolchain.sh` prints `ok` from a standalone x86-64 ELF binary with exit code `0`, and `angr` loads that binary without error.

---

## Phase 1: Frontend — Lexer, AST, & Recursive-Descent Parser

**Goal:** Parse any valid Plumb v1.0 source file (`.plmb`) into an immutable, span-annotated Abstract Syntax Tree (AST), including `requires`/`ensures` clauses, `Tensor<DType, [R, C]>`, `Weights`, and `ToolResult<T>`.

### Deliverables

1. **`src/ast_nodes.py`**
   * Define `@dataclass(frozen=True)` nodes with `Span(file, line, col)`:
     * `Program`, `FunctionDecl`, `Param`, `ContractClause(kind, expr)`
     * Types: `ScalarType`, `TensorType(dtype, dims)`, `WeightsType`, `ToolResultType(inner)`
     * Statements: `LetStmt`, `ReturnStmt`, `IfStmt`, `MatchStmt`, `ExprStmt`
     * Expressions: `IntLit`, `FloatLit`, `BoolLit`, `StrLit`, `Ident`, `UnaryOp`, `BinaryOp`, `CallExpr`, `FieldAccess` (`.rows`, `.cols`, `.size`)
2. **`src/lexer.py`**
   * Tokenize all keywords, operators (`==`, `!=`, `<=`, `>=`, `&&`, `||`, `=>`), delimiters, literals, and `//` comments.
   * Track exact `(line, col)` for every token.
3. **`src/parser.py`**
   * Hand-written recursive-descent parser implementing the exact EBNF in `SPEC.md` Section 3.
   * Clear syntax error messages with file, line, column, and expected token.
4. **`tests/test_lexer_parser.py`**
   * Unit tests covering operator precedence, nested `if`/`else`, `match ok/err`, symbolic tensor shapes, and malformed syntax rejection.

### Phase 1 Gate (Must Pass)

* `pytest tests/test_lexer_parser.py` passes 100%.
* Parser cleanly parses all three reference examples (`linear_layer.plmb`, `broken_shape.plmb`, `safe_file_tool.plmb`) into valid ASTs.

---

## Phase 2: Static Type, Scope, & Contract Purity Checker

**Goal:** Reject all type mismatches, undefined identifiers, missing return paths, and impure contract expressions before Z3 is ever invoked.

### Deliverables

1. **`src/typecheck.py`**
   * **Built-in Registry:** Pre-register all v1.0 built-ins from `SPEC.md` Section 6 (`weights_open`, `weights_slice_f32`, `weights_dequant_q4`, `matmul`, `tensor_add`, `relu`, `softmax`, `str_len`, `fs_read`, `fs_write`, `exec_cmd`, `print`) with their exact parameter types, return types, and built-in `requires`/`ensures` ASTs.
   * **Scope & Immutability:** Enforce lexical scoping; disallow reassigning `let` bindings.
   * **Type Checking:** Enforce strict static types (no implicit `int` $\leftrightarrow$ `f32` coercion).
   * **Symbolic Dimension Binding:** Register symbolic dimensions (e.g., `M`, `K`, `N`) from `Tensor<DType, [M, K]>` parameters so they are valid in return types and contracts.
   * **Contract Purity:** Reject any call to I/O or non-pure functions (`fs_read`, `fs_write`, `exec_cmd`, `print`, `weights_open`) inside `requires` or `ensures`.
   * **Exhaustive Returns:** Verify every control-flow path in a function ends in a `return` statement.
2. **`tests/test_typecheck.py`**
   * Tests for valid programs, type mismatches, impure contracts, unhandled `ToolResult<T>`, and missing return paths.

### Phase 2 Gate (Must Pass)

* `pytest tests/test_typecheck.py` passes 100%.
* Invalid types and impure contracts fail with clear file/line diagnostics.

---

## Phase 3: Z3 Functional, Tensor-Shape, & Weight-Bounds Verifier

**Goal:** Build the core **verify-before-build** engine. Prove `requires`/`ensures`, division-by-zero safety, `int64_t` overflow safety, tensor shape compatibility, and weight file byte-bounds using `z3-solver` — all before any C code is generated.

### Deliverables

1. **`src/verifier.py`**
   * **Symbolic Value Representation:**
     * `int` $\to$ `z3.Int`, additionally constrained to the signed 64-bit range `[-2^63, 2^63 - 1]` (Plumb `int` is exactly C99 `int64_t`)
     * `bool` $\to$ `z3.Bool`
     * `Tensor` $\to$ `SymTensor(rows: z3.Int, cols: z3.Int)` with implicit axioms `rows > 0`, `cols > 0`
     * `Weights` $\to$ `SymWeights(size: z3.Int)` with implicit axiom `size >= 0`
     * `str` $\to$ `SymStr(length: z3.Int)` with implicit axiom `length >= 0`
   * **Modular Function Verification:**
     * Assert function `requires` clauses.
     * Walk AST statements, maintaining path conditions for `if`/`else` branches and `match ok/err` arms.
     * At every `/` or `%`: push frame, assert `divisor == 0`, require `unsat`.
     * At every arithmetic operation: push frame, assert the result leaves `[-2^63, 2^63 - 1]` (including derived byte counts like `rows * cols * 4` and the `INT64_MIN / -1` corner), require `unsat`. Overflow can never silently wrap in generated C99.
     * At every function/built-in call `g(args)`: push frame, assert `Not(g.requires(args))`, require `unsat`; pop frame, assert `g.ensures(args, ret_sym)`.
     * At every `return expr`: push frame, bind `result = expr`, assert `Not(f.ensures)`, require `unsat`.
   * **Counter-Example Formatter:**
     * When `solver.check() == z3.sat`, extract `solver.model()`, map internal Z3 symbols back to human-readable Plumb names (`x.cols = 4`, `out_dim = 8`), and print the exact failing line and violated contract.
   * **Timeout Guard:** Set `solver.set("timeout", 5000)` (5 seconds per obligation). Treat `z3.unknown` as a hard failure.
2. **`tests/test_verifier.py`**
   * Passing proofs: `safe_div`, `linear_layer.plmb`, `safe_file_tool.plmb`, `weights_dequant_q4` alignment.
   * Failing proofs (must return `sat` with accurate counter-examples): `broken_shape.plmb`, out-of-bounds weight slice, division by zero, odd element count in `q4` dequantization, `int64_t` overflow (e.g., proving `a + b` in range from unbounded `a`, `b`).

### Phase 3 Gate (Must Pass)

* `pytest tests/test_verifier.py` passes 100%.
* `plumbc check examples/linear_layer.plmb` exits `0` (`[VERIFIED]`).
* `plumbc check examples/broken_shape.plmb` exits `1` and prints the exact counter-example (`x.cols`, `out_dim`).

---

## Phase 4: Audited C/AVX2 Kernel Runtime (`runtime/plumb_kernels.c`)

**Goal:** Implement, benchmark, and freeze the ~500-line MIT-licensed C99/AVX2 kernel library that handles raw tensor math, `mmap` weight loading, and OS tool I/O. Generated Plumb C99 calls these functions directly — the kernels are plain C99 with a plain C99 API, and there is no glue layer between Plumb code and kernels.

### Deliverables

1. **`runtime/plumb_kernels.h` & `runtime/plumb_kernels.c`**
   * **Handle Tables:** Fixed-capacity arena arrays behind the handle structs declared for generated code: `PlumbWeights { int64_t id; int64_t size; }` and `PlumbTensor { int64_t id; int64_t rows; int64_t cols; }` (kernel-side entries hold `void* ptr`/`float* data`, sizes, and ownership flags).
   * **Direct C99 API:** Ordinary C functions taking/returning handles, `int64_t` dimensions/offsets, `float*` buffers, and `PlumbStr` (`const char *data; int64_t len`). Generated C99 calls them with normal C argument passing — no encoding layer, no byte-array packing, no boundary layer.
   * **Weights & Tensor Kernels:**
     * `plumb_weights_open` (`open` + `fstat` + `mmap(PROT_READ, MAP_PRIVATE)`)
     * `plumb_weights_slice_f32` (zero-copy pointer offset view into mapped weights)
     * `plumb_weights_dequant_q4` (unpacks 4-bit nibbles to `f32` buffer)
     * `plumb_matmul_f32` (AVX2 + FMA `_mm256_fmadd_ps` inner loop with scalar tail)
     * `plumb_tensor_add_f32`, `plumb_relu_f32`, `plumb_softmax_f32`
   * **AI Tool OS Kernels:**
     * `plumb_fs_read`, `plumb_fs_write`, `plumb_exec_cmd` (`popen` stdout capture), `plumb_print`.
   * Each kernel's C contract (preconditions on dimensions/offsets/lengths, postconditions on returned handles/values) is documented in the header and mirrors the built-in `requires`/`ensures` in `SPEC.md` Section 6, so Stage 3 and Stage 6 use the same facts.
2. **`tests/test_kernels.c`**
   * Standalone C test suite compiled with `-Wall -Wextra -Werror -fsanitize=address,undefined -O3 -mavx2 -mfma`.
   * Numerical accuracy tests verifying `matmul`, `relu`, `softmax`, and `dequant_q4` against known reference outputs (tolerance $< 10^{-5}$).

### Phase 4 Gate (Must Pass)

* `test_kernels` compiles with zero warnings under `-Wall -Wextra -Werror` and passes all tests under AddressSanitizer + UBSan.
* Line count of `runtime/plumb_kernels.c` stays compact and auditable (~500–650 LOC max).

---

## Phase 5: C99 Code Generator, Native Build & `angr` Machine-Code Confirmation

**Goal:** Translate verified Plumb ASTs into clean, flat C99 (`src/codegen_c.py`), compile it with `gcc`/`clang` together with `plumb_kernels.c` into a standalone x86-64 ELF, then immediately confirm that ELF's real machine code with `angr` (`src/verify_binary.py`) before the binary is allowed to survive.

### Deliverables

1. **`src/codegen_c.py`**
   * Emit C99 prelude/types: `PlumbStr`, `PlumbTensor`, `PlumbWeights`, and tagged `ToolResult<T>` structs (e.g. `typedef struct { bool is_ok; T value; PlumbStr err; } ...`).
   * Emit `<stdint.h>`/`<stdbool.h>` includes so Plumb `int` $\to$ `int64_t`, `f32` $\to$ `float`, `bool` $\to$ `bool`.
   * Translate verified Plumb functions 1-to-1 into deterministic C99 functions (stripping all proven `requires`/`ensures` clauses — zero runtime overhead).
   * Translate `let`, `if/else`, `match ok/err`, arithmetic, and built-in calls into C99 statements, with built-ins emitted as direct calls to `plumb_kernels.c` functions.
   * Emit a C `main` entry point that calls Plumb's `main` and returns its `int64_t` result as the process exit code.
2. **`src/backend.py`**
   * Compile the generated C99 together with `runtime/plumb_kernels.c` using `gcc`/`clang` with `-O3 -mavx2 -Wall -Werror` directly into a standalone x86-64 Linux ELF binary. Zero FFI glue—Plumb code and kernels are both C.
   * Write the binary to a temporary build path; it is promoted to the requested `-o` output only after Stage 6 passes.
3. **`src/verify_binary.py`**
   * Load the actual x86-64 ELF into `angr` (`pip install angr`, BSD-2-Clause).
   * Symbolically execute each compiled Plumb function's real x86-64 instructions from its entry point, with symbolic inputs constrained by that function's `requires` contract.
   * Hook every `plumb_kernels.c` call (e.g. `plumb_matmul_f32`, `plumb_weights_open`, `plumb_fs_read`) as a contract: assume the argument `requires` and the documented `ensures` instead of executing AVX2 kernel loops, so symbolic execution never stalls on kernels and stays within the 2 GB budget.
   * Confirm each function's `ensures` on return and the absence of crash/invalid paths (out-of-contract kernel calls, trap/undefined-behavior sinks, unresolvable control flow) within configured state/time budgets.
   * **Fail-closed:** on any mismatch or unconfirmed path, delete the binary and abort the build with the failing function/path diagnostic.
4. **`plumbc.py` (CLI Driver)**
   * `plumbc check <file.plmb>` — Runs Stages 1–3 only (Parse $\to$ Typecheck $\to$ Z3 Verify).
   * `plumbc build <file.plmb> -o <out>` — Runs Stages 1–6; refuses to emit — and deletes any tentative binary — if Stage 3, Stage 5, or Stage 6 fails.
   * `plumbc run <file.plmb>` — Builds (including Stage 6 confirmation) and executes the verified binary.

### Phase 5 Gate (Must Pass)

* `plumbc build examples/safe_file_tool.plmb -o build/safe_file_tool` succeeds, passes `angr` confirmation, and produces a standalone ELF binary (`ldd build/safe_file_tool` shows only standard libc/libm).
* Running `./build/safe_file_tool` writes `hello.txt` with `"verified by plumb"` and exits `0`.
* `plumbc build examples/broken_shape.plmb -o build/broken` fails at Stage 3 (before any C is generated) and leaves **no** binary in `build/`.
* Feeding `verify_binary.py` a deliberately contract-violating ELF (e.g. a hand-written C99 binary whose `ensures` is false) fails Stage 6, deletes the output binary, and exits non-zero.

---

## Phase 6: End-to-End AI Model & Agent Tool Integration Tests

**Goal:** Prove that Plumb v1.0 can build and run both a real tiny AI model (with binary weights) and a real AI coding-agent tool end-to-end.

### Deliverables

1. **`examples/tiny_mlp.plmb` + `scripts/gen_dummy_weights.py`**
   * Generate a binary `.bin` weight file containing a 2-layer MLP (`input -> linear_relu -> linear -> softmax`).
   * Write `tiny_mlp.plmb` to `weights_open`, slice both weight matrices with Z3-verified offsets, run forward inference, and print the output.
2. **`examples/agent_patch_tool.plmb`**
   * A contract-verified AI coding tool that reads a source file, validates path/size constraints, writes an updated file, and runs a shell test command via `exec_cmd`.
3. **`tests/test_e2e.py`**
   * Automated end-to-end test suite that runs `plumbc build` (Stages 1–6, including `angr` confirmation) and executes the compiled binaries for:
     * `tiny_mlp.plmb` (verifying inference output matches a Python/NumPy reference within $10^{-5}$).
     * `agent_patch_tool.plmb` (verifying file read/write and command execution).
     * `broken_shape.plmb` (verifying compilation is strictly blocked).
   * Memory check confirming peak RSS during `plumbc build` (compiler + Z3 + `angr`) stays under **2 GB**.

### Phase 6 Gate (v1.0 Release Criteria)

* `pytest tests/` passes 100% (lexer, parser, typechecker, verifier, kernels, and e2e).
* Compiled binaries run cleanly on a fresh Linux x86-64 environment with zero Python, `z3-solver`, or `angr` installed at runtime.
* Peak build RAM measured via `/usr/bin/time -v` is `< 2.0 GB`.

---

## Post-v1.0 Milestones (Deferred)

* **v1.1:** `for` / `while` loops with mandatory Z3 `invariant` clauses (enabling multi-token autoregressive generation loops directly in Plumb).
* **v1.2:** User-defined `struct` types and verified fixed-size slices.
* **v1.3:** 3D/4D batched tensors (`[B, H, T, D]`) and OpenMP multi-threading in `plumb_kernels.c`.
* **v2.0:** Self-hosted `plumbc` rewritten in Plumb.
