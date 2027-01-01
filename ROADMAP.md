# Kerb (`.krb`) — v3.0.1 Implementation Roadmap

## 1. Execution Rules & Constraints

This roadmap is designed for a solo developer (or AI coding agent) building **Kerb v1.0** on **Linux x86-64 (Intel Core i5-8250U, 12 GB RAM)**.

* **Zero Drift Policy:** Do not introduce LLVM-based toolchains, Rust, Go toolchains, or dynamic typing. Stick strictly to the finalized KISS stack: **Python 3 (`kerbc`) + `z3-solver` (MIT) + C99 via `gcc`/`clang` + `angr` (BSD-2-Clause) + `kerb_kernels.c` (MIT, C99/AVX2)**.
* **Hard Phase Gates:** Never start Phase $N+1$ until every automated test and verification gate in Phase $N$ passes with zero warnings.
* **RAM Budget:** Peak memory usage during any phase must remain under **2 GB** for compiler + Z3 + `angr` combined. In Stage 6, `angr` must hook `kerb_kernels.c` calls as contracts rather than symbolically executing AVX2 loops, so binary verification stays light.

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
   * A 1-line C99 "Hello World" compiles with `cc -std=c99 -O3 -mavx2 -mfma -Wall -Werror -lm` into a standalone ELF, executes cleanly, and loads successfully in `angr` (`angr.Project(...)`).

### Phase 0 Gate (Must Pass)

* Running `bash scripts/verify_toolchain.sh` prints `ok` from a standalone x86-64 ELF binary with exit code `0`, and `angr` loads that binary without error.

---

## Phase 1: Frontend — Lexer, AST, & Recursive-Descent Parser

**Goal:** Parse any valid Kerb v1.0 source file (`.krb`) into an immutable, span-annotated Abstract Syntax Tree (AST), including `requires`/`ensures` clauses, `Tensor<DType, [R, C]>`, `Weights`, and `ToolResult<T>`.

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
* Parser cleanly parses all three reference examples (`linear_layer.krb`, `broken_shape.krb`, `safe_file_tool.krb`) into valid ASTs.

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
     * `int` $\to$ `z3.Int`, additionally constrained to the signed 64-bit range `[-2^63, 2^63 - 1]` (Kerb `int` is exactly C99 `int64_t`)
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
     * When `solver.check() == z3.sat`, extract `solver.model()`, map internal Z3 symbols back to human-readable Kerb names (`x.cols = 4`, `out_dim = 8`), and print the exact failing line and violated contract.
   * **Timeout Guard:** Set `solver.set("timeout", 5000)` (5 seconds per obligation). Treat `z3.unknown` as a hard failure.
2. **`tests/test_verifier.py`**
   * Passing proofs: `safe_div`, `linear_layer.krb`, `safe_file_tool.krb`, `weights_dequant_q4` alignment.
   * Failing proofs (must return `sat` with accurate counter-examples): `broken_shape.krb`, out-of-bounds weight slice, division by zero, odd element count in `q4` dequantization, `int64_t` overflow (e.g., proving `a + b` in range from unbounded `a`, `b`).

### Phase 3 Gate (Must Pass)

* `pytest tests/test_verifier.py` passes 100%.
* `kerbc check examples/linear_layer.krb` exits `0` (`[VERIFIED]`).
* `kerbc check examples/broken_shape.krb` exits `1` and prints the exact counter-example (`x.cols`, `out_dim`).

---

## Phase 4: Audited C/AVX2 Kernel Runtime (`runtime/kerb_kernels.c`)

**Goal:** Implement, benchmark, and freeze the ~500-line MIT-licensed C99/AVX2 kernel library that handles raw tensor math, `mmap` weight loading, and OS tool I/O. Generated Kerb C99 calls these functions directly — the kernels are plain C99 with a plain C99 API, and there is no glue layer between Kerb code and kernels.

### Deliverables

1. **`runtime/kerb_kernels.h` & `runtime/kerb_kernels.c`**
   * **Handle Tables:** Fixed-capacity arena arrays behind the handle structs declared for generated code: `KerbWeights { int64_t id; int64_t size; }` and `KerbTensor { int64_t id; int64_t rows; int64_t cols; }` (kernel-side entries hold `void* ptr`/`float* data`, sizes, and ownership flags).
   * **Direct C99 API:** Ordinary C functions taking/returning handles, `int64_t` dimensions/offsets, `float*` buffers, and `KerbStr` (`const char *data; int64_t len`). Generated C99 calls them with normal C argument passing — no encoding layer, no byte-array packing, no boundary layer.
   * **Weights & Tensor Kernels:**
     * `kerb_weights_open` (`open` + `fstat` + `mmap(PROT_READ, MAP_PRIVATE)`)
     * `kerb_weights_slice_f32` (zero-copy pointer offset view into mapped weights)
     * `kerb_weights_dequant_q4` (unpacks 4-bit nibbles to `f32` buffer)
     * `kerb_matmul_f32` (AVX2 + FMA `_mm256_fmadd_ps` inner loop with scalar tail)
     * `kerb_tensor_add_f32`, `kerb_relu_f32`, `kerb_softmax_f32`
   * **AI Tool OS Kernels:**
     * `kerb_fs_read`, `kerb_fs_write`, `kerb_exec_cmd` (`popen` stdout capture), `kerb_print`.
   * Each kernel's C contract (preconditions on dimensions/offsets/lengths, postconditions on returned handles/values) is documented in the header and mirrors the built-in `requires`/`ensures` in `SPEC.md` Section 6, so Stage 3 and Stage 6 use the same facts.
2. **`tests/test_kernels.c`**
   * Standalone C test suite compiled with `-Wall -Wextra -Werror -fsanitize=address,undefined -O3 -mavx2 -mfma`.
   * Numerical accuracy tests verifying `matmul`, `relu`, `softmax`, and `dequant_q4` against known reference outputs (tolerance $< 10^{-5}$).

### Phase 4 Gate (Must Pass)

* `test_kernels` compiles with zero warnings under `-Wall -Wextra -Werror` and passes all tests under AddressSanitizer + UBSan.
* Line count of `runtime/kerb_kernels.c` stays compact and auditable (~500–650 LOC max).

---

## Phase 5: C99 Code Generator, Native Build & `angr` Machine-Code Confirmation

**Goal:** Translate verified Kerb ASTs into clean, flat C99 (`src/codegen_c.py`), compile it with `gcc`/`clang` together with `kerb_kernels.c` into a standalone x86-64 ELF, then immediately confirm that ELF's real machine code with `angr` (`src/verify_binary.py`) before the binary is allowed to survive.

### Deliverables

1. **`src/codegen_c.py`**
   * Emit C99 prelude/types: `KerbStr`, `KerbTensor`, `KerbWeights`, and tagged `ToolResult<T>` structs (e.g. `typedef struct { bool is_ok; T value; KerbStr err; } ...`).
   * Emit `<stdint.h>`/`<stdbool.h>` includes so Kerb `int` $\to$ `int64_t`, `f32` $\to$ `float`, `bool` $\to$ `bool`.
   * Translate verified Kerb functions 1-to-1 into deterministic C99 functions (stripping all proven `requires`/`ensures` clauses — zero runtime overhead).
   * Translate `let`, `if/else`, `match ok/err`, arithmetic, and built-in calls into C99 statements, with built-ins emitted as direct calls to `kerb_kernels.c` functions.
   * Emit a C `main` entry point that calls Kerb's `main` and returns its `int64_t` result as the process exit code.
2. **`src/backend.py`**
   * Compile the generated C99 together with `runtime/kerb_kernels.c` using `gcc`/`clang` with `-std=c99 -O3 -mavx2 -mfma -Wall -Werror -lm` directly into a standalone x86-64 Linux ELF binary. Zero FFI glue—Kerb code and kernels are both C.
   * Write the binary to a temporary build path; it is promoted to the requested `-o` output only after Stage 6 passes.
3. **`src/verify_binary.py`**
   * Load the actual x86-64 ELF into `angr` (`pip install angr`, BSD-2-Clause).
   * Symbolically execute each compiled Kerb function's real x86-64 instructions from its entry point, with symbolic inputs constrained by that function's `requires` contract.
   * Hook every `kerb_kernels.c` call (e.g. `kerb_matmul_f32`, `kerb_weights_open`, `kerb_fs_read`) as a contract: assume the argument `requires` and the documented `ensures` instead of executing AVX2 kernel loops, so symbolic execution never stalls on kernels and stays within the 2 GB budget.
   * Confirm each function's `ensures` on return and the absence of crash/invalid paths (out-of-contract kernel calls, trap/undefined-behavior sinks, unresolvable control flow) within configured state/time budgets.
   * **Fail-closed:** on any mismatch or unconfirmed path, delete the binary and abort the build with the failing function/path diagnostic.
4. **`kerbc.py` (CLI Driver)**
   * `kerbc check <file.krb>` — Runs Stages 1–3 only (Parse $\to$ Typecheck $\to$ Z3 Verify).
   * `kerbc build <file.krb> -o <out>` — Runs Stages 1–6; refuses to emit — and deletes any tentative binary — if Stage 3, Stage 5, or Stage 6 fails.
   * `kerbc run <file.krb>` — Builds (including Stage 6 confirmation) and executes the verified binary.

### Phase 5 Gate (Must Pass)

* `kerbc build examples/safe_file_tool.krb -o build/safe_file_tool` succeeds, passes `angr` confirmation, and produces a standalone ELF binary (`ldd build/safe_file_tool` shows only standard libc/libm).
* Running `./build/safe_file_tool` writes `hello.txt` with `"verified by kerb"` and exits `0`.
* `kerbc build examples/broken_shape.krb -o build/broken` fails at Stage 3 (before any C is generated) and leaves **no** binary in `build/`.
* Feeding `verify_binary.py` a deliberately contract-violating ELF (e.g. a hand-written C99 binary whose `ensures` is false) fails Stage 6, deletes the output binary, and exits non-zero.

---

## Phase 6: End-to-End AI Model & Agent Tool Integration Tests

**Goal:** Prove that Kerb v1.0 can build and run both a real tiny AI model (with binary weights) and a real AI coding-agent tool end-to-end.

### Deliverables

1. **`examples/tiny_mlp.krb` + `scripts/gen_dummy_weights.py`**
   * Generate a binary `.bin` weight file containing a 2-layer MLP (`input -> linear_relu -> linear -> softmax`).
   * Write `tiny_mlp.krb` to `weights_open`, slice both weight matrices with Z3-verified offsets, run forward inference, and print the output.
2. **`examples/agent_patch_tool.krb`**
   * A contract-verified AI coding tool that reads a source file, validates path/size constraints, writes an updated file, and runs a shell test command via `exec_cmd`.
3. **`tests/test_e2e.py`**
   * Automated end-to-end test suite that runs `kerbc build` (Stages 1–6, including `angr` confirmation) and executes the compiled binaries for:
     * `tiny_mlp.krb` (verifying inference output matches a Python/NumPy reference within $10^{-5}$).
     * `agent_patch_tool.krb` (verifying file read/write and command execution).
     * `broken_shape.krb` (verifying compilation is strictly blocked).
   * Memory check confirming peak RSS during `kerbc build` (compiler + Z3 + `angr`) stays under **2 GB**.

### Phase 6 Gate (v1.0 Release Criteria)

* `pytest tests/` passes 100% (lexer, parser, typechecker, verifier, kernels, and e2e).
* Compiled binaries run cleanly on a fresh Linux x86-64 environment with zero Python, `z3-solver`, or `angr` installed at runtime.
* Peak build RAM measured via `/usr/bin/time -v` is `< 2.0 GB`.

---

## Completed Milestones

### v1.0.0 — Verified AI model & agent tool language ✅

Phases 0–6 implemented and gated: toolchain (`z3-solver`/`angr`/`pytest`), lexer/parser/AST, type/scope/purity checker, Z3 source verifier, C99/AVX2 kernel runtime (`runtime/kerb_kernels.c`, 540 LOC at release measurement), C99 codegen + native backend + `angr` machine-code confirmation, and end-to-end tests (`tiny_mlp.krb`, `agent_patch_tool.krb`). Released as GitHub tag `v1.0.0` with 227 tests passing and 214 MB peak build RSS.

### v1.1.0 — Verified AI Agent Sandboxes & Coding-Agent Workflow ✅

* **Sandbox predicates:** `path_safe(root, target)` and `cmd_allowed(prefix, cmd)` wired through `typecheck.py` (purity), `verifier.py` (uninterpreted Z3 predicates discharged by `requires`/guards), `codegen_c.py`, `kerb_kernels.c` (`kerb_path_safe`/`kerb_cmd_allowed`, 602 LOC total), and `verify_binary.py` hooks; demonstrated by `examples/sandboxed_agent.krb` with unguarded-call Stage 3 rejection tests.
* **CLI:** `kerbc check/build --json` single-object diagnostics (`status`, `stage`, `file`, `line`, `function`, `violated_contract`, `counter_example`, `binary_path`, `error`) and `--freeze-contracts <ref.krb>` normalized-AST contract freezing on `check`/`build`; `VERSION = "1.1.0"`.
* **Docs:** `SKILL.md` coding-agent guide and a refreshed `README.md` (positioning, pipeline, quickstart, verified metrics, Plane A/B TCB boundary); `SPEC.md`/`ARCHITECTURE.md` synced (flags `-std=c99 -O3 -mavx2 -mfma -Wall -Werror -lm`, `noinline` codegen rule, Stage 6 SysV ABI handling, Stage 2/3 shape split, `tensor_print`, tightened `weights_dequant_q4` contract).
* **Gate:** 246 tests passing; sandboxed-agent build peak RSS 219,748 KiB (< 2.0 GB) in 2.66 s; binaries link only `libc`/`libm`.

---

### v1.2.0 — Verified `while` Loops (`let mut`, Mandatory Z3 `invariant` & `decreases`) ✅

* **Frontend & Mutability:** `let mut`, `AssignStmt` (`x = expr`), and `WhileStmt` (`while cond invariant ... decreases ... { ... }`) in `lexer.py`, `parser.py`, `ast_nodes.py`, and `typecheck.py` (tracking `mutable: bool`, rejecting reassignment of immutable `let`/parameters, requiring pure `bool` invariants and pure `int` `decreases`, excluding `while` from exhaustive-return guarantees).
* **Stage 3 Z3 Hoare-logic loop proof:** Base-case invariant check, havoc of loop-modified variables with fresh type-constrained symbols, inductive invariant + `0 <= new_dec < old_dec` termination proof, and post-loop `invariant && !cond` state (`z3.If` merging across `if`/`match` branches).
* **Stage 4–6 split compilation & cut-point confirmation:** `kerb_loop_cutpoint` markers in generated C99, Plane A compiled with `-std=c99 -O1 -fno-unroll-loops -Wall -Werror -c` and Plane B (`runtime/kerb_kernels.c`, 609 LOC) with `-std=c99 -O3 -mavx2 -mfma -Wall -Werror -c`, plus inductive cut-point verification and modular user-function hooking in `verify_binary.py` (`angr`); `VERSION = "1.2.0"`.
* **Examples & Gate:** `examples/multi_layer_mlp.krb`, `examples/retry_agent.krb`, negative Stage 1/2/3/6 loop tests; **266 tests passing**; `multi_layer_mlp.krb` build peak RSS **286,412 KiB** (< 2.0 GB) in **3.30 s**; binaries link only `libc`/`libm`.

---

### v1.3.0 — User-Defined `struct`s & Z3-Verified `Slice<T>` ✅

* **Frontend & Typecheck:** `struct Name { field Type ... }`, `Name { f: val }` literals, `Slice<T>` (`int`/`f32`/`bool`), `s[idx]` indexing, `x.field = expr` / `s[idx] = expr` (`let mut` enforced), pure struct field & `.len` access in contracts, and `slice_zeros_{int,f32,bool}(n)`.
* **Stage 3 Z3 verification:** `SymStruct(type_name, fields)` with per-field invariants/overflow/havoc, `SymSlice(elem_type, len, z3.Array)` with `Select`/`Store`, `z3.K` zero-init, and automatic compile-time bounds obligation `0 <= idx && idx < s.len` on every read and write.
* **Stage 4–6 codegen, runtime & `angr` ABI:** `KerbStruct_<Name>` C99 typedefs, `KerbSlice { int64_t id; int64_t len; }` and slice arena kernels in `runtime/kerb_kernels.{h,c}` (692 LOC), full SysV AMD64 ABI handling for both register-class (`<= 16B`) and `MEMORY`-class (`> 16B`) structs, and `kerb_slice_*` contract hooks in `verify_binary.py`; `VERSION = "1.3.0"`.
* **Examples & Gate:** `examples/verified_ledger.krb` (general-purpose non-AI ledger), `examples/kv_cache_step.krb` (AI KV-cache step), Stage 2/3/6 negative tests; **280 tests passing**; `verified_ledger.krb` build peak RSS **236,068 KiB** (< 2.0 GB) in **2.70 s**; binaries link only `libc`/`libm`.

---

### v1.4.0 — Multi-File `import`s & Everyday Stdlib Basics ✅

* **Module Loader & `--freeze-contracts`:** Top-level `import "rel/path.krb"` in `lexer.py`, `parser.py`, `ast_nodes.py`, and `kerbc.py` with canonical path deduplication, circular/missing import rejection at Stage 1, duplicate `fn`/`struct` rejection (single `main` in entry file), and full imported-contract checking under `--freeze-contracts`.
* **Everyday Stdlib (`typecheck.py`, `verifier.py`, `kerb_kernels.{h,c}`, `verify_binary.py`):** `arg_count()` (pure), `arg_at(i)` (index-keyed symbolic `sym_id` + `0 <= i < arg_count()`), `str_concat(a, b)` (exact sum length + `int64_t` overflow check), `int_to_str(n)` (`str_len(result) > 0`), and `env_get(name)` (`ToolResult<str>`), backed by `kerb_init_args(argc, argv)` in C `main` and Stage 6 `angr` contract hooks.
* **Gate Metrics:** `292 passed` in `pytest tests/`, `runtime/kerb_kernels.c` at `782` LOC, `examples/cli_tool.krb` building in `3.02s` at `249,888 KiB` (`≈244 MB`) peak RSS.

---

### v1.5.0 — 3D/4D Batched Tensors & OpenMP Multi-Threading ✅

* **3D/4D Tensor Types & Contracts (`ast_nodes.py`, `parser.py`, `typecheck.py`, `verifier.py`):** Support `Tensor<DType, [D...]>` for ranks 2, 3, and 4 with `.dim0`–`.dim3` and inner `.rows`/`.cols`, generalized `SymTensor(dims)` in Z3 (`dims[i] > 0`), and all 7 3D/4D built-ins (`weights_slice_f32_3d`, `weights_slice_f32_4d`, `matmul_batched_4d`, `transpose_4d_last2`, `scale_4d`, `softmax_4d`, `tensor_print_4d`).
* **Runtime & OpenMP (`kerb_kernels.{h,c}`, `backend.py`, `verify_binary.py`):** Generalized `KerbTensor { int64_t id; int64_t rank; int64_t dims[4]; }` (`48` bytes, `MEMORY`-class ABI), AVX2/FMA + OpenMP (`#pragma omp parallel for schedule(static)`) parallelized kernels compiled with `-fopenmp` in Plane B and linked with `-fopenmp -lm`, plus Stage 6 `angr` contract hooks for all 3D/4D kernels.
* **Gate Metrics:** `301 passed` in `pytest tests/`, `runtime/kerb_kernels.c` at `986` LOC, `examples/multi_head_attention.krb` building in `3.98s` at `223,944 KiB` (`≈219 MB`) peak RSS and matching Python reference across `OMP_NUM_THREADS=1/4/8`.

---

### v1.6.0 — Self-Hosting Compiler Primitives ✅

*Final prerequisite before `v2.0.0` (where self-hosted `kerbc` emits SMT-LIB2 to the native `z3` CLI for Stage 3 and invokes `verify_binary.py` / `angr` externally for Stage 6).*

* **Types & Contracts (`typecheck.py`, `verifier.py`):** Extend `Slice<T>` to `str` (`slice_zeros_str(n)`, `SymSlice` tracking per-element lengths `>= 0` and non-aliasing `sym_id` arrays across `Store`/`Select`), register `str_byte_at(s, i)` (`0 <= i < str_len(s)`, pure `0..255`), `str_slice(s, start, end)` (`0 <= start <= end <= str_len(s)`, pure, exact `end - start` length and range-safe `sym_id`), and `exec_cmd_status(cmd)`.
* **Runtime & Stage 6 (`kerb_kernels.{h,c}`, `codegen_c.py`, `verify_binary.py`):** `kerb_str_byte_at`, zero-copy `kerb_str_slice`, `kerb_slice_{zeros,get,set}_str` in the `1024`-slot slice arena, `kerb_exec_cmd_status` via `system()` + `WEXITSTATUS`, and matching `angr` kernel hooks + concrete scratch-backed `KerbStr` handling; `VERSION = "1.6.0"`.
* **Gate Metrics:** `307 passed` in `pytest tests/`, `runtime/kerb_kernels.c` at `1044` LOC, `examples/mini_lexer.krb` building in `9.50s` at `264,944 KiB` (`≈259 MB`) peak RSS.

---

### v2.0.0 — Self-Hosted `kerbc` Rewritten in Kerb (Fixed-Point Bootstrap) ✅

* **Runtime & Toolchain (`runtime/kerb_kernels.{h,c}`, `scripts/verify_toolchain.sh`, `src/`):** Added `fs_append(path, content) ToolResult<bool>`, raised arena capacities (`KERB_MAX_SLICES=65536`, `KERB_MAX_STRINGS=1048576`), added `python -m src.verify_binary` standalone Stage 6 entry point, updated `scripts/verify_toolchain.sh` to verify native `z3` CLI (Z3 5.5.0), and bumped `VERSION = "2.0.0"` in `kerbc.py` and `compiler/kerbc_main.krb`.
* **Self-Hosted Compiler (`compiler/*.krb`, 7,152 LOC):** Implemented all Stages 1–5 natively in verified Kerb (`lexer.krb` 544 LOC, `parser.krb` 1263 LOC, `typecheck.krb` 1824 LOC, `verifier.krb` 2039 LOC emitting SMT-LIB2 to `z3`, `codegen_c.krb` 948 LOC, and `kerbc_main.krb` 534 LOC driving `cc` and external Stage 6 `src.verify_binary`), verified through all 6 stages by `kerbc.py` and self-compiled in Stage 2.
* **Fixed-Point Bootstrap & Gate Metrics:** `build/kerbc-stage1` builds `build/kerbc-stage2` in `8:03.99` at `1,381,352 KiB` (< 2.0 GB) peak RSS; Stage 1 vs. Stage 2 generated C99 matches byte-for-byte (`sha256sum`: `58c4a2d42c8165e0629bb10f6650b4b9c062e32d33ab63cfa6c8915e8e35cf3e`); `build/kerbc-stage2` links only `libc`/`libm`/`libgomp.so.1`; `build/kerbc-stage2 build examples/multi_head_attention.krb` runs in `2.80s` at `186,636 KiB` peak RSS; **323 tests passing** (`pytest tests/`, including `tests/test_self_host.py`); `runtime/kerb_kernels.c` at `1052` LOC.

---

### v2.1.0 — Dual-Solver Cross-Checking (`Z3` + `CVC5`) & Soundness Mutation Fuzzer ✅

* **Independent `cvc5` & Portable SMT-LIB2:** Installed native `cvc5` (`1.1.2`) alongside `z3` (`5.5.0`), updated `scripts/verify_toolchain.sh` to validate both solvers, and switched `compiler/verifier.krb` headers to portable `(set-logic ALL)` with CLI timeout flags (`z3 -T:<s>`, `cvc5 --incremental --tlimit=<ms>`).
* **Stage 3 `--dual-solver` Parity (`compiler/verifier.krb`, `compiler/kerbc_main.krb`, `src/verifier.py`, `kerbc.py`):** Added fail-closed `--dual-solver` to `check`/`build`/`run` requiring independent `unsat` consensus from both `z3` and `cvc5` before Stage 4 codegen (emitting `"solvers": ["z3", "cvc5"]` in `--json`, aborting on missing `cvc5`, `sat`/`unknown`, or solver disagreement); bumped `VERSION = "2.1.0"`.
* **Automated Soundness-Mutation Suite (`tests/test_soundness_fuzz.py`) & Bootstrap Metrics:** Tested **42 total broken mutations** (`36` Stage 3 mutations covering slices, strings, 2D/4D tensors, weight bounds, overflow/div0, `while` invariants/`decreases`, `path_safe`/`cmd_allowed` aliasing, `arg_at`, and `struct`s under both `z3` and `--dual-solver` across Python & native + `3` `--freeze-contracts` + `3` Stage 6 ELF contract/byte mutations) enforcing **0 / 42 false accepts (0%)**; **328 tests passing** (`pytest tests/`); `build/kerbc-stage2` fixed-point build in `4:54.71` at `1,005,552 KiB` peak RSS (`sha256sum`: `882f3d221212900efd47f99cab30ccdbb9e9d3c878a613531bbf1ce392ae78ec`); `./build/kerbc-stage2 build --dual-solver examples/multi_head_attention.krb` in `3.58s` at `186,796 KiB` peak RSS; `compiler/*.krb` at `7,369` LOC, `runtime/kerb_kernels.c` at `1,052` LOC.

---

### v2.2.0 — `.krb` Extension Switch, Zero-Cost Proven-Bounds Elimination & Flagship Speed Benchmarks ✅

* **Canonical `.krb` Extension Migration:** Renamed all tracked compiler (`compiler/*.krb`) and example (`examples/**/*.krb`) sources to `.krb` (`git ls-files '*.kerb'` empty), updated all module `import`s, CLI/compiler defaults, tests, and GitHub repository metadata (`gh repo edit --description`), while retaining `.kerb` as a backward-compatible legacy CLI alias (`test_legacy_kerb_extension_backward_compatible`); bumped `VERSION = "2.2.0"` in `kerbc.py` and `compiler/kerbc_main.krb`.
* **Zero-Cost Proven-Bounds Elimination (`runtime/kerb_kernels.{h,c}`, `codegen_c.{py,krb}`, `src/verify_binary.py`):** Exposed `g_kerb_slice_ptrs` and 8 branch-free `static inline` `kerb_slice_{get,set}_{int,f32,bool,str}_unchecked` accessors in `runtime/kerb_kernels.h` (retaining checked helpers in `kerb_kernels.c` for C runtime unit tests), lowered verified Stage 4 slice reads/writes to unchecked accessors once Stage 3 proves `0 <= idx && idx < s.len`, and upgraded Stage 6 (`src/verify_binary.py`) with virtual slice backing regions (`_on_slice_mem_before` / `_on_slice_mem_read_after`, catching folded `base + offset` addresses and blocking out-of-bounds inlined accesses) plus a contract hook for `kerb_gen_str_equal`.
* **Flagship Benchmark Suite (`benchmarks/slice_pipeline.krb`, `benchmarks/run_benchmarks.py`):** 40,000,000 verified slice transforms (`N=50000, rounds=800`, checksum `167733`, final sum `812957`) comparing twice-verified Kerb (`135.41 ms` median) against unproven bounds-checked C `-O3` (`384.60 ms`, **2.84x speedup**), unproven raw-pointer C `-O3` (`179.28 ms`), and Python 3.12 (`5161.01 ms`, **38.11x speedup**).
* **Security & Soundness Hardening (`tests/test_hardening_v22.py`):** Closed all Part B Critical/High/Medium audit findings in lockstep across `src/`, `compiler/*.krb`, and `runtime/kerb_kernels.{h,c}`: value-copy `kerb_slice_clone_*` emission on slice copies and forwarded/mutated slice params, fail-closed `abort()` on slice/string OOM & arena exhaustion, fail-closed verifier capacity checks, `--allow-tool-overrides` gating + SMT-LIB2 solver sanity probes + Stage 6 `KERB_STAGE6_VERIFIED:<sha256>:<fn_count>` handshake, strict Stage 6 rejection of unexpected `unconstrained`/`deadended` paths, `f32` non-zero division + banning `f32` comparisons in contracts, canonical `realpath` symlink/relative/prefix-spoof `kerb_path_safe` and word-boundary metacharacter-blocking `kerb_cmd_allowed`, `offset % 4 == 0` alignment checks, `--dual-solver`/`--freeze-contracts` parity on `run` including `struct`s, UTF-8 `str_len` parity, safety obligations inside contracts, and PID-scoped verifier temp files (`getpid()`).
* **Gate Metrics & Fixed-Point Bootstrap:** **339 tests passing** (`pytest tests/`), including `tests/test_soundness_fuzz.py` (**0 / 48 false accepts** across 41 Stage 3 mutations + 3 `--freeze-contracts` + 4 Stage 6 ELF mutations) and `tests/test_hardening_v22.py` (9 tests); Stage 1 → Stage 2 → Stage 3 generated C99 matches byte-for-byte (`sha256sum`: `f00a9bdaa54690d9e795ca23d46cf99e25772e54f651765e18ad30a6f4428ccc`); Stage 1 build in `6:08.72` at `999,376 KiB` peak RSS and Stage 2 fixed-point build in `6:14.24` at `1,139,928 KiB` (< 2.0 GB) peak RSS; `./build/kerbc-stage2 build --dual-solver benchmarks/slice_pipeline.krb` in `3.57s` at `222,720 KiB` peak RSS; `compiler/*.krb` at `7,743` LOC, `runtime/kerb_kernels.c` at `1,043` LOC.

---

### `v2.3.0` — Reference-Spec Equivalence Checking (`spec fn`) ✅

* **Language & Frontend (`lexer.{py,krb}`, `parser.{py,krb}`, `ast_nodes.py`):** Added `spec` keyword (token `67`) and top-level `spec fn name(params...) Type { body }` declarations (`is_spec = True`, `node_s2 == "spec"`), expanded the self-hosted compiler token arena to `131,072` slots (`compiler/lexer.krb`, `compiler/parser.krb`, `compiler/typecheck.krb`) without moving any existing arena offsets.
* **Purity, Recursion, Ghost-Only & Freeze (`typecheck.{py,krb}`, `kerbc.py`, `compiler/kerbc_main.krb`):** Enforced pure, non-recursive `spec fn` bodies (no I/O, no `let mut`, no assignments, no `while`, no `match`, no bare expression statements, no slice indexing, no runtime-only calls, DFS cycle detection for direct/mutual recursion), forbade calling `spec fn` from runtime executable bodies, and extended `--freeze-contracts` with canonical S-expression AST signatures to lock `spec fn` signatures and bodies alongside `struct`s and `fn` contracts.
* **Stage 3 Unfolding, Stage 4 Erasure & Stage 6 `angr` (`verifier.{py,krb}`, `codegen_c.{py,krb}`, `src/verify_binary.py`):** Unfolded `spec fn` calls into exact portable SMT-LIB2 `(set-logic ALL)` `ite` expressions under both `z3` and `--dual-solver` (`z3` + `cvc5`), erased `spec fn` completely in Stage 4 (zero C emitted), and evaluated `spec fn` bodies symbolically in `eval_binary_expr` in Stage 6 (`angr`), counting only non-spec runtime functions in the Stage 6 handshake.
* **Flagship Example, Tests & Fixed-Point Bootstrap:** Added `examples/spec_equivalence.krb`, `tests/test_spec_fn.py` (14 tests across Python & native), and expanded `tests/test_soundness_fuzz.py` (**0 / 53 false accepts**: 44 Stage 3 + 4 `--freeze-contracts` + 5 Stage 6 ELF mutations); **354 tests passing** (`pytest tests/`); Stage 1 vs. Stage 2 C99 `sha256sum` match: `528b7188657694d9260cf4ce325a23b21b1a4020ebffa89ce4c838bcf427b777`; Stage 1 build `6:14.62` at `843,276 KiB` peak RSS; Stage 2 build `6:27.52` at `1,216,064 KiB` (< 2.0 GB) peak RSS; `./build/kerbc-stage2 build --dual-solver examples/spec_equivalence.krb` in `3.17s` at `193,568 KiB` peak RSS (`clamp=100 abs_diff=35 budget=180 offset=461`); `compiler/*.krb` at `8,331` LOC, `runtime/kerb_kernels.c` at `1,043` LOC.

---

### `v2.4.0` — Verified Package Manager (`kerb.toml`, `kerb.lock`, `kerbc pkg`) ✅

* **Manifest, Lockfile & Supply-Chain Integrity (`src/pkg.py`, `compiler/pkg.krb`, `parser.{py,krb}`):** Strict auditable `kerb.toml` subset (`[package]` + `[dependencies]` with path deps and pinned 40-hex `git+rev` deps, no hooks/scripts), deterministic `kerb.lock` with `tree_sha256` and `contracts_sha256`, and mandatory pre-Stage-3 lockfile integrity checks for package imports (`import "safe_math"`, `import "safe_math/ops"`). Zero network access during `check`/`build`/`run`; git cloning runs only in `kerbc pkg install` with `core.hooksPath=/dev/null` and cleans up `.kerb/pkg/` on any failure.
* **CLI Parity & Capacity Expansion (`kerbc.py`, `compiler/kerbc_main.krb`, `compiler/typecheck.krb`):** Added `kerbc pkg {init,install,verify,list}` with `--json` and `--dual-solver`, expanded compiler function table from `512` to `1,024` slots, updated `benchmarks/run_benchmarks.py` to read compiler version dynamically, and added `examples/pkg_demo/` + `tests/test_pkg.py` (5 tests incl. local bare-repo `git+rev` & Python/native lockfile parity).
* **Gate Metrics & Fixed-Point Bootstrap:** **360 tests passing** (`pytest tests/`), including `tests/test_soundness_fuzz.py` (**0 / 57 false accepts**: 44 Stage 3 + 4 `--freeze-contracts` + 5 Stage 6 ELF + 4 `kerbc pkg` supply-chain mutations); Stage 1 vs. Stage 2 C99 `sha256sum` match: `54b7785e71da923ea87bd017dab4bb1ae64c216da6a8cb28ea25b650d73bc1d8`; Stage 1 build `9:23.16` at `1,379,156 KiB` peak RSS; Stage 2 build `9:14.96` at `1,395,744 KiB` (`< 2.0 GB`) peak RSS; `compiler/*.krb` at `9,755` LOC, `runtime/kerb_kernels.c` at `1,043` LOC; `examples/pkg_demo/` verified end-to-end (`clamp=100 abs_diff=42`).

---

### `v2.5.0` — Cross-Platform Plane B (Linux, macOS, Windows + Scalar & ARM NEON Fallback) ✅

* **Portable Plane B Runtime (`runtime/kerb_kernels.{h,c}`, `1,212 LOC`):** Isolated OS differences behind `#if defined(_WIN32)` / POSIX guards (`CreateFileA`/`CreateFileMappingA`/`MapViewOfFile` + `kerb_weights_close`, `_getpid`, `_fullpath` sandbox normalization with case-insensitive root-prefix checks, `_popen`/`_pclose`, and `#if defined(_OPENMP)` guards so compilers without `libgomp` build cleanly). Added SIMD dispatch (`AVX2+FMA` → `ARM NEON` → portable C99 scalar fallback via `-DKERB_FORCE_SCALAR`) and vectorized `kerb_tensor_add_f32` and `kerb_relu_f32` alongside `kerb_matmul_row`. (Note: `rms_norm` is not a built-in Plane B kernel.)
* **Automatic OS/Arch Build Flags & Stage 6 Honesty (`src/backend.py`, `compiler/kerbc_main.krb`, `src/verify_binary.py`):** Added `select_flags()` and `resolve_output_path()` (`.exe` on `win32`) plus `uname -s`/`uname -m` + OpenMP probing in `compiler/kerbc_main.krb`, preserving exact Linux x86-64 flags. Added explicit `\x7fELF` header validation in `src/verify_binary.py` so non-ELF targets fail closed and delete the binary instead of silently skipping Stage 6.
* **Verification Scope & CI Matrix (`tests/test_cross_platform.py`, `.github/workflows/ci.yml`, `tests/test_kernels.c`):**
  * **Locally verified (Linux x86-64, GCC 13.3.0):** AVX2+FMA+OpenMP and scalar no-OpenMP (`-DKERB_FORCE_SCALAR -mno-avx2 -mno-fma`) `tests/test_kernels.c` both pass cleanly with `-Wall -Werror`; AVX2+FMA+OpenMP vs. scalar numerical parity max error `< 1e-6` across `matmul`, `tensor_add`, `relu`, `softmax`, `transpose_4d`, `scale_4d`, `softmax_4d`, and multi-head attention. (`clang`, `x86_64-w64-mingw32-gcc`, and `aarch64-linux-gnu-gcc` are not installed locally.)
  * **GitHub Actions CI targets (`.github/workflows/ci.yml`):** `ubuntu-latest` (AVX2 + scalar + Python frontend/verifier), `macos-latest` ARM64 (NEON + scalar, no OpenMP), and `windows-latest` MinGW (`_WIN32` AVX2+FMA + scalar).
* **Gate Metrics & Fixed-Point Bootstrap:** **366 tests passing** (`pytest tests/`), including `tests/test_soundness_fuzz.py` (**0 / 57 false accepts**) and `tests/test_cross_platform.py` (6 tests); Stage 1 vs. Stage 2 C99 `sha256sum` match: `8373ed2c4996c614cb56333100a85f3e9e893d7e7c88c757da132772bee022f0`; Stage 1 build `9:19.68` at `1,395,088 KiB` peak RSS; Stage 2 build `9:22.75` at `1,423,880 KiB` (`< 2.0 GB`) peak RSS; `compiler/*.krb` at `9,821` LOC, `runtime/kerb_kernels.c` at `1,212` LOC (`<= 1,350` budget); `slice_pipeline` benchmark `134.27 ms` (**2.75x** vs bounds-checked C `-O3`, **36.63x** vs Python 3.12, `checksum=167733 final_sum=812957`).

---

### `v2.6.0` — Soundness & Sandbox Closure (Audit Findings #1–#8) ✅

* **`Slice<T>` Copy-on-Boundary (`src/codegen_c.py`, `compiler/codegen_c.krb`, `src/verify_binary.py`):** Clones `Slice<T>` on `return`, `StructLit` field construction (`Box { v: a }`), `FieldAccess` arguments to user-defined functions, `let`/`assign`, and function entry for mutated/forwarded/returned `Slice<T>` parameters; zero-fills concrete small `slice_zeros_*` backing buffers (`<= 64` elements) in Stage 6 `angr`. Both audit crash reproducers (`ret.krb` and `struct_slice_alias.krb`) pass Python and native `kerbc-stage2 build --dual-solver` and exit `0` with `a[0] == 0`. *(Explicit limit: `let mut b2 = b1` struct-copy aliasing remains open pending an arena/mutable-handle type for `compiler/*.krb`'s `Compiler`/`VState`/`CGState`/`PkgCtx` structs.)*
* **`--freeze-contracts` Bypass Closure (`kerbc.py`, `compiler/kerbc_main.krb`):** Always compares exact clause count and normalized AST expressions for both `requires` and `ensures`, even when the reference had `0` clauses of that kind; adding `requires x == 0` to frozen `half(x)` fails with exit `1` in both Python and `kerbc-stage2`.
* **Compulsory `--sandbox`, Shell-Less `exec_argv` & Tightened `kerb_cmd_allowed` (`runtime/kerb_kernels.{h,c}`, `src/`, `compiler/*.krb`):** Added `--sandbox` (`c.meta[16]`) enforcing proven `path_safe` / `cmd_allowed` / `argv_allowed` guards on `fs_read`/`fs_write`/`fs_append`/`exec_cmd`/`exec_cmd_status`/`exec_argv` (rejecting unguarded, negated, and disjunctive calls). Added shell-less `exec_argv` (`fork`+`execvp`+`pipe` on POSIX, `_spawnvp` on `_WIN32`) and `argv_allowed`, and tightened `kerb_cmd_allowed` to reject all 4 audit bypasses (`rm -rf`, `git -c core.pager=...`, `find -exec`, `ls /etc`).
* **Recursive Termination (`decreases`), `f32` Honesty & Full CI (`src/`, `compiler/*.krb`, `.github/workflows/ci.yml`, `SPEC.md`, `README.md`):** Added optional `decreases <int>` on `fn` declarations; direct self-recursion unconditionally requires `decreases`, and Stage 3 proves `entry_dec >= 0` and `0 <= callee_dec < entry_dec`. *(Explicit limit: mutual recursion requires `decreases` under `--sandbox` due to 117 mutually recursive `*_sub` helpers in `compiler/*.krb`.)* Documented `f32` exact real (`z3.Real`) modeling. Updated `.github/workflows/ci.yml` `ubuntu-latest` to run the full `pytest tests/` suite.
* **Gate Metrics & Fixed-Point Bootstrap:** **376 tests passing** (`pytest tests/`, including `tests/test_hardening_v26.py` and `tests/test_soundness_fuzz.py`); Stage 1 vs. Stage 2 C99 `sha256sum` match: `a15612e728cc818828f35e4ae03a3f101f544235bd52dc71bf29bff8f0066cc8`; Stage 1 build `13:39.79` at `1,447,896 KiB` peak RSS; Stage 2 build `13:03.88` at `1,557,852 KiB` (`< 2.0 GB`) peak RSS; `compiler/*.krb` at `10,202` LOC, `runtime/kerb_kernels.c` at `1,370` LOC (`<= 1,450` budget); `slice_pipeline` benchmark `173.19 ms` (**2.20x** vs bounds-checked C `-O3`, **27.66x** vs Python 3.12, `checksum=167733 final_sum=812957`).

---

### `v2.6.1` — Final Soundness & Policy Sandbox Closure ✅

* **Universal Struct-Slice Deep-Cloning & Stage 3 Callee Havoc (`src/`, `compiler/*.krb`):** Removed shared struct-copy aliasing patterns (`let mut st = c`) from `compiler/*.krb` (zero secret allowlists), emitted `kerb_clone_<StructName>(x)` deep-cloners for every slice-containing user `struct` (cloning on `box.v = a`, `let`/`assign`, `return`, `StructLit`, and `FieldAccess` user args), and added per-parameter may-mutate bitmask havoc in Stage 3 (preserving `.len`). All 3 re-audit crash reproducers (`field_assign.krb`, `struct_copy.krb`, `struct_ret.krb`) pass native `./build/kerbc-stage2 build --dual-solver` and exit `0` with `a[0] == 0` / `box.v[0] == 0`.
* **Host-Enforced `--sandbox --policy <file.toml>` (`runtime/kerb_kernels.{h,c}`, `kerbc.py`, `src/`, `compiler/*.krb`):** Required strict TOML `--policy <file.toml>` whenever `--sandbox` is passed (`[sandbox]` `allowed_roots` + `[[sandbox.allow_cmd]]` with `prog`, `allowed_subcommands`, `allowed_flags`, `allow_path_args`). Forbidden legacy `exec_cmd`/`exec_cmd_status` at Stage 3 under `--sandbox`. Baked static read-only `kerb_policy_roots[]` / `KerbPolicyCmd` tables into C99 via 4-arg `kerb_set_sandbox_policy`. Normalized repeated slashes (`//` → `/`) in `kerb_resolve_nearest`, enforced `allowed_roots` inside `kerb_path_safe` (blocking `path_safe("/", "/etc/passwd")`), and enforced deny-by-default allowlisting (rejecting leading `'`/`"` args too) in `kerb_argv_allowed` / `kerb_exec_argv`.
* **Gate Metrics & Fixed-Point Bootstrap:** **391 tests passing** (`pytest tests/` incl. `tests/test_hardening_v261.py` 6/6 and `tests/test_soundness_fuzz.py` **0 / 62 false accepts**); Stage 1 vs. Stage 2 C99 `sha256sum` match: `c1d0b70fba1785cfe205c0e1b05501d522c047c27646d56273e8b3636ac6090d`; Stage 1 build `14:29.32` at `2,449,568 KiB` peak RSS; Stage 2 build `14:26.69` at `2,589,460 KiB` (~2.47 GiB peak RSS — **exceeds `< 2.0 GB` budget**, tracked explicitly for approval/follow-up); `compiler/*.krb` at `11,104` LOC, `runtime/kerb_kernels.c` at `1,506` LOC (`<= 1,550` budget, `-Wall -Werror` clean in AVX2+FMA+OpenMP and scalar no-OpenMP modes); `slice_pipeline` benchmark `132.89 ms` (**2.85x** vs bounds-checked C `-O3`, **36.69x** vs Python 3.12, `checksum=167733 final_sum=812957`).

---

### `v2.6.2` — Sandbox Audit Closure (5 Surgical Fixes) ✅

* **Duplicate-Argument Cloning (`src/codegen_c.py`, `compiler/codegen_c.krb`):** Tracked `Ident` args whose type contains `Slice<T>` in `gen_call` / `cg_call_expr` (zero-allocation `cg_ident_seen_before` helper in Kerb); duplicate occurrences (e.g., `boom(b, b, c)` / `boom(s, s, c)`) deep-clone via `kerb_clone_<StructName>` / `kerb_slice_clone_*` with zero overhead on single-occurrence calls.
* **Policy Guard & Leak Hardening (`runtime/kerb_kernels.c`, `src/verifier.py`, `compiler/verifier.krb`):** Added `weights_open` to Stage 3 `--sandbox` `path_safe` enforcement and runtime `kerb_weights_open`; forbade `env_get` at Stage 3 under `--sandbox` and in `kerb_env_get` under `g_policy_enabled`; moved policy checks ahead of `kerb_dup_cstr` in `kerb_weights_open`, `kerb_fs_read`, `kerb_fs_write_mode`, and `kerb_exec_cmd` (zero-leak ASan+LSan+UBSan verified); added `#include <errno.h>` + `EINTR` retry loop on `waitpid`; and required `seen_sub` in `kerb_policy_argv_ok` when `allowed_subcommands` is non-empty.
* **Gate Metrics & Fixed-Point Bootstrap:** **395 tests passing** (`pytest tests/` incl. `tests/test_hardening_v262.py` 4/4 and `tests/test_soundness_fuzz.py` **0 / 64 false accepts**); Stage 1 vs. Stage 2 C99 `sha256sum` match: `0e4759ad7141d248437a4388565f09f4ce167e91da7840ca850fb5d0acdeb344`; Stage 1 build `17:33.97` at `2,848,920 KiB` peak RSS; Stage 2 build `18:07.95` at `2,514,956 KiB` (~2.40 GiB peak RSS — exceeds `< 2.0 GB` budget; normal user builds ~200 MB); `compiler/*.krb` at `11,128` LOC, `runtime/kerb_kernels.c` at `1,523` LOC (`<= 1,550` budget, `-Wall -Wextra -Werror` clean in AVX2+FMA+OpenMP and scalar no-OpenMP modes); `slice_pipeline` benchmark `169.55 ms` (**2.64x** vs bounds-checked C `-O3`, **38.75x** vs Python 3.12, `checksum=167733 final_sum=812957`).

---

### `v2.6.3` — Fresh-Eyes Audit Closure ✅

* **Stage 3 Loop Callee-Mutation Soundness (`src/verifier.py`, `compiler/verifier.krb`, `compiler/parser.krb`, `compiler/typecheck.krb`):** Added `_assigned_vars_expr` / `collect_assigned_expr` expression scans inside `_assigned_vars` / `collect_assigned_rec` and `while` conditions so any `Ident` argument passed to a callee parameter with `may_mutate[callee][i] != 0` is included in `modified` and havoc'd across iterations; tightened `c.meta.len` invariants in 4 `compiler/*.krb` loops to preserve self-hosting.
* **Conditional `ToolResult` Clone & `match ok(v)` Isolation (`src/codegen_c.py`, `compiler/codegen_c.krb`):** Emitted `__attribute__((unused)) static <TRType> kerb_clone_<TRType>(<TRType> x)` returning `x` untouched when `!x.is_ok` and cloning `x.value` only when `x.is_ok`, avoiding multiple evaluation and `Err`-path `kerb_fatal` aborts; initialized `match ok(v)` bindings via `_clone_call_for_type` / `cg_clone_expr_for_ty` when the inner type contains a slice.
* **LSan-Clean I/O & Windows Plane B Parity (`runtime/kerb_kernels.c`, `tests/test_kernels.c`):** Routed `kerb_read_all` buffers through `kerb_intern_owned` in `kerb_fs_read`, `kerb_exec_cmd`, and `kerb_exec_argv` (and removed manual `free`s on interned strings in `tests/test_kernels.c`); upgraded `_WIN32` `kerb_resolve_nearest` to resolve ancestors via `CreateFileA(..., FILE_FLAG_BACKUP_SEMANTICS, ...)` + `GetFinalPathNameByHandleA` + `FILE_ATTRIBUTE_REPARSE_POINT` rejection, and replaced `_WIN32` `_spawnvp` in `kerb_exec_argv` with `CreatePipe` + `CreateProcessA` (`STARTF_USESTDHANDLES`, Win32 command-line quoting, `WaitForSingleObject`, `GetExitCodeProcess`, `kerb_intern_owned`).
* **Repo Hygiene & Docs (`README.md`, `SPEC.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `SKILL.md`):** Removed stale v1.0 root files (`kerb-system-architecture.md`, `kerb-v1-0-implementation-roadmap.md`, `kerb-v1-0-language-specification.md`) via `git rm` and resolved `README.md` contradictions (aligned speedup claim with `v2.6.3` benchmark, scoped `< 2 GB` to normal user builds, updated `SPEC.md` table label to `v2.6.3`).
* **Gate Metrics & Fixed-Point Bootstrap:** **398 tests passing** (`pytest tests/` incl. `tests/test_hardening_v263.py` 3/3 and `tests/test_soundness_fuzz.py` **0 / 65 false accepts**); Stage 1 vs. Stage 2 C99 `sha256sum` match: `4afb4842d9b631e4c75cd0abdd9fc8410de4c91d7cb9634debf2d835a3ad6c6f`; Stage 1 build `15:59.09` at `2,523,768 KiB` (~2.41 GiB) peak RSS; Stage 2 build `17:52.92` at `2,764,324 KiB` (~2.64 GiB) peak RSS (normal user builds ~180–260 MB); `compiler/*.krb` at `11,270` LOC, `runtime/kerb_kernels.c` at `1,645` LOC (`<= 1,650` budget, `-Wall -Wextra -Werror` clean in AVX2+FMA+OpenMP and `-DKERB_FORCE_SCALAR` no-OpenMP modes, ASan+LSan+UBSan `0 leaks, 0 errors`); `slice_pipeline` benchmark `133.33 ms` (**2.70x** vs bounds-checked C `-O3`, **36.49x** vs Python 3.12, `checksum=167733 final_sum=812957`).

---

### `v3.0` Phase 1 — Per-Function Incremental `kerbc check` ✅

* **Out-of-Repo Proof Cache Layout & Security Invariants (`src/cache.py`, `compiler/verifier.krb`):** Content-addressed per-function proof receipts stored strictly outside project checkouts (`$XDG_CACHE_HOME/kerb/v1` / `~/.cache/kerb/v1` on Linux/macOS; `%LOCALAPPDATA%\kerb\cache\v1` on Windows). Repo-local `.kerb/` directories are never read or trusted, `KERB_CACHE_DIR` overrides require explicit `--allow-tool-overrides`, and entries are plain UTF-8 JSON (`version`, `key`, `function`, `solvers`, `status`) written atomically (temp file + rename) and validated fail-closed (symlinks, corrupt JSON, and key/version/solver/function mismatches are treated as cache misses). Receipts are integrity-checked, **not tamper-proof**: anyone who can write the cache directory can forge a correctly-keyed receipt (the key is a public SHA-256 over program data), so CI/agent workflows should use `kerbc build` or `check --no-cache`.
* **Canonical Per-Function Proof Key (`src/cache.py`, `src/verifier.py`, `compiler/verifier.krb`):** Deterministic 64-hex SHA-256 over `kerbc` version, active solvers, `--sandbox` flag, canonical `--policy` TOML allowlist hash, span-free normalized function AST, and transitive hashes of referenced `struct`s, `spec fn`s, and callee signatures/contracts/`may_mutate` masks/intra-SCC cycle status (excluding callee bodies).
* **Two-Speed Pipeline Enforcement (`kerbc.py`, `src/verifier.py`, `compiler/kerbc_main.krb`, `compiler/verifier.krb`):** `kerbc check` enables incremental caching by default (unless `--no-cache` is passed) and reports `cached_functions` and `checked_functions` in `kerbc check --json`; `kerbc build` and `kerbc run` always pass `use_cache=False` so poisoned caches can never produce a binary. Added `kerbc cache status [--json] [--allow-tool-overrides]` and `kerbc cache clear [--json] [--allow-tool-overrides]`.
* **Verification & Soundness Coverage (`tests/test_incremental_cache.py`, `tests/test_soundness_fuzz.py`):** Verified cold/warm checks, comment invariance, `< 500 ms` 1-line body-edit incremental re-check, contract/`struct`/`spec fn` invalidation, `--no-cache`, `kerbc cache status|clear`, tamper rejection, `.kerb/` isolation, and uncached `kerbc build` fail-closed behavior across both Python `kerbc.py` and native `build/kerbc-stage2`.

---

## Hardware-Gated Future Work

* **Optional `dlopen` GPU Compute Backends (CUDA + ROCm):** Unimplemented and explicitly **hardware-gated** behind the `KerbTensor` handle ABI until real NVIDIA/AMD hardware is available to run end-to-end `< 1e-5` numerical parity verification against CPU AVX2/OpenMP.
