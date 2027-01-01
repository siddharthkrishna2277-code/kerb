# Kerb (`.krb`) — System Architecture

## 1. Executive Summary & Core Philosophy

**Kerb** is a fast, auditable, formally verified, Go-derived statically typed programming language built **for AI-assisted software development (any project)** — with first-class AI model (`Tensor`/`Weights`) and coding-agent sandbox primitives:

1. **Verified General-Purpose Software:** User-defined `struct`s, Z3-verified bounds-checked `Slice<T>`, `while` loops with mandatory `invariant` and `decreases`, and strict `int64_t` overflow safety for reliable systems and application logic.
2. **AI Model Execution & Developer Agents:** Native `Tensor` and `Weights` primitives for inference, plus contract-verified filesystem, process, and sandbox primitives (`path_safe`, `cmd_allowed`) for coding agents.

Kerb enforces a strict **verify-before-build** invariant: **no executable survives unless (a) all functional contracts, tensor dimensions, and memory/weight bounds are mathematically proven by Z3 at source level *before* any C code is generated, (b) the generated C99 compiles cleanly with system `cc` (tested with GCC 13.3.0; `clang` untested), and (c) the actual x86-64 ELF binary is loaded into `angr` and symbolically confirmed (with a SHA-256 + function-count handshake and strict rejection of unexpected `unconstrained`/`deadended` paths) to still obey those contracts. Any failure deletes the binary and aborts the build.**

### Core Design Pillars

* **AI-Friendly Grammar:** Minimal, explicit Go-lite syntax. No inheritance, no operator overloading, no exceptions, no implicit type coercion, and no hidden heap allocations.
* **Zero-Bug Compilation Gate:** Functions declare `requires` (preconditions) and `ensures` (postconditions). If Z3 finds *any* counter-example—or returns `unknown`—the build aborts immediately, before code generation.
* **Machine-Code Confirmation:** Immediately after native compilation, `angr` symbolically executes the real x86-64 instructions of each compiled Kerb function and confirms the machine code still obeys `requires`/`ensures` and cannot hit crash/invalid paths.
* **Native Hardware Speed:** Dense linear algebra (`matmul`, `dot`, `dequant`), `mmap` weight loading, and OS syscalls execute in a tiny, fixed, manually audited C/AVX2 kernel library (`kerb_kernels.c`) that the generated C99 calls directly, *only after* Z3 has proven all buffer sizes and tensor shapes.
* **100% Open Distribution:** The distributed toolchain is permissively licensed (MIT for `z3-solver` and `kerb_kernels.c`; BSD-2-Clause for `angr`). `gcc`/`clang` are ordinary system compilers. Compiled Kerb binaries are standalone x86-64 Linux ELF executables with zero runtime dependency on Python, Z3, `angr`, or any compiler.

---

## 2. Target Hardware & Toolchain Budget

Kerb is engineered to build and verify smoothly on modest local hardware without multi-hour builds or 64 GB RAM requirements.

| Component | Specification / Tool | License | Role | Peak RAM Budget |
| :--- | :--- | :--- | :--- | :--- |
| **Host Hardware** | Intel Core i5-8250U (x86-64, AVX2), 12 GB RAM | — | Local development & compilation target | < 2.0 GB total |
| **Native Compiler (`kerbc`)** | Self-hosted `compiler/*.krb` (`build/kerbc-stage2`, MIT) + Python bootstrap `kerbc.py` | MIT (Kerb's own code) | Multi-file parser, type/shape checker, SMT-LIB2 emitter, C99 codegen, build driver | ~50–120 MB |
| **SMT Verifier** | Native `z3` CLI + optional `cvc5` CLI (`--dual-solver`, plus `z3-solver` for Python bootstrap) | MIT / GPL-3.0 (`cvc5`) | Proves contracts, tensor shapes, weight bounds, and `int64_t` overflow safety at source level (`z3` + `cvc5` consensus in `--dual-solver`) | ~100–500 MB |
| **Native Compiler** | `gcc` / `clang` (system `cc`) | System compiler (not redistributed) | Compiles `kerb_kernels.c` (`-std=c99 -O3 -mavx2 -mfma -fopenmp -Wall -Werror -c`) + generated C99 (`-std=c99 -O1 -fno-unroll-loops -Wall -Werror -c`) and links with `-fopenmp -lm` into a standalone x86-64 ELF | ~50–150 MB |
| **Binary Verifier** | External `angr` (`src/verify_binary.py`, `pip install angr`) | BSD-2-Clause | Symbolically executes the compiled ELF; confirms machine code obeys contracts | ~200 MB–1.0 GB |

> **Critical Constraint:** Peak RAM for compiler + Z3 + `angr` combined must stay **under 2 GB** on the 12 GB target. `angr` therefore treats every `kerb_kernels.c` call as a hooked contract (see Stage 6) instead of symbolically executing AVX2 kernel loops, which keeps binary verification fast and small.

---

## 3. Six-Stage Compilation Pipeline

Compilation is strictly sequential and fail-fast. No C file is generated if Stages 1–3 fail, and no binary survives if Stage 5 or Stage 6 fails.

```text
  [ .krb Source ]
         │
         ▼
  Stage 1: Frontend (lexer.py -> parser.py -> ast_nodes.py)
         │  Parses Go-lite .krb syntax, requires/ensures contracts,
         │  and Tensor/Weights/ToolResult types into a typed AST
         ▼
  Stage 2: Type & Shape Checker (typecheck.py)
         │  Static types, symbolic tensor dimensions, contract purity
         ▼
  Stage 3: Source-Level Proof (verifier.py + z3-solver)
         │  Proves requires/ensures, tensor shapes & weight byte-bounds
         │  BEFORE any C is generated
         │  [FAIL on sat or unknown -> counter-example & ABORT]
         ▼
  Stage 4: C99 Code Generation (codegen_c.py)
         │  Strips proven contracts; emits clean, flat, deterministic C99
         ▼
  Stage 5: Native Build (backend.py + gcc/clang)
         │  Plane B (kerb_kernels.c): -std=c99 -O3 -mavx2 -mfma -fopenmp -Wall -Werror -c
         │  Plane A (generated C99):  -std=c99 -O1 -fno-unroll-loops -Wall -Werror -c
         │  Linked together with -fopenmp -lm -> standalone x86-64 ELF
         ▼
  Stage 6: Machine-Code Confirmation (verify_binary.py + angr)
         │  Symbolically executes the real ELF instructions of each
         │  Kerb function; kernel calls hooked as contracts;
         │  loops verified inductively at cut-points
         │  [FAIL on mismatch/crash path -> DELETE binary & ABORT]
         ▼
  [ Standalone x86-64 Linux Executable — verified twice ]
```

### Stage 1: Frontend (`lexer.py`, `parser.py`, `ast_nodes.py`)

* **Lexer:** Produces a flat stream of tokens with exact `(file, line, col)` source spans for precise error and counter-example reporting.
* **Parser & Module Loader:** Hand-written recursive-descent parser (no external parser generator dependencies). Parses Go-lite `.krb` syntax (accepting `.kerb` as a legacy CLI alias), `import "..."` declarations, `struct` definitions, function definitions, `requires`/`ensures` clauses, symbolic tensor types (`Tensor<f32, [M, K]>`), `Weights`, `Slice<T>`, `ToolResult<T>`, `let`/`let mut` bindings, assignments, `if`/`else`, `while ... invariant ... decreases ...` loops, and `ToolResult<T>` matching. The loader resolves relative imports against each importing file's directory, deduplicates canonical paths, rejects missing or circular imports at Stage 1, and flattens imported `struct`/`fn` declarations (keeping only the entry file's `main`).
* **AST:** Immutable Python `@dataclass` nodes representing the complete program.

### Stage 2: Type & Shape Checker (`typecheck.py`)

* **Symbol Resolution:** Resolves all local bindings, function signatures, and built-in primitives. Tracks `mutable: bool` per binding so only `let mut` locals may be reassigned (`parameters`, plain `let`, and `match` arm bindings are immutable).
* **Static Type Checking:** Enforces exact type equality (`int`, `f32`, `bool`, `str`, `Weights`, `Tensor<DType, [D...]>`, `ToolResult<T>`); no implicit coercion. Enforces `bool` `while` conditions, pure `bool` `invariant`s, and pure `int` `decreases` clauses, and does not assume `while` bodies always execute when checking exhaustive returns.
* **Symbolic Dimension Extraction:** Extracts symbolic dimension variables (e.g., `M`, `K`, `N`) and literal dimension expressions from function signatures and registers them as positive integer constraints (`M > 0`, `K > 0`, `N > 0`) for Stage 3.
* **Tensor Shape Split:** Stage 2 validates only the tensor `DType` (`f32`, `q4`, or type-level-only `i8` — runtime compute kernels currently execute `f32` only) and that tensors are 2D/3D/4D. All dimension equalities and shape compatibility (e.g., `a.cols == b.rows` for `matmul`) are proven in Stage 3 by Z3 — which is why `examples/broken_shape.krb` passes Stage 2 and aborts at Stage 3.
* **Contract Purity & `spec fn` Check:** Guarantees that expressions inside `requires`, `ensures`, `invariant`, and `decreases` contain zero side effects (no I/O, no `fs_write`, no `exec_cmd`, no slice indexing). Pure, non-recursive, ghost-only `spec fn` declarations may contain only immutable `let`, `if`/`else`, `return`, literals, field accesses, struct literals, pure built-ins, and calls to other `spec fn`s (DFS cycle detection forbids direct and mutual recursion), and may only be called from contracts and other `spec fn`s — never from runtime executable bodies. `--freeze-contracts` locks `spec fn` signatures and normalized bodies alongside `struct`s and `fn` contracts.

### Stage 3: Source-Level Proof (`verifier.py` + `z3-solver`)

Kerb uses **modular verification**: each function is verified independently against its own contract and the contracts of the functions it calls (never by blindly inlining entire call graphs). This stage completes — and can fail the build — *before* any C code exists.

For every function $f(p_1, \dots, p_n) \to \text{result}$:

1. **Symbolic State Setup:**
   * Instantiate Z3 `Int` variables for `int` parameters, `Bool` for `bool` parameters, and abstract Z3 `Int` metadata properties for AI/tool types:
     * For `Tensor<DType, [R, C]>`: `t_rows = Int(...)`, `t_cols = Int(...)` with implicit axioms `t_rows > 0`, `t_cols > 0`.
     * For `Weights`: `w_size = Int(...)` with implicit axiom `w_size >= 0`.
     * For `str`: `s_len = Int(...)` with implicit axiom `s_len >= 0`.
   * `int` is exactly C99 `int64_t`: every arithmetic operation (`+`, `-`, `*`, unary `-`, `/`, `%`, and derived quantities such as `rows * cols * 4`) additionally carries an obligation that its result stays within `[-2^63, 2^63 - 1]`. Overflow is a proof failure, never silent wraparound.
2. **Precondition Injection:** Assert all `requires` clauses into the Z3 solver.
3. **Symbolic Execution:**
   * Walk the AST top-to-bottom.
   * `let x = expr` / `let mut x = expr`: bind `x` to its symbolic Z3 expression; `x = expr` updates `x`'s binding in the current scope, and `if`/`match` branches merge modified bindings with `z3.If`.
   * `while cond invariant ... decreases dec { body }`: Hoare-logic loop verification — (1) prove each `invariant` base case on entry, (2) havoc all loop-modified `let mut` variables with fresh type-constrained symbolic values, (3) assume `And(invariants)` and `cond`, prove `old_dec >= 0`, symbolically check `body`, and on every non-returning path reaching the back-edge prove `And(invariants)` and `0 <= new_dec < old_dec`, and (4) havoc modified variables again and assert `And(invariants) && !cond` for statements after the loop.
   * `if`/`else` and `match` are **statements** (not expressions): walk each branch under its path condition (`cond_sym` for the `then`/`ok` arm, `Not(cond_sym)` for the `else`/`err` arm), and verify the function's `ensures` (and every call-site/division/overflow obligation) at **every `return` inside the branches** under that branch's path conditions. There is no single final return expression.
   * **Call-Site Verification:** When calling `g(a_1, ..., a_k)` (including built-ins like `matmul` or `weights_slice_f32`):
     * Push a new solver frame (`solver.push()`).
     * Assert `Not(g.requires(a_1, ..., a_k))` under the current path condition.
     * Check satisfiability. If `sat` or `unknown`, **abort immediately** and report the exact call site and failing counter-example from `solver.model()`.
     * Pop the frame (`solver.pop()`) and assert `g.ensures(a_1, ..., a_k, ret_sym)` as a proven fact for subsequent statements.
4. **Postcondition Verification:**
   * At every `return` (including returns inside `if`/`else` and `match` branches), bind `result` to that return's expression.
   * Assert `Not(And(f.ensures))`.
   * Run `solver.check()` with a configurable per-function timeout (default: `5000ms`).
   * **`unsat`:** Mathematically proven.
   * **`sat`:** Extract `solver.model()`, map Z3 variables back to Kerb parameter names, and halt the build.
   * **`unknown`:** Halt the build (unproven code is never compiled).

### Stage 4: C99 Code Generation (`codegen_c.py`)

Once Stage 3 succeeds for every function:

* All `requires` and `ensures` clauses and all `spec fn` declarations are completely erased (zero C99 emitted, zero runtime overhead).
* Every generated Kerb function (except the C `main` entry point) is marked `__attribute__((noinline, used))` so compiler optimization passes cannot inline small functions into `main` or emit `.constprop`/`.isra` clones that would break symbol lookup and calling conventions in Stage 6. `runtime/kerb_kernels.c` is compiled separately without this restriction.
* Kerb AST nodes translate 1-to-1 into clean, flat, deterministic **C99**:
  * Kerb `int` $\to$ C `int64_t` (with `<stdint.h>`); `f32` $\to$ `float`; `bool` $\to$ `bool` (`<stdbool.h>`); `str` $\to$ `KerbStr` (`const char *data; int64_t len`).
  * Kerb `let x = e` / `let mut x = e` $\to$ a C99 block-scoped declaration `int64_t x = e;` (and `x = e;` for `AssignStmt`).
  * Kerb `if c { a } else { b }` $\to$ C99 `if (c) { ... } else { ... }`.
  * Kerb `while c invariant ... decreases d { body }` $\to$ C99 `while` loop instrumented with lightweight `kerb_loop_cutpoint` markers (header/body/exit) referencing the loop's stack-homed variables so Stage 6 can identify loop headers deterministically without `-O3` unrolling.
  * Kerb `ToolResult<T>` $\to$ a tagged C struct, e.g. `typedef struct { bool is_ok; T value; KerbStr err; } KerbToolResult_T;`, matched by C99 `if (res.is_ok) { ... } else { ... }`.
  * Kerb `struct Name { ... }` $\to$ C99 `typedef struct { ... } KerbStruct_Name;` emitted in dependency order; `Name { f: v }` $\to$ compound literal `(KerbStruct_Name){ .f = v }`; `s.f = v` $\to$ field assignment.
  * Kerb `Slice<T>` $\to$ `KerbSlice { int64_t id; int64_t len; }` backed by the slice arena (`kerb_slice_zeros_*`) and lowered directly to branch-free `static inline` `kerb_slice_{get,set}_*_unchecked` accessors reading/writing `g_kerb_slice_ptrs[s.id]` (bounds already proven by Stage 3 and re-confirmed on real loads/stores by Stage 6; bounds-checked `kerb_slice_{get,set}_*` remain in Plane B for direct C runtime callers/tests).
  * Kerb `Tensor<...>` $\to$ `KerbTensor` and `Weights` $\to$ `KerbWeights` handle structs (see Section 4).
  * Kerb built-in AI/tool primitives $\to$ direct C99 calls into `runtime/kerb_kernels.c` (`kerb_matmul_f32(...)`, `kerb_weights_open(...)`, `kerb_fs_read(...)`, etc.). Kerb code and kernels are both C, so there is **zero FFI glue** — no translation layer, no byte-array encoding, no boundary to cross.

### Stage 5: Native Build (`backend.py` + system `cc`)

1. Split compilation keeps compute kernels maximally optimized while preserving clean control-flow structure for Stage 6 (locally tested with GCC 13.3.0 on Linux x86-64; `clang`, `x86_64-w64-mingw32-gcc`, and `aarch64-linux-gnu-gcc` are not installed locally):
   * **Plane B (`runtime/kerb_kernels.c`):** OS/arch-selected flags via `select_flags()` (`src/backend.py`) and host detection (`compiler/kerbc_main.krb`):
     * Linux x86-64: `-std=c99 -O3 -mavx2 -mfma -fopenmp -Wall -Werror -c`, link `-fopenmp -lm`.
     * Linux ARM64: `-std=c99 -O3 -fopenmp -Wall -Werror -c` (NEON active), link `-fopenmp -lm`.
     * macOS (`darwin` ARM64 / x86-64): `-std=c99 -O3` (plus `-mavx2 -mfma` on x86-64), omitting `-fopenmp` unless OpenMP is probed; link `-lm`.
     * Windows MinGW (`win32` x86-64 / other): `-std=c99 -O3` (plus `-mavx2 -mfma` on x86-64), omitting `-fopenmp` unless probed; appends `.exe` via `resolve_output_path()`.
   * **Plane A (generated Kerb C99):** compiled with `-std=c99 -O1 -fno-unroll-loops -Wall -Werror -c` so `angr` can verify `while` loops cleanly without `-O3` loop-unrolling mangling.
2. Any compiler warning is an error (`-Werror`); a failed build produces no surviving binary.
3. The binary is written to a temporary build path first — it only becomes the requested output after Stage 6 passes. Stage 6 (`src/verify_binary.py`) checks ELF magic (`\x7fELF`) first and fails closed (deleting the binary) on any non-ELF target binary.

### Stage 6: Machine-Code Confirmation (`verify_binary.py` + `angr`)

Immediately after compilation, before the binary is handed to the user:

1. Load the actual x86-64 ELF into `angr` (`pip install angr`, BSD-2-Clause).
2. For each compiled Kerb function, symbolically execute its **real x86-64 instructions**, starting from the function's entry point with symbolic inputs constrained by its `requires` contract (argument registers/stack slots concretized per the Stage 4 calling convention).
3. **Hook the kernels:** every call into `kerb_kernels.c` (`kerb_matmul_f32`, `kerb_weights_open`, `kerb_fs_read`, …) is replaced by a hooked contract — `angr` assumes the kernel's documented `ensures` for its return values and constrains its arguments to the proven `requires`, instead of executing AVX2 loops symbolically. Symbolic execution therefore never stalls on kernel internals.
4. **Inductive cut-point loop confirmation:** at `kerb_loop_cutpoint` markers, `verify_binary.py` verifies `while` loops inductively without path explosion:
   * **Base case (loop entry):** reads live stack-homed variables and confirms all `invariant` clauses hold.
   * **Havoc & exit split:** havocs all loop-modified variables in stack memory, assumes `And(invariants)`, and lets the real machine code evaluate the loop condition `cond` — the false branch exits via the exit marker with `And(invariants) && !cond` active for post-loop code, while the true branch enters the body.
   * **Inductive step & termination:** at body entry checks `old_dec >= 0`, executes the body's real instructions (checking `ensures` on any early `return`), and at the back-edge verifies `And(invariants)` and `0 <= new_dec < old_dec` before retiring the step path.
5. **System V AMD64 ABI, Unchecked Slice & `spec fn` Verification:** entry states are built per the SysV classification of each Kerb type. Structs over 16 bytes (`KerbTensor` at `48` bytes, `KerbToolResult_T`, and large user `struct`s) are `MEMORY`-class: passed by stack contents in the stack argument area and returned via a hidden `sret` pointer in `rdi`. Register-class structs up to 16 bytes (`KerbStr`, `KerbWeights`, `KerbSlice`, and small user `struct`s) are packed into GP (`INTEGER`-class) and XMM (`SSE`-class) eightbytes. Symbolic `KerbStr` data pointers are always backed by concrete zeroed scratch memory (mapped by `verify_binary.py`), so string arguments never fault on unconstrained pointers; `kerb_gen_str_equal` is hooked by contract instead of stepping bytewise `memcmp`. Calls to `spec fn` inside `requires`/`ensures` are evaluated directly in `eval_binary_expr` by inlining the pure AST body on symbolic `angr` values (`claripy.If`), confirming the compiled x86-64 machine code obeys `ensures result == ref_spec(...)` while counting only non-spec runtime functions in the Stage 6 handshake. For inlined `kerb_slice_{get,set}_*_unchecked` reads/writes over `g_kerb_slice_ptrs`, Stage 6 maps each allocated `BinSlice` to a dedicated virtual slice region in `g_kerb_slice_ptrs`, intercepts every load/store into that region (including constant-folded `base + offset` addresses), proves `0 <= byte_offset < len * elem_size` in Claripy/Z3 before any out-of-bounds access can succeed, and redirects symbolic offsets cleanly to avoid `angr` `ITE` explosion while keeping `kerb_slice_{get,set}_*` and 3D/4D `Tensor` hooks active.
6. Confirm, over the explored paths, that:
   * the function's `ensures` postconditions hold on return,
   * no path reaches a crash or invalid-path sink (undefined behavior traps, out-of-contract kernel calls, unresolvable jumps, or `angr` errors), and
   * exploration terminates within the configured state/time budget with every path accounted for.
7. **Fail-closed:** if `angr` finds any mismatch, crash/invalid path, or unconfirmed path, `kerbc` **deletes the binary and aborts the build** with a diagnostic naming the function and failing path. No binary survives a Stage 6 failure.

---

## 4. Dual-Layer Runtime Architecture

To achieve both **source-level proof** and **machine-code confirmation** plus **real-world AI performance** on a 12 GB laptop, Kerb separates execution into two cleanly isolated planes:

### Plane A: The Verified Control & Logic Plane (Generated C99 Machine Code)

* **What runs here:** Model layer graphs, attention/MLP routing, token sampling logic, KV-cache index math, AI agent state machines, tool dispatchers, and prompt assembly — all emitted as plain C99 by Stage 4 and compiled natively in Stage 5.
* **Guarantees:** Source logic proven by Z3 in Stage 3; the compiled x86-64 instructions of each Kerb function re-confirmed by `angr` in Stage 6.

### Plane B: The Audited Compute & OS Kernel Plane (`runtime/kerb_kernels.c`)

* **What runs here:** A fixed, minimal, zero-dependency portable C99 library (`#ifdef _WIN32` / POSIX guards, optional `#ifdef _OPENMP`, SIMD dispatch `AVX2+FMA` → `ARM NEON` → scalar C99 via `-DKERB_FORCE_SCALAR`) whose functions the generated C99 calls directly:
  * **Weights:** `kerb_weights_open` (`mmap` on POSIX, `CreateFileMappingA`/`MapViewOfFile` on `_WIN32`), `kerb_weights_close` (`munmap` / `UnmapViewOfFile` + `CloseHandle`), `kerb_weights_slice_f32` (2D), `kerb_weights_slice_f32_3d`, `kerb_weights_slice_f32_4d`, `kerb_weights_dequant_q4`.
  * **Tensor Compute (`AVX2+FMA` / `ARM NEON` / Scalar + optional OpenMP):** 2D (`kerb_matmul_f32`, `kerb_tensor_add_f32`, `kerb_relu_f32`, `kerb_softmax_f32`, `kerb_tensor_print_f32`) and 4D batched (`kerb_matmul_batched_4d_f32`, `kerb_transpose_4d_last2_f32`, `kerb_scale_4d_f32`, `kerb_softmax_4d_f32`, `kerb_tensor_print_4d_f32`). (Note: `rms_norm` is not a built-in Plane B kernel.)
  * **AI Tool I/O:** `kerb_fs_read`, `kerb_fs_write`, `kerb_fs_append`, `kerb_exec_cmd`, `kerb_exec_cmd_status`, `kerb_print`.
  * **Verified Slices:** `kerb_slice_zeros_{int,f32,bool,str}` and `kerb_slice_clone_{i64,f32,bool,str}` in `kerb_kernels.c`, branch-free `static inline` `kerb_slice_{get,set}_{int,f32,bool,str}_unchecked` over `g_kerb_slice_ptrs` in `kerb_kernels.h` (plus bounds-checked `kerb_slice_{get,set}_{int,f32,bool,str}` retained in `kerb_kernels.c`) for `KerbSlice { int64_t id; int64_t len; }`.
  * **Everyday Stdlib, CLI & String Scanning:** `kerb_init_args` (invoked in C `main(argc, argv)`), `kerb_arg_count`, `kerb_arg_at`, `kerb_str_concat`, `kerb_int_to_str`, `kerb_env_get`, `kerb_str_byte_at`, `kerb_str_slice`, `kerb_getpid`.
  * **Sandbox Predicates:** `kerb_path_safe`, `kerb_cmd_allowed` — pure, contract-usable predicates (Section 6.2 of `SPEC.md`); Stage 3 models them as uninterpreted functions, Stage 6 hooks them as their definitions.
* **Memory Model:** Tensors, mapped weights, and slices are referenced by small handle structs (`KerbTensor { int64_t id; int64_t rank; int64_t dims[4]; }`, `KerbWeights { int64_t id; int64_t size; }`, `KerbSlice { int64_t id; int64_t len; }`) whose ids index fixed-capacity arena tables inside `kerb_kernels.c` (`64` weights, `1024` tensors, and `65536` slices). Generated string results from `kerb_str_concat` and `kerb_int_to_str` are backed by a fixed-capacity string arena (`1048576` slots, raised from `4096` in `v2.0.0`), `kerb_str_slice` returns a zero-copy `(s.data + start, end - start)` view sharing the backing buffer's lifetime, `kerb_slice_zeros_str` initializes `n` empty `{ "", 0 }` `KerbStr` entries inside the `65536`-slot slice arena, and `kerb_env_get` reads process `environ` directly via `getenv`. **Fail-closed OOM/arena exhaustion:** slice and string allocation or arena exhaustion (`KERB_MAX_SLICES`, `KERB_MAX_STRINGS`, `calloc`/`malloc` failure, or unaligned `f32` weight slice offsets) prints `kerb runtime fatal: ...` to `stderr` and calls `abort()` immediately rather than returning invalid handles or empty strings. Stage 4 emits `kerb_slice_clone_*` when copying a `Slice<T>` binding/field or entering a function that mutates or forwards a `Slice<T>` parameter, preserving Z3 value-copy semantics while keeping in-place hot loops zero-copy. Stage 6 prints `KERB_STAGE6_VERIFIED:<sha256>:<fn_count>` verified by `kerbc`, and tool env overrides (`KERB_PYTHON`, `KERB_Z3`, `KERB_CVC5`, `KERB_HOME`) are disabled unless `--allow-tool-overrides` is passed.

---

## 5. Repository Layout

```text
kerb/
├── ARCHITECTURE.md           # System architecture (this file)
├── SPEC.md                   # Formal v3.0.1 language specification
├── ROADMAP.md                # Implementation roadmap (v1.0.0–v3.0.1 & hardware-gated GPU future work)
├── README.md                 # Project overview, quickstart, verified metrics, TCB boundary
├── SKILL.md                  # Coding-agent guide (contracts, --sandbox --policy, exec_argv, spec fn, kerbc pkg, --freeze-contracts)
├── kerbc.py                  # Python bootstrap CLI driver (v3.0.1)
├── .github/workflows/ci.yml  # Cross-platform CI matrix (ubuntu-latest full pytest, macos-latest, windows-latest)
├── compiler/                 # Self-hosted Kerb v3.0.1 compiler written in Kerb
│   ├── lexer.krb             # Verified tokenizer & 4-slice Compiler arena state (131,072 tokens)
│   ├── parser.krb            # Recursive-descent parser, module loader & lockfile-verified pkg imports
│   ├── typecheck.krb         # Static type, mutability, struct/slice/tensor, & purity checker (1,024 fns)
│   ├── verifier.krb          # Modular Stage 3 SMT-LIB2 emitter + z3/cvc5 dual-solver + Phase 1 proof cache
│   ├── pkg.krb               # Verified package manager (kerb.toml, kerb.lock, contracts_sha256, kerbc pkg)
│   ├── codegen_c.krb         # Deterministic C99 emitter (zero-cost unchecked slices, Stage 4)
│   └── kerbc_main.krb        # Native CLI (Stages 1-5 + external Stage 6 angr invocation + pkg + cache)
├── src/                      # Python bootstrap implementation & Stage 6 ELF verifier
│   ├── __init__.py
│   ├── ast_nodes.py          # Immutable AST dataclasses
│   ├── cache.py              # Out-of-repo per-function SHA-256 proof cache & receipt validation (v3.0 Phase 1)
│   ├── lexer.py              # Tokenizer with source spans
│   ├── parser.py             # Recursive-descent parser (`.krb` + `.kerb` legacy alias + pkg imports)
│   ├── pkg.py                # Verified package manager & lockfile verifier (v2.4.0)
│   ├── typecheck.py          # Static type, scope, & purity checker
│   ├── verifier.py           # SMT source-level prover (Stage 3, Z3 + optional CVC5)
│   ├── codegen_c.py          # Verified AST -> clean C99 emitter (Stage 4)
│   ├── backend.py            # gcc/clang native build orchestration (Stage 5)
│   └── verify_binary.py      # angr ELF machine-code confirmation CLI & library (Stage 6)
├── runtime/
│   ├── kerb_kernels.h        # Handle structs, g_kerb_slice_ptrs, & unchecked inline slice accessors
│   └── kerb_kernels.c        # Fixed AVX2/OpenMP tensor math, mmap, slices, CLI/env & OS I/O
├── benchmarks/
│   ├── slice_pipeline.krb    # Flagship 40M-op verified slice benchmark (v2.2)
│   └── run_benchmarks.py     # Head-to-head comparison: Kerb v2.2 vs C (-O3) vs Python 3
├── examples/
│   ├── linear_layer.krb      # Verified AI linear layer + weight slicing
│   ├── broken_shape.krb      # Intentional shape bug caught by Z3
│   ├── safe_file_tool.krb    # Verified AI coding-agent file writer
│   ├── tiny_mlp.krb          # End-to-end 2-layer MLP over dummy_weights.bin
│   ├── agent_patch_tool.krb  # End-to-end verified coding-agent patch tool
│   ├── sandboxed_agent.krb   # Verified sandbox writer + allowlisted command runner (v1.1)
│   ├── multi_layer_mlp.krb   # Verified N-layer MLP using while/invariant/decreases (v1.2)
│   ├── retry_agent.krb       # Verified bounded retry loop for sandboxed agent op (v1.2)
│   ├── verified_ledger.krb   # Verified struct Account + Slice<int> ledger loop (v1.3)
│   ├── kv_cache_step.krb     # Verified struct KVCache + Slice<f32> write step (v1.3)
│   ├── lib/math_utils.krb    # Reusable helper module imported by cli_tool.krb (v1.4)
│   ├── cli_tool.krb          # Multi-file CLI program using args, env_get, str_concat, int_to_str (v1.4)
│   ├── multi_head_attention.krb # Verified 4D batched scaled dot-product multi-head attention (v1.5)
│   └── mini_lexer.krb        # Verified self-hosting mini tokenizer using str_byte_at/str_slice/Slice<str> (v1.6)
│   └── spec_equivalence.krb  # Verified spec fn equivalence proofs (clamp/abs_diff/budget/tile_offset, v2.3)
│   └── pkg_demo/             # Verified package demo (kerb.toml, kerb.lock, packages/safe_math, v2.4)
└── tests/
    ├── test_lexer_parser.py
    ├── test_typecheck.py
    ├── test_verifier.py
    ├── test_kernels.c
    ├── test_e2e.py           # Full .krb -> twice-verified ELF execution tests
    ├── test_self_host.py     # Fixed-point bootstrap & native kerbc parity tests (v2.0–v2.5)
    ├── test_spec_fn.py       # Pure/ghost/acyclic/freeze/erasure spec fn tests (v2.3)
    ├── test_pkg.py           # kerbc pkg init/install/verify/list, git+rev, lockfile parity tests (v2.4)
    ├── test_cross_platform.py # Scalar/no-OpenMP, AVX2-vs-scalar parity, OS/arch flags, non-ELF fail-closed (v2.5)
    ├── test_hardening_v26.py  # v2.6.0 soundness & sandbox closure tests (16 tests)
    ├── test_hardening_v261.py # v2.6.1 struct-slice deep-clone, havoc & TOML policy tests (6 tests)
    ├── test_hardening_v262.py # v2.6.2 duplicate-arg clone, weights_open/env_get policy, ASan leaks & subcmd (4 tests)
    ├── test_hardening_v263.py # v2.6.3 loop callee-mutation, ToolResult Err-clone/match isolation & LSan I/O (3 tests)
    ├── test_incremental_cache.py # v3.0 Phase 1 incremental kerbc check, tamper resistance & latency (4 tests)
    ├── test_audit_v300.py        # v3.0.0 audit regressions: eval order, >16-param cache masks, f32 branches, __argc collision (9 tests)
    └── test_soundness_fuzz.py # Adversarial soundness fuzzing suite across Stages 1/3/6, pkg, policy & cache
```

---

## 6. Trusted Computing Base (TCB) & Self-Hosting Architecture

Kerb is transparent about what is machine-checked versus what is trusted in v3.0.1:

* **Machine-Checked:**
  * All function contracts, loop invariants/termination (`decreases`), slice bounds (`0 <= idx < s.len`), string byte/slice bounds (`0 <= i < str_len(s)` and `0 <= start <= end <= str_len(s)`), CLI argument bounds (`0 <= i < arg_count()`), struct field invariants, 2D/3D/4D tensor shape invariants, weight byte-bounds, and `int64_t` overflow safety at source level (Z3, or dual-solver `z3` + `cvc5` consensus under `--dual-solver` in Stage 3) — including the self-hosted `compiler/*.krb` compiler itself.
  * All compiled Kerb functions' real x86-64 machine code against the same contracts, loop cut-points, and proven-unchecked slice backing-buffer bounds, with no reachable crash/invalid path (`angr`, Stage 6) — including `build/kerbc-stage1` and `build/kerbc-stage2`.
* **Trusted / Manually Audited in v3.0.1:**
  1. `compiler/*.krb` (verified through Stages 1–6 via fixed-point bootstrap) and the thin Python bootstrap/Stage 6 driver (`src/verify_binary.py`, `kerbc.py`).
  2. `kerb_kernels.{h,c}` (compact C99/AVX2/OpenMP math, unchecked inline slice accessors + slice arena, CLI/env/string stdlib & scanning, POSIX/`_WIN32` syscalls with `GetFinalPathNameByHandleA` + `FILE_ATTRIBUTE_REPARSE_POINT` symlink protection and `CreatePipe`/`CreateProcessA` stdout capture on `_WIN32`, `kerb_intern_owned` arena-tracked I/O results, and baked read-only `KerbPolicyCmd` / `kerb_policy_roots[]` sandbox enforcement with zero-leak pre-alloc policy checks, `weights_open` root checks, forbidden `env_get`, required subcommands, and `EINTR`-safe `waitpid`) — trusted in Stage 6 by hooking kernel calls as contracts and verifying slice memory bounds on inlined `g_kerb_slice_ptrs` loads/stores. Its fixed-capacity arenas (`64` weights / `1024` tensors / `65536` slices / `1048576` allocated strings, never freed during a process) are part of this trusted assumption; slice and string OOM or arena exhaustion fails closed via immediate `abort()`.
  3. Native `z3` solver (and optional `cvc5` solver under `--dual-solver`), the system C compiler/linker (`gcc`/`clang` + OpenMP `libgomp`), and `angr`'s symbolic execution engine.
* **Fixed-Point Self-Hosting Bootstrap, Dual-Solver & Proven-Unchecked Lowering (`v2.0`–`v2.6.3`):** `compiler/*.krb` implements Stages 1–5 natively in verified Kerb (emitting portable `(set-logic ALL)` SMT-LIB2 to the native `z3` CLI — and independently to `cvc5` under `--dual-solver` — for Stage 3, streaming deterministic C99 with zero-cost `kerb_slice_{get,set}_*_unchecked` accessors for Stage 4, and invoking `cc` for Stage 5) and calls external `python -m src.verify_binary` (`angr`) for Stage 6, eliminating Python from compiled `kerbc` runtime Stages 1–5 while verifying byte-for-byte identical Stage 4 C99 (`sha256sum`) across bootstrap stages.
* **Two-Speed Verification & Out-of-Repo Proof Cache (`v3.0` Phase 1):** `kerbc check` caches per-function Stage 3 verification receipts in `$XDG_CACHE_HOME/kerb/v1` (default `$HOME/.cache/kerb/v1`) on Linux/macOS or `%LOCALAPPDATA%\kerb\cache\v1` on Windows (`KERB_CACHE_DIR` honored only with `--allow-tool-overrides`; repo-local `.kerb/` directories are never read). Each entry is a plain UTF-8 JSON receipt keyed by a canonical SHA-256 over version, verifier-source fingerprint, active solvers, sandbox/policy hash, span-free normalized function AST, and transitive `struct`/`spec fn`/callee-interface/`may_mutate`/SCC hashes (excluding callee bodies). Receipts are integrity-checked against corruption/mismatch but are **not tamper-proof** against writers of the cache directory (the key is public); `kerbc build` bypasses the cache entirely. `kerbc build` and `kerbc run` always pass `use_cache=False`, guaranteeing full uncached Stage 3 + Stage 6 verification before any binary is emitted or executed.

---

## 7. Known Limits & Hardware-Gated Future Work (Post-`v2.6.3`)

With `v2.6.3`, `while`-loop callee-mutation soundness, conditional `ToolResult<Slice<T>>`/`ToolResult<Box>` cloning & `match ok(v)` isolation, LSan-clean successful I/O (`fs_read`, `exec_cmd`, `exec_argv`), and Windows Plane B parity (`kerb_resolve_nearest`, `kerb_exec_argv`) are closed in lockstep across `src/`, `compiler/*.krb`, and `runtime/kerb_kernels.c`. Remaining explicit boundaries:
* **Self-build peak RSS (`v2.6.3`):** Stage 1 (`2,523,768 KiB` / ~2.41 GiB) and Stage 2 (`2,764,324 KiB` / ~2.64 GiB) fixed-point self-builds currently exceed the `< 2.0 GB` budget due to `compiler/*.krb` growing to `11,270 LOC` (`verifier.krb` 3,155 LOC); normal user builds stay ~180–260 MB.
* **Mutual-recursion `decreases`:** Enforced under `--sandbox` (not unconditionally) because `compiler/*.krb` contains 117 mutually recursive `*_sub` functions.
* **`f32` exact real model:** Stage 3 models `f32` as `z3.Real` (no bit-exact IEEE-754 rounding); `f32` comparisons remain forbidden in contracts.
* **Hardware-Gated GPU Plane B Seams (`dlopen` CUDA + ROCm):** Unimplemented until real NVIDIA/AMD GPUs are available to verify `< 1e-5` numerical parity against CPU AVX2/OpenMP.
