# Kerb — Agent Skill Guide

> **Installed location:** `~/.kerb/SKILL.md` (with `kerbc` available on `PATH` after running `scripts/install.sh` / `scripts/install.ps1`). Check `kerbc --version` first; if missing, add `~/.local/bin` (Linux/macOS) or `%USERPROFILE%\.kerb\bin` (Windows) to `PATH`.

Kerb (`.krb`; legacy `.kerb` CLI alias accepted) is a fast, auditable, Go-derived, statically typed language
built for AI-assisted software development (any project) — with first-class AI
model (`Tensor`/`Weights`) and coding-agent sandbox primitives — and a
**verify-before-build** pipeline. Treat the contracts as the program: if Z3
cannot prove them, nothing is compiled.

## The pipeline (fail-closed, in order)

1. **Parse** — `kerbc check` → lexer/parser. Fix syntax first; errors name
   `file:line:col`.
2. **Typecheck** — strict types (no `int`↔`f32` coercion), lexical scope,
   `let` immutable by default (`let mut` required for reassignment; parameters
   and `match` bindings are always immutable), pure contracts/invariants/decreases,
   exhaustive returns (a `while` body is never assumed to run), every
   `ToolResult<T>` matched. Tensor *dtype/rank* are checked here.
3. **Z3 proof** — dimension equalities, weight bounds, division-by-zero,
   `int64_t` overflow, and `while` loop `invariant`/`decreases` (base case,
   inductive step, and `0 <= new_dec < old_dec` termination) are proven here.
   A `sat` model is a concrete counter-example (e.g. `x.cols = 2` vs
   `out_dim = 1`): add a `requires`, strengthen an `invariant`, add a guarding
   `if`, or fix the code — **never just delete/weaken the clause to make it pass**.
4. **Codegen** — verified AST → flat C99; contracts erased; `Slice<T>` reads/writes
   lower to zero-cost branch-free `kerb_slice_{get,set}_*_unchecked` inline
   accessors (already proven in bounds by Stage 3); `while` loops emit
   `kerb_loop_cutpoint` markers.
5. **Native build** — Plane B (`kerb_kernels.c`) with OS/arch-selected flags
   (`AVX2+FMA` → `ARM NEON` → scalar C99, optional `-fopenmp`; Linux x86-64:
   `-std=c99 -O3 -mavx2 -mfma -fopenmp -Wall -Werror -c`, link `-fopenmp -lm`);
   Plane A (generated C99) with `-std=c99 -O1 -fno-unroll-loops -Wall -Werror -c`.
   Override SIMD with `-DKERB_FORCE_SCALAR` for portable scalar builds.
6. **angr confirmation** — the real ELF is symbolically executed against the
   same contracts and loop cut-points; failure deletes the binary.

## Commands

```sh
kerbc check <file.krb>                           # Stages 1-3 (incremental proof cache on by default)
kerbc check --no-cache <file.krb>                # Stages 1-3 bypassing the proof cache
kerbc check --json <file.krb>                    # single JSON object on stdout (incl. cached_functions/checked_functions)
kerbc check --dual-solver <file.krb>             # fail-closed z3 + cvc5 consensus
kerbc cache status [--json]                      # report out-of-repo proof cache dir, entries, and bytes
kerbc cache clear [--json]                       # clear all cached proof receipts
kerbc build --dual-solver <file.krb> -o <out>    # Stages 1-6 (ALWAYS uncached) with dual SMT consensus
kerbc build --json <file.krb> -o <out>           # Stages 1-6, JSON diagnostics
kerbc run <file.krb>                             # build (Stages 1-6, ALWAYS uncached) and execute
kerbc build --fast <file.krb> -o <out>           # UNVERIFIED dev build: skips Stage 6 angr (never for releases)
kerbc check --timing --jobs 0 <file.krb>        # per-stage + per-function proof timings, peak RSS (stderr); --jobs = parallel proof workers
kerbc check --freeze-contracts <ref.krb> <file.krb>
kerbc run --dual-solver --freeze-contracts <ref.krb> <file.krb>
kerbc check --sandbox --policy <policy.toml> --dual-solver <file.krb>  # host policy + dual SMT
kerbc build --sandbox --policy <policy.toml> --dual-solver <file.krb> -o <out>
kerbc --version                                  # kerbc 3.0.1
kerbc pkg init <name>                            # scaffold kerb.toml + src/main.krb
kerbc pkg install --dual-solver                  # verify (Stages 1-3) & lock deps in kerb.lock
kerbc pkg verify --dual-solver                   # re-hash & re-verify locked deps
kerbc pkg list --json                            # inspect locked packages & SHA-256 hashes
```

Stage 3 (`z3`), Stage 5 (`cc`, locally tested with GCC 13.3.0 on Linux x86-64; `clang`/MinGW/`aarch64` cross-compilers not installed locally — macOS ARM64 NEON and Windows MinGW run in `.github/workflows/ci.yml`), and Stage 6 (`angr` with SHA-256 + function-count handshake, strict rejection of unexpected `unconstrained`/`deadended` paths, and fail-closed rejection of non-ELF binaries) run by default. Tool environment overrides (`KERB_PYTHON`, `KERB_Z3`, `KERB_CVC5`, `KERB_HOME`, `KERB_CACHE_DIR`) are disabled unless `--allow-tool-overrides` is passed. `--dual-solver` and `--freeze-contracts` (which locks both `struct` definitions and `fn` contracts) are opt-in on `check`, `build`, and `run`. Note: `f32` comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`) are forbidden inside contracts, `weights_slice_f32*` require `offset % 4 == 0`, and OOM/arena exhaustion for slices and strings aborts fail-closed.

Exit code is `1` on any failure. With `--json` the single stdout object has
`status` (`verified`/`failed`), `stage` (1–6), `file`, `line`, `function`,
`violated_contract`, `counter_example` (or `null`), `binary_path`, `error`,
`solvers` (`["z3"]` or `["z3", "cvc5"]`), plus `cached_functions` and
`checked_functions` integers on `kerbc check --json`. Parse JSON instead of scraping stderr in automation.

## Two-speed pipeline & proof cache (`v3.0` Phase 1)

- **Fast inner loop (`kerbc check`):** Caches per-function Stage 3 proof receipts out-of-repo (`$XDG_CACHE_HOME/kerb/v1` or `~/.cache/kerb/v1` on Linux/macOS; `%LOCALAPPDATA%\kerb\cache\v1` on Windows) unless `--no-cache` is passed.
- **Canonical SHA-256 proof key per function:** Covers `kerbc` version, active solvers, `--sandbox` + canonical `--policy` allowlist hash, span-free normalized function AST, and transitive hashes of referenced `struct`s, `spec fn`s, and callee signatures/contracts/`may_mutate` masks/SCC cycle bits (excluding callee bodies). Editing a function body re-verifies only that function; editing a contract, signature, `may_mutate` mask, `struct`, or `spec fn` invalidates dependents.
- **Security invariants:** Receipts are integrity-checked, **not tamper-proof** — anyone who can write the cache directory can forge a correctly-keyed receipt, so use `kerbc build` or `check --no-cache` in CI/agent workflows. Repo-local `.kerb/` directories are **never** read or trusted; cache receipts are plain UTF-8 JSON (`version`, `key`, `function`, `solvers`, `status`) written atomically and validated fail-closed; `KERB_CACHE_DIR` requires `--allow-tool-overrides`.
- **Uncached release gate (`kerbc build` / `kerbc run`):** Always passes `use_cache=False` and runs a full Stage 3 + Stage 6 proof so a poisoned or stale cache can never produce a binary.

## Writing contracts

- `requires` = caller obligations; `ensures` may use `result`. Contracts are
  pure: arithmetic, comparisons, field access (`.rows`/`.cols`/`.dim0`–`.dim3`/
  `.size`/`.len` and struct fields `s.field`), `str_len`, `str_byte_at`,
  `str_slice`, `path_safe`, `cmd_allowed`, `arg_count`, and user-defined
  `spec fn` calls — no I/O calls or `s[i]` indexing.
- **Reference specs (`spec fn`, v2.3):** define short, pure, non-recursive,
  ghost-only specs with `spec fn ref_spec(x int) int { ... }` (only immutable
  `let`, `if`/`else`, `return`, pure built-ins, and other `spec fn`s — no I/O,
  no `let mut`, no `while`, no recursion, and never callable from runtime code).
  Prove optimized implementations equivalent with `ensures result == ref_spec(x)`.
  `spec fn`s are unfolded symbolically in Stage 3 (`z3` + `cvc5`), completely
  erased in Stage 4 (zero runtime overhead), evaluated symbolically in Stage 6
  (`angr`), and locked by `--freeze-contracts`.
- Prove call sites by carrying the callee's `requires` in your own
  `requires`, or by guarding with `if path_safe(root, target) { ... }` /
  `if cmd_allowed(prefix, cmd) { ... }`. Unguarded sandboxed calls fail at
  Stage 3 by design.
- Weight/tensor bounds must be `requires` (e.g.
  `offset + (x.cols * out_dim * 4) <= w.size`) or runtime `if` guards on
  `w.size` — the verifier only sees `w.size >= 0` from `weights_open`.
- Every arithmetic result must stay in `[-2^63, 2^63-1]`; bound inputs with
  `requires` (e.g. `a >= 0 && a <= 100`) when proving `a + b`, `a / b`, `-a`.
- `match` every `ToolResult`; handle both `ok` and `err`.

## Verified `while` loops & `let mut` (v1.2)

- Declare loop-updated locals with `let mut x = ...`; plain `let`, parameters,
  and `match` bindings are immutable (reassignment fails at Stage 2).
- Every `while` requires at least one pure `bool` `invariant` and one pure `int`
  `decreases` clause:
  ```kerb
  let mut i = 0
  while i < n
      invariant i >= 0 && i <= n
      decreases n - i
  {
      i = i + 1
  }
  ```
- Z3 checks four obligations per loop: (1) **base case** (`invariant` holds
  on entry), (2) **non-negative measure** (`decreases >= 0` when `cond` is
  true), (3) **inductive step & strict decrease** (assuming `invariant && cond`
  with modified `mut` vars havoced, body preserves `invariant` and proves
  `0 <= new_dec < old_dec`), and (4) **post-loop** (`invariant && !cond` after
  the loop).
- If a loop fails Stage 3: check if an `invariant` is missing a bound needed
  for the body (base-case vs inductive counter-example) or if a branch fails to
  strictly reduce `decreases`. Never drop invariants to bypass verification.

## User-defined `struct`s & verified `Slice<T>` (v1.3)

- Define product types with `struct Name { field1 Type1 ... }` and construct
  values with `Name { field1: expr1, ... }`.
- Create zero-initialized slices with `slice_zeros_int(n)`,
  `slice_zeros_f32(n)`, or `slice_zeros_bool(n)` (requires `n >= 0`, ensures
  `result.len == n`).
- Every `s[idx]` read or `s[idx] = val` write generates a mandatory Stage 3
  bounds obligation `0 <= idx && idx < s.len`. Prove it with `requires`,
  `if idx >= 0 && idx < s.len`, or `while` `invariant`s.
- Mutating struct fields (`x.field = val`) or slice elements (`s[i] = val`,
  `x.slice[i] = val`) requires `x`/`s` to be declared with `let mut`. Parameters
  and plain `let` bindings are immutable (fails at Stage 2).

## Multi-file `import`s & everyday stdlib (v1.4)

- Put `import "rel/path.krb"` at the top of a file; paths resolve relative to
  the importing file, diamond imports deduplicate, and circular/missing imports
  fail at Stage 1. Only the entry file should provide `main`.
- Guard `arg_at(i)` with `i >= 0 && i < arg_count()` (`arg_count()` is pure and
  usable in `requires`/`ensures`/`invariant`).
- `str_concat(a, b)` enforces `int64_t` overflow on `str_len(a) + str_len(b)` —
  bound string lengths in `requires` or `if` guards when concatenating
  unbounded parameters.
- `env_get(name)` requires `str_len(name) > 0` and returns `ToolResult<str>`;
  always `match` both `ok` and `err`.

## 3D & 4D batched tensors (v1.5)

- `Tensor<DType, [D...]>` supports 2D (`[R, C]`), 3D (`[D0, D1, D2]`), and 4D
  (`[B, H, T, D]`) shapes. Access `.dim0`, `.dim1`, `.dim2` (3D/4D), `.dim3`
  (4D), and inner `.rows`/`.cols` (all implicitly `> 0`) in expressions and
  pure contracts.
- Batched 4D attention primitives: `weights_slice_f32_3d`,
  `weights_slice_f32_4d`, `matmul_batched_4d(a, b)` (requires
  `a.dim0 == b.dim0 && a.dim1 == b.dim1 && a.cols == b.rows`),
  `transpose_4d_last2(x)`, `scale_4d(x, factor)`, `softmax_4d(x)`, and
  `tensor_print_4d(t)`.
- `weights_slice_f32_3d` / `weights_slice_f32_4d` prove total element count and
  byte offset stay within `int64_t` and `<= w.size` at Stage 3; Plane B executes
  batched ops with AVX2/FMA and OpenMP (`libgomp.so.1`).

## Self-hosting compiler primitives (v1.6)

- `Slice<str>` is supported alongside `int`/`f32`/`bool` via
  `slice_zeros_str(n)` (elements start as `""` with length `0`). Mutating
  `s[i] = val` requires `let mut s`, and Stage 3 proves non-aliasing across
  distinct array slots.
- `str_byte_at(s, i)` (pure, `0 <= i < str_len(s)`, returns `0..255`) and
  `str_slice(s, start, end)` (pure, `0 <= start <= end <= str_len(s)`, returns
  a substring of length `end - start`) are usable in expressions, `while`
  conditions, and contracts.
- `exec_cmd_status(cmd)` requires `str_len(cmd) > 0` and returns the process
  exit status (`int`, or `-1` on spawn/signal failure).
- `fs_append(path, content)` appends `content` to `path` (`requires str_len(path) > 0`)
  and returns `ToolResult<bool>`.

## Self-hosted compiler, dual-solver & proven-bounds lowering (`v2.0`–`v2.2`)

- Canonical source files use `.krb` (legacy `.kerb` CLI inputs are still accepted).
- Self-hosted `kerbc` (`compiler/*.krb`) runs natively without Python in Stages
  1–5 (`z3` CLI via portable SMT-LIB2, plus independent `cvc5` consensus under
  `--dual-solver`, and `cc` for Stage 5) and invokes `python -m src.verify_binary`
  (`angr`) externally for Stage 6.
- Optional `--dual-solver` fails closed if `cvc5` is missing or if `z3` and
  `cvc5` disagree on any obligation.
- Optional `--emit-c <path>` (or `KERB_EMIT_C=<path>`) saves Stage 4 generated
  C99 alongside `check`/`build` for auditability and fixed-point bootstrap checks.

## Fixing counter-examples (do not weaken)

Read `counter_example` values literally — they are a real execution that
breaks the contract. Fix by strengthening `requires`, adding a runtime
guard that Z3 can see (path conditions), or correcting the expression.
Removing a clause to silence Z3 defeats evacuation of the bug and is caught
by `--freeze-contracts` in review/CI:

```sh
kerbc check --freeze-contracts <approved-ref.krb> <file.krb>
```

This aborts (exit 1, before verification/codegen) if any reference `struct`,
`spec fn` (signature or normalized body), or function `requires`/`ensures` was
removed, weakened, or modified (normalized AST comparison).

## Verified packages (`kerb.toml`, `kerb.lock`, `kerbc pkg` — v2.4)

- Define packages in `kerb.toml` with `[package]` (`name`, `version`, `entry`) and
  `[dependencies]` (`dep = { path = "..." }` or pinned `dep = { git = "...", rev = "<40-hex>" }`).
  Never use unpinned branches/tags or install hooks — `kerbc pkg install` rejects them.
- Always run `kerbc pkg install --dual-solver` before `check`/`build`/`run` on a project
  with package imports (`import "safe_math"`, `import "safe_math/ops"`). Every imported
  package's `tree_sha256` is verified against `kerb.lock` before Stage 3; any 1-byte tamper
  fails closed with `[PKG ERROR]`.
- Zero network access occurs during `check`, `build`, or `run` (git cloning happens only in
  `kerbc pkg install` and cleans up `.kerb/pkg/` if any dependency fails verification).

## Sandbox mode (`--sandbox --policy <file.toml>`), `exec_argv` & recursive `decreases` (`v2.6.1`)

- Pass `--sandbox --policy <file.toml>` on `check`, `build`, and `run` for AI-agent / untrusted code (`--sandbox` **requires** `--policy`, failing closed with exit `1` if missing or invalid):
  ```toml
  [sandbox]
  allowed_roots = ["/tmp/workspace"]

  [[sandbox.allow_cmd]]
  prog = "git"
  allowed_subcommands = ["status", "diff", "log"]
  allowed_flags = ["--stat", "--oneline"]
  allow_path_args = true
  ```
- Under `--sandbox`, legacy shell execution (`exec_cmd` / `exec_cmd_status`) and `env_get` are **forbidden** at Stage 3; every `fs_read`/`fs_write`/`fs_append`/`weights_open` must be guarded by a proven `path_safe(root, path)`, and every `exec_argv(prog, args)` by `argv_allowed(prog, args, allowed_prog)`. Negated or disjunctive guards fail closed at Stage 3.
- At runtime, the host policy is baked as static read-only `kerb_policy_roots[]` / `KerbPolicyCmd` tables (`kerb_set_sandbox_policy`): `kerb_path_safe` and `kerb_weights_open` enforce `allowed_roots` (normalizing `//`, `..`, and symlinks via `realpath`+`lstat` on POSIX and `GetFinalPathNameByHandleA`+`FILE_ATTRIBUTE_REPARSE_POINT` on `_WIN32`, so `path_safe("/", "/etc/passwd")` returns `false`), `kerb_env_get` fails closed, policy denials allocate zero heap memory, successful `fs_read`/`exec_cmd`/`exec_argv` buffers are arena-interned via `kerb_intern_owned` (LSan-clean), and `kerb_argv_allowed`/`kerb_exec_argv` enforce the strict deny-by-default command/subcommand/flag/path allowlist (requiring a subcommand when `allowed_subcommands` is non-empty, rejecting `-rfv`, `'-rf'`, `-delete`, `//etc/passwd`, and leading `'`/`"` arguments, and retrying `waitpid` on `EINTR`).
- Prefer shell-less `exec_argv(prog str, args Slice<str>) ToolResult<str>` (POSIX `fork`+`execvp`+`pipe` and `_WIN32` `CreatePipe`+`CreateProcessA` stdout capture, zero `/bin/sh -c`) over `exec_cmd`.
- Both direct self-recursion and SCC mutual recursion unconditionally require a single `decreases <int>` clause on `fn` (`entry_dec >= 0` and `0 <= callee_dec < entry_dec` proven in Stage 3; multiple `decreases` clauses on the same function are rejected).
- `--freeze-contracts` rejects **added** `requires`/`ensures` clauses as well as removed
  or modified ones (even when the frozen reference had zero `requires` clauses).

## Sandbox predicates

```kerb
fn write_in_sandbox(root str, target str, content str) ToolResult<bool>
    requires path_safe(root, target)
{ return fs_write(target, content) }
```

`path_safe`/`cmd_allowed` are uninterpreted predicates in Z3 and byte-exact
checks in `kerb_kernels.c` at runtime. Guard or `requires` them; never call
`fs_write`/`exec_cmd` directly on unchecked paths/commands in agent tools.

## Stage map for failures

Stage 1 syntax · 2 types/scope/purity · 3 Z3 counter-example · 4 codegen ·
5 C compile (`-Werror`) · 6 `angr` (binary deleted). Fix the earliest stage
reported; later stages never ran.
