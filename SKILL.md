# Kerb — Agent Skill Guide

Kerb (`.kerb`) is a Go-derived, statically typed language for AI systems and
coding agents with a **verify-before-build** pipeline. Treat the contracts as
the program: if Z3 cannot prove them, nothing is compiled.

## The pipeline (fail-closed, in order)

1. **Parse** — `kerbc check` → lexer/parser. Fix syntax first; errors name
   `file:line:col`.
2. **Typecheck** — strict types (no `int`↔`f32` coercion), lexical scope,
   immutable `let`, pure contracts, exhaustive returns, every
   `ToolResult<T>` matched. Tensor *dtype/rank* are checked here.
3. **Z3 proof** — dimension equalities, weight bounds, division-by-zero, and
   `int64_t` overflow are proven here. A `sat` model is a concrete
   counter-example (e.g. `x.cols = 2` vs `out_dim = 1`): add a `requires`,
   add a guarding `if`, or fix the code — **never just delete/weaken the
   clause to make it pass**.
4. **Codegen** — verified AST → flat C99; contracts erased.
5. **Native build** — `cc -std=c99 -O3 -mavx2 -mfma -Wall -Werror -lm`.
6. **angr confirmation** — the real ELF is symbolically executed against the
   same contracts; failure deletes the binary.

## Commands

```sh
kerbc check <file.kerb>                          # Stages 1-3, [VERIFIED] on success
kerbc check --json <file.kerb>                   # single JSON object on stdout
kerbc build --json <file.kerb> -o <out>          # Stages 1-6, JSON diagnostics
kerbc run <file.kerb>                            # build (incl. angr) and execute
kerbc check --freeze-contracts <ref.kerb> <file.kerb>
kerbc --version                                  # kerbc 1.1.0
```

Exit code is `1` on any failure. With `--json` the single stdout object has
`status` (`verified`/`failed`), `stage` (1–6), `file`, `line`, `function`,
`violated_contract`, `counter_example` (or `null`), `binary_path`, `error`.
Parse JSON instead of scraping stderr in automation.

## Writing contracts

- `requires` = caller obligations; `ensures` may use `result`. Contracts are
  pure: arithmetic, comparisons, field access (`.rows`/`.cols`/`.size`),
  `str_len`, `path_safe`, `cmd_allowed` — no I/O calls.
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

## Fixing counter-examples (do not weaken)

Read `counter_example` values literally — they are a real execution that
breaks the contract. Fix by strengthening `requires`, adding a runtime
guard that Z3 can see (path conditions), or correcting the expression.
Removing a clause to silence Z3 defeats evacuation of the bug and is caught
by `--freeze-contracts` in review/CI:

```sh
kerbc check --freeze-contracts <approved-ref.kerb> <file.kerb>
```

This aborts (exit 1, before codegen) if any reference function's
`requires`/`ensures` were removed, weakened, or modified (normalized AST
comparison).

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
