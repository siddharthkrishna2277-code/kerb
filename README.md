# Kerb (`.kerb`)

![Status: v2.1.0](https://img.shields.io/badge/Status-v2.1.0-blue)

> **Status: v2.1.0 — dual-solver Stage 3 consensus (`z3` + `cvc5`) & 42-mutation soundness suite on top of self-hosted `kerbc` (`kerbc --version`)**

A fast, auditable, formally verified Go-lite programming language built for AI-assisted software development (any project) — with first-class AI model (`Tensor`/`Weights`) and coding-agent sandbox primitives. Contracts are proven before codegen, and machine code is confirmed before delivery.

> **Why Kerb:** Instead of trusting unaudited custom proof checkers, Kerb composes battle-tested **Z3 + CVC5** (`--dual-solver` consensus) and **`angr`**, delivers fast **~3–9 s** verified builds at **~180–260 MB RAM** on modest laptops with **0 / 42** false accepts on soundness mutation fuzzing, and follows an active [roadmap](ROADMAP.md) toward zero-cost proven bounds elimination (`v2.2`), `spec fn` equivalence proofs (`v2.3`), verified `kerb.toml` packages (`v2.4`), and cross-platform + hardware-gated GPU backends (`v2.5`).

## Overview

Kerb (`.kerb`) is a standalone, statically typed language engineered so AI coding agents and developers can ship provably safe native software across general-purpose systems (`struct`s, bounds-checked `Slice<T>`, verified `while` loops, `int64_t` overflow proofs) as well as AI inference (`Tensor`, `Weights`) and sandboxed agent tools (`ToolResult<T>`, `path_safe`, `cmd_allowed`).

```text
Self-hosted kerbc (`compiler/*.kerb`: lexer → parser → type/shape checker)
        │   (with `kerbc.py` Python bootstrap for initial stage1 build)
        ▼
Native z3 / cvc5 CLIs (`.smt2` obligations via Stage 3; `--dual-solver` requires both `unsat`)
        │   source-level proof of requires/ensures, loops, slices, structs, tensors, and int64 overflow
        │   BEFORE any C code is generated
        ▼
Flat, deterministic C99 (`compiler/codegen_c.kerb`, -O1 -fno-unroll-loops)
        │   + kerb_kernels.c (-O3 -mavx2 -mfma -fopenmp) linked with -fopenmp -lm
        ▼
External angr (`src.verify_binary`) — symbolic confirmation of x86-64 ELF
            (kernel calls hooked as contracts; loops verified at cut-points)
```

No stage may be skipped, and **no binary survives a failed gate**: Z3 fails on any `sat`/`unknown` counterexample, the native build fails on any compiler diagnostic, and `angr` failure deletes the binary and aborts the build.

## Core Guarantees

- **Zero broken builds** — every function contract, loop `invariant`/`decreases`, slice bounds (`0 <= idx < s.len`), struct invariant, tensor shape, and weight bound is proven by Z3 before code generation; the compiled ELF is then re-confirmed by `angr` (including inductive loop cut-points). Broken code can never produce a surviving binary.
- **Built for any verified project + AI systems** — self-hosted multi-module `kerbc` compiler (`compiler/*.kerb`), multi-file `import` modules, CLI/env/string/scanning/file stdlib (`arg_count`, `arg_at`, `str_concat`, `int_to_str`, `env_get`, `str_byte_at`, `str_slice`, `fs_append`, `exec_cmd_status`), user-defined `struct`s, Z3-verified `Slice<T>` (`int`/`f32`/`bool`/`str`), 2D/3D/4D `Tensor<DType, [D...]>` with symbolic dimensions and OpenMP-accelerated 4D batched kernels, `mmap`-backed `Weights`, `ToolResult<T>`, sandbox predicates (`path_safe`, `cmd_allowed`), and OS/file/exec primitives.
- **100% open to distribute** — MIT (`z3-solver` bindings, `kerb_kernels.c`) + BSD-2-Clause (`angr`); output binaries are standalone x86-64 Linux ELFs linking only `libc`/`libm`/`libgomp.so.1` with zero Python/Z3/`angr` runtime dependencies.
- **Runs on modest hardware** — Linux x86-64, Intel Core i5-8250U, 12 GB RAM; peak compiler + Z3 + `angr` memory stays under 2 GB.

## Quickstart

```sh
kerbc check examples/linear_layer.kerb                          # Stages 1-3 → [VERIFIED]
kerbc check --dual-solver examples/linear_layer.kerb            # dual SMT consensus (z3 + cvc5)
kerbc check --json examples/broken_shape.kerb                   # machine-readable diagnostics
kerbc build examples/safe_file_tool.kerb -o build/safe_file_tool  # Stages 1-6 (Z3 + native + angr)
./build/safe_file_tool                                          # writes hello.txt, exits 0
kerbc run examples/tiny_mlp.kerb                                # verified build + execute
kerbc check --freeze-contracts examples/safe_file_tool.kerb examples/safe_file_tool.kerb
```

Coding agents: see [SKILL.md](SKILL.md) for contract-writing rules, the
`--json` schema, `--freeze-contracts`, and how to fix counter-examples
without weakening contracts.

## Verified metrics (v2.1.0)

- **328 tests passing** (`pytest tests/`), including `tests/test_soundness_fuzz.py`
  (**0 / 42** false accepts across 36 Stage 3 mutations in single + `--dual-solver`
  modes, 3 `--freeze-contracts` mutations, and 3 Stage 6 ELF mutations),
  `tests/test_self_host.py`, and ASan+UBSan C kernel tests.
- **Fixed-point self-hosting (`stage1` vs `stage2` C99 `sha256sum` match):**
  `882f3d221212900efd47f99cab30ccdbb9e9d3c878a613531bbf1ce392ae78ec` (`4:54.71` wall, `1,005,552 KiB` peak RSS for full 6-stage `kerbc-stage2` self-build).
- **`compiler/*.kerb`: 7,369 LOC** (`lexer.kerb` 544, `parser.kerb` 1263, `typecheck.kerb` 1824, `verifier.kerb` 2226, `codegen_c.kerb` 948, `kerbc_main.kerb` 564).
- **`runtime/kerb_kernels.c`: 1052 LOC** — the entire audited kernel plane.
- **`./build/kerbc-stage2 build --dual-solver examples/multi_head_attention.kerb`:
  3.58 s wall, 186,796 KiB (≈182 MB) peak RSS** — well under the 2.0 GB budget.
- **`build/kerbc-stage2` and output binaries link only `libc`/`libm`/`libgomp.so.1`** (plus vdso/ld) — zero
  Python, `libz3`, or `angr` linked at runtime.

## TCB boundary: Plane A vs Plane B

- **Plane A (machine-checked):** generated Kerb C99 (including self-hosted
  `build/kerbc-stage2`) — source contracts proven by Z3 (Stage 3) and the
  compiled ELF's real instructions re-confirmed by `angr` (Stage 6). Sandbox
  predicates are *assumed as uninterpreted pure functions* in Z3, so
  guarded/required call sites are proven; their string semantics themselves live
  in Plane B.
- **Plane B (trusted, manually audited):** `runtime/kerb_kernels.c` — AVX2/FMA +
  OpenMP tensor math (2D and 3D/4D batched), `mmap` weights, verified
  `KerbSlice` storage (`int`/`f32`/`bool`/`str`), CLI/env/string/process stdlib
  (`str_byte_at`, zero-copy `str_slice`, `fs_append`, `exec_cmd_status`), OS I/O,
  and the byte-exact `kerb_path_safe` / `kerb_cmd_allowed` implementations,
  behind fixed-capacity handle arenas (64 weights / 1024 tensors / 65,536
  slices / 1,048,576 allocated strings; exhaustion yields invalid
  handles/`err`/empty fallbacks, never crashes). Stage 6 trusts it by hooking
  its calls as contracts.

## Documentation

| Document | Contents |
| :--- | :--- |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System design: 6-stage pipeline, self-hosted `compiler/*.kerb`, dual-plane runtime, repository layout, and trusted computing base |
| [SPEC.md](SPEC.md) | v2.1 language specification: grammar, imports, stdlib, compiler primitives, structs, slices, 2D/3D/4D tensors, and contracts |
| [ROADMAP.md](ROADMAP.md) | Phased implementation plan (Phase 0–6 & v1.1–v2.5) with deliverables and hard gates |
| [SKILL.md](SKILL.md) | Coding-agent guide: contracts, `--json`, `--freeze-contracts`, counter-example fixes |

## License

MIT — see [LICENSE](LICENSE). Third-party components retain their own licenses (`z3-solver`: MIT; `angr`: BSD-2-Clause).
