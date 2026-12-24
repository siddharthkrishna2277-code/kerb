# Kerb (`.kerb`)

![Status: v1.2.0](https://img.shields.io/badge/Status-v1.2.0-blue)

> **Status: v1.2.0 — verified `while` loops (`let mut`, Z3 `invariant` & `decreases`)** (`kerbc --version`)

An AI-native, Go-lite, verify-before-build programming language — contracts proven before codegen, machine code confirmed before delivery.

## Overview

Kerb (`.kerb`) is a standalone, statically typed language engineered specifically for AI systems: native `Tensor` and `Weights` primitives for efficient model inference, plus contract-verified filesystem, process, and structured-data primitives for building reliable AI coding tools and agents.

```text
Python 3 bootstrap (kerbc: lexer → parser → type/shape checker)
        │
        ▼
z3-solver — source-level proof of requires/ensures contracts,
        │   tensor shapes, weight byte-bounds, and int64 overflow
        │   BEFORE any C code is generated
        ▼
Flat, deterministic C99 (codegen_c.py, -O1 -fno-unroll-loops)
        │   + kerb_kernels.c (-O3 -mavx2 -mfma) linked with -lm
        ▼
angr — symbolic confirmation of the actual x86-64 ELF machine code
            (kernel calls hooked as contracts; loops verified at cut-points)
```

No stage may be skipped, and **no binary survives a failed gate**: Z3 fails on any `sat`/`unknown` counterexample, the native build fails on any compiler diagnostic, and `angr` failure deletes the binary and aborts the build.

## Core Guarantees

- **Zero broken builds** — every function contract, loop `invariant`/`decreases`, tensor shape, and weight bound is proven by Z3 before code generation; the compiled ELF is then re-confirmed by `angr` (including inductive loop cut-points). Broken code can never produce a surviving binary.
- **Native AI support** — `Tensor<DType, [D1, D2]>` with symbolic dimensions, `mmap`-backed `Weights`, `ToolResult<T>`, sandbox predicates (`path_safe`, `cmd_allowed` — pure in contracts, byte-exact in the kernel runtime), and OS/file/exec primitives for building both AI models and AI coding tools.
- **100% open to distribute** — MIT (`z3-solver` bindings, `kerb_kernels.c`) + BSD-2-Clause (`angr`); output binaries are standalone x86-64 Linux ELFs with zero runtime dependencies and no commercial restrictions.
- **Runs on modest hardware** — Linux x86-64, Intel Core i5-8250U, 12 GB RAM; peak compiler + Z3 + `angr` memory stays under 2 GB.

## Quickstart

```sh
kerbc check examples/linear_layer.kerb                          # Stages 1-3 → [VERIFIED]
kerbc check --json examples/broken_shape.kerb                   # machine-readable diagnostics
kerbc build examples/safe_file_tool.kerb -o build/safe_file_tool  # Stages 1-6 (Z3 + native + angr)
./build/safe_file_tool                                          # writes hello.txt, exits 0
kerbc run examples/tiny_mlp.kerb                                # verified build + execute
kerbc check --freeze-contracts examples/safe_file_tool.kerb examples/safe_file_tool.kerb
```

Coding agents: see [SKILL.md](SKILL.md) for contract-writing rules, the
`--json` schema, `--freeze-contracts`, and how to fix counter-examples
without weakening contracts.

## Verified metrics (v1.2.0)

- **266 tests passing** (`pytest tests/`), including C kernel tests under
  ASan+UBSan and full-pipeline end-to-end tests.
- **`runtime/kerb_kernels.c`: 609 LOC** — the entire audited kernel plane.
- **`kerbc build examples/multi_layer_mlp.kerb`: 3.30 s wall, 286,412 KiB
  (≈280 MB) peak RSS** — well under the 2.0 GB budget.
- **Binaries link only `libc`/`libm`** (plus vdso/ld) — zero Python, Z3, or
  `angr` at runtime.

## TCB boundary: Plane A vs Plane B

- **Plane A (machine-checked):** generated Kerb C99 — source contracts proven
  by Z3 (Stage 3) and the compiled ELF's real instructions re-confirmed by
  `angr` (Stage 6). Sandbox predicates are *assumed as uninterpreted pure
  functions* in Z3, so guarded/required call sites are proven; their string
  semantics themselves live in Plane B.
- **Plane B (trusted, manually audited):** `runtime/kerb_kernels.c` — AVX2
  tensor math, `mmap` weights, OS I/O, and the byte-exact `kerb_path_safe` /
  `kerb_cmd_allowed` implementations, behind fixed-capacity handle arenas
  (64 weights / 1024 tensors; exhaustion yields invalid handles/`err`, never
  crashes). Stage 6 trusts it by hooking its calls as contracts.

## Documentation

| Document | Contents |
| :--- | :--- |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System design: 6-stage pipeline, dual-plane runtime, repository layout, and trusted computing base |
| [SPEC.md](SPEC.md) | v1.2 language specification: grammar, mutability, loop contracts, type system, and built-in primitives |
| [ROADMAP.md](ROADMAP.md) | Phased implementation plan (Phase 0–6) with deliverables and hard gates |
| [SKILL.md](SKILL.md) | Coding-agent guide: contracts, `--json`, `--freeze-contracts`, counter-example fixes |

## License

MIT — see [LICENSE](LICENSE). Third-party components retain their own licenses (`z3-solver`: MIT; `angr`: BSD-2-Clause).
