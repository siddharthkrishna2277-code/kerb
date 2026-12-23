# Plumb (`.plmb`)

![Status: Architecture Locked — Ready for Phase 0](https://img.shields.io/badge/Status-Architecture%20Locked%20%E2%80%94%20Ready%20for%20Phase%200-blue)

> **Status: Architecture Locked — Ready for Phase 0**

An AI-native, Go-lite, verify-before-build programming language — contracts proven before codegen, machine code confirmed before delivery.

## Overview

Plumb (`.plmb`) is a standalone, statically typed language engineered specifically for AI systems: native `Tensor` and `Weights` primitives for efficient model inference, plus contract-verified filesystem, process, and structured-data primitives for building reliable AI coding tools and agents.

```text
Python 3 bootstrap (plumbc: lexer → parser → type/shape checker)
        │
        ▼
z3-solver — source-level proof of requires/ensures contracts,
        │   tensor shapes, weight byte-bounds, and int64 overflow
        │   BEFORE any C code is generated
        ▼
Flat, deterministic C99 (codegen_c.py) + plumb_kernels.c (AVX2)
        │   compiled with gcc/clang (-O3 -mavx2 -Wall -Werror)
        ▼
angr — symbolic confirmation of the actual x86-64 ELF machine code
            (kernel calls hooked as contracts)
```

No stage may be skipped, and **no binary survives a failed gate**: Z3 fails on any `sat`/`unknown` counterexample, the native build fails on any compiler diagnostic, and `angr` failure deletes the binary and aborts the build.

## Core Guarantees

- **Zero broken builds** — every function contract, tensor shape, and weight bound is proven by Z3 before code generation; the compiled ELF is then re-confirmed by `angr`. Broken code can never produce a surviving binary.
- **Native AI support** — `Tensor<DType, [D1, D2]>` with symbolic dimensions, `mmap`-backed `Weights`, `ToolResult<T>`, and OS/file/exec primitives for building both AI models and AI coding tools.
- **100% open to distribute** — MIT (`z3-solver` bindings, `plumb_kernels.c`) + BSD-2-Clause (`angr`); output binaries are standalone x86-64 Linux ELFs with zero runtime dependencies and no commercial restrictions.
- **Runs on modest hardware** — Linux x86-64, Intel Core i5-8250U, 12 GB RAM; peak compiler + Z3 + `angr` memory stays under 2 GB.

## Documentation

| Document | Contents |
| :--- | :--- |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System design: 6-stage pipeline, dual-plane runtime, repository layout, and trusted computing base |
| [SPEC.md](SPEC.md) | v1.0 language specification: grammar, static type system, contract semantics, and built-in primitives |
| [ROADMAP.md](ROADMAP.md) | Phased implementation plan (Phase 0–6) with deliverables and hard gates |

## License

MIT — see [LICENSE](LICENSE). Third-party components retain their own licenses (`z3-solver`: MIT; `angr`: BSD-2-Clause).
