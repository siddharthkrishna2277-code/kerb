# Kerb (`.krb`)

![Status: v2.6.0](https://img.shields.io/badge/Status-v2.6.0-blue)

> **Status: v2.6.0 — soundness & sandbox closure (copy-on-boundary `Slice<T>`, `--sandbox`, shell-less `exec_argv` / `argv_allowed`, `--freeze-contracts` added-`requires` fix, recursive `decreases`, full CI `pytest tests/`) on top of cross-platform Plane B, `kerbc pkg`, `spec fn`, and dual-solver self-hosted `kerbc`**

A fast, auditable, formally verified Go-lite programming language built for AI-assisted software development (any project) — with first-class AI model (`Tensor`/`Weights`) and coding-agent sandbox primitives. Contracts are proven before codegen, and machine code is confirmed before delivery.

> **Why Kerb:** Instead of trusting unaudited custom proof checkers, Kerb composes battle-tested **Z3** (and optional **CVC5** via `--dual-solver` consensus) and **`angr`**, proves implementations equivalent to pure erased `spec fn` reference specs (`v2.3`), verifies and locks dependencies via `kerbc pkg` (`v2.4`), runs a portable Plane B runtime across Linux/macOS/Windows with scalar fallback (`v2.5`), eliminates proven runtime bounds checks cleanly (**2.75x** faster than bounds-checked C `-O3` on a 40M-op slice pipeline), delivers fast **~3–9 s** verified builds at **~180–260 MB RAM** on modest laptops with **0 false accepts** on a curated adversarial mutation/regression suite (`tests/test_soundness_fuzz.py`), and keeps CUDA/ROCm GPU backends parked as hardware-gated future work in [ROADMAP.md](ROADMAP.md).

## Quick Install (1 Command)

**Linux & macOS:**
```sh
curl -fsSL https://raw.githubusercontent.com/siddharthkrishna2277-code/kerb/main/scripts/install.sh | bash
```

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/siddharthkrishna2277-code/kerb/main/scripts/install.ps1 | iex
```

**Uninstall (Linux & macOS):**
```sh
curl -fsSL https://raw.githubusercontent.com/siddharthkrishna2277-code/kerb/main/scripts/uninstall.sh | bash -s -- --yes
```

End users running compiled Kerb binaries need zero Python, Z3, or `angr` runtime dependencies.

### Start Building with an AI Agent

Point any AI coding agent at the installed guide and CLI:

> *"Read `~/.kerb/SKILL.md`, run `kerbc pkg init my_app`, and build a verified app using `kerbc build --json --dual-solver`."*

## Overview

Kerb (`.krb`) is a standalone, statically typed language engineered so AI coding agents and developers can ship provably safe native software across general-purpose systems (`struct`s, bounds-checked `Slice<T>`, verified `while` loops, `int64_t` overflow proofs) as well as AI inference (`Tensor`, `Weights`) and sandboxed agent tools (`ToolResult<T>`, `path_safe`, `cmd_allowed`).

```text
Self-hosted kerbc (`compiler/*.krb`: lexer → parser → type/shape checker)
        │   (with `kerbc.py` Python bootstrap for initial stage1 build)
        ▼
Native z3 / cvc5 CLIs (`.smt2` obligations via Stage 3; `--dual-solver` requires both `unsat`)
        │   source-level proof of requires/ensures, loops, slices, structs, tensors, and int64 overflow
        │   BEFORE any C code is generated
        ▼
Flat, deterministic C99 (`compiler/codegen_c.krb`, -O1 -fno-unroll-loops)
        │   + kerb_kernels.c (-O3 -mavx2 -mfma -fopenmp) linked with -fopenmp -lm
        ▼
External angr (`src.verify_binary`) — symbolic confirmation of x86-64 ELF
            (kernel calls hooked as contracts; loops verified at cut-points)
```

No stage may be skipped, and **no binary survives a failed gate**: Z3 fails on any `sat`/`unknown` counterexample, the native build fails on any compiler diagnostic, and `angr` failure deletes the binary and aborts the build.

## Core Guarantees

- **Zero broken builds** — every function contract, loop `invariant`/`decreases`, slice bounds (`0 <= idx < s.len`), struct invariant, tensor shape, and weight bound is proven by Z3 before code generation; the compiled ELF is then re-confirmed by `angr` (including inductive loop cut-points). Broken code can never produce a surviving binary.
- **Built for any verified project + AI systems** — self-hosted multi-module `kerbc` compiler (`compiler/*.krb`), multi-file `import` modules, CLI/env/string/scanning/file stdlib (`arg_count`, `arg_at`, `str_concat`, `int_to_str`, `env_get`, `str_byte_at`, `str_slice`, `fs_append`, `exec_cmd_status`), user-defined `struct`s, Z3-verified `Slice<T>` (`int`/`f32`/`bool`/`str`), 2D/3D/4D `Tensor<DType, [D...]>` with symbolic dimensions and OpenMP-accelerated 4D batched kernels, `mmap`-backed `Weights`, `ToolResult<T>`, sandbox predicates (`path_safe`, `cmd_allowed`), and OS/file/exec primitives.
- **100% open to distribute** — MIT (`z3-solver` bindings, `kerb_kernels.c`) + BSD-2-Clause (`angr`); output binaries are standalone x86-64 Linux ELFs linking only `libc`/`libm`/`libgomp.so.1` with zero Python/Z3/`angr` runtime dependencies.
- **Runs on modest hardware** — Linux x86-64, Intel Core i5-8250U, 12 GB RAM; peak compiler + Z3 + `angr` memory stays under 2 GB.

## Quickstart

```sh
kerbc check examples/linear_layer.krb                          # Stages 1-3 → [VERIFIED]
kerbc check --dual-solver examples/linear_layer.krb            # dual SMT consensus (z3 + cvc5)
kerbc check --json examples/broken_shape.krb                   # machine-readable diagnostics
kerbc build examples/safe_file_tool.krb -o build/safe_file_tool  # Stages 1-6 (Z3 + native + angr)
./build/safe_file_tool                                          # writes hello.txt, exits 0
kerbc run --dual-solver examples/tiny_mlp.krb                   # opt-in dual SMT + run
kerbc check --freeze-contracts examples/safe_file_tool.krb examples/safe_file_tool.krb
```

**Default vs. opt-in CLI flags:** Stage 3 (`z3`), Stage 5 (`cc` GCC 13.3.0), and Stage 6 (`angr` with SHA-256 + function-count handshake and rejection of unexpected `unconstrained`/`deadended` paths) are **always on by default**. Environment tool overrides (`KERB_PYTHON`, `KERB_Z3`, `KERB_CVC5`, `KERB_HOME`) are **disabled by default** and require `--allow-tool-overrides`. Opt-in flags: `--sandbox` (compulsory `path_safe`/`cmd_allowed`/`argv_allowed` guards + mutual-recursion `decreases`), `--dual-solver` (adds `cvc5` consensus on `check`/`build`/`run`), `--freeze-contracts REF` (locks `struct`s, `spec fn`s, and exact `requires`/`ensures` sets including added clauses), `--json` (machine-readable output), and `--allow-tool-overrides`.

## Verified metrics (v2.6.0)

- **376 tests passing** (`python -m pytest tests/`), including `tests/test_hardening_v26.py`
  (audit #1–#7 reproducers: `ret.krb`, `struct_slice_alias.krb`, `field_pass`, `--freeze-contracts` added `requires`, `--sandbox` compulsory guards, shell-less `exec_argv` + tightened `kerb_cmd_allowed`, recursive `decreases`, full CI check),
  `tests/test_soundness_fuzz.py` (0 false accepts across Stage 3, `--freeze-contracts` incl. added `requires`, Stage 6 ELF, and `kerbc pkg` supply-chain mutations),
  `tests/test_cross_platform.py` (6 tests), `tests/test_install.py` (2 tests), `tests/test_pkg.py` (5 tests), `tests/test_spec_fn.py` (14 tests), `tests/test_hardening_v22.py` (9 tests), `tests/test_self_host.py`, and ASan+UBSan C kernel tests.
- **Fixed-point self-hosting (`stage1` vs `stage2` C99 `sha256sum` match):**
  `a15612e728cc818828f35e4ae03a3f101f544235bd52dc71bf29bff8f0066cc8` (`13:03.88` wall, `1,557,852 KiB` peak RSS for full 6-stage `kerbc-stage2` self-build; Stage 1: `13:39.79` wall, `1,447,896 KiB` peak RSS).
- **`compiler/*.krb`: 10,202 LOC** (`lexer.krb` 547, `parser.krb` 1700, `typecheck.krb` 2272, `verifier.krb` 2660, `pkg.krb` 1104, `codegen_c.krb` 1105, `kerbc_main.krb` 814).
- **`runtime/kerb_kernels.c`: 1,370 LOC** (within `<= 1,450` cap; `-Wall -Werror` clean in AVX2+FMA+OpenMP and scalar no-OpenMP modes).
- **Explicit proof limits:** Stage 3 models `f32` as exact reals (`z3.Real`, not bit-exact IEEE-754 rounding; `f32` comparisons are forbidden in contracts). Copying a `struct` containing a `Slice<T>` (`let mut b2 = b1`) still shares the underlying slice handle because `compiler/*.krb`'s `Compiler`/`VState`/`CGState`/`PkgCtx` arenas rely on shared handles. Mutual-recursion `decreases` is enforced under `--sandbox` (direct self-recursion is always enforced).
- **Platform verification scope:** Linux x86-64 (`AVX2+FMA+OpenMP` & portable scalar no-OpenMP fallback) is **locally verified** with GCC 13.3.0; macOS ARM64 (`NEON` + scalar) and Windows MinGW (`_WIN32` `AVX2+FMA` + scalar) run via `.github/workflows/ci.yml` (`.github/workflows/ci.yml` `ubuntu-latest` now runs the full `pytest tests/` suite). CUDA/ROCm GPU backends remain unimplemented and hardware-gated.
- **`build/kerbc-stage2` and output binaries link only `libc`/`libm`/`libgomp.so.1`** (plus vdso/ld) — zero Python, `libz3`, or `angr` linked at runtime.

### Benchmark (`benchmarks/slice_pipeline.krb` — 40,000,000 slice transforms, `N=50000`, `rounds=800`)

| Implementation | Median (ms) | vs Bounds-Checked C | vs Python 3 |
| :--- | ---: | ---: | ---: |
| **Kerb v2.6.0 (`z3`+`cvc5`+`angr`, unchecked)** | **173.19** | **2.20x** | **27.66x** |
| Unproven bounds-checked C (`-O3`) | 381.44 | 1.00x | 12.56x |
| Unproven raw pointer C (`-O3`) | 178.15 | 2.14x | 26.89x |
| Python 3.12 | 4790.58 | 0.08x | 1.00x |

Verified identical output across all 4 variants: `checksum=167733 final_sum=812957`.

## TCB boundary: Plane A vs Plane B

- **Plane A (machine-checked):** generated Kerb C99 (including self-hosted
  `build/kerbc-stage2`) — source contracts proven by Z3 (Stage 3) and the
  compiled ELF's real instructions re-confirmed by `angr` (Stage 6). Sandbox
  predicates are *assumed as uninterpreted pure functions* in Z3, so
  guarded/required call sites are proven; their string semantics themselves live
  in Plane B.
- **Plane B (trusted, manually audited):** `runtime/kerb_kernels.c` — portable
  C99 (`_WIN32` / POSIX, optional OpenMP, `AVX2+FMA` → `ARM NEON` → scalar via
  `-DKERB_FORCE_SCALAR`) tensor math (2D and 3D/4D batched), `mmap`/Win32 weights
  (+ `kerb_weights_close`), verified `KerbSlice` storage (`int`/`f32`/`bool`/`str`),
  CLI/env/string/process stdlib (`str_byte_at`, zero-copy `str_slice`, `fs_append`,
  `exec_cmd_status`, `getpid`), OS I/O, and the canonicalized `kerb_path_safe` /
  word-boundary `kerb_cmd_allowed` implementations, behind fixed-capacity handle
  arenas (64 weights / 1024 tensors / 65,536 slices / 1,048,576 allocated strings).
  **OOM and fixed arena exhaustion for slices and strings fail closed via immediate `abort()`**
  with a diagnostic on `stderr` rather than returning invalid handles or empty strings.
  Stage 6 trusts Plane B by hooking its calls as contracts (and fails closed on non-ELF
  binaries). Runtime kernels currently execute `f32` (`Tensor<i8>` is parsed at the
  type level only; `weights_dequant_q4` unpacks `q4` into `f32`). Locally verified
  with system `cc` (GCC 13.3.0 on Linux x86-64, both AVX2+OpenMP and scalar no-OpenMP);
  macOS ARM64 NEON and Windows MinGW run in `.github/workflows/ci.yml`.

## Documentation

| Document | Contents |
| :--- | :--- |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System design: 6-stage pipeline, self-hosted `compiler/*.krb`, dual-plane runtime, repository layout, and trusted computing base |
| [SPEC.md](SPEC.md) | v2.5 language specification: grammar, `spec fn`, `kerb.toml`/`kerb.lock`, `kerbc pkg`, cross-platform Plane B, structs, slices, 2D/3D/4D tensors, and contracts |
| [ROADMAP.md](ROADMAP.md) | Phased implementation plan (Phase 0–6 & v1.1–v2.5) with deliverables and hard gates |
| [SKILL.md](SKILL.md) | Coding-agent guide: contracts, `--json`, `--freeze-contracts`, counter-example fixes |

## License

MIT — see [LICENSE](LICENSE). Third-party components retain their own licenses (`z3-solver`: MIT; `angr`: BSD-2-Clause).
