# Kerb (`.krb`) — `v3.0` Phased Implementation Roadmap (`roadmap-v3.2.md`)

**Baseline:** Kerb `v2.6.2` / `v2.6.3` (self-hosted 6-stage fail-closed compiler, `compiler/*.krb` + `runtime/kerb_kernels.c`, byte-identical 3-stage fixed-point bootstrap, Z3 + optional `--dual-solver` CVC5, Stage 6 `angr` ELF confirmation, `spec fn`, `kerbc pkg`, host-enforced `--sandbox --policy`, and cross-platform Plane B).

**Strategic Objective:** Combine **Blood's fast, testable inner development loop** (`code → incremental check → property test`) with **Kerb/Rattle's fail-closed mathematical proof and `angr` machine-code release gate**, while turning every known weakness of Blood into an explicit Kerb strength.

## `v3.0` Charter & Non-Negotiable Invariants

1. **Two-Speed Verification Pipeline:** Fast sub-second inner loop (`kerbc check` + `kerbc test`) feeding into a non-skippable, uncached 6-stage outer ship gate (`kerbc build` = Z3/CVC5 → C99 → GCC → `angr`).
2. **No Unverified Binaries Survive:** `kerbc build -o <out>` never trusts cached proofs and deletes any partial output on failure. `kerbc test` compiles into a temporary directory and deletes its test runner binary immediately after execution.
3. **Zero Untrusted Code Execution During `check`:** No compile-time macro execution during `kerbc check`. The proof cache lives strictly outside the repository (`~/.cache/kerb/` on Linux/macOS, `%LOCALAPPDATA%\kerb\cache` on Windows).
4. **Tiny, Auditable Plane B TCB:** Keep `runtime/kerb_kernels.c` compact (`<= 2,000` LOC across all of `v3.0`, `-Wall -Wextra -Werror` clean in AVX2+OpenMP and scalar modes, ASan+LSan+UBSan clean). Never roll unaudited cryptography or TLS in-house.
5. **Lockstep Self-Hosting:** Every `v3.0` feature ships in lockstep across Python (`src/`, `kerbc.py`) and native self-hosted (`compiler/*.krb`), verified by a byte-identical Stage 1 / Stage 2 C99 fixed-point bootstrap.

## Phased Implementation Plan

### Phase 1 — Per-Function Incremental `kerbc check` (Fail-Closed Cache)

*Adopts Blood's sub-second incremental feedback loop while eliminating Blood's cache-poisoning and untrusted-checkout execution risks. Receipts are integrity-checked but forgeable by cache-directory writers; `kerbc build`/`run` always bypass the cache.*

**Deliverables:**

* Out-of-repo content-addressed proof cache (`~/.cache/kerb/` on Linux/macOS, `%LOCALAPPDATA%\kerb\cache` on Windows); repo-committed `.kerb/` caches are never read or trusted.
* Canonical SHA-256 proof key per function covering:
  * `kerbc` version, solver mode (`z3` vs. `z3+cvc5`), and sandbox/policy hash
  * Canonical function AST
  * Transitive hashes of referenced `struct` declarations, `spec fn` definitions, callee `requires`/`ensures` contracts, and callee `may_mutate` masks
* Granular invalidation:
  * Editing a function's body (with an unchanged contract) re-verifies **only that function**.
  * Editing a function's contract re-verifies that function and its callers.
* **Uncached ship gate:** `kerbc build` always bypasses the proof cache and executes a full Stage 3 + Stage 6 proof so a forged or stale cache can never compromise a release binary.
* CLI & JSON additions: `kerbc cache status`, `kerbc cache clear`, `--no-cache` on `check`, and `cached_functions` / `checked_functions` fields in `kerbc check --json`.
* Lockstep implementation in `src/verifier.py`, `kerbc.py`, `compiler/verifier.krb`, and `compiler/kerbc_main.krb`.

**Hard Verification Gate:**

* A 1-line body edit in a multi-function module re-checks in `< 500 ms` with `N - 1` cache hits.
* Modifying any callee contract or tampering with a cache entry forces a cache miss.
* `kerbc build` ignores a deliberately poisoned cache entry and fails closed.
* Byte-identical 3-stage fixed-point bootstrap and full `pytest tests/` pass.

### Phase 2 — Built-in `kerbc test` with Seeded Property Shrinking & Deterministic Replay

*Adopts Blood's built-in property testing and deterministic `--replay` while keeping Stage 3 mathematical proofs mandatory.*

**Deliverables:**

* First-class `test "name" { ... }` blocks and seeded property `test "name" (seed int) { ... }` blocks in `.krb` grammar, parser, typechecker, and codegen.
* Built-in `assert <expr>` inside `test` blocks and a deterministic seeded generator (`rand_range(seed, lo, hi)`).
* Automatic input shrinking on property failures, printing the minimal failing input and a deterministic `--replay <seed:case>` token.
* Affected-only test execution driven by Phase 1's per-function dependency hashes.
* **Proof-first execution:** Unlike Blood (where `requires`/`ensures` are runtime-only), `kerbc test` still requires every function under test to pass Stage 3 mathematical proof first (accelerated by the Phase 1 cache), then compiles a temporary test runner, executes it, and **deletes the temp binary immediately**.
* Machine-readable `kerbc test --json` output for coding agents.
* Lockstep implementation across `src/` and `compiler/*.krb`.

**Hard Verification Gate:**

* A failing property test shrinks automatically to the minimal counterexample and reproduces identically via `kerbc test --replay <token>`.
* Unverified code under test is rejected at Stage 3 before any test runs.
* Zero test runner binaries remain on disk after `kerbc test` finishes.
* ASan+LSan+UBSan clean and byte-identical 3-stage bootstrap.

### Phase 3 — Coarse-Grained Capabilities (`needs`) & Compile-Time Test Service Injection (`provide`)

*Adopts Blood's hermetic compile-time service swapping while avoiding Blood's signature bloat and unsandboxed FFI.*

**Deliverables:**

* Optional coarse-grained capability annotations on functions (`needs { Fs, Exec, Weights, Env }`), aligned directly with `--sandbox --policy <file.toml>` — avoiding verbose per-error `fails { ... }` boilerplate on every helper.
* Compile-time `provide { Fs.Memory, Exec.Stub, Env.Stub }` inside `test` blocks, swapping Plane B's I/O entry points at compile/link time to an in-memory virtual filesystem and canned `exec_argv` / `env_get` responders (zero real disk writes or subprocesses during tests).
* Static rejection if `provide` appears outside `test` blocks; `provide` stubs are stripped and forbidden in `kerbc build`.
* Host-enforced, deny-by-default `--sandbox --policy <file.toml>` remains mandatory for all real sandboxed builds at both Stage 3 and Plane B runtime.
* Lockstep implementation across `src/`, `compiler/*.krb`, and `runtime/kerb_kernels.c`.

**Hard Verification Gate:**

* Agent tool tests using `provide { Fs.Memory, Exec.Stub }` execute complete file/command workflows with zero host filesystem or subprocess side effects.
* Calling `fs_write` inside a pure function or a function declaring only `needs { Exec }` is rejected at Stage 2/3.
* Attempting to leak `provide` stubs into `kerbc build` is rejected; ASan+LSan+UBSan clean.

### Phase 4 — Verified Scoped Arenas (`arena { ... }`) for Long-Running Services

*Delivers deterministic memory reclamation for long-running loops and services without a garbage collector or a soundness-gapped borrow checker.*

**Deliverables:**

* Scoped `arena { ... }` blocks in `.krb` backed by $O(1)$ slice/string watermark rewind in `runtime/kerb_kernels.c` (`kerb_arena_mark()` / `kerb_arena_reset()`).
* Stage 2/3 non-escape enforcement: slices, strings, and slice-containing structs allocated inside an `arena { ... }` block cannot escape via `return` or outer-variable assignment unless explicitly cloned into the parent scope.
* Preserves Kerb's zero-lifetime syntax and fail-closed OOM semantics while removing the fixed-process-lifetime arena ceiling for iterative and daemon workloads.
* Lockstep implementation across `src/`, `compiler/*.krb`, and `runtime/kerb_kernels.c`.

**Hard Verification Gate:**

* A 1,000,000-iteration loop allocating slices and strings inside `arena { ... }` runs in flat constant memory without exhausting `KERB_MAX_SLICES` / `KERB_MAX_STRINGS` and passes ASan+LSan+UBSan with `0 leaks, 0 errors`.
* Any arena-escape attempt (returning or storing an arena-allocated slice or slice-containing struct outside the block without cloning) is rejected at compile time.
* New arena-escape adversarial mutations added to `tests/test_soundness_fuzz.py` with `0` false accepts.

### Phase 5 — Live 3-OS CI, Adversarial `v3.0` Audit & `v3.0.0` Release

*Eliminates Blood's experimental-Windows and `0.0.x` stability debt before tagging `v3.0.0`.*

**Deliverables:**

* Live `.github/workflows/ci.yml` passing green across all three OS legs:
  * `ubuntu-latest`: full `pytest tests/` + ASan+LSan+UBSan + scalar fallback
  * `macos-latest`: ARM64 NEON + scalar fallback + installer smoke check
  * `windows-latest`: MinGW `_WIN32` (`GetFinalPathNameByHandleA`, `CreateProcessA`, path/junction tests, PowerShell UTF-8/BOM handling)
* Independent adversarial security and soundness audit covering all `v3.0` surfaces: cache poisoning, `kerbc test` binary-escape attempts, `provide` stub leakage into `kerbc build`, `arena` escape mutations, and Windows path/junction attacks.
* Full documentation update (`README.md`, `SPEC.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `SKILL.md`) teaching coding agents the two-speed loop: `kerbc check` → `kerbc test` → `kerbc build --dual-solver`.
* Clean `v3.0.0` tag and GitHub release with zero tracked `build/` artifacts.

**Hard Verification Gate:**

* All 3 GitHub Actions OS legs green on push.
* `0` soundness fuzz false accepts across the expanded adversarial mutation suite.
* `runtime/kerb_kernels.c <= 2,000` LOC (`-Wall -Wextra -Werror` and ASan+LSan+UBSan clean).
* Byte-identical 3-stage fixed-point bootstrap (`stage1` vs. `stage2` C99 `sha256sum` match).
* `benchmarks/run_benchmarks.py` (`slice_pipeline`) maintains `>= 2.5x` speedup over bounds-checked C `-O3`.

## Coverage Matrix: Blood's Weaknesses Turned Into Kerb `v3.0` Strengths

| Blood Weakness | How Kerb `v3.0` Turns It Into a Strength | Target Phase |
| :--- | :--- | :--- |
| Runtime-only `requires`/`ensures` (not proofs) | Compile-time Z3/CVC5 mathematical proofs + Stage 6 `angr` ELF confirmation (never bypassed) | Existing + Phases 1–2 |
| Cache poisoning & untrusted code execution during `check` | Out-of-repo `~/.cache/kerb/`, zero user-code execution in `check`, uncached `kerbc build` | Phase 1 |
| Pre-alpha ownership checker with known soundness holes | Value-copy slices + Stage 2/3 verified non-escaping `arena { ... }` with $O(1)$ rewind | Phase 4 |
| Verbose `needs { ... } fails { ... }` signature bloat | Coarse-grained, policy-aligned `needs { Fs, Exec, Weights, Env }` + test-only `provide` | Phase 3 |
| Unsandboxed `allow_ffi` & opt-in workspace `caps` | Host-enforced, deny-by-default `--sandbox --policy` at Stage 3 + Plane B runtime | Existing + Phase 3 |
| Massive 3.6M-LOC TCB & unaudited crypto/TLS | Compact `<= 2,000`-LOC audited C99 Plane B runtime; zero unaudited crypto/TLS in-house | All Phases |
| Experimental Windows & breaking `0.0.x` churn | Live 3-OS CI (`ubuntu`/`macos`/`windows`) + stable Go-lite core syntax | Phase 5 |