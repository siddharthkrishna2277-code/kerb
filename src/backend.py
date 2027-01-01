import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = ROOT / "runtime"
KERNEL_SOURCE = RUNTIME_DIR / "kerb_kernels.c"

CC = "cc"
CFLAGS = ["-std=c99", "-O3", "-mavx2", "-mfma", "-Wall", "-Werror"]
PLANE_A_CFLAGS = ["-std=c99", "-O1", "-fno-unroll-loops", "-Wall", "-Werror"]
PLANE_B_CFLAGS = ["-std=c99", "-O3", "-mavx2", "-mfma", "-fopenmp", "-Wall", "-Werror"]
LINK_FLAGS = ["-fopenmp", "-lm"]


class BackendError(Exception):
    pass


def _norm_os(os_name: str | None = None) -> str:
    raw = (sys.platform if os_name is None else os_name).lower()
    if raw.startswith("linux"):
        return "linux"
    if raw.startswith("darwin") or raw == "macos":
        return "darwin"
    if raw.startswith(("win32", "cygwin", "msys", "windows")):
        return "win32"
    return raw


def _norm_arch(arch: str | None = None) -> str:
    raw = (platform.machine() if arch is None else arch).lower()
    if raw in ("x86_64", "amd64", "x64"):
        return "x86_64"
    if raw in ("aarch64", "arm64"):
        return "arm64"
    return raw


def _probe_openmp(cc: str) -> bool:
    if shutil.which(cc) is None:
        return False
    with tempfile.TemporaryDirectory() as tmp_dir:
        src = Path(tmp_dir) / "omp_probe.c"
        out = Path(tmp_dir) / "omp_probe"
        src.write_text("#include <omp.h>\nint main(void) { return omp_get_max_threads() > 0 ? 0 : 1; }\n", encoding="utf-8")
        proc = subprocess.run([cc, "-std=c99", "-fopenmp", str(src), "-o", str(out)], capture_output=True)
        return proc.returncode == 0


def select_flags(
    os_name: str | None = None,
    arch: str | None = None,
    *,
    cc: str | None = None,
    has_openmp: bool | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Select (plane_a_cflags, plane_b_cflags, link_flags) for the target OS/arch."""
    target_os = _norm_os(os_name)
    target_arch = _norm_arch(arch)
    plane_a = ["-std=c99", "-O1", "-fno-unroll-loops", "-Wall", "-Werror"]

    if target_os == "linux":
        use_omp = True if has_openmp is None else has_openmp
        omp = ["-fopenmp"] if use_omp else []
        if target_arch == "x86_64":
            plane_b = ["-std=c99", "-O3", "-mavx2", "-mfma", *omp, "-Wall", "-Werror"]
        else:
            plane_b = ["-std=c99", "-O3", *omp, "-Wall", "-Werror"]
        link = [*omp, "-lm"]
        return plane_a, plane_b, link

    if target_os == "darwin":
        if has_openmp is None:
            use_omp = _probe_openmp(cc or CC) if os_name is None else False
        else:
            use_omp = has_openmp
        omp = ["-fopenmp"] if use_omp else []
        if target_arch == "x86_64":
            plane_b = ["-std=c99", "-O3", "-mavx2", "-mfma", *omp, "-Wall", "-Werror"]
        else:
            plane_b = ["-std=c99", "-O3", *omp, "-Wall", "-Werror"]
        link = [*omp, "-lm"]
        return plane_a, plane_b, link

    if target_os == "win32":
        if has_openmp is None:
            use_omp = _probe_openmp(cc or CC) if os_name is None else False
        else:
            use_omp = has_openmp
        omp = ["-fopenmp"] if use_omp else []
        if target_arch == "x86_64":
            plane_b = ["-std=c99", "-O3", "-mavx2", "-mfma", *omp, "-Wall", "-Werror"]
        else:
            plane_b = ["-std=c99", "-O3", *omp, "-Wall", "-Werror"]
        link = [*omp, "-lm"]
        return plane_a, plane_b, link

    return plane_a, ["-std=c99", "-O3", "-Wall", "-Werror"], ["-lm"]


def resolve_output_path(output_path: str | Path, os_name: str | None = None) -> Path:
    path = Path(output_path)
    if _norm_os(os_name) == "win32" and path.suffix == "":
        return path.with_suffix(".exe")
    return path


def _run_cc(cmd: list[str], output_path: Path) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        output_path.unlink(missing_ok=True)
        raise BackendError(
            f"native build failed ({' '.join(cmd[:2])} ...):\n{result.stderr.strip()}"
        )
    if result.stderr:
        output_path.unlink(missing_ok=True)
        raise BackendError(f"native build produced diagnostics:\n{result.stderr.strip()}")


def compile_c(
    generated_path: str | Path,
    output_path: str | Path,
    *,
    allow_tool_overrides: bool = False,
) -> Path:
    """Compile generated C99 (Plane A: -O1 -fno-unroll-loops) and
    kerb_kernels.c (Plane B: OS/arch SIMD + optional OpenMP) into a native binary.

    Writes only to output_path on success; on failure any partial output
    is removed and BackendError carries the compiler diagnostics.
    """
    generated_path = Path(generated_path)
    output_path = resolve_output_path(output_path)
    cc = (os.environ.get("CC", "") or CC) if allow_tool_overrides else CC
    if shutil.which(cc) is None:
        raise BackendError(f"C compiler '{cc}' not found")
    if not generated_path.is_file():
        raise BackendError(f"generated C file not found: {generated_path}")
    plane_a_flags, plane_b_flags, link_flags = select_flags(cc=cc)
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        plane_a_obj = tmp / "plane_a.o"
        plane_b_obj = tmp / "plane_b.o"
        # Plane A and Plane B compilations are independent subprocesses;
        # run them concurrently (bounded at 2) to cut wall time.
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_a = pool.submit(
                _run_cc,
                [cc, *plane_a_flags, f"-I{RUNTIME_DIR}", "-c", str(generated_path), "-o", str(plane_a_obj)],
                output_path,
            )
            fut_b = pool.submit(
                _run_cc,
                [cc, *plane_b_flags, f"-I{RUNTIME_DIR}", "-c", str(KERNEL_SOURCE), "-o", str(plane_b_obj)],
                output_path,
            )
            fut_a.result()
            fut_b.result()
        _run_cc(
            [cc, str(plane_a_obj), str(plane_b_obj), *link_flags, "-o", str(output_path)],
            output_path,
        )
    return output_path
