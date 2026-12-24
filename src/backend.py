import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = ROOT / "runtime"
KERNEL_SOURCE = RUNTIME_DIR / "kerb_kernels.c"

CC = os.environ.get("CC", "cc")
CFLAGS = ["-std=c99", "-O3", "-mavx2", "-mfma", "-Wall", "-Werror"]
PLANE_A_CFLAGS = ["-std=c99", "-O1", "-fno-unroll-loops", "-Wall", "-Werror"]
PLANE_B_CFLAGS = ["-std=c99", "-O3", "-mavx2", "-mfma", "-fopenmp", "-Wall", "-Werror"]


class BackendError(Exception):
    pass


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


def compile_c(generated_path: str | Path, output_path: str | Path) -> None:
    """Compile generated C99 (Plane A: -O1 -fno-unroll-loops) and
    kerb_kernels.c (Plane B: -O3 -mavx2 -mfma -fopenmp) into an ELF.

    Writes only to output_path on success; on failure any partial output
    is removed and BackendError carries the compiler diagnostics.
    """
    generated_path = Path(generated_path)
    output_path = Path(output_path)
    if shutil.which(CC) is None:
        raise BackendError(f"C compiler '{CC}' not found")
    if not generated_path.is_file():
        raise BackendError(f"generated C file not found: {generated_path}")
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        plane_a_obj = tmp / "plane_a.o"
        plane_b_obj = tmp / "plane_b.o"
        _run_cc(
            [CC, *PLANE_A_CFLAGS, f"-I{RUNTIME_DIR}", "-c", str(generated_path), "-o", str(plane_a_obj)],
            output_path,
        )
        _run_cc(
            [CC, *PLANE_B_CFLAGS, f"-I{RUNTIME_DIR}", "-c", str(KERNEL_SOURCE), "-o", str(plane_b_obj)],
            output_path,
        )
        _run_cc(
            [CC, str(plane_a_obj), str(plane_b_obj), "-fopenmp", "-lm", "-o", str(output_path)],
            output_path,
        )
