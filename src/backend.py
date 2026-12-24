import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = ROOT / "runtime"
KERNEL_SOURCE = RUNTIME_DIR / "kerb_kernels.c"

CC = os.environ.get("CC", "cc")
CFLAGS = ["-std=c99", "-O3", "-mavx2", "-mfma", "-Wall", "-Werror"]


class BackendError(Exception):
    pass


def compile_c(generated_path: str | Path, output_path: str | Path) -> None:
    """Compile generated C99 together with kerb_kernels.c into an ELF.

    Writes only to output_path on success; on failure any partial output
    is removed and BackendError carries the compiler diagnostics.
    """
    generated_path = Path(generated_path)
    output_path = Path(output_path)
    if shutil.which(CC) is None:
        raise BackendError(f"C compiler '{CC}' not found")
    if not generated_path.is_file():
        raise BackendError(f"generated C file not found: {generated_path}")
    cmd = [
        CC,
        *CFLAGS,
        f"-I{RUNTIME_DIR}",
        str(generated_path),
        str(KERNEL_SOURCE),
        "-lm",
        "-o",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        output_path.unlink(missing_ok=True)
        raise BackendError(
            f"native build failed ({' '.join(cmd[:2])} ...):\n{result.stderr.strip()}"
        )
    if result.stderr:
        raise BackendError(f"native build produced diagnostics:\n{result.stderr.strip()}")
