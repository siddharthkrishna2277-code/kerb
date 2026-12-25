from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INSTALL_SH = ROOT / "scripts" / "install.sh"
UNINSTALL_SH = ROOT / "scripts" / "uninstall.sh"
VENV_PY = ROOT / ".venv" / "bin" / "python"


def test_shell_scripts_syntax():
    proc = subprocess.run(
        ["bash", "-n", str(INSTALL_SH), str(UNINSTALL_SH)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"bash -n failed:\n{proc.stderr}"


def test_offline_install_smoke_and_uninstall(tmp_path: Path):
    prefix = tmp_path / "kerb"
    bin_dir = tmp_path / "bin"
    kerbc = bin_dir / "kerbc"

    install = subprocess.run(
        [
            "bash",
            str(INSTALL_SH),
            "--local",
            "--prefix",
            str(prefix),
            "--bin-dir",
            str(bin_dir),
            "--python",
            str(VENV_PY),
            "--skip-pip",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert install.returncode == 0, f"install.sh failed:\n{install.stderr}\n{install.stdout}"
    assert kerbc.is_file()
    skill_md = prefix / "SKILL.md"
    assert skill_md.is_file() and skill_md.stat().st_size > 0
    assert str(skill_md) in install.stdout
    assert "kerbc 2.6.2" in install.stdout
    assert "[VERIFIED]" in install.stdout

    ver = subprocess.run([str(kerbc), "--version"], capture_output=True, text=True, timeout=30)
    assert ver.returncode == 0, ver.stderr
    assert ver.stdout.strip() == "kerbc 2.6.2"

    chk = subprocess.run(
        [str(kerbc), "check", str(prefix / "repo" / "examples" / "linear_layer.krb")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert chk.returncode == 0, f"check failed:\n{chk.stderr}\n{chk.stdout}"
    assert "[VERIFIED]" in chk.stdout

    uninstall = subprocess.run(
        [
            "bash",
            str(UNINSTALL_SH),
            "--prefix",
            str(prefix),
            "--bin-dir",
            str(bin_dir),
            "--yes",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert uninstall.returncode == 0, f"uninstall.sh failed:\n{uninstall.stderr}\n{uninstall.stdout}"
    assert not kerbc.exists()
    assert not prefix.exists()
