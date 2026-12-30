from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INSTALL_SH = ROOT / "scripts" / "install.sh"
INSTALL_PS1 = ROOT / "scripts" / "install.ps1"
REQUIREMENTS_LOCK = ROOT / "requirements.lock"
UNINSTALL_SH = ROOT / "scripts" / "uninstall.sh"
VENV_PY = ROOT / ".venv" / "bin" / "python"


def test_installers_pin_dependencies_and_harden_ps1():
    assert REQUIREMENTS_LOCK.is_file()
    lock_txt = REQUIREMENTS_LOCK.read_text(encoding="utf-8")
    assert "--hash=sha256:" in lock_txt
    assert "z3-solver==" in lock_txt and "angr==" in lock_txt

    sh_txt = INSTALL_SH.read_text(encoding="utf-8")
    assert 'DEFAULT_GIT_REF="v2.6.3"' in sh_txt
    assert "--require-hashes" in sh_txt
    assert "KERB_GIT_REF overridden" in sh_txt
    assert "protocol.file.allow=never" in sh_txt

    ps1_txt = INSTALL_PS1.read_text(encoding="utf-8")
    assert '$DefaultGitRef = "v2.6.3"' in ps1_txt
    assert "--require-hashes" in ps1_txt
    assert "KERB_GIT_REF overridden" in ps1_txt
    assert "OrdinalIgnoreCase" in ps1_txt
    assert "ValidateAndEscapeBatch" in ps1_txt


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
    assert "kerbc 2.6.3" in install.stdout
    assert "[VERIFIED]" in install.stdout

    ver = subprocess.run([str(kerbc), "--version"], capture_output=True, text=True, timeout=30)
    assert ver.returncode == 0, ver.stderr
    assert ver.stdout.strip() == "kerbc 2.6.3"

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


def test_uninstall_refuses_home_trailing_slash_and_system_dirs(tmp_path: Path):
    home = os.environ.get("HOME", "")
    if home:
        r_home = subprocess.run(
            ["bash", str(UNINSTALL_SH), "--prefix", home.rstrip("/") + "/", "--yes"],
            capture_output=True, text=True, timeout=15,
        )
        assert r_home.returncode == 1
        assert "refusing" in r_home.stderr.lower()

    for bad_dir in ("/", "/usr/", "/etc/", "/tmp/"):
        r_sys = subprocess.run(
            ["bash", str(UNINSTALL_SH), "--prefix", bad_dir, "--yes"],
            capture_output=True, text=True, timeout=15,
        )
        assert r_sys.returncode == 1
        assert "refusing" in r_sys.stderr.lower()

    link_prefix = tmp_path / "home_link"
    if home:
        link_prefix.symlink_to(home)
        r_link = subprocess.run(
            ["bash", str(UNINSTALL_SH), "--prefix", str(link_prefix), "--yes"],
            capture_output=True, text=True, timeout=15,
        )
        assert r_link.returncode == 1
        assert "refusing" in r_link.stderr.lower()
