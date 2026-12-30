import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.pkg import compute_contracts_sha256, compute_tree_sha256

ROOT = Path(__file__).resolve().parent.parent
STAGE2_BIN = ROOT / "build" / "kerbc-stage2"


def _compilers() -> list[tuple[str, list[str]]]:
    cmds = [("python", [sys.executable, str(ROOT / "kerbc.py")])]
    if STAGE2_BIN.is_file():
        cmds.append(("native", [str(STAGE2_BIN)]))
    return cmds


def _make_local_git_pkg(tmp_path: Path, name: str, lib_src: str) -> tuple[str, str]:
    work = tmp_path / f"{name}_work"
    bare = tmp_path / f"{name}.git"
    (work / "src").mkdir(parents=True)
    (work / "kerb.toml").write_text(
        f'[package]\nname = "{name}"\nversion = "0.2.0"\nentry = "src/lib.krb"\n\n[dependencies]\n',
        encoding="utf-8",
    )
    (work / "src" / "lib.krb").write_text(lib_src, encoding="utf-8")
    subprocess.run(["git", "init", "-b", "main", str(work)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(work), "config", "user.email", "test@kerb.local"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(work), "config", "user.name", "Kerb Test"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(work), "add", "-A"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(work), "commit", "-m", "init"], check=True, capture_output=True)
    rev = subprocess.run(
        ["git", "-C", str(work), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    subprocess.run(["git", "clone", "--bare", str(work), str(bare)], check=True, capture_output=True)
    return str(bare), rev


def test_pkg_init_and_duplicate_reject(tmp_path):
    for label, cmd in _compilers():
        proj = tmp_path / f"init_{label}"
        proj.mkdir()
        r1 = subprocess.run([*cmd, "pkg", "init", "hello_pkg", "--json"], cwd=proj, capture_output=True, text=True, timeout=60)
        assert r1.returncode == 0, f"{label}: {r1.stdout}\n{r1.stderr}"
        p1 = json.loads(r1.stdout)
        assert p1["status"] == "ok"
        assert (proj / "kerb.toml").is_file()
        assert (proj / "src" / "main.krb").is_file()

        # Second init must fail (kerb.toml already exists)
        r2 = subprocess.run([*cmd, "pkg", "init", "hello_pkg", "--json"], cwd=proj, capture_output=True, text=True, timeout=60)
        assert r2.returncode == 1
        assert "already exists" in json.loads(r2.stdout)["error"]


def test_pkg_path_dep_install_verify_list_build_and_parity(tmp_path):
    locks: dict[str, str] = {}
    for label, cmd in _compilers():
        proj = tmp_path / f"app_{label}"
        pkg_dir = proj / "packages" / "safe_math"
        (proj / "src").mkdir(parents=True)
        (pkg_dir / "src").mkdir(parents=True)
        (pkg_dir / "kerb.toml").write_text(
            '[package]\nname = "safe_math"\nversion = "0.1.0"\nentry = "src/lib.krb"\n\n[dependencies]\n',
            encoding="utf-8",
        )
        (pkg_dir / "src" / "lib.krb").write_text(
            "spec fn add_s(a int, b int) int { return a + b }\n"
            "fn safe_add(a int, b int) int\n"
            "    requires a >= 0 && a <= 100 && b >= 0 && b <= 100\n"
            "    ensures result == add_s(a, b)\n"
            "{ return a + b }\n",
            encoding="utf-8",
        )
        (pkg_dir / "src" / "ops.krb").write_text(
            "fn inc_safe(x int) int requires x >= 0 && x <= 100 ensures result == x + 1 { return x + 1 }\n",
            encoding="utf-8",
        )
        (proj / "kerb.toml").write_text(
            f'[package]\nname = "app_{label}"\nversion = "0.1.0"\nentry = "src/main.krb"\n\n'
            '[dependencies]\nsafe_math = { path = "packages/safe_math" }\n',
            encoding="utf-8",
        )
        (proj / "src" / "main.krb").write_text(
            'import "safe_math"\n'
            'import "safe_math/ops"\n'
            "fn main() int {\n"
            "    let a = safe_add(10, 20)\n"
            "    let b = inc_safe(a)\n"
            "    return b - 31\n"
            "}\n",
            encoding="utf-8",
        )

        # Before pkg install, building must fail closed (missing kerb.lock)
        r_nolock = subprocess.run([*cmd, "check", "src/main.krb"], cwd=proj, capture_output=True, text=True, timeout=60)
        assert r_nolock.returncode == 1
        assert "[PKG ERROR]" in (r_nolock.stdout + r_nolock.stderr)

        r_inst = subprocess.run(
            [*cmd, "pkg", "install", "--dual-solver", "--json"],
            cwd=proj,
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert r_inst.returncode == 0, f"{label}: {r_inst.stdout}\n{r_inst.stderr}"
        pi = json.loads(r_inst.stdout)
        assert pi["status"] == "verified"
        assert pi["solvers"] == ["z3", "cvc5"]
        assert len(pi["packages"]) == 1
        assert pi["packages"][0]["tree_sha256"] == compute_tree_sha256(pkg_dir)
        assert pi["packages"][0]["contracts_sha256"] == compute_contracts_sha256(pkg_dir)
        locks[label] = (proj / "kerb.lock").read_text(encoding="utf-8")

        r_ver = subprocess.run(
            [*cmd, "pkg", "verify", "--dual-solver", "--json"],
            cwd=proj,
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert r_ver.returncode == 0, f"{label}: {r_ver.stdout}\n{r_ver.stderr}"

        r_ls = subprocess.run([*cmd, "pkg", "list", "--json"], cwd=proj, capture_output=True, text=True, timeout=60)
        assert r_ls.returncode == 0
        assert json.loads(r_ls.stdout)["packages"][0]["name"] == "safe_math"

        out_bin = tmp_path / f"app_bin_{label}"
        r_bld = subprocess.run(
            [*cmd, "build", "--dual-solver", "src/main.krb", "-o", str(out_bin)],
            cwd=proj,
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert r_bld.returncode == 0, f"{label}: {r_bld.stdout}\n{r_bld.stderr}"
        run_r = subprocess.run([str(out_bin)], capture_output=True, timeout=30)
        assert run_r.returncode == 0

        # Tamper 1 byte -> both pkg verify and build must fail closed
        lib_file = pkg_dir / "src" / "lib.krb"
        lib_file.write_text(lib_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        r_tv = subprocess.run([*cmd, "pkg", "verify", "--json"], cwd=proj, capture_output=True, text=True, timeout=60)
        assert r_tv.returncode == 1
        assert "tree_sha256 mismatch" in json.loads(r_tv.stdout)["error"]

        tamper_bin = tmp_path / f"tamper_bin_{label}"
        r_tb = subprocess.run([*cmd, "build", "src/main.krb", "-o", str(tamper_bin)], cwd=proj, capture_output=True, text=True, timeout=60)
        assert r_tb.returncode == 1
        assert "tree_sha256 mismatch" in (r_tb.stdout + r_tb.stderr)
        assert not tamper_bin.exists()

    if "native" in locks:
        assert locks["python"] == locks["native"]


def test_pkg_local_bare_git_rev_dep(tmp_path):
    bare_url, rev = _make_local_git_pkg(
        tmp_path,
        "git_math",
        "fn triple_safe(x int) int requires x >= 0 && x <= 100 ensures result == x * 3 { return x * 3 }\n",
    )
    for label, cmd in _compilers():
        proj = tmp_path / f"git_app_{label}"
        (proj / "src").mkdir(parents=True)
        (proj / "kerb.toml").write_text(
            f'[package]\nname = "git_app"\nversion = "0.1.0"\nentry = "src/main.krb"\n\n'
            f'[dependencies]\ngit_math = {{ git = "{bare_url}", rev = "{rev}" }}\n',
            encoding="utf-8",
        )
        (proj / "src" / "main.krb").write_text(
            'import "git_math"\nfn main() int { return triple_safe(7) - 21 }\n',
            encoding="utf-8",
        )
        r_inst = subprocess.run([*cmd, "pkg", "install", "--json"], cwd=proj, capture_output=True, text=True, timeout=90)
        assert r_inst.returncode == 0, f"{label}: {r_inst.stdout}\n{r_inst.stderr}"
        pinfo = json.loads(r_inst.stdout)["packages"][0]
        assert pinfo["source"] == f"git+{bare_url}#{rev}"
        assert (proj / ".kerb" / "pkg" / f"git_math@{rev}").is_dir()

        out_bin = tmp_path / f"git_bin_{label}"
        r_bld = subprocess.run([*cmd, "build", "src/main.krb", "-o", str(out_bin)], cwd=proj, capture_output=True, text=True, timeout=90)
        assert r_bld.returncode == 0, f"{label}: {r_bld.stdout}\n{r_bld.stderr}"
        assert subprocess.run([str(out_bin)], timeout=30).returncode == 0


def test_pkg_install_unverified_cleans_staged_git_and_no_lock(tmp_path):
    bare_url, rev = _make_local_git_pkg(
        tmp_path,
        "bad_git",
        "fn boom(x int) int { return 10 / x }\n",
    )
    for label, cmd in _compilers():
        proj = tmp_path / f"bad_git_app_{label}"
        (proj / "src").mkdir(parents=True)
        (proj / "kerb.toml").write_text(
            f'[package]\nname = "bad_app"\nversion = "0.1.0"\nentry = "src/main.krb"\n\n'
            f'[dependencies]\nbad_git = {{ git = "{bare_url}", rev = "{rev}" }}\n',
            encoding="utf-8",
        )
        r_inst = subprocess.run([*cmd, "pkg", "install", "--json"], cwd=proj, capture_output=True, text=True, timeout=90)
        assert r_inst.returncode == 1
        assert not (proj / "kerb.lock").exists()
        assert not (proj / ".kerb" / "pkg" / f"bad_git@{rev}").exists()
        assert not (proj / ".kerb").exists()


def test_pkg_cycle_rejected(tmp_path):
    a_dir = tmp_path / "pkg_a"
    b_dir = a_dir / "packages" / "pkg_b"
    (a_dir / "src").mkdir(parents=True)
    (b_dir / "src").mkdir(parents=True)
    (a_dir / "kerb.toml").write_text(
        '[package]\nname = "pkg_a"\nversion = "0.1.0"\nentry = "src/lib.krb"\n\n'
        '[dependencies]\npkg_b = { path = "packages/pkg_b" }\n',
        encoding="utf-8",
    )
    (b_dir / "kerb.toml").write_text(
        '[package]\nname = "pkg_b"\nversion = "0.1.0"\nentry = "src/lib.krb"\n\n'
        '[dependencies]\npkg_a = { path = "../.." }\n',
        encoding="utf-8",
    )
    (a_dir / "src" / "lib.krb").write_text("fn fa() int { return 1 }\n", encoding="utf-8")
    (b_dir / "src" / "lib.krb").write_text("fn fb() int { return 2 }\n", encoding="utf-8")
    for label, cmd in _compilers():
        r = subprocess.run([*cmd, "pkg", "install", "--json"], cwd=a_dir, capture_output=True, text=True, timeout=60)
        assert r.returncode == 1
        assert "circular" in json.loads(r.stdout)["error"].lower()
        assert not (a_dir / "kerb.lock").exists()
