from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .ast_nodes import (
    BinaryOp,
    BoolLit,
    CallExpr,
    FieldAccess,
    FloatLit,
    Ident,
    IfStmt,
    IndexExpr,
    IntLit,
    LetStmt,
    ReturnStmt,
    ScalarType,
    SliceType,
    StrLit,
    StructLit,
    StructType,
    TensorType,
    ToolResultType,
    UnaryOp,
    WeightsType,
)

VERSION = "3.0.1"

_PKG_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_VERSION_RE = re.compile(r"^[0-9A-Za-z._-]+$")
_HEX40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_SHELL_BAD_CHARS = set(";|&$`<>()'\"\\\n\r\x00")


class PackageError(Exception):
    def __init__(self, message: str, package: str | None = None, path: str | None = None):
        self.package = package
        self.path = path
        self.raw_message = message
        prefix = "[PKG ERROR] " if not message.startswith("[PKG ERROR]") else ""
        super().__init__(f"{prefix}{message}")


@dataclass(frozen=True)
class DepSpec:
    name: str
    kind: str  # "path" | "git"
    value: str  # path string or git URL
    rev: str = ""  # 40-hex lowercase SHA for git


@dataclass(frozen=True)
class Manifest:
    name: str
    version: str
    entry: str
    deps: tuple[DepSpec, ...]


@dataclass(frozen=True)
class LockedPackage:
    name: str
    version: str
    source: str
    entry: str
    tree_sha256: str
    contracts_sha256: str
    verified_by: str


def _has_bad_chars(s: str, *, forbid_space: bool = False) -> bool:
    for ch in s:
        if ch in _SHELL_BAD_CHARS:
            return True
        if forbid_space and ch.isspace():
            return True
    return False


def validate_pkg_name(name: str) -> str:
    if not name or len(name) > 64 or not _PKG_NAME_RE.match(name):
        raise PackageError(
            f"invalid package name '{name}' (must match [a-z][a-z0-9_]*, max 64 chars)",
            package=name,
        )
    return name


def validate_version(ver: str) -> str:
    if not ver or len(ver) > 64 or not _VERSION_RE.match(ver):
        raise PackageError(f"invalid version '{ver}'")
    return ver


def validate_rel_entry(entry: str) -> str:
    if not entry or _has_bad_chars(entry) or entry.startswith("/") or not entry.endswith(".krb"):
        raise PackageError(f"invalid entry path '{entry}' (must be a relative .krb path)")
    parts = entry.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise PackageError(f"invalid entry path '{entry}' (must not contain '..', '.', or empty segments)")
    return entry


def validate_path_value(path_str: str) -> str:
    if not path_str or _has_bad_chars(path_str) or os.path.isabs(path_str) or Path(path_str).is_absolute():
        raise PackageError(f"invalid dependency path '{path_str}' (must be relative to project root)")
    return path_str


def validate_git_url(url: str) -> str:
    if not url or url.startswith("-") or _has_bad_chars(url, forbid_space=True):
        raise PackageError(f"invalid git URL '{url}'")
    if url.lower().startswith("ext::") or "::" in url:
        raise PackageError(f"invalid git URL '{url}' (ext:: transport is forbidden)")
    if "://" in url:
        scheme = url.split("://", 1)[0].lower()
        if scheme not in ("https", "ssh", "git"):
            raise PackageError(f"invalid git URL scheme '{scheme}://' in '{url}' (allowed: https://, ssh://, git://)")
    return url


def validate_git_rev(rev: str, pkg_name: str) -> str:
    if not rev or not _HEX40_RE.match(rev):
        raise PackageError(
            f"git dependency '{pkg_name}' must pin an exact 40-character hex commit rev (got '{rev}')",
            package=pkg_name,
        )
    return rev.lower()


def validate_subpath(subpath: str) -> str:
    if _has_bad_chars(subpath, forbid_space=True) or subpath.startswith("/"):
        raise PackageError(f"invalid package import subpath '{subpath}'")
    parts = subpath.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise PackageError(f"invalid package import subpath '{subpath}'")
    return subpath


def is_package_import(spec: str) -> bool:
    if not spec:
        return False
    if spec.endswith(".krb") or spec.endswith(".kerb"):
        return False
    if spec.startswith("./") or spec.startswith("../") or spec.startswith("/"):
        return False
    return True


def _strip_comment(line: str) -> str:
    in_str = False
    esc = False
    for i, ch in enumerate(line):
        if esc:
            esc = False
            continue
        if in_str:
            if ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "#":
                return line[:i]
    return line


def _parse_quoted_str(raw: str, ctx: str) -> str:
    s = raw.strip()
    if len(s) < 2 or not s.startswith('"') or not s.endswith('"'):
        raise PackageError(f"expected double-quoted string for {ctx}, got '{s}'")
    inner = s[1:-1]
    if '"' in inner or "\\" in inner or "\x00" in inner or "\n" in inner or "\r" in inner:
        raise PackageError(f"invalid characters in string for {ctx}")
    return inner


def _parse_inline_table(raw: str, dep_name: str) -> dict[str, str]:
    s = raw.strip()
    if not s.startswith("{") or not s.endswith("}"):
        raise PackageError(f"dependency '{dep_name}' must be an inline table {{ ... }}", package=dep_name)
    inner = s[1:-1].strip()
    if not inner:
        raise PackageError(f"dependency '{dep_name}' table is empty", package=dep_name)
    items: list[str] = []
    buf: list[str] = []
    in_str = False
    esc = False
    for ch in inner:
        if esc:
            esc = False
            buf.append(ch)
            continue
        if ch == "\\" and in_str:
            esc = True
            buf.append(ch)
            continue
        if ch == '"':
            in_str = not in_str
            buf.append(ch)
            continue
        if ch == "," and not in_str:
            items.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    if in_str:
        raise PackageError(f"unterminated quoted string in dependency '{dep_name}'", package=dep_name)
    items.append("".join(buf))
    out: dict[str, str] = {}
    for item in items:
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise PackageError(f"malformed entry '{item}' in dependency '{dep_name}'", package=dep_name)
        k, v = item.split("=", 1)
        key = k.strip()
        if key in out:
            raise PackageError(f"duplicate key '{key}' in dependency '{dep_name}'", package=dep_name)
        if key not in ("path", "git", "rev"):
            raise PackageError(f"unknown key '{key}' in dependency '{dep_name}'", package=dep_name)
        out[key] = _parse_quoted_str(v, f"{dep_name}.{key}")
    return out


def parse_manifest(path: str | Path) -> Manifest:
    p = Path(path)
    if not p.is_file():
        raise PackageError(f"manifest not found: {p}", path=str(p))
    text = p.read_text(encoding="utf-8")
    section = ""
    pkg_kv: dict[str, str] = {}
    deps: list[DepSpec] = []
    seen_deps: set[str] = set()

    for lineno, orig in enumerate(text.splitlines(), start=1):
        line = _strip_comment(orig).strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            sec = line[1:-1].strip()
            if sec not in ("package", "dependencies"):
                raise PackageError(f"{p}:{lineno}: unknown section '[{sec}]'", path=str(p))
            section = sec
            continue
        if "=" not in line:
            raise PackageError(f"{p}:{lineno}: expected key = value", path=str(p))
        k, v = line.split("=", 1)
        key = k.strip()
        if section == "package":
            if key not in ("name", "version", "entry"):
                raise PackageError(f"{p}:{lineno}: unknown [package] key '{key}'", path=str(p))
            if key in pkg_kv:
                raise PackageError(f"{p}:{lineno}: duplicate [package] key '{key}'", path=str(p))
            pkg_kv[key] = _parse_quoted_str(v, f"package.{key}")
        elif section == "dependencies":
            dep_name = validate_pkg_name(key)
            if dep_name in seen_deps:
                raise PackageError(f"{p}:{lineno}: duplicate dependency '{dep_name}'", package=dep_name, path=str(p))
            seen_deps.add(dep_name)
            tbl = _parse_inline_table(v, dep_name)
            has_path = "path" in tbl
            has_git = "git" in tbl
            if has_path == has_git:
                raise PackageError(
                    f"{p}:{lineno}: dependency '{dep_name}' must specify exactly one of 'path' or 'git'",
                    package=dep_name,
                    path=str(p),
                )
            if has_path:
                if "rev" in tbl:
                    raise PackageError(
                        f"{p}:{lineno}: path dependency '{dep_name}' must not specify 'rev'",
                        package=dep_name,
                        path=str(p),
                    )
                deps.append(DepSpec(dep_name, "path", validate_path_value(tbl["path"])))
            else:
                url = validate_git_url(tbl["git"])
                rev = validate_git_rev(tbl.get("rev", ""), dep_name)
                deps.append(DepSpec(dep_name, "git", url, rev))
        else:
            raise PackageError(f"{p}:{lineno}: key '{key}' outside [package] or [dependencies]", path=str(p))

    if "name" not in pkg_kv or "version" not in pkg_kv or "entry" not in pkg_kv:
        raise PackageError(f"{p}: [package] must define name, version, and entry", path=str(p))
    return Manifest(
        name=validate_pkg_name(pkg_kv["name"]),
        version=validate_version(pkg_kv["version"]),
        entry=validate_rel_entry(pkg_kv["entry"]),
        deps=tuple(deps),
    )


def parse_lock(path: str | Path) -> dict[str, LockedPackage]:
    p = Path(path)
    if not p.is_file():
        raise PackageError(f"missing kerb.lock at {p}; run 'kerbc pkg install' first", path=str(p))
    text = p.read_text(encoding="utf-8")
    entries: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    seen_lock_version = False
    allowed_keys = {"name", "version", "source", "entry", "tree_sha256", "contracts_sha256", "verified_by"}
    for lineno, orig in enumerate(text.splitlines(), start=1):
        line = _strip_comment(orig).strip()
        if not line:
            continue
        if line == "[[package]]":
            if current is not None:
                entries.append(current)
            current = {}
            continue
        if "=" not in line:
            raise PackageError(f"{p}:{lineno}: malformed kerb.lock line", path=str(p))
        k, v = line.split("=", 1)
        key = k.strip()
        if current is None:
            if key == "lock_version" and v.strip() == "1" and not seen_lock_version:
                seen_lock_version = True
                continue
            raise PackageError(f"{p}:{lineno}: unexpected or invalid header key '{key}' in kerb.lock", path=str(p))
        if key not in allowed_keys:
            raise PackageError(f"{p}:{lineno}: unknown key '{key}' in kerb.lock", path=str(p))
        if key in current:
            raise PackageError(f"{p}:{lineno}: duplicate key '{key}' in kerb.lock", path=str(p))
        current[key] = _parse_quoted_str(v, f"lock.{key}")
    if current is not None:
        entries.append(current)
    if not seen_lock_version:
        raise PackageError(f"{p}: kerb.lock missing required 'lock_version = 1' header", path=str(p))

    locked: dict[str, LockedPackage] = {}
    req_keys = ("name", "version", "source", "entry", "tree_sha256", "contracts_sha256", "verified_by")
    for ent in entries:
        for rk in req_keys:
            if rk not in ent:
                raise PackageError(f"{p}: kerb.lock [[package]] missing '{rk}'", path=str(p))
        name = validate_pkg_name(ent["name"])
        if name in locked:
            raise PackageError(f"{p}: duplicate locked package '{name}'", package=name, path=str(p))
        locked[name] = LockedPackage(
            name=name,
            version=ent["version"],
            source=ent["source"],
            entry=validate_rel_entry(ent["entry"]),
            tree_sha256=ent["tree_sha256"].lower(),
            contracts_sha256=ent["contracts_sha256"].lower(),
            verified_by=ent["verified_by"],
        )
    return locked


def format_lock(packages: list[LockedPackage]) -> str:
    lines = ["# Generated by kerbc pkg install. Do not edit.", "lock_version = 1"]
    for pkg in sorted(packages, key=lambda x: x.name):
        lines.extend(
            [
                "",
                "[[package]]",
                f'name = "{pkg.name}"',
                f'version = "{pkg.version}"',
                f'source = "{pkg.source}"',
                f'entry = "{pkg.entry}"',
                f'tree_sha256 = "{pkg.tree_sha256}"',
                f'contracts_sha256 = "{pkg.contracts_sha256}"',
                f'verified_by = "{pkg.verified_by}"',
            ]
        )
    return "\n".join(lines) + "\n"


def find_project_root(start_path: str | Path) -> Path | None:
    p = Path(start_path).resolve()
    cur = p if p.is_dir() else p.parent
    while True:
        if (cur / "kerb.toml").is_file():
            return cur
        if cur.parent == cur:
            return None
        cur = cur.parent


def _collect_pkg_files(pkg_dir: Path, *, include_manifest: bool = True) -> list[str]:
    rels: list[str] = []
    if not pkg_dir.is_dir():
        return rels
    root = pkg_dir.resolve()
    for dirpath, dirnames, filenames in os.walk(pkg_dir, followlinks=False):
        cur = Path(dirpath)
        # Prune excluded metadata directories, but reject symlinks elsewhere.
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            dpath = cur / dname
            if dname in (".git", ".kerb"):
                continue
            if dpath.is_symlink():
                raise PackageError(
                    f"symlink not permitted inside package tree: {dpath}",
                    path=str(dpath),
                )
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        for fname in sorted(filenames):
            fpath = cur / fname
            if fpath.is_symlink():
                raise PackageError(
                    f"symlink not permitted inside package tree: {fpath}",
                    path=str(fpath),
                )
            if not fpath.is_file():
                continue
            try:
                fpath.resolve().relative_to(root)
            except ValueError as exc:
                raise PackageError(
                    f"package file escapes package directory: {fpath}",
                    path=str(fpath),
                ) from exc
            rel = fpath.relative_to(pkg_dir)
            if fname == "kerb.toml" and include_manifest:
                rels.append(rel.as_posix())
            elif fpath.suffix == ".krb":
                rels.append(rel.as_posix())
    return sorted(rels)


def compute_tree_sha256(pkg_dir: str | Path) -> str:
    root = Path(pkg_dir)
    if not root.is_dir():
        raise PackageError(f"package directory not found: {root}", path=str(root))
    rels = _collect_pkg_files(root, include_manifest=True)
    lines: list[str] = []
    for rel in rels:
        file_sha = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        lines.append(f"{file_sha}  {rel}\n")
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def _escape_str_sig(s: str) -> str:
    out = ['"']
    for ch in s:
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\r":
            out.append("\\r")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _type_ast_sig(t) -> str:
    if isinstance(t, ScalarType):
        return t.name
    if isinstance(t, WeightsType):
        return "Weights"
    if isinstance(t, SliceType):
        return f"Slice<{_type_ast_sig(t.elem)}>"
    if isinstance(t, StructType):
        return t.name
    if isinstance(t, ToolResultType):
        return f"ToolResult<{_type_ast_sig(t.inner)}>"
    if isinstance(t, TensorType):
        dims = ",".join(d.name if isinstance(d, Ident) else str(d.value) for d in t.dims)
        return f"Tensor<{t.dtype},[{dims}]>"
    return "?"


def _expr_sig(e) -> str:
    if isinstance(e, IntLit):
        return f"(i {e.value})"
    if isinstance(e, FloatLit):
        return f"(f {e.value!r})"
    if isinstance(e, BoolLit):
        return f"(b {1 if e.value else 0})"
    if isinstance(e, StrLit):
        return f"(s {_escape_str_sig(e.value)})"
    if isinstance(e, Ident):
        return f"(id {e.name})"
    if isinstance(e, UnaryOp):
        return f"(u {e.op} {_expr_sig(e.operand)})"
    if isinstance(e, BinaryOp):
        return f"(bin {e.op} {_expr_sig(e.left)} {_expr_sig(e.right)})"
    if isinstance(e, FieldAccess):
        return f"(fld {_expr_sig(e.obj)} {e.field})"
    if isinstance(e, IndexExpr):
        return f"(idx {_expr_sig(e.obj)} {_expr_sig(e.index)})"
    if isinstance(e, CallExpr):
        args = "".join(f" {_expr_sig(a)}" for a in e.args)
        return f"(call {e.name}{args})"
    if isinstance(e, StructLit):
        fields = "".join(f" ({fn} {_expr_sig(fv)})" for fn, fv in e.fields)
        return f"(lit {e.name}{fields})"
    return "(?)"


def _stmt_sig(st) -> str:
    if isinstance(st, LetStmt):
        ty_ann = _type_ast_sig(st.type) if st.type is not None else ""
        mut = 1 if st.mutable else 0
        return f"(let {st.name} {mut} {ty_ann} {_expr_sig(st.value)})"
    if isinstance(st, ReturnStmt):
        return f"(ret {_expr_sig(st.expr)})"
    if isinstance(st, IfStmt):
        cs = _expr_sig(st.cond)
        ts = _block_sig(st.then_body)
        if isinstance(st.else_body, IfStmt):
            es = _block_sig((st.else_body,))
        elif st.else_body is not None:
            es = _block_sig(st.else_body)
        else:
            es = "()"
        return f"(if {cs} {ts} {es})"
    return "(st)"


def _block_sig(stmts) -> str:
    inner = "".join(f" {_stmt_sig(s)}" for s in stmts)
    return f"(blk{inner})"


def compute_contracts_sha256(pkg_dir: str | Path) -> str:
    from .parser import parse

    root = Path(pkg_dir)
    if not root.is_dir():
        raise PackageError(f"package directory not found: {root}", path=str(root))
    krb_rels = _collect_pkg_files(root, include_manifest=False)
    lines: list[str] = []
    for rel in krb_rels:
        src = (root / rel).read_text(encoding="utf-8")
        prog = parse(src, filename=str(root / rel))
        lines.append(f"FILE {rel}\n")
        for s in prog.structs:
            fdefs = ",".join(f"{f.name}:{_type_ast_sig(f.type)}" for f in s.fields)
            lines.append(f"STRUCT {s.name} {fdefs}\n")
        for fn in prog.functions:
            params = ",".join(f"{pm.name}:{_type_ast_sig(pm.type)}" for pm in fn.params)
            ret = _type_ast_sig(fn.return_type)
            if fn.is_spec:
                lines.append(f"SPEC {fn.name}({params})->{ret} {_block_sig(fn.body)}\n")
            else:
                reqs = ";".join(_expr_sig(c.expr) for c in fn.contracts if c.kind == "requires")
                enss = ";".join(_expr_sig(c.expr) for c in fn.contracts if c.kind == "ensures")
                decs = ";".join(_expr_sig(c.expr) for c in fn.contracts if c.kind == "decreases")
                lines.append(f"FN {fn.name}({params})->{ret} R[{reqs}] E[{enss}] D[{decs}]\n")
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def locked_pkg_dir(project_root: Path, locked: LockedPackage) -> Path:
    validate_pkg_name(locked.name)
    validate_rel_entry(locked.entry)
    root = project_root.resolve()
    if locked.source.startswith("path:"):
        raw = locked.source[5:]
        p = Path(raw)
        if not raw or os.path.isabs(raw) or p.is_absolute():
            raise PackageError(
                f"invalid path source '{locked.source}' for package '{locked.name}'",
                package=locked.name,
            )
        resolved = (project_root / p).resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise PackageError(
                f"path dependency '{locked.name}' escapes project root: {resolved}",
                package=locked.name,
                path=str(resolved),
            ) from exc
        return resolved
    if locked.source.startswith("git+") and "#" in locked.source:
        rev = locked.source.rsplit("#", 1)[1]
        validate_git_rev(rev, locked.name)
        pkg_root = (root / ".kerb" / "pkg").resolve()
        resolved = (pkg_root / f"{locked.name}@{rev}").resolve()
        try:
            resolved.relative_to(pkg_root)
        except ValueError as exc:
            raise PackageError(
                f"git package '{locked.name}' escapes .kerb/pkg: {resolved}",
                package=locked.name,
                path=str(resolved),
            ) from exc
        return resolved
    raise PackageError(f"unsupported source '{locked.source}' for package '{locked.name}'", package=locked.name)


def resolve_package_import(
    spec: str,
    importing_file: Path,
    verified_cache: dict[str, tuple[Path, LockedPackage]],
) -> Path:
    if "/" in spec:
        pkg_name, subpath = spec.split("/", 1)
        validate_pkg_name(pkg_name)
        validate_subpath(subpath)
    else:
        pkg_name = validate_pkg_name(spec)
        subpath = ""

    if pkg_name in verified_cache:
        pkg_dir, locked = verified_cache[pkg_name]
    else:
        project_root = find_project_root(importing_file)
        if project_root is None:
            raise PackageError(
                f"package import '{spec}' requires kerb.toml and kerb.lock in an enclosing directory",
                package=pkg_name,
            )
        lock_path = project_root / "kerb.lock"
        locked_map = parse_lock(lock_path)
        if pkg_name not in locked_map:
            raise PackageError(
                f"package '{pkg_name}' is not locked in {lock_path}; run 'kerbc pkg install' first",
                package=pkg_name,
                path=str(lock_path),
            )
        locked = locked_map[pkg_name]
        pkg_dir = locked_pkg_dir(project_root, locked)
        if not pkg_dir.is_dir():
            raise PackageError(
                f"locked package '{pkg_name}' directory is missing: {pkg_dir}",
                package=pkg_name,
                path=str(pkg_dir),
            )
        actual_tree = compute_tree_sha256(pkg_dir)
        if actual_tree != locked.tree_sha256:
            raise PackageError(
                f"integrity check failed for package '{pkg_name}': tree_sha256 mismatch "
                f"(expected {locked.tree_sha256}, got {actual_tree})",
                package=pkg_name,
                path=str(pkg_dir),
            )
        verified_cache[pkg_name] = (pkg_dir, locked)

    if not subpath:
        target = (pkg_dir / locked.entry).resolve()
    else:
        cand1 = pkg_dir / "src" / f"{subpath}.krb"
        cand2 = pkg_dir / f"{subpath}.krb"
        if cand1.is_file():
            target = cand1.resolve()
        elif cand2.is_file():
            target = cand2.resolve()
        else:
            raise PackageError(
                f"module '{spec}' not found in package '{pkg_name}' ({pkg_dir})",
                package=pkg_name,
                path=str(pkg_dir),
            )
    try:
        target.relative_to(pkg_dir)
    except ValueError as exc:
        raise PackageError(
            f"package import '{spec}' escapes package directory '{pkg_dir}'",
            package=pkg_name,
            path=str(target),
        ) from exc
    if not target.is_file():
        raise PackageError(
            f"entry file '{target}' missing for package '{pkg_name}'",
            package=pkg_name,
            path=str(target),
        )
    return target


def _git_clone_pinned(url: str, rev: str, dest: Path, pkg_name: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        head = subprocess.run(
            ["git", "-c", "core.hooksPath=/dev/null", "-C", str(dest), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        )
        if head.returncode == 0 and head.stdout.strip().lower() == rev:
            return
        shutil.rmtree(dest)
    protocol_args = ["-c", "protocol.ext.allow=never"]
    if "://" in url:
        protocol_args += ["-c", "protocol.file.allow=never"]
    c1 = subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", *protocol_args, "clone", "--no-checkout", "--", url, str(dest)],
        capture_output=True,
        text=True,
    )
    if c1.returncode != 0:
        raise PackageError(
            f"failed to clone git dependency '{pkg_name}' from '{url}': {c1.stderr.strip() or c1.stdout.strip()}",
            package=pkg_name,
        )
    c2 = subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", *protocol_args, "-C", str(dest), "checkout", "--detach", rev],
        capture_output=True,
        text=True,
    )
    if c2.returncode != 0:
        raise PackageError(
            f"failed to checkout pinned rev '{rev}' for '{pkg_name}': {c2.stderr.strip() or c2.stdout.strip()}",
            package=pkg_name,
        )
    head = subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", "-C", str(dest), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
    if head.returncode != 0 or head.stdout.strip().lower() != rev:
        raise PackageError(
            f"checked-out HEAD mismatch for '{pkg_name}': expected {rev}, got {head.stdout.strip()}",
            package=pkg_name,
        )


def _verify_pkg_modules(pkg_dir: Path, pkg_name: str, dual_solver: bool, allow_tool_overrides: bool) -> None:
    from .parser import parse_file
    from .typecheck import typecheck
    from .verifier import verify

    krb_rels = _collect_pkg_files(pkg_dir, include_manifest=False)
    if not krb_rels:
        raise PackageError(f"package '{pkg_name}' contains no .krb source files", package=pkg_name, path=str(pkg_dir))
    for rel in krb_rels:
        mod_path = pkg_dir / rel
        prog = parse_file(mod_path)
        typecheck(prog)
        verify(prog, dual_solver=dual_solver, allow_tool_overrides=allow_tool_overrides)


def pkg_init(name: str, target_dir: str | Path = ".") -> Path:
    validate_pkg_name(name)
    root = Path(target_dir).resolve()
    manifest_path = root / "kerb.toml"
    if manifest_path.exists():
        raise PackageError(f"kerb.toml already exists at {manifest_path}", package=name, path=str(manifest_path))
    (root / "src").mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        f'[package]\nname = "{name}"\nversion = "0.1.0"\nentry = "src/main.krb"\n\n[dependencies]\n',
        encoding="utf-8",
    )
    main_path = root / "src" / "main.krb"
    if not main_path.exists():
        main_path.write_text(
            "fn main() int {\n"
            f'    print("hello from {name}\\n")\n'
            "    return 0\n"
            "}\n",
            encoding="utf-8",
        )
    return manifest_path


def _resolve_dep_tree(
    root: Path,
    manifest: Manifest,
    *,
    dual_solver: bool,
    allow_tool_overrides: bool,
) -> list[LockedPackage]:
    kerb_dir = root / ".kerb"
    pkg_cache_dir = kerb_dir / "pkg"
    existed_kerb = kerb_dir.exists()
    existed_pkg_cache = pkg_cache_dir.exists()
    newly_staged: list[Path] = []
    locked: dict[str, LockedPackage] = {}
    visiting: list[str] = [manifest.name]

    def visit_dep(dep: DepSpec, base_dir: Path) -> None:
        if dep.name in visiting:
            cycle = " -> ".join([*visiting, dep.name])
            raise PackageError(f"circular package dependency detected: {cycle}", package=dep.name)
        if dep.name in locked:
            return
        if dep.kind == "path":
            raw = Path(dep.value)
            dep_dir = raw.resolve() if raw.is_absolute() else (base_dir / raw).resolve()
            if not dep_dir.is_dir():
                raise PackageError(
                    f"path dependency '{dep.name}' not found: {dep_dir}",
                    package=dep.name,
                    path=str(dep_dir),
                )
            # Report dependency cycles before containment checks so circular
            # graphs fail with the more specific diagnostic.
            pre_manifest_path = dep_dir / "kerb.toml"
            if pre_manifest_path.is_file():
                try:
                    pre_manifest = parse_manifest(pre_manifest_path)
                    for sub in pre_manifest.deps:
                        if sub.name in visiting:
                            cycle = " -> ".join([*visiting, sub.name])
                            raise PackageError(
                                f"circular package dependency detected: {cycle}",
                                package=sub.name,
                            )
                except PackageError:
                    raise
            try:
                dep_dir.relative_to(root.resolve())
            except ValueError as exc:
                raise PackageError(
                    f"path dependency '{dep.name}' escapes project root: {dep_dir}",
                    package=dep.name,
                    path=str(dep_dir),
                ) from exc
            source = f"path:{dep.value}"
        else:
            dep_dir = (pkg_cache_dir / f"{dep.name}@{dep.rev}").resolve()
            if not dep_dir.exists():
                newly_staged.append(dep_dir)
            _git_clone_pinned(dep.value, dep.rev, dep_dir, dep.name)
            source = f"git+{dep.value}#{dep.rev}"

        dep_manifest_path = dep_dir / "kerb.toml"
        dep_manifest = parse_manifest(dep_manifest_path)
        visiting.append(dep.name)
        try:
            for subdep in dep_manifest.deps:
                visit_dep(subdep, dep_dir)
        finally:
            visiting.pop()

        # Verify all .krb modules before locking this package.
        _verify_pkg_modules(dep_dir, dep.name, dual_solver=dual_solver, allow_tool_overrides=allow_tool_overrides)
        tree_sha = compute_tree_sha256(dep_dir)
        contracts_sha = compute_contracts_sha256(dep_dir)
        solver_tag = "z3+cvc5" if dual_solver else "z3"
        locked[dep.name] = LockedPackage(
            name=dep.name,
            version=dep_manifest.version,
            source=source,
            entry=dep_manifest.entry,
            tree_sha256=tree_sha,
            contracts_sha256=contracts_sha,
            verified_by=f"{solver_tag} (kerbc {VERSION})",
        )

    try:
        for dep in manifest.deps:
            visit_dep(dep, root)
    except Exception:
        for staged in newly_staged:
            if staged.exists():
                shutil.rmtree(staged, ignore_errors=True)
        if not existed_pkg_cache and pkg_cache_dir.exists():
            shutil.rmtree(pkg_cache_dir, ignore_errors=True)
        if not existed_kerb and kerb_dir.exists():
            try:
                kerb_dir.rmdir()
            except OSError:
                pass
        raise

    return sorted(locked.values(), key=lambda x: x.name)


def pkg_install(
    root: str | Path = ".",
    *,
    dual_solver: bool = False,
    allow_tool_overrides: bool = False,
) -> list[LockedPackage]:
    root_path = Path(root).resolve()
    manifest = parse_manifest(root_path / "kerb.toml")
    packages = _resolve_dep_tree(
        root_path,
        manifest,
        dual_solver=dual_solver,
        allow_tool_overrides=allow_tool_overrides,
    )
    (root_path / "kerb.lock").write_text(format_lock(packages), encoding="utf-8")
    return packages


def pkg_verify(
    root: str | Path = ".",
    *,
    dual_solver: bool = False,
    allow_tool_overrides: bool = False,
) -> list[LockedPackage]:
    root_path = Path(root).resolve()
    manifest = parse_manifest(root_path / "kerb.toml")
    locked_map = parse_lock(root_path / "kerb.lock")
    for dep in manifest.deps:
        if dep.name not in locked_map:
            raise PackageError(
                f"dependency '{dep.name}' from kerb.toml is missing from kerb.lock",
                package=dep.name,
            )
    results: list[LockedPackage] = []
    for name in sorted(locked_map.keys()):
        locked = locked_map[name]
        dep_dir = locked_pkg_dir(root_path, locked)
        if not dep_dir.is_dir():
            raise PackageError(
                f"locked package '{name}' directory missing: {dep_dir}",
                package=name,
                path=str(dep_dir),
            )
        actual_tree = compute_tree_sha256(dep_dir)
        if actual_tree != locked.tree_sha256:
            raise PackageError(
                f"tree_sha256 mismatch for package '{name}' (expected {locked.tree_sha256}, got {actual_tree})",
                package=name,
                path=str(dep_dir),
            )
        actual_contracts = compute_contracts_sha256(dep_dir)
        if actual_contracts != locked.contracts_sha256:
            raise PackageError(
                f"contracts_sha256 drift for package '{name}' (expected {locked.contracts_sha256}, got {actual_contracts})",
                package=name,
                path=str(dep_dir),
            )
        _verify_pkg_modules(dep_dir, name, dual_solver=dual_solver, allow_tool_overrides=allow_tool_overrides)
        results.append(locked)
    return results


def pkg_list(root: str | Path = ".") -> list[LockedPackage]:
    root_path = Path(root).resolve()
    locked_map = parse_lock(root_path / "kerb.lock")
    return [locked_map[k] for k in sorted(locked_map.keys())]
