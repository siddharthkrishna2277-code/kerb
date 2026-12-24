import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from src.codegen_c import generate_c
from src.lexer import LexError
from src.parser import ParseError, parse_file
from src.typecheck import TypeCheckError, typecheck
from src.verifier import VerificationError, verify

VERSION = "1.0.0"

_PIPELINE_ERRORS = (LexError, ParseError, TypeCheckError, VerificationError, OSError)


def _load_verified(path):
    program = parse_file(path)
    typecheck(program)
    verify(program)
    return program


def _build_tentative(program, tentative: Path) -> None:
    from src.backend import compile_c
    from src.verify_binary import confirm_binary

    generated = tentative.with_suffix(".c")
    generated.write_text(generate_c(program), encoding="utf-8")
    compile_c(generated, tentative)
    confirm_binary(tentative, program)


def _pipeline_errors():
    from src.backend import BackendError
    from src.verify_binary import BinaryVerificationError

    return _PIPELINE_ERRORS + (BackendError, BinaryVerificationError)


def _remove_output(output: str) -> None:
    path = Path(output)
    if path.is_file() or path.is_symlink():
        path.unlink(missing_ok=True)


def cmd_check(args) -> int:
    try:
        _load_verified(args.file)
    except _PIPELINE_ERRORS as error:
        print(error, file=sys.stderr)
        return 1
    print(f"[VERIFIED] {args.file}")
    return 0


def cmd_build(args) -> int:
    try:
        program = _load_verified(args.file)
        with tempfile.TemporaryDirectory() as tmp:
            tentative = Path(tmp) / "binary"
            _build_tentative(program, tentative)
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(tentative), str(output))
    except _pipeline_errors() as error:
        _remove_output(args.output)
        print(error, file=sys.stderr)
        return 1
    print(f"[VERIFIED] {args.output}")
    return 0


def cmd_run(args) -> int:
    try:
        program = _load_verified(args.file)
        with tempfile.TemporaryDirectory() as tmp:
            tentative = Path(tmp) / "binary"
            _build_tentative(program, tentative)
            result = subprocess.run([str(tentative)])
            return result.returncode
    except _pipeline_errors() as error:
        print(error, file=sys.stderr)
        return 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="kerbc")
    parser.add_argument("--version", action="version", version=f"kerbc {VERSION}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    check_parser = subparsers.add_parser("check", help="parse, typecheck, and Z3-verify a .kerb file")
    check_parser.add_argument("file")
    check_parser.set_defaults(func=cmd_check)

    build_parser = subparsers.add_parser(
        "build", help="verify (Stages 1-3), generate C99, compile, and angr-confirm (Stage 6)"
    )
    build_parser.add_argument("file")
    build_parser.add_argument("-o", "--output", required=True)
    build_parser.set_defaults(func=cmd_build)

    run_parser = subparsers.add_parser("run", help="build (Stages 1-6) and execute the verified binary")
    run_parser.add_argument("file")
    run_parser.set_defaults(func=cmd_run)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
