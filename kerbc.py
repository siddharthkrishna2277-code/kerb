import argparse
import sys

from src.lexer import LexError
from src.parser import ParseError, parse_file
from src.typecheck import TypeCheckError, typecheck
from src.verifier import VerificationError, verify


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="kerbc")
    subparsers = parser.add_subparsers(dest="command", required=True)
    check_parser = subparsers.add_parser("check", help="parse, typecheck, and Z3-verify a .kerb file")
    check_parser.add_argument("file")
    args = parser.parse_args(argv)

    try:
        program = parse_file(args.file)
        typecheck(program)
        verify(program)
    except (LexError, ParseError, TypeCheckError, VerificationError, OSError) as error:
        print(error, file=sys.stderr)
        return 1
    print(f"[VERIFIED] {args.file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
