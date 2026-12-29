"""
MarkUs Exam Matcher: __main__.py

Information
===============================
Environment for top-level code (entry point into package).
"""

import os.path
import sys
from argparse import ArgumentParser, BooleanOptionalAction

from .core.char_types import CharType
from .core.errors import ScannerError
from .qr_scan import scan_qr


def config_arg_parser() -> ArgumentParser:
    """
    Configure a command line argument parser.
    :return: Command line argument parser.
    """
    # Initialize parser
    parser = ArgumentParser(
        prog="python -m markus_exam_matcher",
        description="Scan QR codes, or predict handwritten characters in rectangular grids.",
    )

    # Scan type argument
    parser.add_argument(
        "scan_type", choices=["char", "qr"], help="Whether to scan for characters or a QR code."
    )

    # Positional arguments
    parser.add_argument("path", type=str, help="Path to file/directory to scan.")

    # Optional arguments
    parser.add_argument(
        "--char_type",
        choices=["digit", "letter"],
        default="digit",
        help="Type of character to classify (default: digit). Letters are not supported yet.",
    )
    parser.add_argument(
        "--bulk",
        action=BooleanOptionalAction,
        help="Whether to enable bulk mode for scanning",
    )
    parser.add_argument(
        "-d",
        "--debug",
        action="store_true",
        help="Specify whether to run program with debug mode enabled.",
    )

    return parser


if __name__ == "__main__":
    # Parse command line arguments
    parser = config_arg_parser()
    args = parser.parse_args(sys.argv[1:])

    if args.scan_type == "char":
        # Imported here because PyTorch is slow to load and is not needed for scanning QR codes
        from .image_processing import read_chars

        char_type = CharType.DIGIT if args.char_type == "digit" else CharType.LETTER

        # Make prediction
        try:
            pred = read_chars.run(args.path, char_type=char_type, debug=args.debug)
        except ScannerError as e:
            sys.exit(f"Error: {e}")
        print(pred)
    else:
        if args.bulk:
            filenames = sys.stdin.read().split("\n")
            paths = [
                os.path.join(args.path, filename.strip())
                for filename in filenames
                if filename.strip()
            ]
            scan_qr.scan_qr_codes_from_pdfs(paths)
        else:
            try:
                scanned_result = scan_qr.read_qr(args.path)
            except ScannerError as e:
                sys.exit(f"Error: {e}")
            print(scanned_result)
