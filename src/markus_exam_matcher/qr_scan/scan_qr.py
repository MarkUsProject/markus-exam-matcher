"""
MarkUs Exam Matcher: Reading QR code

Information
===============================
This module defines the function that reads the QR code.
"""

import csv
import os.path
import sys
from typing import Optional

import cv2
import zxingcpp
from pdf2image import convert_from_path
from pdf2image.exceptions import PDFInfoNotInstalledError

from ..core.errors import ScannerError

# Maximum time to wait for a page to be converted to an image, in seconds. This usually takes less
# than a second.
PDF_CONVERSION_TIMEOUT = 30


def read_qr(img_path: str) -> str:
    img = cv2.imread(img_path)
    if img is None:
        raise ScannerError(f"Could not read image: {img_path}")

    result = zxingcpp.read_barcode(
        img, try_rotate=False, try_downscale=False, formats=zxingcpp.QRCode
    )

    if result is None:
        print("Could not find any barcode.", file=sys.stderr)
        sys.exit(1)
    else:
        return result.text


def scan_qr_codes_from_pdfs(paths: list[str], dpi: Optional[int] = None) -> None:
    """Scan QR codes from the provided single-page PDFs.

    Print the QR codes scanned from each page (one per page) and the orientation of the QR code,
    which is used to detect rotated pages. Each page is printed as one CSV record.

    The dpi argument can be used to specify the resolution at which the page is converted to an image.

    If a page can't be scanned because of an error (including if it takes too long to convert to an
    image), report the error to stderr and continue with the next page. Raise
    PDFInfoNotInstalledError if poppler is not installed, since then no pages can be scanned.
    """
    # Quote all text, so that a page without a QR code has an empty string rather than a missing value
    writer = csv.writer(sys.stdout, quoting=csv.QUOTE_NONNUMERIC, lineterminator="\n")

    for pdf_path in paths:
        pdf_filename = os.path.basename(pdf_path)
        try:
            pages = convert_from_path(
                pdf_path,
                dpi=(dpi or 150),
                fmt="jpeg",
                single_file=True,
                timeout=PDF_CONVERSION_TIMEOUT,
            )
            page = pages[0]

            data = zxingcpp.read_barcode(
                page,
                try_rotate=False,
                try_downscale=False,
                formats=zxingcpp.QRCode,
            )

            if not data:
                # Try a higher resolution (if dpi is unspecified) and with rotation and downscaling
                pages = convert_from_path(
                    pdf_path,
                    dpi=(dpi or 300),
                    fmt="jpeg",
                    single_file=True,
                    timeout=PDF_CONVERSION_TIMEOUT,
                )
                page = pages[0]
                data = zxingcpp.read_barcode(
                    page,
                    try_rotate=True,
                    try_downscale=True,
                    formats=zxingcpp.QRCode,
                )

            if data:
                writer.writerow([pdf_filename, data.text, data.rotation])
            else:
                writer.writerow([pdf_filename, ""])
        except PDFInfoNotInstalledError:
            raise
        except Exception as e:
            print(f"Error scanning {pdf_filename}: {e!r}", file=sys.stderr)
            writer.writerow([pdf_filename, ""])
