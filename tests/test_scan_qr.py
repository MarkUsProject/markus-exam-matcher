"""Tests for scanning QR codes from PDFs, using sample scanned exams from MarkUs."""

import csv
import io
import os
import subprocess
import sys
import time
from pathlib import Path

import pdf2image.pdf2image
import pytest
import zxingcpp
from PIL import Image

from markus_exam_matcher.qr_scan import scan_qr

SCANNED_EXAMS = Path(__file__).parent / "file_fixtures" / "scanned_exams"


def split_pdf(filename: str, output_dir: Path) -> list[Path]:
    """Split a sample PDF into single-page PDFs, as MarkUs does before scanning.

    pdfseparate is part of poppler, which pdf2image already requires.
    """
    subprocess.run(
        ["pdfseparate", str(SCANNED_EXAMS / filename), str(output_dir / "page-%d.pdf")],
        check=True,
    )
    return sorted(output_dir.glob("page-*.pdf"))


def parse_output(output: str) -> dict[str, tuple[str, int | None]]:
    """Return a mapping from filename to (QR code text, orientation).

    The orientation is None if no QR code was found.
    """
    return {
        row[0]: (row[1], int(row[2]) if len(row) > 2 else None)
        for row in csv.reader(io.StringIO(output, newline=""), strict=True)
    }


def assert_upright(orientation: int | None) -> None:
    """Assert that a page is upright, allowing for a slight skew in the scan."""
    assert orientation is not None
    assert abs(orientation) <= 1


def test_scan_mixed_order_and_upside_down(tmp_path, capsys):
    """Test that pages in a mixed order are identified, and upside-down pages are reported."""
    scan_qr.scan_qr_codes_from_pdfs(split_pdf("midterm_scan_101.pdf", tmp_path))
    results = parse_output(capsys.readouterr().out)

    assert {name: text for name, (text, _) in results.items()} == {
        "page-1.pdf": "midterm1-v2-test-101-5",
        "page-2.pdf": "midterm1-v2-test-101-6",
        "page-3.pdf": "midterm1-v2-test-101-1",
        "page-4.pdf": "midterm1-v2-test-101-2",
        "page-5.pdf": "midterm1-v2-test-101-3",
        "page-6.pdf": "midterm1-v2-test-101-4",
    }
    for name in ["page-1.pdf", "page-2.pdf", "page-3.pdf", "page-4.pdf"]:
        assert_upright(results[name][1])
    # MarkUs rotates pages with an orientation within 1 degree of +/-180
    for name in ["page-5.pdf", "page-6.pdf"]:
        assert abs(results[name][1]) in {179, 180, 181}


def test_scan_partly_obscured_qr_code(tmp_path, capsys):
    """Test that a lightly scribbled-over QR code gives an empty result, and other pages are scanned."""
    scan_qr.scan_qr_codes_from_pdfs(split_pdf("midterm_scan_102.pdf", tmp_path))
    results = parse_output(capsys.readouterr().out)

    assert results.pop("page-2.pdf") == ("", None)
    assert {name: text for name, (text, _) in results.items()} == {
        f"page-{i}.pdf": f"midterm1-v2-test-102-{i}" for i in [1, 3, 4, 5, 6]
    }
    for _, orientation in results.values():
        assert_upright(orientation)


def test_scan_unreadable_qr_code(tmp_path, capsys):
    """Test that an unreadable QR code gives an empty result, and other pages are scanned."""
    scan_qr.scan_qr_codes_from_pdfs(split_pdf("midterm_scan_103.pdf", tmp_path))
    results = parse_output(capsys.readouterr().out)

    assert results.pop("page-1.pdf") == ("", None)
    assert {name: text for name, (text, _) in results.items()} == {
        f"page-{i}.pdf": f"midterm1-v2-test-103-{i}" for i in range(2, 7)
    }
    for _, orientation in results.values():
        assert_upright(orientation)


def test_scan_page_without_qr_code(tmp_path, capsys):
    """Test that a page with no QR code gives an empty result."""
    pages = split_pdf("midterm1-v2-test.pdf", tmp_path)
    scan_qr.scan_qr_codes_from_pdfs(pages[:1])

    assert capsys.readouterr().out == '"page-1.pdf",""\n'


@pytest.mark.parametrize("text", ['{"id": 5}', '"', "a,b", "a\nb", 'a","b'])
def test_scan_special_characters(tmp_path, capsys, text):
    """Test that the output is valid CSV when a QR code contains special characters."""
    barcode = zxingcpp.create_barcode(text, zxingcpp.QRCode)
    page = Image.new("L", (1275, 1650), 255)
    page.paste(Image.fromarray(zxingcpp.write_barcode_to_image(barcode, scale=6)), (200, 200))
    pdf_path = tmp_path / "page.pdf"
    page.save(pdf_path, resolution=150)

    scan_qr.scan_qr_codes_from_pdfs([pdf_path])

    assert parse_output(capsys.readouterr().out) == {"page.pdf": (text, 0)}


def test_scan_invalid_pdf(tmp_path, capsys):
    """Test that an error is reported for an invalid PDF, and other pages are scanned."""
    invalid_page = tmp_path / "invalid.pdf"
    invalid_page.write_text("This is not a PDF")
    pages = split_pdf("test-auto-parse-scan-success.pdf", tmp_path)
    scan_qr.scan_qr_codes_from_pdfs([invalid_page, pages[0]])
    captured = capsys.readouterr()

    results = parse_output(captured.out)
    assert results["invalid.pdf"] == ("", None)
    assert results["page-1.pdf"][0] == "test-auto-parse-1-1"
    assert "Error scanning invalid.pdf" in captured.err
    assert "page-1.pdf" not in captured.err


def test_scan_conversion_timeout(tmp_path, capsys, monkeypatch):
    """Test that a page is skipped if poppler hangs when converting it, and other pages are scanned."""
    pages = split_pdf("test-auto-parse-scan-success.pdf", tmp_path)[:2]
    hung_processes = []

    def popen(args, **kwargs):
        """Start a process that hangs instead of pdftoppm when converting the first page."""
        if "pdftoppm" in args[0] and str(pages[0]) in args:
            process = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(60)"], **kwargs
            )
            hung_processes.append(process)
            return process
        return subprocess.Popen(args, **kwargs)

    monkeypatch.setattr(pdf2image.pdf2image, "Popen", popen)
    monkeypatch.setattr(scan_qr, "PDF_CONVERSION_TIMEOUT", 5)

    start = time.monotonic()
    scan_qr.scan_qr_codes_from_pdfs([str(page) for page in pages])
    assert time.monotonic() - start < 30
    captured = capsys.readouterr()

    assert len(hung_processes) == 1
    assert hung_processes[0].poll() is not None
    results = parse_output(captured.out)
    assert results["page-1.pdf"] == ("", None)
    assert results["page-2.pdf"][0] == "test-auto-parse-1-2"
    assert "Error scanning page-1.pdf: PDFPopplerTimeoutError" in captured.err


def test_bulk_command_without_poppler(tmp_path):
    """Test that the command fails with an informative error if poppler is not installed."""
    result = subprocess.run(
        [sys.executable, "-m", "markus_exam_matcher", "--bulk", "qr", str(SCANNED_EXAMS)],
        input="midterm_scan_101.pdf",
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": str(tmp_path)},
    )

    assert result.returncode != 0
    assert result.stdout == ""
    assert "poppler" in result.stderr


def test_bulk_command(tmp_path):
    """Test the command run by MarkUs, which passes the page filenames through stdin."""
    pages = split_pdf("test-auto-parse-scan-success.pdf", tmp_path)
    result = subprocess.run(
        [sys.executable, "-m", "markus_exam_matcher", "--bulk", "qr", str(tmp_path)],
        input="\n".join(page.name for page in pages),
        capture_output=True,
        text=True,
        check=True,
    )
    results = parse_output(result.stdout)

    assert {name: text for name, (text, _) in results.items()} == {
        f"page-{i}.pdf": f"test-auto-parse-1-{i}" for i in range(1, 7)
    }
    for _, orientation in results.values():
        assert_upright(orientation)
