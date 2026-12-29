"""Tests for the arguments and error messages of the command-line interface."""

import subprocess
import sys
from pathlib import Path

import cv2
import pytest

from markus_exam_matcher.core import display_elements
from markus_exam_matcher.core.errors import ScannerError

STUDENT_INFO = Path(__file__).parent / "file_fixtures" / "student_info_num.jpg"


def run_command(*args: str) -> subprocess.CompletedProcess:
    """Run the command-line interface with the given arguments."""
    return subprocess.run(
        [sys.executable, "-m", "markus_exam_matcher", *args], capture_output=True, text=True
    )


def test_char_type_defaults_to_digit():
    """Test that digits are read when no character type is given."""
    result = run_command("char", str(STUDENT_INFO))
    assert result.returncode == 0
    assert result.stdout.strip() == "0001250981"


def test_letters_not_supported():
    """Test that reading letters gives an informative error."""
    result = run_command("--char_type", "letter", "char", str(STUDENT_INFO))
    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.strip() == "Error: Reading letters is not supported yet."


@pytest.mark.parametrize("scan_type", ["char", "qr"])
def test_missing_image(tmp_path, scan_type):
    """Test that an image that can't be read gives an informative error."""
    path = str(tmp_path / "missing.jpg")
    result = run_command(scan_type, path)
    assert result.returncode == 1
    assert result.stdout == ""
    assert f"Error: Could not read image: {path}" in result.stderr
    assert "Traceback" not in result.stderr


def test_unknown_scan_type():
    """Test that an unknown scan type gives a usage error."""
    result = run_command("unknown", str(STUDENT_INFO))
    assert result.returncode == 2
    assert "invalid choice: 'unknown'" in result.stderr


def test_display_not_supported(monkeypatch):
    """Test that debug mode gives an informative error when OpenCV can't display images."""

    def imshow(*_):
        raise cv2.error("The function is not implemented.")

    monkeypatch.setattr(cv2, "imshow", imshow)
    with pytest.raises(ScannerError, match="opencv-python-headless"):
        display_elements.display_img(None)
