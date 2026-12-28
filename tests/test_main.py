"""Tests for the command-line interface."""

import subprocess
import sys


def test_qr_does_not_load_torch(tmp_path):
    """Test that PyTorch, which is slow to load, is not loaded when scanning QR codes."""
    code = f"""
import runpy, sys
sys.argv = ["markus_exam_matcher", "--bulk", "qr", {str(tmp_path)!r}]
runpy.run_module("markus_exam_matcher", run_name="__main__")
assert "markus_exam_matcher.qr_scan.scan_qr" in sys.modules
assert "torch" not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", code], input="", capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
