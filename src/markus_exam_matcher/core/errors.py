"""
MarkUs Exam Matcher: Errors

Information
===============================
This module defines the errors that are reported to users of the
command-line interface.
"""


class ScannerError(Exception):
    """An error with a message that can be shown to the user without a traceback."""
