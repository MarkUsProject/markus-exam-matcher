# Changelog

## [unreleased]

- Improve command-line error messages and help text, and make `--char_type` default to `digit`
- Add support for numpy 2.5 (Python 3.12+)
- Reduce startup time for QR code scanning by only loading PyTorch when reading characters
- Add tests for scanning QR codes from PDFs
- Report errors when scanning QR codes to stderr, and fail if poppler is not installed
- Update `zxing-cpp` to 3.2.2
- Fix invalid CSV output when a QR code's text contains quotation marks
- Add support for Python 3.15
- Update `torch` to 2.16.0 and `Pillow` to 13.0.0
- Update `opencv-python-headless` to 5.1.0.95
- Convert the letter recognition model weights to the current PyTorch file format
- Fix the order of characters when more than 10 are read from an image
- Remove dependency on `torchvision`

## [0.4.0]

- Switched QR code scanning to scan full page and report orientation
- Added second attempt for QR code scanning with higher default resolution, `try_rotate=True`, and `try_downscale=True`
- Removed dependency on `scipy`
- Improved digit OCR pre-processing and performed some code cleanup

## [0.3.0]

- Adopt uv for project structure
- Update dependencies and modify supported Python versions to 3.11-3.14
