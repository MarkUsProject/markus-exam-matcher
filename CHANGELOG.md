# Changelog

## [unreleased]

## [0.5.0]

- Improve command-line error messages and help text, and make `--char_type` default to `digit`
- Add support for numpy 2.5 (Python 3.12+)
- Add tests for scanning QR codes from PDFs
- Report errors when scanning QR codes to stderr, and fail if poppler is not installed
- Add a 30-second time limit for converting each PDF page to an image when scanning QR codes
- Update `zxing-cpp` to 3.2.2
- Fix invalid CSV output when a QR code's text contains quotation marks
- Add support for Python 3.15
- Update `Pillow` to 13.0.0
- Update `opencv-python-headless` to 5.1.0.95
- Fix the order of characters when more than 10 are read from an image
- Remove dependencies on `torch` and `torchvision`, and run the character recognition models with OpenCV instead

## [0.4.0]

- Switched QR code scanning to scan full page and report orientation
- Added second attempt for QR code scanning with higher default resolution, `try_rotate=True`, and `try_downscale=True`
- Removed dependency on `scipy`
- Improved digit OCR pre-processing and performed some code cleanup

## [0.3.0]

- Adopt uv for project structure
- Update dependencies and modify supported Python versions to 3.11-3.14
