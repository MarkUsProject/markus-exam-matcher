# Changelog

## [unreleased]

- Improve command-line error messages and help text, and make `--char_type` default to `digit`
- Add support for numpy 2.5 (Python 3.12+)
- Add tests for scanning QR codes from PDFs
- Update `zxing-cpp` to 3.2.2
- Add support for Python 3.15
- Update `torch` to 2.16.0, `torchvision` to 0.29.2, and `Pillow` to 13.0.0
- Convert the letter recognition model weights to the current PyTorch file format

## [0.4.0]

- Switched QR code scanning to scan full page and report orientation
- Added second attempt for QR code scanning with higher default resolution, `try_rotate=True`, and `try_downscale=True`
- Removed dependency on `scipy`
- Improved digit OCR pre-processing and performed some code cleanup

## [0.3.0]

- Adopt uv for project structure
- Update dependencies and modify supported Python versions to 3.11-3.14
