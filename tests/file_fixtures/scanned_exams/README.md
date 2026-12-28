# Sample scanned exams

These files are copied unmodified from
[MarkUs](https://github.com/MarkUsProject/Markus/tree/master/db/data/scanned_exams).

- `midterm1-v2-test.pdf`: the original exam template, which has no QR codes.
- `midterm_scan_101.pdf`: a test paper with the pages in a mixed order, and pages 3 and 4 upside down.
- `midterm_scan_102.pdf`: a test paper where the QR code on page 2 is lightly scribbled over.
  `zxing-cpp` 3.2.2 can't read it, but some other versions (e.g., 3.1.1) can.
- `midterm_scan_103.pdf`: a test paper where the QR code on page 1 is scribbled out and can't be read.
- `test-auto-parse-scan-success.pdf`: a test paper scanned on a different scanner.
