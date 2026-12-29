from pathlib import Path

import cv2
import numpy as np
import pytest

from markus_exam_matcher.core.char_types import CharType
from markus_exam_matcher.image_processing import read_chars


def test_read_char_example():
    """Test read_chars on example student_info_num.jpg."""
    input_file = Path(__file__).parent / "file_fixtures" / "student_info_num.jpg"
    actual = read_chars.run(input_file, char_type=CharType.DIGIT)
    expected = "0001250981"
    assert actual == expected


@pytest.mark.parametrize("num_copies", [1, 2, 3])
def test_read_char_preserves_order(tmp_path, num_copies):
    """Test that digits are read in left-to-right order, including when there are more than 10."""
    input_file = Path(__file__).parent / "file_fixtures" / "student_info_num.jpg"
    image = cv2.imread(str(input_file))
    wide_file = tmp_path / "wide.png"
    cv2.imwrite(str(wide_file), np.hstack([image] * num_copies))

    actual = read_chars.run(str(wide_file), char_type=CharType.DIGIT)
    assert actual == "0001250981" * num_copies
