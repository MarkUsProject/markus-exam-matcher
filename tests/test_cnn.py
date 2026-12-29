"""Tests for the character recognition models."""

from pathlib import Path

import numpy as np
import pytest

from markus_exam_matcher._cnn import cnn


@pytest.mark.parametrize(
    "name, load_model", [("numeric", cnn.numeric_model), ("char", cnn.char_model)]
)
def test_scores_match_pytorch(name, load_model):
    """Test that each model gives the same scores as the PyTorch model it was exported from.

    cnn_scores.npz contains the processed digits from student_info_num.jpg, and the scores given
    to them by the original PyTorch models.
    """
    with np.load(Path(__file__).parent / "file_fixtures" / "cnn_scores.npz") as data:
        images, expected = list(data["images"]), data[f"{name}_scores"]

    actual = cnn._get_scores(load_model(), images)
    np.testing.assert_allclose(actual, expected, atol=1e-3)


def test_increasing_number_of_images():
    """Test that images can be read repeatedly, with a different number of images each time."""
    image = np.zeros((28, 28), dtype=np.uint8)
    for num_images in [1, 10, 20, 500]:
        assert len(cnn.get_num([image] * num_images)) == num_images


def test_no_images():
    """Test that an empty list of images gives an empty string."""
    assert cnn.get_num([]) == ""
    assert cnn.get_name([], []) == ""


def test_get_name():
    """Test that one uppercase letter is predicted for each image, with spaces inserted."""
    name = cnn.get_name([np.zeros((28, 28), dtype=np.uint8)] * 3, [2])
    assert len(name) == 4
    assert name[1] == " "
    assert name.replace(" ", "").isupper()
