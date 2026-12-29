"""Tests for the character recognition models."""

import numpy as np
import pytest
import torch

from markus_exam_matcher._cnn import cnn


@pytest.mark.parametrize("load_model, num_classes", [(cnn.numeric_model, 10), (cnn.char_model, 26)])
def test_load_model(load_model, num_classes):
    """Test that the saved weights for each model can be loaded and used."""
    output = load_model()(torch.zeros(1, 1, 28, 28))
    assert output.shape == (1, num_classes)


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
