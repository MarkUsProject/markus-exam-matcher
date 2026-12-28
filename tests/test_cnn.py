"""Tests for the character recognition models."""

import pytest
import torch

from markus_exam_matcher._cnn import cnn


@pytest.mark.parametrize("load_model, num_classes", [(cnn.numeric_model, 10), (cnn.char_model, 26)])
def test_load_model(load_model, num_classes):
    """Test that the saved weights for each model can be loaded and used."""
    output = load_model()(torch.zeros(1, 1, 28, 28))
    assert output.shape == (1, num_classes)
