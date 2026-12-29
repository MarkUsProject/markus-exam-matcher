"""
MarkUs Exam Matcher: CNN

Information
===============================
This module defines the structures and functions required
to run a CNN on a series of input images to predict the
characters written in the images. It is trained on the
MNIST dataset for numbers, and the EMNIST dataset for
letters.
"""

from __future__ import print_function

import os.path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Mean and standard deviation of the MNIST dataset, used to normalize images
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


class Net(nn.Module):
    """
    Neural network architecture for reading handwritten characters.
    """

    def __init__(self, num_output):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 20, 5, 1)
        self.conv2 = nn.Conv2d(20, 50, 5, 1)
        self.fc1 = nn.Linear(4 * 4 * 50, 500)
        self.fc2 = nn.Linear(500, num_output)

    def forward(self, x):
        """
        Perform a forward pass.
        """
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2, 2)
        x = x.view(-1, 4 * 4 * 50)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)


def numeric_model():
    """
    Load a trained CNN for predicting numbers. CNN was trained on
    the MNIST dataset.
    :return: CNN model for predicting numbers.
    """
    model = Net(10)
    model.load_state_dict(
        torch.load(os.path.join(os.path.dirname(__file__), "model_numeric_epoch_24.pth"))
    )
    return model


def char_model():
    """
    Load a trained CNN for predicting letters. CNN was trained on
    the EMNIST dataset.
    :return: CNN model for predicting letters.
    """
    model = Net(26)
    model.load_state_dict(torch.load(os.path.join(os.path.dirname(__file__), "emnist_cnn.pt")))
    return model


def _predict(model: Net, imgs: list[np.ndarray]) -> list[int]:
    """
    Return the class predicted by model for each image, preserving order.

    :param model: Trained CNN.
    :param imgs: 28x28 grayscale images (dtype uint8).
    """
    if not imgs:
        return []

    # Scale pixels to [0, 1], then normalize to match the training data
    batch = torch.from_numpy(np.stack(imgs)).unsqueeze(1).float() / 255
    batch = (batch - MNIST_MEAN) / MNIST_STD

    with torch.no_grad():
        return model(batch).argmax(dim=1).tolist()


def get_num(imgs: list[np.ndarray]) -> str:
    """
    Predict the digits in a series of images. The images should
    contain only digits.

    :param imgs: 28x28 grayscale images (dtype uint8).
    :return: String representing the prediction of the
    digits in the images, preserving order.
    """
    return "".join(str(pred) for pred in _predict(numeric_model(), imgs))


def get_name(imgs: list[np.ndarray], spaces: list[int]) -> str:
    """
    Predict the letters in a series of images. The images should
    contain only letters.

    :param imgs: 28x28 grayscale images (dtype uint8).
    :param spaces: List of indices specifying where spaces
                   should go in the output string.
    :return: String representing the prediction of the
    letters in the images, preserving order.
    """
    out = "".join(chr(pred + 97) for pred in _predict(char_model(), imgs))
    return _insert_spaces(out, spaces).upper()


def _insert_spaces(out, spaces):
    """
    Insert spaces into the string specified by out.

    :param out: String to insert spaces into.
    :param spaces: List of indices specifying where spaces
                   should go in the output string.
    :return: out with spaces added to it, removing any trailing
             spaces.
    """
    for s in spaces:
        out = out[: s - 1] + " " + out[s - 1 :]
    return out.strip()
