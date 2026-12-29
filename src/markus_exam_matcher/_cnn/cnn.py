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

import os.path

import cv2
import numpy as np

# Mean and standard deviation of the MNIST dataset, used to normalize images
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def numeric_model() -> cv2.dnn.Net:
    """
    Load a trained CNN for predicting numbers. CNN was trained on
    the MNIST dataset.
    :return: CNN model for predicting numbers.
    """
    return _load_model("mnist_cnn.onnx")


def char_model() -> cv2.dnn.Net:
    """
    Load a trained CNN for predicting letters. CNN was trained on
    the EMNIST dataset.
    :return: CNN model for predicting letters.
    """
    return _load_model("emnist_cnn.onnx")


def _load_model(filename: str) -> cv2.dnn.Net:
    """
    Load a trained CNN from an ONNX file in this directory.
    """
    return cv2.dnn.readNetFromONNX(os.path.join(os.path.dirname(__file__), filename))


def _get_scores(model: cv2.dnn.Net, imgs: list[np.ndarray]) -> np.ndarray:
    """
    Return the score given by model to each class, with one row for each image.

    Only call this once for each loaded model: OpenCV 5.1 can crash when a model is
    run on a larger batch of images than before.

    :param model: Trained CNN.
    :param imgs: 28x28 grayscale images (dtype uint8).
    """
    # Scale pixels to [0, 1], then normalize to match the training data
    batch = np.stack(imgs)[:, np.newaxis].astype(np.float32) / 255
    batch = (batch - MNIST_MEAN) / MNIST_STD

    model.setInput(batch)
    return model.forward()


def _predict(model: cv2.dnn.Net, imgs: list[np.ndarray]) -> list[int]:
    """
    Return the class predicted by model for each image, preserving order.

    :param model: Trained CNN.
    :param imgs: 28x28 grayscale images (dtype uint8).
    """
    if not imgs:
        return []

    return _get_scores(model, imgs).argmax(axis=1).tolist()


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
