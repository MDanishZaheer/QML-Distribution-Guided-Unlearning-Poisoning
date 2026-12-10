"""Checksum-verified Fashion-MNIST IDX files, without TensorFlow or torchvision.

URLs and SHA-256 values follow the official Keras Fashion-MNIST loader:
https://github.com/keras-team/keras/blob/master/keras/src/datasets/fashion_mnist.py
Class names: https://github.com/zalandoresearch/fashion-mnist#labels
"""

import gzip
from pathlib import Path
import struct
import urllib.request

import numpy as np

from src.data.dataset import ImageDataset, _file_sha256


# Tuple order defines the internal 0/1/2 labels used by the existing VQC.
SOURCE_CLASSES = (0, 1, 6)
CLASS_NAMES = ("T-shirt/top", "Trouser", "Shirt")
BASE_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
FILE_SHA256 = {
    "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
}


def download_fashion_mnist(raw_dir, *, include_test=False):
    """Fetch missing files explicitly; existing corrupt files stop execution."""
    directory = Path(raw_dir) / "fashion_mnist"
    directory.mkdir(parents=True, exist_ok=True)
    for name, checksum in FILE_SHA256.items():
        if name.startswith("t10k") and not include_test:
            continue
        destination = directory / name
        if destination.exists():
            if _file_sha256(destination) != checksum:
                raise ValueError(f"Fashion-MNIST checksum mismatch: {destination}")
            continue
        temporary = destination.with_suffix(".gz.part")
        try:
            print(f"Downloading Fashion-MNIST: {name}", flush=True)
            with urllib.request.urlopen(BASE_URL + name, timeout=60) as response, temporary.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            if _file_sha256(temporary) != checksum:
                raise ValueError(f"Downloaded Fashion-MNIST failed SHA-256: {name}")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    return directory


def _read_pool(directory, split, source_classes):
    prefix, expected_count = ("train", 60000) if split == "train" else ("t10k", 10000)
    image_path = directory / f"{prefix}-images-idx3-ubyte.gz"
    label_path = directory / f"{prefix}-labels-idx1-ubyte.gz"
    for path in (image_path, label_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing Fashion-MNIST file: {path}. Enable the download flag.")
        if _file_sha256(path) != FILE_SHA256[path.name]:
            raise ValueError(f"Fashion-MNIST checksum mismatch: {path}")
    # Decode uint8 arrays, keeping the full pool out of float64/PCA memory.
    with gzip.open(label_path, "rb") as stream:
        header = stream.read(8)
        if len(header) != 8 or struct.unpack(">II", header) != (2049, expected_count):
            raise ValueError("Invalid Fashion-MNIST label IDX header.")
        labels = np.frombuffer(stream.read(), dtype=np.uint8)
    with gzip.open(image_path, "rb") as stream:
        header = stream.read(16)
        if len(header) != 16 or struct.unpack(">IIII", header) != (2051, expected_count, 28, 28):
            raise ValueError("Invalid Fashion-MNIST image IDX header.")
        images = np.frombuffer(stream.read(), dtype=np.uint8)
    if len(labels) != expected_count or images.size != expected_count * 784 or (labels > 9).any():
        raise ValueError("Invalid Fashion-MNIST IDX payload length or labels.")
    lookup = np.full(10, -1, dtype=np.int64)
    lookup[list(source_classes)] = np.arange(3)
    selected = np.flatnonzero(lookup[labels] >= 0)
    ids = np.array([f"fashion_mnist_{split}_{index:05d}" for index in selected])
    return ImageDataset(images.reshape(-1, 28, 28)[selected], lookup[labels[selected]], ids)


def load_fashion_mnist(raw_dir, *, download=False, include_test=False, source_classes=SOURCE_CLASSES):
    """CV uses the official training pool only; the official test pool is optional."""
    source_classes = tuple(source_classes)
    if len(source_classes) != 3 or len(set(source_classes)) != 3 or any(
            not isinstance(value, (int, np.integer)) or not 0 <= value <= 9 for value in source_classes):
        raise ValueError("Choose exactly three distinct original Fashion-MNIST class IDs.")
    directory = Path(raw_dir) / "fashion_mnist"
    if download:
        directory = download_fashion_mnist(raw_dir, include_test=include_test)
    training = _read_pool(directory, "train", source_classes)
    return training, _read_pool(directory, "test", source_classes) if include_test else None
