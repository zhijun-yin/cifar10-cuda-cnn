"""Load the official CIFAR-10 Python batches and augment NHWC mini-batches."""
import hashlib
import pickle

import numpy as np


BATCH_CHECKSUMS = {
    "data_batch_1": "c99cafc152244af753f735de768cd75f",
    "data_batch_2": "d4bba439e000b95fd0a9bffe97cbabec",
    "data_batch_3": "54ebc095f3ab1f0389bbae665268c751",
    "data_batch_4": "634d18415352ddfa80567beed471001a",
    "data_batch_5": "482c414d41f54cd18b22e5b47cb7c3cb",
    "test_batch": "40351d587109b95175f43aff81a1287e",
}
CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")
MEAN = np.array([.4914, .4822, .4465], dtype=np.float32)
STD = np.array([.2023, .1994, .2010], dtype=np.float32)
PIXELS = np.arange(32)


def read_split(data_dir, *, train):
    root = data_dir if data_dir.name == "cifar-10-batches-py" else data_dir / "cifar-10-batches-py"
    files = [f"data_batch_{i}" for i in range(1, 6)] if train else ["test_batch"]
    images, labels = [], []
    for name in files:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"{path}: extract the official CIFAR-10 Python archive here")
        raw = path.read_bytes()
        if hashlib.md5(raw).hexdigest() != BATCH_CHECKSUMS[name]:
            raise ValueError(f"{path} does not match the official CIFAR-10 checksum")
        batch = pickle.loads(raw, encoding="bytes")
        images.append(batch[b"data"].reshape(-1, 3, 32, 32))
        labels.append(np.asarray(batch[b"labels"], dtype=np.int64))
    nhwc = np.concatenate(images).transpose(0, 2, 3, 1)
    return np.ascontiguousarray(nhwc), np.concatenate(labels)


def augmentation_choices(indices, rng, cutout):
    count = len(indices)
    y_offset, x_offset = rng.integers(0, 9, size=(2, count))
    mirrored = rng.random(count) < .5
    masked = rng.integers(0, 33 - cutout, size=(count, 2)) if cutout else np.zeros((count, 2))
    return np.column_stack((indices, y_offset, x_offset, mirrored, masked)).astype(np.float32)


def batches(images, labels, ids, batch_size, *, rng=None, cutout=0, device_images=None):
    for start in range(0, len(ids), batch_size):
        idx = ids[start:start + batch_size]
        if device_images is not None:
            yield device_images.batch(augmentation_choices(idx, rng, cutout), cutout), labels[idx]
            continue

        x = images[idx]
        if rng is not None:
            padded = np.pad(x, ((0, 0), (4, 4), (4, 4), (0, 0)), mode="reflect")
            choices = augmentation_choices(idx, rng, cutout).astype(np.int64)
            rows = choices[:, 1:2] + PIXELS
            cols = choices[:, 2:3] + np.where(choices[:, 3:4], 31 - PIXELS, PIXELS)
            x = padded[np.arange(len(idx))[:, None, None], rows[:, :, None], cols[:, None, :]]
        x = x.astype(np.float32)
        x *= np.float32(1.0 / 255)
        x -= MEAN
        x /= STD
        if rng is not None and cutout:
            for sample, (y, col) in enumerate(choices[:, 4:6]):
                x[sample, y:y + cutout, col:col + cutout] = 0
        yield x, labels[idx]
