"""Compare the CPU and CUDA augmentation paths on identical training epochs."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from backend import cuda
from data import MEAN, STD, read_split
from model import AdamW, Classifier
from train import train_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.batch_size < 1 or args.repeats < 1:
        parser.error("batch size and repeats must be positive")

    images, labels = read_split(args.data_dir, train=True)
    rng = np.random.default_rng(42)
    train_ids = rng.permutation(len(labels))[5000:]
    initial = Classifier(42)
    initial.fit_whitening(images, train_ids)

    cuda.synchronize()
    started = perf_counter()
    device_images = cuda.CifarImages(images, MEAN, STD)
    cuda.synchronize()
    upload_seconds = perf_counter() - started
    modes = {"cpu": None, "cuda": device_images}

    def run(mode, order, seed):
        model = Classifier(42)
        model.track_average(initial, 0.)
        optimizer = AdamW(model.parameters.values())
        loss, seconds = train_epoch(
            model, optimizer, images, labels, order, args.batch_size,
            rng=np.random.default_rng(seed), cutout=8, smoothing=.05, lr=.0006,
            device_images=modes[mode])
        return {"train_loss": loss, "seconds": seconds}

    for mode in modes:
        run(mode, train_ids[:2048], 100)
    timings = []
    for i in range(args.repeats):
        order = rng.permutation(train_ids)
        sequence = ("cpu", "cuda") if i % 2 == 0 else ("cuda", "cpu")
        timings.append({mode: run(mode, order, 100 + i) for mode in sequence})

    medians = {mode: median(row[mode]["seconds"] for row in timings) for mode in modes}
    result = dict(batch_size=args.batch_size, training_count=len(train_ids), warmup_count=2048,
                  gpu=cuda.device_name(), input_bytes=images.nbytes,
                  upload_seconds=upload_seconds, runs=timings, median_seconds=medians,
                  examples_per_second={mode: len(train_ids) / time for mode, time in medians.items()},
                  max_loss_difference=max(abs(r["cpu"]["train_loss"] - r["cuda"]["train_loss"])
                                          for r in timings))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
