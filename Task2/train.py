"""Train or evaluate the standalone CUDA classifier on CIFAR-10."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from autodiff import cross_entropy, loss_terms
from backend import cuda
from data import CLASSES, MEAN, STD, batches, read_split
from model import AdamW, Classifier


def prediction_views(model, x, views):
    original = model(x).data
    if views == 1:
        return original, original
    logits = 0.5 * (original + model(x[:, :, ::-1, :]).data)
    if views == 6:
        padding = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="reflect")
        logits *= .5
        for crop in (padding[:, :-2, :-2, :], padding[:, 2:, 2:, :]):
            logits += .125 * (model(crop).data + model(crop[:, :, ::-1, :]).data)
    return original, logits


def evaluate(model, images, labels, ids, batch_size, views=2):
    loss = 0.0
    single_hits = 0
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    for x, y in batches(images, labels, ids, batch_size):
        original, logits = prediction_views(model, x, views)
        single_hits += int(np.count_nonzero(original.argmax(axis=1) == y))
        losses, _, _ = loss_terms(logits, y, smoothing=0)
        loss += float(losses.sum())
        np.add.at(confusion, (y, logits.argmax(axis=1)), 1)
    return {
        "loss": loss / len(ids),
        "accuracy": int(confusion.trace()) / len(ids),
        "single_view_accuracy": single_hits / len(ids),
        "class_correct": confusion.diagonal().tolist(),
        "class_total": confusion.sum(axis=1).tolist(),
        "confusion": confusion.tolist(),
    }


def test_model(model, data_dir, batch_size, views):
    images, labels = read_split(data_dir, train=False)
    return evaluate(model, images, labels, np.arange(len(labels)), batch_size, views)


def train_epoch(model, optimizer, images, labels, order, batch_size, *, rng,
                cutout, smoothing, lr, device_images=None, average=None, ema_decay=0.):
    cuda.synchronize()
    started = perf_counter()
    loss_sum = 0.0
    steps = batches(images, labels, order, batch_size, rng=rng, cutout=cutout,
                    device_images=device_images)
    for x, y in steps:
        logits = model(x, record=True)
        loss = cross_entropy(logits, y, smoothing=smoothing)
        loss.backward()
        optimizer.step(lr)
        if average is not None and optimizer.steps % 16 == 0:
            average.track_average(model, ema_decay)
        loss_sum += float(loss.data) * len(y)
    cuda.synchronize()
    return loss_sum / len(order), perf_counter() - started


def train(args, model):
    rng = np.random.default_rng(args.seed + (2 if args.init is not None else 1))
    images, labels = read_split(args.data_dir, train=True)
    ids = np.random.default_rng(args.seed).permutation(len(labels))
    val_ids, train_ids = ids[:5000], ids[5000:]
    if args.all_training_data:
        val_ids, train_ids = ids[:0], ids
    if args.init is None:
        model.fit_whitening(images, train_ids)
    else:
        model.load(args.init)
    evaluation_model = model
    if args.ema_decay:
        evaluation_model = Classifier(args.seed)
        evaluation_model.track_average(model, 0.0)
    optimizer = AdamW(model.parameters.values(), weight_decay=args.weight_decay)
    device_images = None if args.cpu_preprocessing else cuda.CifarImages(images, MEAN, STD)
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "best_model.npz"
    history = []
    best_accuracy = -1.0
    best_epoch = 0
    min_lr = args.lr * .05
    warmup = min(2, args.epochs - 1)
    for epoch in range(1, args.epochs + 1):
        if epoch <= warmup:
            lr = args.lr * epoch / (warmup + 1)
        else:
            phase = (epoch - warmup - 1) / max(1, args.epochs - warmup - 1)
            lr = min_lr + (args.lr - min_lr) * .5 * (1 + math.cos(math.pi * phase))
        order = rng.permutation(train_ids)
        train_loss, seconds = train_epoch(
            model, optimizer, images, labels, order, args.batch_size, rng=rng,
            cutout=args.cutout, smoothing=args.smoothing, lr=lr, device_images=device_images,
            average=evaluation_model if args.ema_decay else None, ema_decay=args.ema_decay)
        row = dict(epoch=epoch, lr=lr, train_loss=train_loss, train_seconds=seconds)
        status = f"{epoch:02d}  train_loss={row['train_loss']:.4f}  train={seconds:.2f}s"
        if len(val_ids):
            val = evaluate(evaluation_model, images, labels, val_ids, args.batch_size)
            row.update(val_loss=val["loss"], val_accuracy=val["accuracy"])
            if val["accuracy"] > best_accuracy:
                best_accuracy, best_epoch = val["accuracy"], epoch
                evaluation_model.save(checkpoint)
            status += f"  val={val['accuracy']:.2%}"
        elif epoch == args.epochs:
            best_epoch = epoch
            evaluation_model.save(checkpoint)
        history.append(row)
        print(status, flush=True)
        (args.out / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    settings = dict(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
                    smoothing=args.smoothing, cutout=args.cutout, weight_decay=args.weight_decay,
                    training_count=len(train_ids), validation_count=len(val_ids),
                    warmup_epochs=warmup, mirror_averaging=True, ema_decay=args.ema_decay,
                    preprocessing="cpu" if args.cpu_preprocessing else "cuda",
                    init_checkpoint=str(args.init) if args.init is not None else None)
    result = dict(settings=settings, history=history, best_epoch=best_epoch,
                  parameters=model.parameter_count(),
                  classes=CLASSES, gpu=cuda.device_name(), numpy=np.__version__)
    if not args.skip_test:
        model.load(checkpoint)
        result["test"] = test_model(model, args.data_dir, args.batch_size, args.views)
        settings["test_count"] = sum(result["test"]["class_total"])
        settings["test_views"] = args.views
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if len(val_ids):
        print(f"Best epoch: {best_epoch}  Validation accuracy: {best_accuracy:.2%}", flush=True)
    if "test" in result:
        print(f"Test accuracy: {result['test']['accuracy']:.2%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=.0018)
    parser.add_argument("--weight-decay", type=float, default=.02)
    parser.add_argument("--smoothing", type=float, default=.05)
    parser.add_argument("--cutout", type=int, default=8)
    parser.add_argument("--evaluate", type=Path, metavar="CHECKPOINT")
    parser.add_argument("--init", type=Path, metavar="CHECKPOINT", help="Start from saved weights")
    parser.add_argument("--ema-decay", type=float, default=0.,
                        help="Average parameters and running statistics every 16 steps")
    parser.add_argument("--views", type=int, choices=(1, 2, 6), default=6,
                        help="Evaluate original images, mirror pairs, or six translated/mirrored views")
    parser.add_argument("--all-training-data", action="store_true",
                        help="Use all 50,000 official training images and save the last epoch")
    parser.add_argument("--cpu-preprocessing", action="store_true",
                        help="Run the NumPy reference augmentation on the host")
    parser.add_argument("--skip-test", action="store_true", help="Train and validate only")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.lr <= 0 or args.weight_decay < 0:
        parser.error("epochs, batch size and lr must be positive, and weight decay nonnegative")
    if not 0 <= args.smoothing < 1 or not 0 <= args.cutout <= 32:
        parser.error("smoothing must be in [0, 1), and cutout in [0, 32]")
    if not 0 <= args.ema_decay < 1:
        parser.error("ema decay must be in [0, 1)")
    model = Classifier(args.seed)
    if args.evaluate is not None:
        model.load(args.evaluate)
        print(json.dumps(test_model(model, args.data_dir, args.batch_size, args.views), indent=2))
    else:
        print(f"Device: {cuda.device_name()}", flush=True)
        train(args, model)


if __name__ == "__main__":
    main()
