"""HW1 LeNet baseline with a separate validation split."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torchvision.datasets import CIFAR10


class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)
        self.relu = nn.ReLU()

    def forward(self, images):
        x = self.pool(self.relu(self.conv1(images)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.relu(self.fc1(x.flatten(1)))
        x = self.relu(self.fc2(x))
        return self.fc3(x)


class BatchImages:
    """Vectorize HW1's zero padding, random crop and horizontal flip."""
    def __init__(self, data, device):
        self.device = device
        self.data = torch.as_tensor(data, device=device)
        self.coords = torch.arange(32, device=device)
        self.mean = torch.tensor([.4914, .4822, .4465], device=device)
        self.std = torch.tensor([.2023, .1994, .2010], device=device)

    def batch(self, ids, augment=False):
        ids = torch.as_tensor(ids, device=self.device)
        x = self.data[ids]
        if augment:
            n = len(ids)
            x = nn.functional.pad(x, (0, 0, 4, 4, 4, 4))
            offsets = torch.randint(9, (2, n, 1), device=self.device)
            flip = torch.rand(n, 1, device=self.device) < .5
            rows = offsets[0] + self.coords
            cols = offsets[1] + torch.where(flip, 31 - self.coords, self.coords)
            x = x[torch.arange(n, device=self.device)[:, None, None],
                  rows[:, :, None], cols[:, None, :]]
        x = (x.float() / 255.0 - self.mean) / self.std
        return x.permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def evaluate(model, images, labels, ids, criterion, batch_size):
    model.eval()
    correct = torch.zeros(10, dtype=torch.long, device=labels.device)
    totals = torch.zeros_like(correct)
    loss = torch.zeros((), device=labels.device)
    for start in range(0, len(ids), batch_size):
        batch_ids = ids[start:start + batch_size]
        y = labels[batch_ids]
        output = model(images.batch(batch_ids))
        hits = output.argmax(dim=1) == y
        counts = nn.functional.one_hot(y, num_classes=10)
        totals += counts.sum(dim=0)
        correct += (counts * hits[:, None]).sum(dim=0)
        loss += criterion(output, y) * len(y)
    return {
        "loss": float(loss) / len(ids),
        "accuracy": int(correct.sum()) / len(ids),
        "class_correct": correct.tolist(),
        "class_total": totals.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=.1)
    parser.add_argument("--momentum", type=float, default=.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.lr <= 0 or not 0 <= args.momentum < 1:
        parser.error("epochs, batch size and lr must be positive, and momentum in [0, 1)")
    if not torch.cuda.is_available():
        raise RuntimeError("Install a CUDA-enabled PyTorch and check the NVIDIA driver.")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    train_set = CIFAR10(args.data_dir, train=True, download=args.download)
    images = BatchImages(train_set.data, device)
    labels = torch.tensor(train_set.targets, device=device)
    ids = np.random.default_rng(args.seed).permutation(len(train_set))
    val_ids, train_ids = ids[:5000], ids[5000:]
    shuffle = np.random.default_rng(args.seed + 1)

    model = LeNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                                weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    args.out.mkdir(parents=True, exist_ok=True)
    history = []
    best_accuracy = -1.0
    best_epoch = 0
    checkpoint = args.out / "best_model.pth"
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = shuffle.permutation(train_ids)
        loss_sum = torch.zeros((), device=device)
        lr = optimizer.param_groups[0]["lr"]
        torch.cuda.synchronize()
        started = perf_counter()
        for start in range(0, len(order), args.batch_size):
            batch_ids = order[start:start + args.batch_size]
            x = images.batch(batch_ids, augment=True)
            y = labels[batch_ids]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(y)
        torch.cuda.synchronize()
        seconds = perf_counter() - started
        scheduler.step()

        val = evaluate(model, images, labels, val_ids, criterion, args.batch_size)
        row = dict(epoch=epoch, lr=lr, train_loss=float(loss_sum) / len(train_ids),
                   val_loss=val["loss"], val_accuracy=val["accuracy"], train_seconds=seconds)
        history.append(row)
        if val["accuracy"] > best_accuracy:
            best_accuracy, best_epoch = val["accuracy"], epoch
            torch.save(model.state_dict(), checkpoint)
        print(f"{epoch:02d}  train_loss={row['train_loss']:.4f}  "
              f"val={val['accuracy']:.2%}  "
              f"train={seconds:.2f}s", flush=True)

    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    test_set = CIFAR10(args.data_dir, train=False, download=args.download)
    test_ids = np.arange(len(test_set))
    test = evaluate(model, BatchImages(test_set.data, device),
                    torch.tensor(test_set.targets, device=device), test_ids, criterion, args.batch_size)
    settings = dict(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                    momentum=args.momentum, seed=args.seed, training_count=len(train_ids),
                    validation_count=len(val_ids), test_count=len(test_set))
    result = dict(settings=settings, history=history, best_epoch=best_epoch, test=test,
                  parameters=sum(p.numel() for p in model.parameters()), classes=test_set.classes,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda)
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Best epoch: {best_epoch}  Test accuracy: {test['accuracy']:.2%}", flush=True)


if __name__ == "__main__":
    main()
