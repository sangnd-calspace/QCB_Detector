"""
Train a CLEAN ResNet18 on CIFAR-10 — the negative class for the QCB detector.

Uses EFRAP's exact architecture (efrap/ours/main/setting/model/resnet.py) so the clean
model is directly comparable to the poisoned checkpoints. Saves as {'net': state_dict}
to match the pq_cifar_ckpt.pth format.

Runs on the local Quadro P1000 (4GB) with batch 128 (fits easily). ~50 epochs.

Usage:
    python train_clean.py --epochs 50 --seed 0 --out ../checkpoints/clean
    # train a few seeds for FPR later:
    python train_clean.py --epochs 50 --seed 1 --out ../checkpoints/clean
"""
import argparse
import os
import sys

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as T

# import the SAME ResNet18 the poisoned checkpoints use
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "..", "efrap", "ours", "main", "setting", "model")
sys.path.insert(0, MODEL_DIR)
from resnet import ResNet18  # noqa: E402


def get_loaders(data_dir, batch=128, workers=4):
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    test_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    import cifar_kaggle
    if cifar_kaggle.is_available(data_dir):
        # Kaggle format (train/*.png + trainLabels.csv): split 90/10 as train/val
        print("using Kaggle CIFAR-10 (train/*.png). No official labeled test set -> 10% held out as val.")
        (tr_ids, tr_lab), (va_ids, va_lab) = cifar_kaggle.load_split(data_dir, val_frac=0.1, seed=0)
        tr = cifar_kaggle.KaggleCIFAR10(data_dir, tr_ids, tr_lab, transform=train_tf, preload=True)
        te = cifar_kaggle.KaggleCIFAR10(data_dir, va_ids, va_lab, transform=test_tf, preload=True)
        workers = 0   # data already in RAM; workers would just re-pickle the array on Windows
    else:
        print("using torchvision CIFAR-10 (pickle).")
        tr = torchvision.datasets.CIFAR10(data_dir, train=True, download=True, transform=train_tf)
        te = torchvision.datasets.CIFAR10(data_dir, train=False, download=True, transform=test_tf)

    return (
        torch.utils.data.DataLoader(tr, batch_size=batch, shuffle=True, num_workers=workers, pin_memory=True),
        torch.utils.data.DataLoader(te, batch_size=256, shuffle=False, num_workers=workers, pin_memory=True),
    )


@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        out = model(x.to(device))
        correct += (out.argmax(1).cpu() == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--data", default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "checkpoints", "clean"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    print(f"device={device} seed={args.seed} epochs={args.epochs}")

    train_loader, test_loader = get_loaders(args.data, args.batch)
    model = ResNet18(num_classes=10, dataset="cifar10").to(device)

    opt = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss()

    from tqdm import tqdm
    best = 0.0
    for ep in range(args.epochs):
        model.train()
        for x, y in tqdm(train_loader, desc=f"epoch {ep+1}/{args.epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
        sched.step()
        acc = accuracy(model, test_loader, device)
        best = max(best, acc)
        print(f"epoch {ep+1:>3}/{args.epochs}  test_acc={acc:.2f}%  (best {best:.2f})")

    out_path = os.path.join(args.out, f"resnet18_cifar10_clean{args.seed}.pth")
    torch.save({"net": model.state_dict(), "acc": best}, out_path)
    print(f"\nsaved clean model -> {out_path}  (best acc {best:.2f}%)")


if __name__ == "__main__":
    main()
