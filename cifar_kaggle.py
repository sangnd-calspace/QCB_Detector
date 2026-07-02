"""
Dataset loader for the Kaggle CIFAR-10 format (train/*.png + trainLabels.csv),
since the download we have is the Kaggle competition zip, not torchvision's pickle.

Layout expected under `data_dir`:
    data_dir/train/1.png ... 50000.png
    data_dir/trainLabels.csv     ("id,label" ; label = class NAME e.g. 'frog')
"""
import csv
import os
import random

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

# standard CIFAR-10 class order (index 0..9)
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


class KaggleCIFAR10(Dataset):
    def __init__(self, root, ids, labels, transform=None, preload=True):
        self.root = root
        self.ids = ids
        self.labels = labels
        self.transform = transform
        self.data = None
        if preload:
            # read all PNGs into RAM once (~150MB) so training is GPU-bound, not disk-bound
            from tqdm import tqdm
            arr = np.empty((len(ids), 32, 32, 3), dtype=np.uint8)
            for i, id_ in enumerate(tqdm(ids, desc="preloading CIFAR into RAM", leave=False)):
                arr[i] = np.asarray(
                    Image.open(os.path.join(root, "train", f"{id_}.png")).convert("RGB"))
            self.data = arr

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        if self.data is not None:
            img = Image.fromarray(self.data[i])
        else:
            img = Image.open(os.path.join(self.root, "train", f"{self.ids[i]}.png")).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[i]


def is_available(data_dir):
    return (os.path.isfile(os.path.join(data_dir, "trainLabels.csv"))
            and os.path.isdir(os.path.join(data_dir, "train")))


def load_split(data_dir, val_frac=0.1, seed=0):
    """Return (train_ids, train_labels), (val_ids, val_labels)."""
    ids, labels = [], []
    with open(os.path.join(data_dir, "trainLabels.csv")) as f:
        reader = csv.reader(f)
        next(reader)  # header: id,label
        for row in reader:
            ids.append(row[0])
            labels.append(CLASS_TO_IDX[row[1]])
    order = list(range(len(ids)))
    random.Random(seed).shuffle(order)
    ids = [ids[i] for i in order]
    labels = [labels[i] for i in order]
    n_val = int(len(ids) * val_frac)
    return (ids[n_val:], labels[n_val:]), (ids[:n_val], labels[:n_val])
