"""PneumoniaMNIST loader (MedMNIST v2). 28x28 grayscale pediatric chest X-rays,
labels: 0 = normal, 1 = pneumonia. Splits: 4,708 train / 524 val / 624 test."""
from __future__ import annotations

import torch
from torch.utils.data import ConcatDataset


class _Fake(torch.utils.data.Dataset):
    """Random blobs, used only when GENSTUDIO_FAKE_DATA=1 (CI smoke runs of the training scripts)."""

    def __init__(self, n: int, seed: int):
        g = torch.Generator().manual_seed(seed)
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, 28), torch.linspace(-1, 1, 28), indexing="ij")
        c = torch.rand(n, 2, generator=g) * 0.6 - 0.3
        self.x = torch.exp(-((xx - c[:, :1, None]) ** 2 + (yy - c[:, 1:, None]) ** 2) * 4)[:, None].float()

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], torch.tensor([0])


def get_datasets(root: str = "./data", size: int = 28):
    import os

    if os.getenv("GENSTUDIO_FAKE_DATA") == "1":
        return _Fake(512, 0), _Fake(128, 1), _Fake(128, 2)
    root = os.path.abspath(root)
    os.makedirs(root, exist_ok=True)  # medmnist refuses to create a missing root folder
    from medmnist import PneumoniaMNIST
    from torchvision import transforms

    tf = transforms.ToTensor()  # [0,1], shape (1,28,28)
    kw = dict(root=root, download=True, transform=tf)
    if size != 28:  # MedMNIST+ (v3) also ships 64/128/224; 28 is the default everywhere
        kw["size"] = size
    return (PneumoniaMNIST(split="train", **kw), PneumoniaMNIST(split="val", **kw), PneumoniaMNIST(split="test", **kw))


class TensorLoader:
    """Whole dataset held as one tensor (on the GPU if available) and batched by indexing.

    PneumoniaMNIST is tiny (4,708 x 28 x 28 floats = 15 MB), so this replaces
    torch DataLoader workers entirely. On Windows, DataLoader workers are re-spawned
    every epoch, which made training several times slower than the GPU itself."""

    def __init__(self, x, y, batch_size, shuffle=False, drop_last=False, seed=0, device=None):
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.x, self.y = x.to(dev), y.to(dev)
        self.bs, self.shuffle, self.drop_last = batch_size, shuffle, drop_last
        self.g = torch.Generator(device="cpu").manual_seed(seed)

    def __len__(self):
        n = len(self.x)
        return n // self.bs if self.drop_last else -(-n // self.bs)

    def __iter__(self):
        n = len(self.x)
        idx = torch.randperm(n, generator=self.g) if self.shuffle else torch.arange(n)
        idx = idx.to(self.x.device)
        for i in range(len(self)):
            j = idx[i * self.bs:(i + 1) * self.bs]
            yield self.x[j], self.y[j]


def _stack(ds):
    xs, ys = zip(*(ds[i] for i in range(len(ds))))
    return torch.stack(xs), torch.as_tensor([int(torch.as_tensor(v).reshape(-1)[0]) for v in ys])


def get_loaders(batch_size: int = 128, root: str = "./data", num_workers: int = 0, seed: int = 0):
    """Returns (train, val, test) loaders. `num_workers` is kept for API compatibility and ignored."""
    train, val, test = get_datasets(root)
    (xt, yt), (xv, yv), (xs, ys) = _stack(train), _stack(val), _stack(test)
    return (
        TensorLoader(xt, yt, batch_size, shuffle=True, drop_last=True, seed=seed),
        TensorLoader(xv, yv, batch_size),
        TensorLoader(xs, ys, batch_size),
    )


def images_only(ds) -> torch.Tensor:
    """Stack a dataset into an (N,1,28,28) tensor in [0,1]."""
    return torch.stack([ds[i][0] for i in range(len(ds))])


def train_plus_val(root: str = "./data"):
    train, val, _ = get_datasets(root)
    return ConcatDataset([train, val])
