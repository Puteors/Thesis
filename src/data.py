from torchvision import datasets, transforms
from torch.utils.data import DataLoader, DistributedSampler, Subset
import numpy as np


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(train: bool = True, img_size: int = 224):
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def make_bootstrap_indices(targets, seed: int = 0, stratified: bool = True):
    """
    Bootstrap WITH replacement.
    Return indices with length == len(targets).
    stratified=True: bootstrap theo từng lớp để không bị rớt lớp hiếm.
    """
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    n = len(targets)

    if not stratified:
        return rng.integers(0, n, size=n).tolist()

    indices = []
    classes = np.unique(targets)
    for c in classes:
        cls_idx = np.where(targets == c)[0]
        k = len(cls_idx)
        sampled = rng.choice(cls_idx, size=k, replace=True)
        indices.extend(sampled.tolist())

    rng.shuffle(indices)
    return indices


def get_loaders(
    data_dir: str,
    batch_size: int,
    distributed: bool,
    *,
    mode: str = "full",              # "full" | "bootstrap"
    bootstrap_seed: int = 0,
    stratified_bootstrap: bool = True,
    img_size: int = 224,
    num_workers: int = 8,
):
    """
    Returns:
        train_loader, val_loader, num_classes, train_sampler
    """
    if mode not in ["full", "bootstrap"]:
        raise ValueError("mode must be 'full' or 'bootstrap'")

    train_ds = datasets.ImageFolder(f"{data_dir}/train", build_transforms(True, img_size))
    val_ds = datasets.ImageFolder(f"{data_dir}/val", build_transforms(False, img_size))

    if mode == "bootstrap":
        idx = make_bootstrap_indices(
            train_ds.targets, seed=bootstrap_seed, stratified=stratified_bootstrap
        )
        train_used = Subset(train_ds, idx)
    else:
        train_used = train_ds

    train_sampler = DistributedSampler(train_used, shuffle=True) if distributed else None

    train_loader = DataLoader(
        train_used,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        drop_last=distributed,  # tránh batch lệch giữa các rank
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    return train_loader, val_loader, len(train_ds.classes), train_sampler
