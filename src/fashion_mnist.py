
import torch

from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from src.config import (
    DATA_DIR,
    SEED,
    TRAIN_SIZE,
    VAL_SIZE,
    NUM_WORKERS,
)

FASHION_MEAN = (0.2860,)
FASHION_STD = (0.3530,)

FASHION_CLASSES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def get_fashion_dataloaders(batch_size=32):
    """Prepare FashionMNIST datasets."""

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            FASHION_MEAN,
            FASHION_STD,
        ),
    ])

    full_train_dataset = datasets.FashionMNIST(
        root=DATA_DIR,
        train=True,
        download=True,
        transform=transform,
    )

    test_dataset = datasets.FashionMNIST(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=transform,
    )

    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [TRAIN_SIZE, VAL_SIZE],
        generator=torch.Generator().manual_seed(SEED),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        generator=torch.Generator().manual_seed(SEED),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = (
        get_fashion_dataloaders()
    )

    images, labels = next(iter(train_loader))

    print("=" * 60)
    print("FASHION MNIST DATASET")
    print("=" * 60)

    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")

    print(f"Image batch shape: {images.shape}")
    print(f"Label batch shape: {labels.shape}")
    print(f"Image dtype: {images.dtype}")
    print(f"Label dtype: {labels.dtype}")

    print(f"Train batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")

    print("\nClasses:")

    for index, name in enumerate(FASHION_CLASSES):
        print(f"{index}: {name}")

    assert images.shape == (32, 1, 28, 28)
    assert labels.shape == (32,)
    assert torch.isfinite(images).all()

    print("\nFASHION MNIST DATA LOADER OK")
