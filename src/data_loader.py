
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from src.config import (
    DATA_DIR,
    SEED,
    TRAIN_SIZE,
    VAL_SIZE,
    MNIST_MEAN,
    MNIST_STD,
    BATCH_SIZE,
    NUM_WORKERS,
)


def get_dataloaders(batch_size=BATCH_SIZE):
    """Load and prepare MNIST datasets."""

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MNIST_MEAN, MNIST_STD),
    ])

    full_train_dataset = datasets.MNIST(
        root=DATA_DIR,
        train=True,
        download=True,
        transform=transform,
    )

    test_dataset = datasets.MNIST(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=transform,
    )

    generator = torch.Generator().manual_seed(SEED)

    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [TRAIN_SIZE, VAL_SIZE],
        generator=generator,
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
    train_loader, val_loader, test_loader = get_dataloaders()

    images, labels = next(iter(train_loader))

    print("Train samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))
    print("Test samples:", len(test_loader.dataset))

    print("Batch size:", train_loader.batch_size)
    print("Images shape:", images.shape)
    print("Labels shape:", labels.shape)

    print("Images dtype:", images.dtype)
    print("Labels dtype:", labels.dtype)

    print("Train batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Test batches:", len(test_loader))

    print("DATA LOADER OK")
