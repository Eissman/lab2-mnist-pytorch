
from pathlib import Path
import torch

# Project directories
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"
RUNS_DIR = ROOT_DIR / "runs"

# Reproducibility
SEED = 42

# Dataset settings
INPUT_SIZE = 784
NUM_CLASSES = 10
TRAIN_SIZE = 50_000
VAL_SIZE = 10_000
TEST_SIZE = 10_000

# MNIST normalization
MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)

# Neural network architecture
HIDDEN_SIZE_1 = 256
HIDDEN_SIZE_2 = 128

# Default training parameters
EPOCHS = 10
LEARNING_RATE = 0.001
BATCH_SIZE = 64
OPTIMIZER = "Adam"

# Hyperparameter search
LEARNING_RATES = [0.001, 0.01, 0.1]
BATCH_SIZES = [32, 64, 128]
OPTIMIZERS = ["Adam", "SGD"]

# Computing device
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Windows DataLoader settings
NUM_WORKERS = 0
