from pathlib import Path
from torchvision.datasets import MNIST

# Define project root directory
ROOT = Path(__file__).resolve().parents[1]

# Define raw dataset directory
DATA_DIR = ROOT / "data" / "raw"

# Create directory if it does not exist
DATA_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("MNIST DATASET DOWNLOAD")
print("=" * 60)

# Download original training dataset
print("\nDownloading training dataset...")

train_dataset = MNIST(
    root=str(DATA_DIR),
    train=True,
    download=True
)

# Download original testing dataset
print("\nDownloading testing dataset...")

test_dataset = MNIST(
    root=str(DATA_DIR),
    train=False,
    download=True
)

# Display download summary
print("\n" + "=" * 60)
print("DOWNLOAD SUMMARY")
print("=" * 60)

print(f"Training images : {len(train_dataset)}")
print(f"Testing images  : {len(test_dataset)}")
print(f"Total images    : {len(train_dataset) + len(test_dataset)}")
print(f"Saved location  : {DATA_DIR}")

print("\nMNIST dataset downloaded successfully.")
print("=" * 60)