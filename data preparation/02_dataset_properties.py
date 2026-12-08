
from pathlib import Path
import torch
from torchvision.datasets import MNIST

# Define project root directory
ROOT = Path(__file__).resolve().parents[1]

# Define dataset directory
DATA_DIR = ROOT / "data" / "raw"

# Load existing datasets
train_dataset = MNIST(
    root=str(DATA_DIR),
    train=True,
    download=False
)

test_dataset = MNIST(
    root=str(DATA_DIR),
    train=False,
    download=False
)

# Function to inspect dataset properties
def inspect_dataset(dataset, name):

    images = dataset.data
    labels = dataset.targets

    num_samples, height, width = images.shape

    image_memory = (
        images.numel() * images.element_size()
    ) / (1024 ** 2)

    label_memory = (
        labels.numel() * labels.element_size()
    ) / (1024 ** 2)

    print("\n" + "=" * 60)
    print(f"{name} DATASET PROPERTIES")
    print("=" * 60)

    print(f"Number of samples   : {num_samples}")
    print(f"Image tensor shape  : {tuple(images.shape)}")
    print(f"Image height        : {height}")
    print(f"Image width         : {width}")
    print(f"Number of channels  : 1 (Grayscale)")
    print(f"Features per image  : {height * width}")

    print(f"Image data type     : {images.dtype}")
    print(f"Minimum pixel value : {images.min().item()}")
    print(f"Maximum pixel value : {images.max().item()}")

    print(f"Label tensor shape  : {tuple(labels.shape)}")
    print(f"Label data type     : {labels.dtype}")
    print(f"Unique labels       : {torch.unique(labels).tolist()}")
    print(f"Number of classes   : {torch.unique(labels).numel()}")

    print(f"Image memory        : {image_memory:.3f} MiB")
    print(f"Label memory        : {label_memory:.3f} MiB")
    print(f"Total tensor memory : {image_memory + label_memory:.3f} MiB")


# Inspect original training dataset
inspect_dataset(train_dataset, "TRAINING")

# Inspect original testing dataset
inspect_dataset(test_dataset, "TESTING")

print("\n" + "=" * 60)
print("DATASET INSPECTION COMPLETED")
print("=" * 60)
