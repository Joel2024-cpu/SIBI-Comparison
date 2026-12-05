
from pathlib import Path
from collections import Counter

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms

# =====================================
# KONFIGURASI
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

IMAGE_DIR = (
    BASE_DIR
    / "dataset"
    / "sibi_alphabet_multi_bg_no_augmentation"
    / "images"
)

CLASSES = list("ABCDEFGHIKLMNOPQRSTUVWXY")
CLASS_TO_IDX = {label: idx for idx, label in enumerate(CLASSES)}

BATCH_SIZE = 8

# =====================================
# TRANSFORMASI
# =====================================

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomAffine(
        degrees=10,
        translate=(0.05, 0.05),
        scale=(0.95, 1.05)
    ),
    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =====================================
# DATASET
# =====================================

class SIBIDataset(Dataset):

    def __init__(self, split, transform=None):
        self.folder = IMAGE_DIR / split
        self.transform = transform

        self.files = sorted([
            file for file in self.folder.iterdir()
            if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]

        label_name = path.name.split("__", 1)[1][0].upper()
        label = CLASS_TO_IDX[label_name]

        with Image.open(path) as img:
            image = img.convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


# =====================================
# UJI DATALOADER
# =====================================

if __name__ == "__main__":

    torch.set_num_threads(4)

    train_dataset = SIBIDataset(
        "train",
        transform=train_transform
    )

    val_dataset = SIBIDataset(
        "val",
        transform=eval_transform
    )

    test_dataset = SIBIDataset(
        "test",
        transform=eval_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("=" * 50)
    print("UJI DATALOADER SIBI")
    print("=" * 50)

    print("Train:", len(train_dataset))
    print("Validation:", len(val_dataset))
    print("Test:", len(test_dataset))

    images, labels = next(iter(train_loader))

    print("\nContoh batch train:")
    print("Bentuk gambar:", images.shape)
    print("Bentuk label:", labels.shape)
    print("Tipe gambar:", images.dtype)
    print("Tipe label:", labels.dtype)

    print("\nContoh label:")
    print([
        CLASSES[index]
        for index in labels.tolist()
    ])

    print("\nJumlah kelas:", len(CLASS_TO_IDX))
    print("Batch size:", BATCH_SIZE)

    print("\nSTATUS: DATALOADER BERHASIL")
