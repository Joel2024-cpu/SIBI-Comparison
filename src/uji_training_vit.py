
from pathlib import Path
import time
import torch
import torch.nn as nn
import torchvision.models as models

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# Konfigurasi
torch.set_num_threads(4)

DEVICE = torch.device("cpu")
BATCH_SIZE = 4
NUM_CLASSES = 24

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_DIR = (
    BASE_DIR / "dataset"
    / "sibi_alphabet_multi_bg_no_augmentation"
    / "images"
)

CLASSES = list("ABCDEFGHIKLMNOPQRSTUVWXY")
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}

# Transformasi ViT
transform = transforms.Compose([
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

# Dataset
class SIBIDataset(Dataset):

    def __init__(self, split, transform=None):
        self.folder = IMAGE_DIR / split
        self.transform = transform

        self.files = sorted([
            p for p in self.folder.iterdir()
            if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        letter = path.name.split("__", 1)[1][0].upper()

        with Image.open(path) as img:
            image = img.convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, CLASS_TO_IDX[letter]


print("=" * 55)
print("UJI TRAINING VISION TRANSFORMER - CPU")
print("=" * 55)

dataset = SIBIDataset("train", transform)
loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

print("Jumlah data:", len(dataset))
print("Batch size:", BATCH_SIZE)

print("\nMemuat ViT pretrained...")

model = models.vit_b_16(
    weights=models.ViT_B_16_Weights.DEFAULT
)

# Ganti classification head menjadi 24 kelas
model.heads.head = nn.Linear(
    model.heads.head.in_features,
    NUM_CLASSES
)

# Bekukan backbone
for parameter in model.parameters():
    parameter.requires_grad = False

# Latih classification head saja
for parameter in model.heads.parameters():
    parameter.requires_grad = True

model = model.to(DEVICE)
model.eval()
model.heads.train()

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(
    model.heads.parameters(),
    lr=0.0001
)

images, labels = next(iter(loader))
images = images.to(DEVICE)
labels = labels.to(DEVICE)

print("\nBentuk gambar:", images.shape)
print("Bentuk label:", labels.shape)

print("\nMemulai forward dan backward pass...")

start = time.time()

optimizer.zero_grad(set_to_none=True)

outputs = model(images)
loss = criterion(outputs, labels)

loss.backward()
optimizer.step()

elapsed = time.time() - start

print("\nHASIL UJI")
print("-" * 40)
print("Output:", outputs.shape)
print("Loss:", round(loss.item(), 4))
print("Waktu training satu batch:", round(elapsed, 2), "detik")
print("Status: BERHASIL")

del model, images, labels, outputs, loss
