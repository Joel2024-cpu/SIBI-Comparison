
from pathlib import Path
import torch
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import gc

# =====================================
# KONFIGURASI
# =====================================

torch.set_num_threads(4)

BATCH_SIZE = 4
DEVICE = torch.device("cpu")

BASE_DIR = Path(__file__).resolve().parent.parent

IMAGE_DIR = (
    BASE_DIR / "dataset"
    / "sibi_alphabet_multi_bg_no_augmentation"
    / "images"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "features"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = list("ABCDEFGHIKLMNOPQRSTUVWXY")
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}

# =====================================
# TRANSFORMASI INCEPTIONV3
# =====================================

weights = models.Inception_V3_Weights.DEFAULT
transform = weights.transforms()

# =====================================
# DATASET
# =====================================

class SIBIDataset(Dataset):

    def __init__(self, split):
        self.folder = IMAGE_DIR / split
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
            image = transform(image)

        label = CLASS_TO_IDX[letter]

        return image, label


# =====================================
# MODEL FEATURE EXTRACTOR
# =====================================

print("=" * 55)
print("EKSTRAKSI FITUR INCEPTIONV3")
print("=" * 55)

print("\nMemuat InceptionV3 pretrained...")

model = models.inception_v3(weights=weights)
model.aux_logits = False
model.AuxLogits = None

# Mengambil fitur sebelum classification layer
model.fc = torch.nn.Identity()

model = model.to(DEVICE)
model.eval()

# =====================================
# EKSTRAKSI SETIAP SPLIT
# =====================================

for split in ["train", "val", "test"]:

    print(f"\nMemproses {split.upper()}...")

    dataset = SIBIDataset(split)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    all_features = []
    all_labels = []

    with torch.inference_mode():

        for batch_idx, (images, labels) in enumerate(loader):

            images = images.to(DEVICE)

            features = model(images)

            all_features.append(features.cpu())
            all_labels.append(labels)

            if (batch_idx + 1) % 100 == 0:
                print(
                    f"Batch {batch_idx + 1}/{len(loader)}"
                )

    features = torch.cat(all_features)
    labels = torch.cat(all_labels)

    output_path = OUTPUT_DIR / f"inception_{split}.pt"

    torch.save({
        "features": features,
        "labels": labels,
        "classes": CLASSES,
        "class_to_idx": CLASS_TO_IDX
    }, output_path)

    print("Jumlah fitur:", len(features))
    print("Bentuk fitur:", features.shape)
    print("Disimpan:", output_path)

    del features, labels, all_features, all_labels
    gc.collect()

del model
gc.collect()

print("\n" + "=" * 55)
print("EKSTRAKSI INCEPTIONV3 SELESAI")
print("=" * 55)
