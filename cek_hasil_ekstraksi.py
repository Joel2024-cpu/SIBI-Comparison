
from pathlib import Path
import torch

BASE_DIR = Path(__file__).resolve().parent
FEATURE_DIR = BASE_DIR / "outputs" / "features"

print("=" * 55)
print("PEMERIKSAAN HASIL EKSTRAKSI FITUR SIBI")
print("=" * 55)

for model in ["inception", "vit"]:
    print(f"\nMODEL: {model.upper()}")
    print("-" * 40)

    for split in ["train", "val", "test"]:
        file_path = FEATURE_DIR / f"{model}_{split}.pt"

        if not file_path.exists():
            print(f"{split.upper()}: FILE TIDAK DITEMUKAN")
            continue

        data = torch.load(
            file_path,
            map_location="cpu",
            weights_only=False
        )

        print(f"Data       : {split.upper()}")
        print(f"Jumlah     : {len(data['labels'])} citra")
        print(f"Dimensi    : {tuple(data['features'].shape)}")
        print()

print("=" * 55)
print("PEMERIKSAAN SELESAI")
print("=" * 55)

