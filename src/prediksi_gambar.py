
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models


# ==========================================
# KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "outputs" / "models"

DEVICE = torch.device("cpu")

torch.set_num_threads(4)


# ==========================================
# MEMUAT MODEL INCEPTIONV3
# ==========================================

def load_inception():
    print("Memuat model InceptionV3...")

    weights = models.Inception_V3_Weights.DEFAULT

    backbone = models.inception_v3(weights=weights)
    backbone.aux_logits = False
    backbone.AuxLogits = None
    backbone.fc = nn.Identity()
    backbone = backbone.to(DEVICE)
    backbone.eval()

    checkpoint = torch.load(
        MODEL_DIR / "inception_classifier.pth",
        map_location=DEVICE,
        weights_only=False
    )

    classifier = nn.Linear(
        checkpoint["input_dim"],
        checkpoint["num_classes"]
    )

    classifier.load_state_dict(checkpoint["model_state_dict"])
    classifier = classifier.to(DEVICE)
    classifier.eval()

    return backbone, classifier, weights.transforms(), checkpoint["classes"]


# ==========================================
# MEMUAT MODEL VISION TRANSFORMER
# ==========================================

def load_vit():
    print("Memuat model Vision Transformer...")

    weights = models.ViT_B_16_Weights.DEFAULT

    backbone = models.vit_b_16(weights=weights)
    backbone.heads = nn.Identity()
    backbone = backbone.to(DEVICE)
    backbone.eval()

    checkpoint = torch.load(
        MODEL_DIR / "vit_classifier.pth",
        map_location=DEVICE,
        weights_only=False
    )

    classifier = nn.Linear(
        checkpoint["input_dim"],
        checkpoint["num_classes"]
    )

    classifier.load_state_dict(checkpoint["model_state_dict"])
    classifier = classifier.to(DEVICE)
    classifier.eval()

    return backbone, classifier, weights.transforms(), checkpoint["classes"]


# ==========================================
# PREDIKSI GAMBAR
# ==========================================

def predict(image, backbone, classifier, transform, classes):
    image_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        features = backbone(image_tensor)
        logits = classifier(features)
        probabilities = F.softmax(logits, dim=1)

        confidence, predicted_index = probabilities.max(dim=1)

    predicted_class = classes[predicted_index.item()]
    confidence_value = confidence.item() * 100

    return predicted_class, confidence_value


# ==========================================
# PROGRAM UTAMA
# ==========================================

def main():
    parser = argparse.ArgumentParser(
        description="Prediksi alfabet SIBI menggunakan InceptionV3 dan ViT"
    )

    parser.add_argument(
        "image",
        help="Lokasi file gambar tangan alfabet SIBI"
    )

    args = parser.parse_args()

    image_path = Path(args.image)

    if not image_path.exists():
        print(f"ERROR: Gambar tidak ditemukan: {image_path}")
        return

    # Memastikan file model tersedia
    required_models = [
        MODEL_DIR / "inception_classifier.pth",
        MODEL_DIR / "vit_classifier.pth"
    ]

    for model_path in required_models:
        if not model_path.exists():
            print(f"ERROR: File model tidak ditemukan: {model_path}")
            return

    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as error:
        print(f"ERROR saat membaca gambar: {error}")
        return

    print("\n==========================================")
    print("KLASIFIKASI ALFABET BAHASA ISYARAT SIBI")
    print("==========================================")
    print(f"Gambar: {image_path.name}")

    # Memuat kedua model
    inception = load_inception()
    vit = load_vit()

    # Prediksi InceptionV3
    inception_result = predict(
        image,
        inception[0],
        inception[1],
        inception[2],
        inception[3]
    )

    # Prediksi Vision Transformer
    vit_result = predict(
        image,
        vit[0],
        vit[1],
        vit[2],
        vit[3]
    )

    # Menampilkan hasil
    print("\n==========================================")
    print("HASIL PREDIKSI")
    print("==========================================")

    print("\n[INCEPTIONV3]")
    print(f"Prediksi   : {inception_result[0]}")
    print(f"Confidence : {inception_result[1]:.2f}%")

    print("\n[VISION TRANSFORMER]")
    print(f"Prediksi   : {vit_result[0]}")
    print(f"Confidence : {vit_result[1]:.2f}%")

    print("\n==========================================")
    print("PERBANDINGAN HASIL")
    print("==========================================")

    if inception_result[0] == vit_result[0]:
        print("Kedua model menghasilkan prediksi yang sama.")
    else:
        print("Kedua model menghasilkan prediksi yang berbeda.")

    print("==========================================")


if __name__ == "__main__":
    main()
