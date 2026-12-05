
import torch
import torchvision.models as models
import gc

torch.set_num_threads(2)

print("=" * 50)
print("PENGUNDUHAN BOBOT PRETRAINED")
print("=" * 50)

# 1. InceptionV3
print("\n[1/2] Mengunduh bobot InceptionV3...")

inception = models.inception_v3(
    weights=models.Inception_V3_Weights.DEFAULT
)

print("InceptionV3 berhasil dimuat.")

del inception
gc.collect()

print("\n[2/2] Mengunduh bobot Vision Transformer...")

vit = models.vit_b_16(
    weights=models.ViT_B_16_Weights.DEFAULT
)

print("Vision Transformer berhasil dimuat.")

del vit
gc.collect()

print("\n" + "=" * 50)
print("SEMUA BOBOT PRETRAINED BERHASIL DISIAPKAN")
print("=" * 50)

print("\nLokasi cache:")
print(torch.hub.get_dir())
