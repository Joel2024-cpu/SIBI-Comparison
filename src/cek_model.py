
import torch
import torchvision.models as models
import torch.nn as nn
import time
import gc

NUM_CLASSES = 24

print("=" * 50)
print("PENGUJIAN MODEL SIBI - CPU")
print("=" * 50)

print("PyTorch:", torch.__version__)
print("Device: CPU")

# Batasi jumlah thread agar penggunaan CPU lebih terkendali
torch.set_num_threads(4)

# ---------------------------------
# 1. TEST INCEPTIONV3
# ---------------------------------
print("\n[1] Menguji InceptionV3...")

start = time.time()

inception = models.inception_v3(
    weights=None,
    aux_logits=False
)

inception.fc = nn.Linear(
    inception.fc.in_features,
    NUM_CLASSES
)

inception.eval()

dummy_input = torch.randn(1, 3, 299, 299)

with torch.inference_mode():
    output = inception(dummy_input)

print("Output shape:", output.shape)
print("Waktu:", round(time.time() - start, 2), "detik")

del inception, dummy_input, output
gc.collect()

# ---------------------------------
# 2. TEST VISION TRANSFORMER
# ---------------------------------
print("\n[2] Menguji Vision Transformer...")

start = time.time()

vit = models.vit_b_16(weights=None)

vit.heads.head = nn.Linear(
    vit.heads.head.in_features,
    NUM_CLASSES
)

vit.eval()

dummy_input = torch.randn(1, 3, 224, 224)

with torch.inference_mode():
    output = vit(dummy_input)

print("Output shape:", output.shape)
print("Waktu:", round(time.time() - start, 2), "detik")

del vit, dummy_input, output
gc.collect()

print("\n" + "=" * 50)
print("PENGUJIAN SELESAI")
print("=" * 50)
