import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

def local_histogram_mode(img, n=7):
    bins = img // 32
    h, w = bins.shape
    half = n // 2
    
    padded = np.pad(bins, half, mode='reflect')
    counts = np.zeros((h, w, 8), dtype=np.float32)
    
    for b in range(8):
        mask = (padded == b).astype(np.float32)
        box_sum = cv2.boxFilter(mask, ddepth=-1, ksize=(n, n), normalize=False)
        counts[:, :, b] = box_sum[half:half+h, half:half+w]
        
    dominant_bin = np.argmax(counts, axis=2).astype(np.uint8)
    output_img = dominant_bin * 32
    return output_img

img_path = None
for f in os.listdir("."):
    if f.lower().startswith("ornek.") and f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp", ".ppm")):
        img_path = f
        break

if img_path is None:
    raise FileNotFoundError("Klasorde 'ornek' adinda bir resim dosyasi bulunamadi!")

img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

result = local_histogram_mode(img, n=9)
cv2.imwrite("histogram_sele_cikti.png", result)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(img, cmap='gray')
axes[0].set_title(f"Orijinal Resim ({img_path})")
axes[0].axis('off')

axes[1].imshow(result, cmap='gray', vmin=0, vmax=255)
axes[1].set_title("8-Seleli Yerel Histogram Modu (x32)")
axes[1].axis('off')

plt.tight_layout()
plt.show()
