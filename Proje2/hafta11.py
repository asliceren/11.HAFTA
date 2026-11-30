import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

def compute_lbp(img):
    h, w = img.shape
    padded = np.pad(img, 1, mode='edge')
    center = padded[1:h+1, 1:w+1]
    
    lbp = np.zeros((h, w), dtype=np.uint8)
    
    neighbors = [
        (0, 0, 128),
        (0, 1, 64),
        (0, 2, 32),
        (1, 2, 16),
        (2, 2, 8),
        (2, 1, 4),
        (2, 0, 2),
        (1, 0, 1)
    ]
    
    for dy, dx, weight in neighbors:
        neighbor_val = padded[dy:dy+h, dx:dx+w]
        lbp += ((neighbor_val >= center).astype(np.uint8) * weight)
        
    return lbp

img_path = None
for f in os.listdir("."):
    if f.lower().startswith("ornek.") and f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp", ".ppm")):
        img_path = f
        break

if img_path is None:
    raise FileNotFoundError("Klasorde 'ornek' adinda bir resim dosyasi bulunamadi!")

img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
lbp_img = compute_lbp(img)

cv2.imwrite("lbp_oznitelik_resmi.png", lbp_img)

hist, _ = np.histogram(lbp_img.ravel(), bins=256, range=(0, 256))
hist_norm = hist.astype(np.float32) / hist.sum()

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

axes[0].imshow(img, cmap='gray')
axes[0].set_title(f"Orijinal Resim ({img_path})")
axes[0].axis('off')

axes[1].imshow(lbp_img, cmap='gray', vmin=0, vmax=255)
axes[1].set_title("LBP Oznitelik Resmi")
axes[1].axis('off')

axes[2].bar(range(256), hist_norm, width=1.0, color='steelblue')
axes[2].set_title("LBP Oznitelik Histogrami (256 Bin)")
axes[2].set_xlabel("LBP Kodu (0-255)")
axes[2].set_ylabel("Normalize Frekans")
axes[2].set_xlim([0, 255])

plt.tight_layout()
plt.show()
