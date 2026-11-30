import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

img_path = None
for f in os.listdir("."):
    if f.lower().startswith("ornek.") and f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp", ".ppm")):
        img_path = f
        break

if img_path is None:
    raise FileNotFoundError("Klasorde 'ornek' adinda bir resim dosyasi bulunamadi!")

img_color = cv2.imread(img_path)
img_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)

orb = cv2.ORB_create(nfeatures=500)
keypoints, descriptors = orb.detectAndCompute(img_gray, None)

print(f"Tespit edilen ORB anahtar nokta (keypoint) sayisi: {len(keypoints)}")
if descriptors is not None:
    print(f"Oznitelik matrisi (descriptors) boyutu: {descriptors.shape}")

img_kp_basic = cv2.drawKeypoints(img_color, keypoints, None, color=(0, 255, 0))
img_kp_rich = cv2.drawKeypoints(
    img_color,
    keypoints,
    None,
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
)

cv2.imwrite("orb_oznitelik_resmi.png", img_kp_rich)

img_rgb = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)
kp_basic_rgb = cv2.cvtColor(img_kp_basic, cv2.COLOR_BGR2RGB)
kp_rich_rgb = cv2.cvtColor(img_kp_rich, cv2.COLOR_BGR2RGB)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

axes[0].imshow(img_rgb)
axes[0].set_title(f"Orijinal Resim ({img_path})")
axes[0].axis('off')

axes[1].imshow(kp_basic_rgb)
axes[1].set_title(f"ORB Noktalari (Adet: {len(keypoints)})")
axes[1].axis('off')

axes[2].imshow(kp_rich_rgb)
axes[2].set_title("ORB Olcek ve Yonelim Haritasi")
axes[2].axis('off')

plt.tight_layout()
plt.show()
plt.show()
