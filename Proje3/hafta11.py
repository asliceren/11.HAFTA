import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

def compute_and_visualize_hog(img, cell_size=8, block_size=2, nbins=9):
    img_f = img.astype(np.float32) / 255.0
    
    gx = cv2.Sobel(img_f, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(img_f, cv2.CV_32F, 0, 1, ksize=1)
    
    mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    angle = angle % 180.0
    
    h, w = img.shape
    n_cells_y = h // cell_size
    n_cells_x = w // cell_size
    
    mag_cropped = mag[:n_cells_y * cell_size, :n_cells_x * cell_size]
    ang_cropped = angle[:n_cells_y * cell_size, :n_cells_x * cell_size]
    
    bin_width = 180.0 / nbins
    cell_hist = np.zeros((n_cells_y, n_cells_x, nbins), dtype=np.float32)
    
    for cy in range(n_cells_y):
        for cx in range(n_cells_x):
            y0, y1 = cy * cell_size, (cy + 1) * cell_size
            x0, x1 = cx * cell_size, (cx + 1) * cell_size
            
            c_mag = mag_cropped[y0:y1, x0:x1].ravel()
            c_ang = ang_cropped[y0:y1, x0:x1].ravel()
            
            bin_float = c_ang / bin_width
            b0 = np.floor(bin_float).astype(int) % nbins
            b1 = (b0 + 1) % nbins
            w1 = bin_float - np.floor(bin_float)
            w0 = 1.0 - w1
            
            np.add.at(cell_hist[cy, cx], b0, c_mag * w0)
            np.add.at(cell_hist[cy, cx], b1, c_mag * w1)
            
    n_blocks_y = n_cells_y - block_size + 1
    n_blocks_x = n_cells_x - block_size + 1
    hog_features = []
    eps = 1e-5
    
    for by in range(n_blocks_y):
        for bx in range(n_blocks_x):
            block = cell_hist[by:by + block_size, bx:bx + block_size, :].ravel()
            norm = np.sqrt(np.sum(block ** 2) + eps ** 2)
            hog_features.append(block / norm)
            
    hog_vector = np.concatenate(hog_features) if hog_features else np.array([])
    
    hog_vis = np.zeros((n_cells_y * cell_size, n_cells_x * cell_size), dtype=np.float32)
    radius = cell_size // 2 - 1
    
    for cy in range(n_cells_y):
        for cx in range(n_cells_x):
            center_y = cy * cell_size + cell_size // 2
            center_x = cx * cell_size + cell_size // 2
            
            for b in range(nbins):
                strength = cell_hist[cy, cx, b]
                if strength <= 0:
                    continue
                theta = np.deg2rad(b * bin_width + bin_width / 2.0 + 90.0)
                dx = int(round(radius * np.cos(theta)))
                dy = int(round(radius * np.sin(theta)))
                
                p1 = (center_x - dx, center_y - dy)
                p2 = (center_x + dx, center_y + dy)
                cv2.line(hog_vis, p1, p2, float(strength), 1)
                
    hog_vis = cv2.normalize(hog_vis, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    return hog_vector, hog_vis

img_path = None
for f in os.listdir("."):
    if f.lower().startswith("ornek.") and f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp", ".ppm")):
        img_path = f
        break

if img_path is None:
    raise FileNotFoundError("Klasorde 'ornek' adinda bir resim dosyasi bulunamadi!")

img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
hog_vec, hog_image = compute_and_visualize_hog(img, cell_size=8, block_size=2, nbins=9)

print(f"Cikarilan HOG Oznitelik Vektoru Boyutu: {hog_vec.shape[0]}")
cv2.imwrite("hog_oznitelik_resmi.png", hog_image)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(img, cmap='gray')
axes[0].set_title(f"Orijinal Resim ({img_path})")
axes[0].axis('off')

axes[1].imshow(hog_image, cmap='gray')
axes[1].set_title("HOG Oznitelik Resmi")
axes[1].axis('off')

plt.tight_layout()
plt.show()
