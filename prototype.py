import cv2
import numpy as np
from sklearn.cluster import KMeans
import os

# -----------------------------
# Paths
# -----------------------------
INPUT_IMAGE = "upwork/protoype/opencvvv/Gemini_Generated_Image_bdi0m0bdi0m0bdi0.png"
OUTPUT_DIR = "results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# 1. Load image
# -----------------------------
img = cv2.imread(INPUT_IMAGE)
if img is None:
    raise ValueError("Image not found. Check path.")

# -----------------------------
# 2. Preprocess for circle detection
# -----------------------------
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (9, 9), 1.5)

# -----------------------------
# 3. Detect pie chart using Hough Circle
# -----------------------------
circles = cv2.HoughCircles(
    blur,
    cv2.HOUGH_GRADIENT,
    dp=1.2,
    minDist=200,
    param1=100,
    param2=30,
    minRadius=100,
    maxRadius=0
)

if circles is None:
    raise RuntimeError("No circle detected.")

x, y, r = map(int, circles[0][0])

# -----------------------------
# 4. Crop and mask pie chart
# -----------------------------
crop = img[y-r:y+r, x-r:x+r]

mask = np.zeros(crop.shape[:2], dtype=np.uint8)
cv2.circle(mask, (r, r), r, 255, -1)

pie = cv2.bitwise_and(crop, crop, mask=mask)
cv2.imwrite(f"{OUTPUT_DIR}/cropped_pie.png", pie)

# -----------------------------
# 5. Color clustering (9 segments)
# -----------------------------
lab = cv2.cvtColor(pie, cv2.COLOR_BGR2LAB)
pixels = lab.reshape((-1, 3))

mask_flat = mask.reshape(-1)
pie_pixels = pixels[mask_flat > 0]

kmeans = KMeans(n_clusters=9, random_state=42)
labels = kmeans.fit_predict(pie_pixels)

# -----------------------------
# 6. Create segmentation visualization
# -----------------------------
segmented = np.zeros_like(pie)
segmented_pixels = segmented.reshape((-1, 3))

pie_idx = np.where(mask_flat > 0)[0]
colors = np.random.randint(0, 255, size=(9, 3))

for label in range(9):
    segmented_pixels[pie_idx[labels == label]] = colors[label]

segmented = segmented_pixels.reshape(segmented.shape)
cv2.imwrite(f"{OUTPUT_DIR}/segmented_pie.png", segmented)

# -----------------------------
# 7. Side-by-side comparison
# -----------------------------
comparison = np.hstack([pie, segmented])
cv2.imwrite(f"{OUTPUT_DIR}/comparison.png", comparison)

# -----------------------------
# 8. Compute pixel proportions
# -----------------------------
unique, counts = np.unique(labels, return_counts=True)
total = counts.sum()

print("\nSegment proportions:")
for i, c in zip(unique, counts):
    print(f"Segment {i}: {c/total:.3f}")

print("\nSaved outputs:")
print(f"- {OUTPUT_DIR}/cropped_pie.png")
print(f"- {OUTPUT_DIR}/segmented_pie.png")
print(f"- {OUTPUT_DIR}/comparison.png")
