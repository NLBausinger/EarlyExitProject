import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.util import random_noise

# 1. Load your clean picture
# IMPORTANT: Update this with your actual file path (e.g., 'C:/Users/User/Downloads/car.jpg')
img = cv2.imread('clean_picture.jpg') 
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# 2. Crop the image to a PERFECT SQUARE from the center
h, w, _ = img.shape
size = min(h, w) # Get the shortest side

top = (h - size) // 2
bottom = top + size
left = (w - size) // 2
right = left + size

img_square = img[top:bottom, left:right]

# 3. Add the Impulse Noise (Salt and Pepper) to the square image
pixel_density = 0.15
img_noisy = random_noise(img_square / 255.0, mode='s&p', amount=pixel_density)
img_noisy = np.uint8(np.clip(img_noisy * 255, 0, 255))

# 4. Put the two square pictures side-by-side
# figsize=(8, 4) keeps the 2-square ratio correct on your screen
fig, ax = plt.subplots(1, 2, figsize=(8, 4))

# Added a tiny gap (0.05) between them so the squares look distinct
plt.subplots_adjust(wspace=0.05)

# Show Clean Image
ax[0].imshow(img_square)
ax[0].set_title("Clean Base Image")
ax[0].axis('off')

# Show Noisy Image
ax[1].imshow(img_noisy)
ax[1].set_title(f"Impulse Noise (Density = {int(pixel_density*100)}%)")
ax[1].axis('off')

# Save the perfect side-by-side squares with titles included
plt.savefig("Slide4_Impulse_TwoSquares.jpg", bbox_inches='tight', dpi=300)
plt.show()