import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.util import random_noise

# 1. Load the image
# IMPORTANT: Change this to your exact file path (e.g. 'C:/Users/User/Downloads/car.jpg')
img = cv2.imread('cheetah.jpg')
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# 2. Crop the clean image to a PERFECT SQUARE from the center
h, w, _ = img.shape
size = min(h, w)

top_crop = (h - size) // 2
bottom_crop = top_crop + size
left_crop = (w - size) // 2
right_crop = left_crop + size

img_square = img[top_crop:bottom_crop, left_crop:right_crop]

# 3. Create Real-World Instant Film Effect on the square
# A. Motion Blur
kernel_size = 15
kernel = np.zeros((kernel_size, kernel_size))
kernel[int((kernel_size-1)/2), :] = np.ones(kernel_size)
kernel /= kernel_size
img_blur = cv2.filter2D(img_square, -1, kernel)

# B. Flash Overexposure & Vintage Tint
img_flash = cv2.convertScaleAbs(img_blur, alpha=1.3, beta=40)
img_tint = np.array(img_flash, dtype=np.float32)
img_tint[:, :, 0] = np.clip(img_tint[:, :, 0] * 1.1, 0, 255)  # Increase Red
img_tint[:, :, 1] = np.clip(img_tint[:, :, 1] * 1.05, 0, 255) # Increase Green
img_tint[:, :, 2] = np.clip(img_tint[:, :, 2] * 0.8, 0, 255)  # Decrease Blue
img_tint = np.uint8(img_tint)

# C. Film Grain (Uniform/Gaussian real-world static)
img_grain = random_noise(img_tint / 255.0, mode='gaussian', var=0.03)
img_grain = np.uint8(np.clip(img_grain * 255, 0, 255))

# 4. Add the Instant Film White Border
# Math trick: Vertical padding (4% + 16% = 20%) matches Horizontal padding (10% + 10% = 20%)
# This guarantees the final picture remains a perfect square!
border_top = int(size * 0.04)
border_bottom = int(size * 0.16)
border_left = int(size * 0.10)
border_right = int(size * 0.10)

img_polaroid = cv2.copyMakeBorder(
    img_grain, 
    border_top, border_bottom, border_left, border_right, 
    cv2.BORDER_CONSTANT, value=[245, 245, 245]
)

# 5. Put the two square pictures side-by-side
fig, ax = plt.subplots(1, 2, figsize=(8, 4))
plt.subplots_adjust(wspace=0.05) # Tiny gap between the squares

# Show Clean Square Image
ax[0].imshow(img_square)
ax[0].set_title("Clean Base Image")
ax[0].axis('off')

# Show Noisy Square Image
ax[1].imshow(img_polaroid)
ax[1].set_title("Real-World (Flash, Blur, Grain)")
ax[1].axis('off')

# Save the perfect side-by-side squares with titles included
plt.savefig("Slide5_InstantFilm_TwoSquares.jpg", bbox_inches='tight', dpi=300)
plt.show()