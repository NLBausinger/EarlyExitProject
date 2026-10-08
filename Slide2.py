import cv2
import matplotlib.pyplot as plt
import numpy as np

# 1. Load your clean picture (like a picture of a bone or hand)
img = cv2.imread('bone.jpg')
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# 2. Crop the image to a tall rectangle (Width is exactly half of Height)
# This make the final combined image a perfect square layout!
h, w, _ = img.shape
center_y, center_x = h // 2, w // 2

new_h = min(h, w * 2) 
new_w = new_h // 2

top = center_y - (new_h // 2)
bottom = center_y + (new_h // 2)
left = center_x - (new_w // 2)
right = center_x + (new_w // 2)

img_tall = img[top:bottom, left:right]

# 3. Create the "Medical X-ray" effect on the second image
# Turn it grayscale (black and white)
img_gray = cv2.cvtColor(img_tall, cv2.COLOR_RGB2GRAY)
# Make the contrast very high like an X-ray screen
img_xray = cv2.convertScaleAbs(img_gray, alpha=1.5, beta=-30)
# Convert back to 3-color channels so it can sit next to the normal picture
img_xray_rgb = cv2.cvtColor(img_xray, cv2.COLOR_GRAY2RGB)

# 4. Add the Shot Noise (Poisson) to the X-ray
# We change the image to math decimals between 0 and 1 first
img_math = img_xray_rgb / 255.0

# The Photon Count parameter! Lower number = less light = MORE noise
photon_count = 15.0 
img_noisy = np.random.poisson(img_math * photon_count) / photon_count
img_noisy = np.uint8(np.clip(img_noisy * 255, 0, 255))

# 5. Put them right next to each other with titles in a square layout
fig, ax = plt.subplots(1, 2, figsize=(8, 4))

# Remove the gap between the two pictures completely
plt.subplots_adjust(wspace=0.0)

# Show Clean Image
ax[0].imshow(img_tall)
ax[0].set_title("Clean Base Image")
ax[0].axis('off')

# Show Noisy X-ray Image
ax[1].imshow(img_noisy)
ax[1].set_title("Shot Noise X-ray (Photon = 15)")
ax[1].axis('off')

# Save the perfect square plot with titles included
plt.savefig("Slide3_Poisson_Square.jpg", bbox_inches='tight', dpi=300)
plt.show()