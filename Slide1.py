import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.util import random_noise

# 1. Load your clean picture of the dog
img = cv2.imread('dog.jpg')
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# 2. Crop the image to a tall rectangle (Width is exactly half of Height)
# This make the final combined image a perfect square!
h, w, _ = img.shape
center_y, center_x = h // 2, w // 2

new_h = min(h, w * 2) 
new_w = new_h // 2

top = center_y - (new_h // 2)
bottom = center_y + (new_h // 2)
left = center_x - (new_w // 2)
right = center_x + (new_w // 2)

img_tall = img[top:bottom, left:right]

# 3. Create the "Night Time" effect on the second image
img_night = np.array(img_tall, dtype=np.float32)
img_night = img_night * 0.35 # Make it much darker
img_night[:, :, 2] = np.clip(img_night[:, :, 2] * 1.4, 0, 255) # Add blue tint for night time
img_night = np.uint8(np.clip(img_night, 0, 255))

# 4. Add the Gaussian Noise (Static) to the night image
# The variance parameter is what make the static spread out!
img_noisy = random_noise(img_night / 255.0, mode='gaussian', var=0.08)
img_noisy = np.uint8(np.clip(img_noisy * 255, 0, 255))

# 5. Put them right next to each other with titles in a square layout
fig, ax = plt.subplots(1, 2, figsize=(8, 4))

# Remove the gap between the two pictures completely
plt.subplots_adjust(wspace=0.0)

# Show Clean Image (Day)
ax[0].imshow(img_tall)
ax[0].set_title("Clean Day Image")
ax[0].axis('off')

# Show Noisy Image (Night)
ax[1].imshow(img_noisy)
ax[1].set_title("Gaussian Night (Var = 0.08)")
ax[1].axis('off')

# Save the perfect square plot with titles included
plt.savefig("Slide2_Gaussian_Square.jpg", bbox_inches='tight', dpi=300)
plt.show()