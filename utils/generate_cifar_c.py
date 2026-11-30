import os
from pathlib import Path
import cv2 # If errors; Use Bash Command: pip install opencv-python-headless torchvision scikit-image numpy
import numpy as np
import torchvision
from skimage.util import random_noise

if __package__:
    from .cifar_paths import cifar_root
else:
    from cifar_paths import cifar_root

def save_image(img_array, save_dir, filename):
    """Converts back to 0-255 uint8 and saves the image."""
    img_save = np.uint8(np.clip(img_array * 255.0, 0, 255))
    # Convert RGB to BGR for OpenCV saving
    img_save = cv2.cvtColor(img_save, cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(save_dir, filename), img_save)

def add_custom_poisson(image, peak):
    """
    Custom physically motivated shot-noise model from email:
    I' = clip(Poisson(lambda * I) / lambda, 0, 1)
    """
    noisy = np.random.poisson(image * peak) / peak
    return np.clip(noisy, 0.0, 1.0)

def main():
    # 1. Download/Load clean CIFAR-100 dataset
    # We use the test set (10,000 images) as is standard for corruption evaluation
    print("Downloading CIFAR-100...")
    data_root = cifar_root(Path("data"), "cifar100")
    cifar100 = torchvision.datasets.CIFAR100(root=str(data_root), train=False, download=True)
    
    # 2. Define parameters exactly as requested in the email
    sp_amounts = np.arange(0.05, 1.05, 0.05)     # 0.05 to 1.00
    gauss_stddevs = np.arange(0.05, 1.05, 0.05)  # 0.05 to 1.00
    speckle_stddevs = np.arange(0.05, 1.05, 0.05)# 0.05 to 1.00
    poisson_peaks = [256, 128, 64, 32, 16, 8, 4, 2]
    
    base_dir = os.path.join(data_root, "Cifar100")
    os.makedirs(base_dir, exist_ok=True)
    
    # Set a constant seed for reproducibility across trials
    np.random.seed(42)

    print("Starting dataset corruption. This may take a while...")
    
    # 3. Iterate through all images in the CIFAR-100 test set
    for img_idx, (img, label) in enumerate(cifar100):
        # Convert PIL image to NumPy array and normalize to [0, 1]
        img_np = np.array(img) / 255.0
        
        filename = f"img_{img_idx:05d}_label_{label}.png"
        
        # --- A. Gaussian Noise ---
        for stddev in gauss_stddevs:
            folder_name = f"cifar100Gaussian{int(stddev*100):02d}"
            save_dir = os.path.join(base_dir, folder_name)
            os.makedirs(save_dir, exist_ok=True)
            
            noisy_img = random_noise(img_np, mode="gaussian", mean=0, var=stddev**2)
            save_image(noisy_img, save_dir, filename)

        # --- B. Salt & Pepper Noise ---
        for amount in sp_amounts:
            folder_name = f"cifar100S&P{int(amount*100):02d}"
            save_dir = os.path.join(base_dir, folder_name)
            os.makedirs(save_dir, exist_ok=True)
            
            noisy_img = random_noise(img_np, mode="s&p", amount=amount, salt_vs_pepper=0.5)
            save_image(noisy_img, save_dir, filename)

        # --- C. Speckle Noise ---
        for stddev in speckle_stddevs:
            folder_name = f"cifar100Speckle{int(stddev*100):02d}"
            save_dir = os.path.join(base_dir, folder_name)
            os.makedirs(save_dir, exist_ok=True)
            
            noisy_img = random_noise(img_np, mode="speckle", mean=0, var=stddev**2)
            save_image(noisy_img, save_dir, filename)

        # --- D. Poisson Noise (Custom implementation) ---
        for peak in poisson_peaks:
            folder_name = f"cifar100Poisson{peak}"
            save_dir = os.path.join(base_dir, folder_name)
            os.makedirs(save_dir, exist_ok=True)
            
            noisy_img = add_custom_poisson(img_np, peak)
            save_image(noisy_img, save_dir, filename)
            
        # Print progress every 1,000 images
        if (img_idx + 1) % 1000 == 0:
            print(f"Processed {img_idx + 1} / {len(cifar100)} images...")

    print("Dataset generation complete! Check the data/Cifar100 directory.")

if __name__ == "__main__":
    main()