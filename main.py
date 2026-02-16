import cv2
import numpy as np
import os
from tqdm import tqdm

# -----------------------------
# AUGMENTATION FUNCTIONS
# -----------------------------

# 1. Contrast Enhancement
def enhance_contrast(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # CLAHE (adaptive contrast)
    clahe = cv2.createCLAHE(clipLimit=2.0,
                            tileGridSize=(8,8))
    l = clahe.apply(l)

    enhanced = cv2.merge((l,a,b))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


# 2. Noise Injection
def add_noise(image):
    noise = np.random.normal(0, 25, image.shape).astype(np.uint8)
    noisy = cv2.add(image, noise)
    return noisy


# 3. Low-light Simulation
def simulate_low_light(image):
    factor = np.random.uniform(0.3, 0.6)
    low_light = (image * factor).astype(np.uint8)
    return low_light


# -----------------------------
# COMPRESSION FUNCTION
# -----------------------------
def compress_image(image, output_path, quality=70):
    cv2.imwrite(
        output_path,
        image,
        [cv2.IMWRITE_JPEG_QUALITY, quality]
    )


# -----------------------------
# DATASET PROCESSOR
# -----------------------------
def process_dataset(input_folder, output_folder):

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    images = os.listdir(input_folder)

    for img_name in tqdm(images):

        path = os.path.join(input_folder, img_name)
        image = cv2.imread(path)

        if image is None:
            continue

        # ---- Apply Augmentations ----
        contrast_img = enhance_contrast(image)
        noisy_img = add_noise(image)
        low_light_img = simulate_low_light(image)

        # ---- Save with Compression ----
        base = os.path.splitext(img_name)[0]

        compress_image(contrast_img,
            f"{output_folder}/{base}_contrast.jpg")

        compress_image(noisy_img,
            f"{output_folder}/{base}_noise.jpg")

        compress_image(low_light_img,
            f"{output_folder}/{base}_lowlight.jpg")


# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    process_dataset("input_images", "enhanced_dataset")
