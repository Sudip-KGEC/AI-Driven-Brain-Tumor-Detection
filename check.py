import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# ----------------- CONFIG -----------------
image_folder = r"C:\Users\amits\Desktop\BTD\image_to_be_checked"  # Change to your folder
sample_count = 5  # number of images to inspect in detail
show_images = True  # set False if you don't want to display images

# ----------------- FUNCTIONS -----------------
def inspect_images(folder_path, sample_count=5):
    files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png','.jpg','.jpeg'))]
    print(f"Total images in folder: {len(files)}\n")

    for f in files[:sample_count]:
        img_path = os.path.join(folder_path, f)
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)  # load as-is
        if img is None:
            print(f"Could not read {f}")
            continue

        print(f"Image: {f}")
        print(f"  Shape (HxWxC): {img.shape}")
        print(f"  Data type: {img.dtype}")
        print(f"  Min pixel value: {np.min(img)}")
        print(f"  Max pixel value: {np.max(img)}")
        print(f"  Mean pixel value: {np.mean(img):.2f}")
        print(f"  Std pixel value: {np.std(img):.2f}")

        if show_images:
            # Convert grayscale to RGB for consistent display
            if len(img.shape) == 2:
                display_img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            else:
                display_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            plt.imshow(display_img)
            plt.title(f)
            plt.axis('off')
            plt.show()

# ----------------- MAIN -----------------
if __name__ == "__main__":
    inspect_images(image_folder, sample_count)
