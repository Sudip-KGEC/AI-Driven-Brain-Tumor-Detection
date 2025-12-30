# btdn_tumor_diagnostic.py
import os
import cv2
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from torchvision import models
import torch
import time

# === Paths (edit if needed) ===
BASE_DIR = r"C:\Users\007\Desktop\BTD"
IMAGE_FOLDER = os.path.join(BASE_DIR, "image_to_be_checked")
DATASET_FOLDER = os.path.join(BASE_DIR, "dataset")
MODEL_PATH = os.path.join(BASE_DIR, "brain_classifier.pth")
OUT_DIR = os.path.join(BASE_DIR, "diagnostic_overlays")
os.makedirs(OUT_DIR, exist_ok=True)

# ROI & cleaning params (same defaults used before)
ERODE_PIX = 14
MIN_COMPONENT_AREA = 200

def find_first_image(folder):
    exts = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    for f in os.listdir(folder):
        if f.lower().endswith(exts):
            return os.path.join(folder, f)
    return None

def build_mean_brain_template(brain_folder, size=(224,224), max_images=400):
    files = [os.path.join(brain_folder, f) for f in os.listdir(brain_folder)
             if f.lower().endswith(('.png','.jpg','.jpeg','.bmp','.tiff'))]
    if not files:
        return None
    acc = None; cnt = 0
    for p in files[:max_images]:
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if im is None: continue
        r = cv2.resize(im, size).astype(np.float32)/255.0
        acc = r if acc is None else acc + r
        cnt += 1
    return (acc / cnt).astype(np.float32) if cnt>0 else None

def roi_from_template(mean_brain, h, w, thr=0.20, erode_px=ERODE_PIX):
    roi = (mean_brain > thr).astype(np.uint8) * 255
    roi = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
    roi = cv2.resize(roi, (w, h), interpolation=cv2.INTER_NEAREST)
    if erode_px > 0:
        roi = cv2.erode(roi, np.ones((3,3), np.uint8), iterations=erode_px)
    return (roi>0).astype(np.uint8)

def clean_mask(mask, min_area=MIN_COMPONENT_AREA):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = np.zeros_like(mask, dtype=np.uint8)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            out[labels == i] = 255
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
    return out

def otsu_mask(gray):
    blur = cv2.GaussianBlur(gray, (7,7), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask

def otsu_inverted_mask(gray):
    blur = cv2.GaussianBlur(gray, (7,7), 0)
    otsu_val, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, mask = cv2.threshold(blur, otsu_val, 255, cv2.THRESH_BINARY_INV)
    return mask

def adaptive_mean_mask(gray):
    blur = cv2.GaussianBlur(gray, (7,7), 0)
    mask = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 31, 10)
    return mask

def clahe_otsu_mask(gray):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(gray)
    _, mask = cv2.threshold(cl, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask

def tophat_mask(gray):
    # top-hat: morphological operation with small kernel to highlight bright spots
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15,15))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    # scale and threshold
    v = np.percentile(tophat, 90)
    _, mask = cv2.threshold(tophat, max(5, int(v*0.5)), 255, cv2.THRESH_BINARY)
    return mask

def dog_mask(gray):
    # Difference of Gaussians to highlight small blobs
    g1 = cv2.GaussianBlur(gray, (3,3), 1)
    g2 = cv2.GaussianBlur(gray, (11,11), 5)
    dog = cv2.subtract(g1, g2)
    dog = cv2.normalize(dog, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mask = cv2.threshold(dog, int(np.mean(dog)+0.5*np.std(dog)), 255, cv2.THRESH_BINARY)
    return mask

def analyze_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        print("Failed to load", img_path); return
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h,w = gray.shape[:2]

    mean_brain = build_mean_brain_template(os.path.join(DATASET_FOLDER,"train","brain"))
    if mean_brain is not None:
        roi_mask = roi_from_template(mean_brain, h, w)
    else:
        roi_mask = np.ones((h,w), dtype=np.uint8)

    methods = {
        "otsu": otsu_mask,
        "otsu_inverted": otsu_inverted_mask,
        "adaptive_mean": adaptive_mean_mask,
        "clahe_otsu": clahe_otsu_mask,
        "tophat": tophat_mask,
        "dog": dog_mask
    }

    results = []
    for name, func in methods.items():
        raw = func(gray)
        # apply ROI
        raw_masked = cv2.bitwise_and(raw, raw, mask=(roi_mask*255).astype(np.uint8))
        cleaned = clean_mask(raw_masked, min_area=MIN_COMPONENT_AREA)
        white = int(np.sum(cleaned==255))
        brain_area = int(np.sum(roi_mask))
        rel = float(white)/brain_area if brain_area>0 else 0.0
        results.append((name, white, rel, cleaned))
        print(f"{name}: white_pixels={white}, rel_frac={rel:.4f}")

    # save overlays
    for name, white, rel, mask in results:
        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        # ROI green
        roi_vis = np.zeros_like(vis)
        roi_vis[roi_mask==1] = (0,255,0)
        vis = cv2.addWeighted(vis, 0.7, roi_vis, 0.3, 0)
        # mask red
        mask_color = np.zeros_like(vis)
        mask_color[mask==255] = (0,0,255)
        vis2 = cv2.addWeighted(vis, 0.85, mask_color, 0.15, 0)
        fname = os.path.splitext(os.path.basename(img_path))[0]
        outp = os.path.join(OUT_DIR, f"{fname}_{name}_w{white}_r{rel:.4f}.png")
        cv2.imwrite(outp, vis2)

    # also save a combined overlay (max of masks)
    combined = np.zeros_like(gray, dtype=np.uint8)
    for _,_,_,mask in results:
        combined = cv2.bitwise_or(combined, mask)
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    roi_vis = np.zeros_like(vis); roi_vis[roi_mask==1] = (0,255,0)
    vis = cv2.addWeighted(vis, 0.7, roi_vis, 0.3, 0)
    mask_color = np.zeros_like(vis); mask_color[combined==255] = (0,0,255)
    visf = cv2.addWeighted(vis, 0.85, mask_color, 0.15, 0)
    outp = os.path.join(OUT_DIR, f"{fname}_combined.png")
    cv2.imwrite(outp, visf)

    print("Wrote overlays to", OUT_DIR)
    print("Suggested next step: inspect the *_clahe_*.png and *_tophat_*.png images first.")

if __name__ == "__main__":
    img_path = find_first_image(IMAGE_FOLDER)
    if img_path is None:
        print("No input images in", IMAGE_FOLDER)
    else:
        print("Analyzing:", img_path)
        analyze_image(img_path)
