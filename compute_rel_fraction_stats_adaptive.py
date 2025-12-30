# compute_rel_fraction_stats_adaptive.py  (fixed)
import os
import cv2
import numpy as np
import csv

BASE_DIR = r"C:\Users\007\Desktop\BTD"
BRAIN_FOLDER = os.path.join(BASE_DIR, "dataset", "train", "brain")  # known normal brains
OUT_CSV = os.path.join(BASE_DIR, "rel_frac_stats_adaptive.csv")

TEMPLATE_SIZE = (224,224)
TEMPLATE_THRESH = 0.20
ERODE_PIX = 12
MIN_COMPONENT_AREA = 200

def build_mean_brain_template(brain_folder, size=TEMPLATE_SIZE):
    files = [os.path.join(brain_folder, f) for f in os.listdir(brain_folder)
             if f.lower().endswith(('.png','.jpg','.jpeg','.bmp','.tiff'))]
    if not files:
        return None
    acc = None; cnt = 0
    for p in files:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        r = cv2.resize(img, size)
        fimg = r.astype(np.float32) / 255.0
        acc = fimg if acc is None else acc + fimg
        cnt += 1
    return (acc / cnt).astype(np.float32) if cnt>0 else None

def template_to_roi(mean_template, thr=TEMPLATE_THRESH, erode_px=ERODE_PIX):
    mask = (mean_template > thr).astype(np.uint8) * 255
    if erode_px > 0:
        kernel = np.ones((3,3), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=erode_px)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
    return mask

def clean_mask(mask, min_area=MIN_COMPONENT_AREA):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            out[labels == i] = 255
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
    return out

def adaptive_threshold_and_clean(gray_img, roi_mask):
    blur = cv2.GaussianBlur(gray_img, (7,7), 0)
    otsu_val, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # otsu_val is the numeric threshold
    roi_bool = (roi_mask == 255)
    if roi_bool.sum() == 0:
        return np.zeros_like(gray_img, dtype=np.uint8), otsu_val, "no_roi"
    above = (blur > otsu_val).astype(np.uint8)
    frac_above = float(np.sum(above[roi_bool]) / float(roi_bool.sum()))

    method = "otsu"
    if frac_above > 0.85:
        # invert
        _, raw = cv2.threshold(blur, otsu_val, 255, cv2.THRESH_BINARY_INV)
        method = "otsu_inverted"
    elif frac_above < 0.01:
        raw = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                    cv2.THRESH_BINARY, 31, 10)
        method = "adaptive_mean"
    else:
        _, raw = cv2.threshold(blur, otsu_val, 255, cv2.THRESH_BINARY)
        method = "otsu"

    raw_masked = cv2.bitwise_and(raw, raw, mask=roi_mask//255)
    cleaned = clean_mask(raw_masked, min_area=MIN_COMPONENT_AREA)
    return cleaned, float(otsu_val), method

def analyze(folder):
    mean_template = build_mean_brain_template(BRAIN_FOLDER)
    if mean_template is None:
        print("No brain training images found in", BRAIN_FOLDER)
        return
    roi_224 = template_to_roi(mean_template)
    files = [os.path.join(folder, f) for f in sorted(os.listdir(folder))
             if f.lower().endswith(('.png','.jpg','.jpeg','.bmp','.tiff'))]
    results = []
    for p in files:
        img = cv2.imread(p)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h,w = gray.shape[:2]
        roi_full = cv2.resize(roi_224, (w,h), interpolation=cv2.INTER_NEAREST)
        roi_full = cv2.erode(roi_full, np.ones((3,3),np.uint8), iterations=ERODE_PIX)
        roi_mask = (roi_full == 255).astype(np.uint8) * 255
        brain_area = int(np.sum(roi_mask==255))
        if brain_area == 0:
            continue

        cleaned, otsu_thr, method = adaptive_threshold_and_clean(gray, roi_mask)
        white_pixels = int(np.sum(cleaned==255))
        rel_frac = white_pixels / brain_area
        results.append((os.path.basename(p), brain_area, white_pixels, rel_frac, otsu_thr, method))
    # write csv and print percentiles
    out_csv = OUT_CSV
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename","brain_area","white_pixels","rel_fraction","otsu_thr","method"])
        for r in results:
            w.writerow(r)
    arr = np.array([r[3] for r in results]) if len(results)>0 else np.array([])
    if arr.size==0:
        print("No results.")
        return
    arr_sorted = np.sort(arr)
    print("Count:", len(arr))
    print("Min rel frac:", float(arr_sorted[0]))
    for p in [50,75,90,95,97,99,100]:
        val = np.percentile(arr_sorted, p)
        print(f"{p}th percentile: {val:.6f}")
    print("Max rel frac:", float(arr_sorted[-1]))
    print("Wrote", out_csv)

if __name__ == "__main__":
    analyze(BRAIN_FOLDER)
