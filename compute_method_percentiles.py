# compute_method_percentiles.py
import os, cv2, numpy as np
from tqdm import tqdm

BASE_DIR = r"C:\Users\amits\Desktop\BTD"
BRAIN_FOLDER = os.path.join(BASE_DIR, "dataset", "train", "brain")
OUT_CSV = os.path.join(BASE_DIR, "method_percentiles.csv")

def methods_masks(gray):
    res = {}
    blur = cv2.GaussianBlur(gray, (7,7), 0)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    res['otsu'] = otsu
    otsu_val, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, otsu_inv = cv2.threshold(blur, otsu_val, 255, cv2.THRESH_BINARY_INV)
    res['otsu_inverted'] = otsu_inv
    res['adaptive_mean'] = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 31, 10)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray)
    _, cl_otsu = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    res['clahe_otsu'] = cl_otsu
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15,15))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    v = np.percentile(tophat, 90)
    _, th = cv2.threshold(tophat, max(5, int(v*0.5)), 255, cv2.THRESH_BINARY)
    res['tophat'] = th
    g1 = cv2.GaussianBlur(gray, (3,3), 1)
    g2 = cv2.GaussianBlur(gray, (11,11), 5)
    dog = cv2.subtract(g1, g2)
    dog = cv2.normalize(dog, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, dmask = cv2.threshold(dog, int(np.mean(dog)+0.5*np.std(dog)), 255, cv2.THRESH_BINARY)
    res['dog'] = dmask
    return res

def main():
    files = [os.path.join(BRAIN_FOLDER, f) for f in os.listdir(BRAIN_FOLDER)
             if f.lower().endswith(('.png','.jpg','.jpeg','.bmp','.tiff'))]
    if not files:
        print("No brain images found in", BRAIN_FOLDER); return
    stats = {m: {'white': [], 'rel': []} for m in ['otsu','otsu_inverted','adaptive_mean','clahe_otsu','tophat','dog']}
    # Use a rough brain ROI as whole image (since we only want within-brain stats)
    for p in tqdm(files):
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if im is None: continue
        h,w = im.shape[:2]
        masks = methods_masks(im)
        brain_area = h*w
        for m,mask in masks.items():
            white = int(np.sum(mask==255))
            rel = white/float(brain_area)
            stats[m]['white'].append(white)
            stats[m]['rel'].append(rel)
    # compute percentiles
    import csv
    percentiles = [50,75,90,95,97,99]
    rows = []
    for m in stats:
        whites = np.array(stats[m]['white'])
        rels = np.array(stats[m]['rel'])
        row = {'method': m}
        for pctl in percentiles:
            row[f'white_p{pctl}'] = int(np.percentile(whites, pctl))
            row[f'rel_p{pctl}'] = float(np.percentile(rels, pctl))
        rows.append(row)
    # write CSV
    keys = ['method'] + [f'white_p{p}' for p in percentiles] + [f'rel_p{p}' for p in percentiles]
    with open(OUT_CSV,'w',newline='') as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print("Wrote percentiles to", OUT_CSV)

if __name__ == "__main__":
    main()
