# visualize_bad_rel_frac.py  (fixed)
import os, cv2, pandas as pd, numpy as np

BASE = r"C:\Users\007\Desktop\BTD"
CSV = os.path.join(BASE, "rel_frac_stats_adaptive.csv")
OUT_DIR = os.path.join(BASE, "inspect_overlays")
os.makedirs(OUT_DIR, exist_ok=True)

# load CSV
if not os.path.isfile(CSV):
    print("CSV not found:", CSV); raise SystemExit(1)
df = pd.read_csv(CSV)

# build mean template quickly (avg first 500 brains)
brain_folder = os.path.join(BASE, "dataset", "train", "brain")
files = [os.path.join(brain_folder, f) for f in os.listdir(brain_folder) if f.lower().endswith(('.png','.jpg','.jpeg'))]
acc = None; cnt = 0
for p in files[:500]:
    im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if im is None: continue
    r = cv2.resize(im, (224,224)).astype(np.float32) / 255.0
    acc = r if acc is None else acc + r
    cnt += 1
if cnt == 0:
    print("No brain images to build template"); raise SystemExit(1)
mean_template = (acc / cnt).astype(np.float32)
roi_224 = (mean_template > 0.20).astype(np.uint8) * 255
roi_224 = cv2.morphologyEx(roi_224, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
roi_224 = cv2.erode(roi_224, np.ones((3,3), np.uint8), iterations=12)

top = df.sort_values('rel_fraction', ascending=False).head(30)
for idx, row in top.iterrows():
    fname = row['filename']
    # try in multiple places
    candidates = [
        os.path.join(BASE, "dataset", "train", "brain", fname),
        os.path.join(BASE, "image_to_be_checked", fname),
        os.path.join(BASE, "dataset", "train", fname)
    ]
    fpath = None
    for c in candidates:
        if os.path.isfile(c):
            fpath = c; break
    if fpath is None:
        continue
    img = cv2.imread(fpath)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h,w = gray.shape[:2]
    roi = cv2.resize(roi_224, (w,h), interpolation=cv2.INTER_NEAREST)
    roi = cv2.erode(roi, np.ones((3,3), np.uint8), iterations=12)
    roi_mask = (roi == 255).astype(np.uint8)
    # adaptive threshold like compute script
    blur = cv2.GaussianBlur(gray, (7,7), 0)
    otsu_val, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    above = (blur > otsu_val).astype(np.uint8)
    frac_above = float(np.sum(above[roi_mask==1]) / (roi_mask.sum() if roi_mask.sum()>0 else 1))
    if frac_above > 0.85:
        _, raw = cv2.threshold(blur, otsu_val, 255, cv2.THRESH_BINARY_INV)
        method = 'otsu_inv'
    elif frac_above < 0.01:
        raw = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 31, 10)
        method = 'adaptive'
    else:
        _, raw = cv2.threshold(blur, otsu_val, 255, cv2.THRESH_BINARY)
        method = 'otsu'
    raw_masked = cv2.bitwise_and(raw, raw, mask=(roi==255).astype(np.uint8))
    # clean
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_masked, connectivity=8)
    cleaned = np.zeros_like(raw_masked)
    for lab in range(1, num_labels):
        area = stats[lab, cv2.CC_STAT_AREA]
        if area >= 200:
            cleaned[labels==lab] = 255
    # overlay
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    roi_color = np.zeros_like(vis); roi_color[roi==255] = (0,255,0)
    mask_color = np.zeros_like(vis); mask_color[cleaned==255] = (0,0,255)
    overlay = cv2.addWeighted(vis, 0.7, roi_color, 0.3, 0)
    overlay = cv2.addWeighted(overlay, 0.8, mask_color, 0.2, 0)
    outp = os.path.join(OUT_DIR, f"{os.path.splitext(fname)[0]}_{method}_frac{row['rel_fraction']:.3f}.png")
    cv2.imwrite(outp, overlay)

print("Wrote overlays to", OUT_DIR)
