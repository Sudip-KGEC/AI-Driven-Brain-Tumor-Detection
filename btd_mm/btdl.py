# python btdl.py
import os
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from skimage.metrics import structural_similarity as ssim
import serial

# ---------------- CONFIG ----------------
BASE_DIR = r"C:\Users\amits\Desktop\BTD"
MODEL_PATH = os.path.join(BASE_DIR, "brain_classifier.pth")
IMAGE_FOLDER = os.path.join(BASE_DIR, "image_to_be_checked")
DATASET_FOLDER = os.path.join(BASE_DIR, "dataset")
ARDUINO_PORT = 'COM7'   # change to your COM if different
ARDUINO_BAUD = 9600

# thresholds (tuned)
BRAIN_PROB_THRESHOLD = 0.85
SSIM_THRESHOLD = 0.07
COMBINED_WEIGHT_CLASS = 0.45
COMBINED_WEIGHT_FEATURE = 0.40
COMBINED_WEIGHT_SSIM = 0.15
COMBINED_THRESHOLD = 0.82
FEATURE_SIM_MIN_FOR_BRAIN = 0.80
FEATURE_SIM_MIN_FOR_TUMOR = 0.82
MEAN_INTENSITY_MIN = 5
MEAN_INTENSITY_MAX = 250

ERODE_PIX = 10
MIN_COMPONENT_AREA = 500

METHOD_THRESHOLDS = {
    'clahe_otsu': {'abs': 12000, 'rel': 0.25},
    'tophat'   : {'abs': 6000,  'rel': 0.08},
    'dog'      : {'abs': 3000,  'rel': 0.03},
}
FALLBACK_OTSUTHRESH = {'abs': 20000, 'rel': 0.35}
MIN_SENSITIVE_METHODS_TO_AGREE = 2

# ---------------- Serial helper (open once) ----------------
class Arduino:
    def __init__(self, port, baud=9600, timeout=1.0):
        self.port = port
        self.baud = baud
        self.timeout = timeout
        self.ser = None
        self.open()

    def open(self):
        try:
            self.ser = serial.Serial(
                self.port, self.baud, timeout=self.timeout
            )
            time.sleep(2.0)  # Give the connection time to establish
            self._drain()
            print(f"[SER] Opened {self.port}")
        except Exception as e:
            print("[SER] Open failed:", e)
            self.ser = None

    def _drain(self):
        try:
            if self.ser and self.ser.in_waiting:
                time.sleep(0.05)
                while self.ser.in_waiting:
                    _ = self.ser.readline()
        except Exception:
            pass

    def send(self, b):
        if not self.ser:
            print("[SER] Not connected")
            return False
        try:
            self.ser.write(b)
            self.ser.flush()  # Force send the data
            time.sleep(0.05)
            # print any Arduino replies
            if self.ser.in_waiting:
                while self.ser.in_waiting:
                    line = self.ser.readline().decode(errors='replace').strip()
                    if line:
                        print("[ARDUINO]", line)
            return True
        except Exception as e:
            print("[SER] Write failed:", e)
            return False

    def close(self):
        try:
            if self.ser:
                self.ser.close()
                print("[SER] Closed")
        except:
            pass

# ---------------- utility functions (masks, template, features) ----------------
def find_first_image(folder):
    if not os.path.isdir(folder):
        return None
    for f in os.listdir(folder):
        if f.lower().endswith(('.png','.jpg','.jpeg')):
            return os.path.join(folder, f)
    return None

def load_classifier(model_path, device='cpu'):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device).eval()
    return model

def build_mean_brain_template(brain_folder, size=(224,224), max_images=400):
    imgs = []
    if not os.path.isdir(brain_folder):
        return None
    for f in os.listdir(brain_folder)[:max_images]:
        if not f.lower().endswith(('.png','.jpg','.jpeg')): continue
        im = cv2.imread(os.path.join(brain_folder, f), cv2.IMREAD_GRAYSCALE)
        if im is None: continue
        imgs.append(cv2.resize(im, size))
    if not imgs: return None
    return np.mean(np.stack(imgs), axis=0).astype(np.float32)/255.0

def template_to_roi(template, thr=0.2, erode_px=ERODE_PIX):
    if template is None:
        return np.ones((224,224), dtype=np.uint8)*255
    mask = (template > thr).astype(np.uint8)*255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
    if erode_px>0:
        mask = cv2.erode(mask, np.ones((3,3), np.uint8), iterations=erode_px)
    return mask

def clean_mask(mask, min_area=MIN_COMPONENT_AREA):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = np.zeros_like(mask, np.uint8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels==i] = 255
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))

# mask methods
def otsu_mask(gray):
    _, m = cv2.threshold(cv2.GaussianBlur(gray,(7,7),0),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    return m
def otsu_inverted_mask(gray):
    blur = cv2.GaussianBlur(gray,(7,7),0)
    thr,_ = cv2.threshold(blur,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    _,m = cv2.threshold(blur,thr,255,cv2.THRESH_BINARY_INV)
    return m
def adaptive_mean_mask(gray):
    blur = cv2.GaussianBlur(gray,(7,7),0)
    return cv2.adaptiveThreshold(blur,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY,31,10)
def clahe_otsu_mask(gray):
    cl = cv2.createCLAHE(2.0,(8,8)).apply(gray)
    _,m = cv2.threshold(cl,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    return m
def tophat_mask(gray):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15))
    t = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    _,m = cv2.threshold(t, max(5,int(np.percentile(t,90)*0.5)),255,cv2.THRESH_BINARY)
    return m
def dog_mask(gray):
    g1 = cv2.GaussianBlur(gray,(3,3),1)
    g2 = cv2.GaussianBlur(gray,(11,11),5)
    d = cv2.subtract(g1,g2)
    d = cv2.normalize(d,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
    _,m = cv2.threshold(d, int(np.mean(d)+0.5*np.std(d)),255,cv2.THRESH_BINARY)
    return m

# feature extractor and centroid
def build_feature_extractor_and_centroid(device, folder, max_images=400):
    base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    extractor = torch.nn.Sequential(*list(base.children())[:-1]).to(device)
    extractor.eval()
    feats = []
    tf = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
                             transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])])
    if not os.path.isdir(folder): return extractor, None
    for f in os.listdir(folder)[:max_images]:
        if not f.lower().endswith(('.png','.jpg','.jpeg')): continue
        try:
            im = Image.open(os.path.join(folder,f)).convert('RGB')
        except Exception:
            continue
        t = tf(im).unsqueeze(0).to(device)
        with torch.no_grad():
            v = extractor(t).reshape(-1).cpu().numpy()
        if np.linalg.norm(v)>0:
            feats.append(v / np.linalg.norm(v))
    if not feats: return extractor, None
    centroid = np.mean(np.stack(feats), axis=0)
    centroid /= np.linalg.norm( centroid)
    return extractor, centroid

def extract_image_feature(extractor, img, device):
    tf = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
                             transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])])
    t = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        v = extractor(t).reshape(-1).cpu().numpy()
    return v / np.linalg.norm(v)

# ---------------- MAIN ----------------
def main():
    # open serial once
    ar = Arduino(ARDUINO_PORT, ARDUINO_BAUD)
    # send "no brain" / idle command.
    ar.send(b'2')

    img_path = find_first_image(IMAGE_FOLDER)
    if not img_path:
        print("Processing: (no image found)")
        print("Status: {No brain detected}")
        ar.send(b'2')
        time.sleep(11.0) # MODIFIED: Wait 11s
        ar.close()
        return

    # Print processing line requested
    print("Processing:", img_path)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if not os.path.isfile(MODEL_PATH):
        print("Status: {No brain detected}")
        ar.send(b'2')
        time.sleep(11.0) # MODIFIED: Wait 11s
        ar.close()
        return

    model = load_classifier(MODEL_PATH, device)
    extractor, centroid = build_feature_extractor_and_centroid(device, os.path.join(DATASET_FOLDER,"train","brain"))
    template = build_mean_brain_template(os.path.join(DATASET_FOLDER,"train","brain"))
    roi_224 = template_to_roi(template)

    # classify
    try:
        pil = Image.open(img_path).convert('RGB')
    except Exception as e:
        print(f"Error opening image {img_path}: {e}")
        print("Status: {No brain detected}")
        ar.send(b'2')
        time.sleep(11.0) # MODIFIED: Wait 11s
        ar.close()
        return
        
    tf_cls = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
                                 transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])])
    t = tf_cls(pil).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(t)
        probs = torch.softmax(logits, dim=1).cpu().numpy().flatten()
    brain_prob = float(probs[0])

    feature_sim = None
    if centroid is not None:
        feat = extract_image_feature(extractor, pil, device)
        feature_sim = float(np.dot(feat, centroid))

    try:
        gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if gray is None: raise Exception("CV2 failed to read image")
        mean_intensity = float(np.mean(gray))
    except Exception as e:
        print(f"Error reading image with CV2 {img_path}: {e}")
        print("Status: {No brain detected}")
        ar.send(b'2')
        time.sleep(11.0) # MODIFIED: Wait 11s
        ar.close()
        return

    ssim_val = None
    if template is not None:
        ssim_val = float(ssim(template, cv2.resize(gray,(224,224))/255.0, data_range=1.0))

    # combined score (normalize weights over available metrics)
    metrics = []; weights = []
    if brain_prob is not None:
        metrics.append(brain_prob); weights.append(COMBINED_WEIGHT_CLASS)
    if feature_sim is not None:
        metrics.append(feature_sim); weights.append(COMBINED_WEIGHT_FEATURE)
    if ssim_val is not None:
        metrics.append(ssim_val); weights.append(COMBINED_WEIGHT_SSIM)
    
    if not weights:
         combined = 0.0 # Handle case where no metrics are available
    else:
        weights = np.array(weights); weights = weights / weights.sum()
        combined = float(np.dot(weights, np.array(metrics)))

    # brain detection guards
    mean_ok = (MEAN_INTENSITY_MIN <= mean_intensity <= MEAN_INTENSITY_MAX)
    feature_ok = (feature_sim is None) or (feature_sim >= FEATURE_SIM_MIN_FOR_BRAIN)
    ssim_ok = (ssim_val is None) or (ssim_val >= SSIM_THRESHOLD)
    classifier_ok = (brain_prob >= BRAIN_PROB_THRESHOLD)
    brain_detected = mean_ok and classifier_ok and ssim_ok and (combined >= COMBINED_THRESHOLD) and feature_ok

    if not brain_detected:
        print("Status: {No brain detected}")
        ar.send(b'2')
        time.sleep(11.0) # MODIFIED: Wait 11s
        ar.close()
        return

    # proceed to tumor detection
    roi_full = cv2.resize(roi_224, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
    brain_area = int(np.sum(roi_full==255))
    if brain_area == 0:
        print("Status: {No brain detected}")
        ar.send(b'2')
        time.sleep(11.0) # MODIFIED: Wait 11s
        ar.close()
        return

    methods = {
        'otsu': otsu_mask,
        'otsu_inverted': otsu_inverted_mask,
        'adaptive_mean': adaptive_mean_mask,
        'clahe_otsu': clahe_otsu_mask,
        'tophat': tophat_mask,
        'dog': dog_mask
    }

    results = {}
    for name, fn in methods.items():
        raw = fn(gray)
        masked = cv2.bitwise_and(raw, raw, mask=(roi_full//255).astype(np.uint8))
        cleaned = clean_mask(masked)
        white = int(np.sum(cleaned==255))
        rel = white / float(brain_area) if brain_area > 0 else 0.0
        results[name] = {'white': white, 'rel': rel}

    passed = []
    for m in ('clahe_otsu','tophat','dog'):
        r = results[m]; th = METHOD_THRESHOLDS.get(m, {'abs':0,'rel':0})
        if r['white'] >= th['abs'] and r['rel'] >= th['rel']:
            passed.append((m, r['white'], r.get('rel', 0)))

    # decide tumor
    feature_ok_for_tumor = (feature_sim is None) or (feature_sim >= FEATURE_SIM_MIN_FOR_TUMOR)
    tumor_detected = False
    if len(passed) >= MIN_SENSITIVE_METHODS_TO_AGREE and any(p[0] in ('tophat','dog') for p in passed) and feature_ok_for_tumor:
        tumor_detected = True
    elif len(passed) == 1 and feature_ok_for_tumor:
        mname, mw, mr = passed[0]
        if mname in ('tophat','dog'):
            tumor_detected = True
        else:
            if (mw >= 20000) or (mr >= 0.35):
                tumor_detected = True
    else:
        otsu_info = results.get('otsu', {'white': 0, 'rel': 0.0}) # Safety get
        if otsu_info['white'] >= FALLBACK_OTSUTHRESH['abs'] and otsu_info['rel'] >= FALLBACK_OTSUTHRESH['rel'] and feature_ok_for_tumor:
            tumor_detected = True
            passed.append(('otsu_fallback', otsu_info['white'], otsu_info['rel']))

    # final output + LED command
    if tumor_detected:
        print("Status: {Brain tumor detected}")
        ar.send(b'1')  # tumor LED
    else:
        print("Status: {No tumor detected}")
        ar.send(b'0')  # OK LED

    time.sleep(11.0) # MODIFIED: Wait 11s
    ar.close()

if __name__ == "__main__":
    main()