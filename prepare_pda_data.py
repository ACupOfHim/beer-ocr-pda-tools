"""
Smart crop for PDA images: use CRNN confidence to find best text row.
Sliding window + CTC confidence + format score = best crop.
"""
import os, sys, glob, re, shutil
import cv2, numpy as np
import torch

PROJ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJ)
os.chdir(PROJ)

from pipeline import preprocess
from crnn import CRNN, strip_to_tensor, decode
from refine import ctc_score
from recognize2 import load_models, norm_twin

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def best_crop(enhanced, rec, label):
    """Slide window over image, pick crop with highest CTC confidence."""
    h, w = enhanced.shape
    win_h = max(24, h // 12)
    step = max(4, win_h // 4)

    best_score = -1e9
    best_crop = None

    for y1 in range(0, h - win_h, step):
        y2 = y1 + win_h
        strip = enhanced[y1:y2, :]

        text, conf = ctc_score(rec, strip, device)
        if not text:
            continue

        text = norm_twin(text)
        score = conf

        # Bonus for correct length
        if len(text) == 17:
            score += 0.3

        if score > best_score:
            best_score = score
            # Generous margin around the window
            y1_m = max(0, y1 - win_h // 2)
            y2_m = min(h, y2 + win_h // 2)
            best_crop = enhanced[y1_m:y2_m, :]

    return best_crop, best_score

def prepare():
    src_dir = os.path.join(PROJ, '..', 'feedback', 'feedback_pairs')
    out_dir = os.path.join(PROJ, "pda_lines")
    os.makedirs(f"{out_dir}/images", exist_ok=True)
    os.makedirs(f"{out_dir}/labels", exist_ok=True)

    load_models()
    from recognize2 import _rec
    rec = _rec

    files = sorted(glob.glob(os.path.join(src_dir, "*.jpg")))
    ok = 0
    skip = 0
    for fp in files:
        base = os.path.basename(fp)
        m = re.match(r'^([A-Z0-9\-]+)_\d+\.jpg$', base)
        if not m:
            print(f"  SKIP (bad filename): {base}")
            skip += 1
            continue
        label = m.group(1)

        if not re.match(r'^\d{8}[A-Z]{3}\d{4}-\d{2}$', label):
            print(f"  SKIP (bad label): {label}  <- {base}")
            skip += 1
            continue

        valid_chars = set('0123456789ABCDEF-')
        unknown = set(label) - valid_chars
        if unknown:
            print(f"  SKIP (unknown chars {unknown}): {label}  <- {base}")
            skip += 1
            continue

        img_bgr = cv2.imread(fp)
        if img_bgr is None:
            print(f"  SKIP (cant read): {base}")
            skip += 1
            continue

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        enhanced = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(4, 4)).apply(gray)

        crop, score = best_crop(enhanced, rec, label)
        if crop is None:
            print(f"  SKIP (no crop found): {label}")
            skip += 1
            continue

        strip_rs = cv2.resize(crop, (192, 32), interpolation=cv2.INTER_AREA)
        safe_name = f"{label}_{ok:03d}"
        cv2.imwrite(f"{out_dir}/images/{safe_name}.png", strip_rs)
        with open(f"{out_dir}/labels/{safe_name}.txt", 'w', encoding='utf-8') as f:
            f.write(label)
        ok += 1
        print(f"  OK {label}  (score={score:.2f})")

    print(f"\nDone: {ok} ok, {skip} skipped")

if __name__ == '__main__':
    prepare()
