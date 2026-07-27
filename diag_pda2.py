"""
深入诊断：oracle 条带可视化 + GT/贪心/约束三方对齐，定位系统性误读
"""
import os, sys, glob, re
import cv2, numpy as np, torch

PROJ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJ)
os.chdir(PROJ)

from pipeline import preprocess
from crnn import norm_twin, recognize_strip, recognize_strip_constrained
from recognize2 import load_models
import recognize2

device = 'cuda' if torch.cuda.is_available() else 'cpu'
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'feedback', 'feedback_pairs')
OUT = os.path.join(PROJ, 'diag', 'pda_oracle')
os.makedirs(OUT, exist_ok=True)

def lev(a, b):
    m, n = len(a), len(b)
    d = list(range(n + 1))
    for i in range(1, m + 1):
        prev, d[0] = d[0], i
        for j in range(1, n + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i-1] != b[j-1]))
            prev = cur
    return d[n]

def acc(pred, gt):
    return 1.0 - lev(pred, gt) / max(len(pred), len(gt)) if gt else 0.0

def get_gt(fp):
    m = re.match(r'^([A-Z0-9\-]+)_\d+\.jpg$', os.path.basename(fp))
    if not m: return None
    label = m.group(1)
    if label.endswith('-28-28'): label = label[:-3]
    return label if re.match(r'^\d{8}[A-Z]{3}\d{4}-\d{2}$', label) else None

def align(gt, pred):
    """简单逐位对齐（等长时）；不等长用 LCS 对齐标记"""
    out = []
    for i, (a, b) in enumerate(zip(gt, pred)):
        out.append(' ' if a == b else f'{i}:{a}->{b}')
    if len(gt) != len(pred):
        out.append(f'len {len(gt)}!={len(pred)}')
    return ' '.join(out) if out else 'OK'

def main():
    load_models()
    rec = recognize2._rec
    files = sorted(glob.glob(os.path.join(SRC, '*.jpg')))
    for fp in files:
        gt = get_gt(fp)
        if not gt: continue
        img = cv2.imread(fp)
        enhanced = preprocess(img)
        h, w = enhanced.shape
        boxes = []
        for hh in (32, 48, 64):
            for y1 in range(0, h - hh, 10):
                boxes.append((0, y1, w, y1 + hh))
        best = (-2.0, None, '', '')
        for box in boxes:
            x1, y1, x2, y2 = box
            strip = enhanced[y1:y2, x1:x2]
            ctext, _, _ = recognize_strip_constrained(rec, strip, device)
            if not ctext: continue
            ctext = norm_twin(ctext)
            a = acc(ctext, gt)
            if a > best[0]:
                best = (a, box, ctext, '')
        a, box, ctext, _ = best
        x1, y1, x2, y2 = box
        strip = enhanced[y1:y2, x1:x2]
        gtext = norm_twin(recognize_strip(rec, strip, device))
        cv2.imwrite(os.path.join(OUT, f'{gt}.png'), cv2.resize(strip, (w*2, (y2-y1)*2), interpolation=cv2.INTER_NEAREST))
        print(f'GT  {gt}')
        print(f'约束 {ctext}  acc={a:.2f}  [{align(gt, ctext)}]')
        print(f'贪心 {gtext}  acc={acc(gtext, gt):.2f}  [{align(gt, gtext)}]')
        print(f'框 y=[{y1},{y2}] h={y2-y1}')
        print()

if __name__ == '__main__':
    main()
