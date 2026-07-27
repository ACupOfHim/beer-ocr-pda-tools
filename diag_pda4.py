"""生成 17 张 PDA 图的 y 轴网格叠加（每 20px 一条线），供人工标定真码带"""
import os, sys, glob, re
import cv2, numpy as np

PROJ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJ)
os.chdir(PROJ)
from pipeline import preprocess

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'feedback', 'feedback_pairs')
OUT = os.path.join(PROJ, 'diag', 'pda_grid')
os.makedirs(OUT, exist_ok=True)

def get_gt(fp):
    m = re.match(r'^([A-Z0-9\-]+)_\d+\.jpg$', os.path.basename(fp))
    if not m: return None
    label = m.group(1)
    if label.endswith('-28-28'): label = label[:-3]
    return label if re.match(r'^\d{8}[A-Z]{3}\d{4}-\d{2}$', label) else None

for fp in sorted(glob.glob(os.path.join(SRC, '*.jpg'))):
    gt = get_gt(fp)
    if not gt: continue
    img = cv2.imread(fp)
    enhanced = preprocess(img)
    vis = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    h, w = enhanced.shape
    for y in range(0, h, 20):
        c = (0, 0, 255) if y % 100 == 0 else (0, 255, 0)
        cv2.line(vis, (0, y), (w, y), c, 1)
        cv2.putText(vis, str(y), (2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1)
    cv2.imwrite(os.path.join(OUT, f'{gt}.png'), vis)
print('done ->', OUT)
