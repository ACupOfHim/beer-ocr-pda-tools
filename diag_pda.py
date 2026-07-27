"""
PDA 域错误预算诊断（17 张标注图）
路线: A=现状滑窗(简化评分)  B=全评分滑窗(CTC×点阵×长度×格式)  C=经典点阵行检测  D=LineDetector+精修  O=oracle上限
输出: diag/pda/ 调试图 + diag_pda_results.json + 控制台汇总表
"""
import os, sys, glob, re, json
import cv2, numpy as np, torch

PROJ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJ)
os.chdir(PROJ)

from pipeline import preprocess
from crnn import norm_twin, recognize_strip, recognize_strip_constrained
from refine import ctc_score, refine_line_box, dotness
from recognize2 import load_models, detect_box
import recognize2

device = 'cuda' if torch.cuda.is_available() else 'cpu'
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'feedback', 'feedback_pairs')
OUT = os.path.join(PROJ, 'diag', 'pda')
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
    if not gt: return 0.0
    return 1.0 - lev(pred, gt) / max(len(pred), len(gt))

def get_gt(fp):
    m = re.match(r'^([A-Z0-9\-]+)_\d+\.jpg$', os.path.basename(fp))
    if not m: return None
    label = m.group(1)
    if label.endswith('-28-28'): label = label[:-3]
    return label if re.match(r'^\d{8}[A-Z]{3}\d{4}-\d{2}$', label) else None

# ---------- 路线 A：现状滑窗（prepare_pda_data 简化评分） ----------
def route_A(rec, enhanced):
    h, w = enhanced.shape
    win_h = max(24, h // 12); step = max(4, win_h // 4)
    best_s, best_box = -1e9, None
    for y1 in range(0, h - win_h, step):
        strip = enhanced[y1:y1+win_h, :]
        text, conf = ctc_score(rec, strip, device)
        if not text: continue
        s = conf + (0.3 if len(norm_twin(text)) == 17 else 0)
        if s > best_s:
            best_s = s
            y1m = max(0, y1 - win_h // 2); y2m = min(h, y1 + win_h + win_h // 2)
            best_box = (0, y1m, w, y2m)
    return best_box

# ---------- 路线 B：全评分滑窗 top3 + 精修 ----------
def route_B(rec, enhanced):
    h, w = enhanced.shape
    cands = []
    for win_h in (32, 48, 64):
        step = max(6, win_h // 4)
        for y1 in range(0, h - win_h, step):
            strip = enhanced[y1:y1+win_h, :]
            text, s = ctc_score(rec, strip, device)
            if text: cands.append((s, (0, y1, w, y1 + win_h)))
    cands.sort(key=lambda x: -x[0])
    best = (-1, None)
    for s0, box in cands[:3]:
        text, s, rbox, _ = refine_line_box(rec, enhanced, box, device)
        if s > best[0]: best = (s, rbox)
    return best[1]

# ---------- 路线 C：经典点阵行检测（域无关） ----------
def dot_row_bands(enhanced):
    binary = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8, cv2.CV_32S)
    h, w = enhanced.shape
    hist = np.zeros(h, np.float32)
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        # 点状连通域：小面积、近似方形（喷码圆点；印刷笔画/条码是大块被滤掉）
        if 2 <= area <= 100 and 2 <= cw <= 16 and 2 <= ch <= 16:
            hist[y + ch // 2] += 1
    if hist.sum() < 30: return []
    hist = cv2.GaussianBlur(hist.reshape(-1, 1), (1, 9), 3).ravel()
    thr = max(6.0, hist.max() * 0.35)
    bands, in_b, y1 = [], False, 0
    for y, v in enumerate(hist):
        if v >= thr and not in_b: in_b, y1 = True, y
        elif v < thr and in_b:
            in_b = False; bands.append((y1, y))
    if in_b: bands.append((y1, h))
    out = []
    for y1, y2 in bands:
        cy, bh = (y1 + y2) // 2, (y2 - y1) * 2
        bh = int(max(28, min(72, bh)))
        out.append((max(0, cy - bh // 2), min(h, cy + bh // 2)))
    return out

def route_C(rec, enhanced):
    bands = dot_row_bands(enhanced)
    h, w = enhanced.shape
    cands = []
    for y1, y2 in bands:
        strip = enhanced[y1:y2, :]
        text, s = ctc_score(rec, strip, device)
        if text: cands.append((s, (0, y1, w, y2)))
    cands.sort(key=lambda x: -x[0])
    best = (-1, None)
    for s0, box in cands[:3]:
        text, s, rbox, _ = refine_line_box(rec, enhanced, box, device)
        if s > best[0]: best = (s, rbox)
    return best[1]

# ---------- 路线 D：LineDetector + 精修（生产管线） ----------
def route_D(rec, enhanced):
    box = detect_box(enhanced)
    text, s, rbox, _ = refine_line_box(rec, enhanced, box, device)
    return rbox

# ---------- oracle：密集带网格 + 各路线候选，约束解码最接近 GT 者 ----------
def route_O(rec, enhanced, gt, extra_boxes):
    h, w = enhanced.shape
    boxes = list(extra_boxes)
    for hh in (32, 48, 64):
        for y1 in range(0, h - hh, 14):
            boxes.append((0, y1, w, y1 + hh))
    best = (-2.0, None, '')
    for box in boxes:
        x1, y1, x2, y2 = box
        strip = enhanced[y1:y2, x1:x2]
        if strip.size == 0: continue
        text, conf, _ = recognize_strip_constrained(rec, strip, device)
        if not text: continue
        a = acc(norm_twin(text), gt)
        if a > best[0]: best = (a, box, norm_twin(text))
    return best  # (acc, box, text)

def decode_box(rec, enhanced, box):
    x1, y1, x2, y2 = [int(v) for v in box]
    strip = enhanced[y1:y2, x1:x2]
    gtext = recognize_strip(rec, strip, device)
    ctext, cconf, _ = recognize_strip_constrained(rec, strip, device)
    return norm_twin(gtext), norm_twin(ctext) if ctext else ''

def main():
    load_models()
    rec = recognize2._rec
    files = sorted(glob.glob(os.path.join(SRC, '*.jpg')))
    routes = ['A', 'B', 'C', 'D']
    stats = {r: {'acc': [], 'exact': 0, 'n': 0} for r in routes + ['O']}
    rows = []
    for fp in files:
        gt = get_gt(fp)
        if not gt:
            print(f'SKIP {os.path.basename(fp)}'); continue
        img = cv2.imread(fp)
        enhanced = preprocess(img)
        vis = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        boxes = {}
        for r, fn in (('A', route_A), ('B', route_B), ('C', route_C), ('D', route_D)):
            try:
                box = fn(rec, enhanced)
            except Exception as e:
                print(f'  {r} 异常: {e}'); box = None
            boxes[r] = box
            if box is None:
                stats[r]['acc'].append(0.0); stats[r]['n'] += 1
                continue
            gtext, ctext = decode_box(rec, enhanced, box)
            a = acc(ctext or gtext, gt)
            stats[r]['acc'].append(a); stats[r]['n'] += 1
            if (ctext or gtext) == gt: stats[r]['exact'] += 1
        oa, obox, otext = route_O(rec, enhanced, gt, [b for b in boxes.values() if b])
        stats['O']['acc'].append(oa); stats['O']['n'] += 1
        if otext == gt: stats['O']['exact'] += 1
        colors = {'A': (0,0,255), 'B': (0,200,0), 'C': (255,0,0), 'D': (0,200,200)}
        for r, c in colors.items():
            if boxes[r]:
                x1, y1, x2, y2 = [int(v) for v in boxes[r]]
                cv2.rectangle(vis, (x1, y1), (x2, y2), c, 1)
        if obox:
            x1, y1, x2, y2 = [int(v) for v in obox]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255,0,255), 2)
        cv2.imwrite(os.path.join(OUT, os.path.basename(fp)), vis)
        row = {'file': os.path.basename(fp), 'gt': gt,
               **{r: round(stats[r]['acc'][-1], 3) for r in routes}, 'O': round(oa, 3)}
        rows.append(row)
        print(f"{gt}  A={row['A']:.2f} B={row['B']:.2f} C={row['C']:.2f} D={row['D']:.2f} O={row['O']:.2f}", flush=True)
    print('\n===== 汇总（约束解码，与GT比对） =====')
    for r in routes + ['O']:
        s = stats[r]
        m = float(np.mean(s['acc'])) if s['acc'] else 0
        print(f"路线 {r}: 字符acc={m*100:.1f}%  整串={s['exact']}/{s['n']}")
    with open(os.path.join(PROJ, 'diag_pda_results.json'), 'w', encoding='utf-8') as f:
        json.dump({'rows': rows, 'summary': {r: {'char_acc': float(np.mean(stats[r]['acc'])),
                  'exact': stats[r]['exact'], 'n': stats[r]['n']} for r in routes + ['O']}},
                  f, ensure_ascii=False, indent=1)

if __name__ == '__main__':
    main()
