"""
真实上限测量：人工 GT 带 → ①直接裁剪 ②弧线拉平裁剪 → CRNN 贪心/约束解码
验证"模型本身是好的"假设；若拉平后准确率高 → 瓶颈=定位+拉平，模型无需重训
"""
import os, sys, glob, re, json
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
OUT = os.path.join(PROJ, 'diag', 'pda_flat')
os.makedirs(OUT, exist_ok=True)

# 人工标定的真码带（y1, y2），x 全宽
GT_BOX = {
    '20250613CCA2107-28': (250, 300),
    '20250614CCA1124-28': (225, 290),
    '20250615CCA0651-28': (270, 305),
    '20250712CCA1908-28': (240, 305),
    '20250719EAA1822-28': (225, 295),
    '20250721EBA2114-28': (200, 255),
    '20250723EBA1112-28': (85, 135),
    '20250724EBA0519-28': (340, 400),
    '20250811CCA0606-28': (312, 348),
    '20250811FBA0405-28': (215, 280),
    '20250815CCA1206-28': (265, 325),
    '20250820EAA0747-28': (210, 270),
    '20250826FAA1156-28': (195, 270),
    '20260427CCA0921-28': (235, 300),
    '20260613CCA1011-28': (290, 345),
    '20260619FAA1900-28': (210, 280),
}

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

def flatten_arc(band, out_h=48):
    """按列估计码行中心 y(x)，逐列搬移拉平弧线"""
    h, w = band.shape
    binary = cv2.adaptiveThreshold(band, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)
    n, _, stats, cents = cv2.connectedComponentsWithStats(binary, 8, cv2.CV_32S)
    # 点状连通域质心
    pts = []
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if 2 <= area <= 150 and 2 <= cw <= 20 and 2 <= ch <= 20:
            pts.append((cents[i][0], cents[i][1]))
    if len(pts) < 40:
        return cv2.resize(band, (w, out_h), interpolation=cv2.INTER_AREA)
    pts = np.array(pts)
    # 分 bin 取中位 y
    nbins = max(8, w // 24)
    edges = np.linspace(0, w, nbins + 1)
    cy = np.full(nbins, np.nan)
    for b in range(nbins):
        m = (pts[:, 0] >= edges[b]) & (pts[:, 0] < edges[b + 1])
        if m.sum() >= 3:
            cy[b] = np.median(pts[m, 1])
    # 填补空 bin + 平滑
    xs = np.arange(nbins)
    ok = ~np.isnan(cy)
    if ok.sum() < 4:
        return cv2.resize(band, (w, out_h), interpolation=cv2.INTER_AREA)
    cy = np.interp(xs, xs[ok], cy[ok])
    k = min(7, nbins // 2 * 2 + 1)
    cy = cv2.GaussianBlur(cy.reshape(1, -1), (k, 1), 0).ravel()
    col_cy = np.interp(np.arange(w), (xs + 0.5) * (w / nbins), cy)
    # 逐列搬移：目标条带中心 out_h/2（向量化 gather）
    shift = np.round(out_h / 2 - col_cy).astype(int)          # (w,)
    ys = np.arange(out_h)[:, None] - shift[None, :]           # (out_h, w)
    valid = (ys >= 0) & (ys < h)
    ys_c = np.clip(ys, 0, h - 1)
    out = np.where(valid, band[ys_c, np.arange(w)[None, :]], 128).astype(np.uint8)
    return out

def main():
    load_models()
    rec = recognize2._rec
    results = []
    tot = {'straight_g': [], 'straight_c': [], 'flat_g': [], 'flat_c': []}
    exact = {k: 0 for k in tot}
    for gt, (y1, y2) in GT_BOX.items():
        fp = glob.glob(os.path.join(SRC, gt + '_*.jpg')) or glob.glob(os.path.join(SRC, gt + '-28_*.jpg'))
        fp = fp[0]
        img = cv2.imread(fp)
        enhanced = preprocess(img)
        band = enhanced[y1:y2, :]
        flat = flatten_arc(band)
        cv2.imwrite(os.path.join(OUT, f'{gt}_flat.png'),
                    cv2.resize(flat, (flat.shape[1]*2, flat.shape[0]*2), interpolation=cv2.INTER_NEAREST))
        row = {'gt': gt}
        for tag, strip in (('straight', band), ('flat', flat)):
            g = norm_twin(recognize_strip(rec, strip, device))
            c, _, _ = recognize_strip_constrained(rec, strip, device)
            c = norm_twin(c) if c else ''
            row[f'{tag}_g'] = g; row[f'{tag}_c'] = c
            tot[f'{tag}_g'].append(acc(g, gt)); tot[f'{tag}_c'].append(acc(c, gt))
            if g == gt: exact[f'{tag}_g'] += 1
            if c == gt: exact[f'{tag}_c'] += 1
        results.append(row)
        print(f"{gt}")
        print(f"  直裁  贪心={row['straight_g']} ({tot['straight_g'][-1]:.2f})")
        print(f"       约束={row['straight_c']} ({tot['straight_c'][-1]:.2f})")
        print(f"  拉平  贪心={row['flat_g']} ({tot['flat_g'][-1]:.2f})")
        print(f"       约束={row['flat_c']} ({tot['flat_c'][-1]:.2f})", flush=True)
    n = len(GT_BOX)
    print('\n===== 真实上限（人工 GT 带） =====')
    for k in tot:
        print(f"{k:12s}: 字符acc={np.mean(tot[k])*100:.1f}%  整串={exact[k]}/{n}")
    with open(os.path.join(PROJ, 'diag_pda_ceiling.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=1)

if __name__ == '__main__':
    main()
