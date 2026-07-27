"""
验证：点密度行直方图能否稳定命中真码行 + 生成逐图带候选接触表供人工确认
输出 diag/pda_bands/{gt}_b{k}.png 每个候选带一张 + {gt}_rows.png 行密度曲线
"""
import os, sys, glob, re, json
import cv2, numpy as np

PROJ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJ)
os.chdir(PROJ)

from pipeline import preprocess

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'feedback', 'feedback_pairs')
OUT = os.path.join(PROJ, 'diag', 'pda_bands')
os.makedirs(OUT, exist_ok=True)

def get_gt(fp):
    m = re.match(r'^([A-Z0-9\-]+)_\d+\.jpg$', os.path.basename(fp))
    if not m: return None
    label = m.group(1)
    if label.endswith('-28-28'): label = label[:-3]
    return label if re.match(r'^\d{8}[A-Z]{3}\d{4}-\d{2}$', label) else None

def dot_row_hist(enhanced):
    """逐行点状连通域计数"""
    binary = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8, cv2.CV_32S)
    h = enhanced.shape[0]
    hist = np.zeros(h, np.float32)
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if 2 <= area <= 100 and 2 <= cw <= 16 and 2 <= ch <= 16:
            hist[y:y + ch] += 1.0 / ch
    return cv2.GaussianBlur(hist.reshape(-1, 1), (1, 15), 4).ravel()

def main():
    files = sorted(glob.glob(os.path.join(SRC, '*.jpg')))
    index = {}
    for fp in files:
        gt = get_gt(fp)
        if not gt: continue
        img = cv2.imread(fp)
        enhanced = preprocess(img)
        h, w = enhanced.shape
        hist = dot_row_hist(enhanced)
        # 找峰（非极大抑制，间距>=24px）
        order = np.argsort(-hist)
        peaks = []
        for y in order:
            if hist[y] < max(4.0, hist.max() * 0.25): break
            if all(abs(y - p) >= 24 for p in peaks):
                peaks.append(int(y))
            if len(peaks) >= 6: break
        peaks.sort()
        index[gt] = peaks
        # 保存候选带（峰±20px）接触表
        tiles = []
        for k, cy in enumerate(peaks):
            y1, y2 = max(0, cy - 20), min(h, cy + 20)
            band = enhanced[y1:y2, :]
            band = cv2.copyMakeBorder(band, 2, 2, 0, 0, cv2.BORDER_CONSTANT, value=200)
            cv2.putText(band, f'b{k} y={cy}', (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)
            tiles.append(band)
        if tiles:
            sheet = np.vstack(tiles)
            cv2.imwrite(os.path.join(OUT, f'{gt}_bands.png'), sheet)
        # 行密度曲线数值存档
        top = sorted([(round(float(hist[y]), 1), int(y)) for y in peaks], reverse=True)
        print(f'{gt}: 峰={peaks} 强度={[(v) for v,_ in top]}')
    with open(os.path.join(OUT, 'peaks.json'), 'w') as f:
        json.dump(index, f, indent=1)

if __name__ == '__main__':
    main()
