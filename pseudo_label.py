"""
PDA 伪标签：用训好的 crnn_pda.pth 在 120 张无标注原始扫描上推理
定位：dot_rows 点阵行检测找候选条带 → CRNN 评分选最优 → 约束束搜索解码
输出：pseudo_pda/images/*.png + pseudo_pda/labels/*.txt
保留置信度 > 0.80 的伪标签
"""
import os, sys, glob
import cv2, numpy as np
import torch

PROJ = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJ)
sys.path.insert(0, PROJ)

from pipeline import preprocess
from crnn import CRNN, recognize_strip_constrained, norm_twin
from refine import dotness

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# ====== 点阵行检测（同 gen_pda_data.py dot_rows）======
def dot_rows(enhanced):
    binary = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8, cv2.CV_32S)
    h = enhanced.shape[0]
    hist = np.zeros(h, np.float32)
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if 2 <= area <= 100 and 2 <= cw <= 16 and 2 <= ch <= 16:
            hist[y + ch // 2] += 1
    if hist.sum() < 30: return []
    hist = cv2.GaussianBlur(hist.reshape(-1, 1), (1, 9), 3).ravel()
    thr = max(6.0, hist.max() * 0.35)
    rows, in_b, y1 = [], False, 0
    for y, v in enumerate(hist):
        if v >= thr and not in_b: in_b, y1 = True, y
        elif v < thr and in_b:
            in_b = False; rows.append((y1, y))
    if in_b: rows.append((y1, h))
    return rows


def main():
    model = CRNN().to(device)
    pth = 'crnn_pda.pth' if os.path.exists('crnn_pda.pth') else 'crnn.pth'
    model.load_state_dict(torch.load(pth, map_location=device))
    model.eval()
    print(f'加载 {pth}')

    SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'feedback', 'pda_raw')
    files = sorted(glob.glob(os.path.join(SRC, '*.jpg')))
    print(f'共 {len(files)} 张原始扫描')

    os.makedirs('pseudo_pda/images', exist_ok=True)
    os.makedirs('pseudo_pda/labels', exist_ok=True)

    made = 0
    for i, fp in enumerate(files):
        img = cv2.imread(fp)
        if img is None: continue
        enhanced = preprocess(img)
        rows = dot_rows(enhanced)
        if not rows:
            continue

        best_text, best_conf, best_band = None, 0.0, None
        for y1, y2 in rows:
            # 扩展 y 范围留余量
            y1e = max(0, y1 - 10)
            y2e = min(enhanced.shape[0], y2 + 10)
            band = enhanced[y1e:y2e, :]
            if band.size == 0: continue

            text, conf, _ = recognize_strip_constrained(model, band, device)
            text = norm_twin(text)
            # 评分 = 约束解码置信度 × 点阵度
            dn = dotness(band)
            score = conf * (0.4 + 0.6 * dn)
            if score > best_conf:
                best_conf = score
                best_text = text
                best_band = band

        if best_text and best_conf > 0.80 and len(best_text) == 18:
            name = f'{made:05d}'
            cv2.imwrite(f'pseudo_pda/images/{name}.png', best_band)
            with open(f'pseudo_pda/labels/{name}.txt', 'w') as f:
                f.write(best_text)
            made += 1
            if made <= 5 or made % 20 == 0:
                print(f'  [{made}] conf={best_conf:.3f} text={best_text}')

    print(f'\n完成！{made} 条高置信度伪标签存入 pseudo_pda/')
    print(f'可加入 finetune_pda_v2.py 训练：')
    print(f'  pseudo_files = sorted(glob.glob(\'pseudo_pda/images/*.png\'))')
    print(f'  pda_train = ConcatDataset([pda_train, SynthDS(pseudo_files, aug=True)])')


if __name__ == '__main__':
    main()
