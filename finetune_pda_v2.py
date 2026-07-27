"""
CRNN PDA 域适配 v2：用真实 PDA 条带 + PDA 字库合成 + 强增广微调
训练：pda_eval 16张×80 repeat + synth_pda_v2(107张, PDA字库) + synth_lines 800(防遗忘) + iPhone 真实×10(防遗忘)
无 PDA 留出验证（全进训练），用 iPhone acc 作为遗忘护栏
保存：loss 新低时写 crnn_pda.pth
"""
import os, sys, glob, random
import cv2, numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset

PROJ = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJ)
sys.path.insert(0, PROJ)

from crnn import CRNN, CHARSET, encode, decode, strip_to_tensor, norm_twin
from train_crnn import RealDS, SynthDS, load_real_items, collate, evaluate

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# ============ PDA 专用强增广 ============
def photometric_pda(img):
    """PDA 域强增广：重旋转 + 强模糊 + 宽对比度 + 高噪声 + X 裁剪抖动"""
    if random.random() < 0.7:
        ang = random.uniform(-3.0, 3.0)
        h, w = img.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderValue=200)
    if random.random() < 0.8:
        k = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), random.uniform(0.5, 2.5))
    if random.random() < 0.6:
        img = cv2.convertScaleAbs(img, alpha=random.uniform(0.55, 1.6), beta=random.randint(-45, 45))
    if random.random() < 0.6:
        noise = np.random.normal(0, random.uniform(3, 20), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if random.random() < 0.6:
        h, w = img.shape
        cut_l = int(w * random.uniform(0, 0.08))
        cut_r = int(w * random.uniform(0, 0.08))
        if cut_l + cut_r < w - 10:
            img = img[:, cut_l:w - cut_r]
    return img


# ============ PDA 真实条带数据集 ============
class PDABandDS(Dataset):
    """加载 pda_eval 真实 PDA 条带，支持 repeat + 强增广"""
    def __init__(self, files, repeat=1, aug=False):
        self.files = files
        self.repeat = repeat
        self.aug = aug

    def __len__(self):
        return len(self.files) * self.repeat

    def __getitem__(self, i):
        fp = self.files[i % len(self.files)]
        img = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
        lb_fp = fp.replace('images', 'labels').replace('.png', '.txt')
        with open(lb_fp, encoding='utf-8') as f:
            label = f.read().strip()
        if self.aug:
            img = photometric_pda(img)
        return strip_to_tensor(img), torch.tensor(encode(label), dtype=torch.long)


# ============ 定性监控：打印 PDA 训练数据解码结果 ============
@torch.no_grad()
def monitor_pda(model, files, n=8):
    """打印前 n 张 PDA 图的贪心解码结果，定性判断是否在学对方向"""
    model.eval()
    print('  [PDA monitor]', flush=True)
    for fp in files[:n]:
        img = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
        t = strip_to_tensor(img).unsqueeze(0).to(device)
        ids = model(t).argmax(2)[:, 0].cpu().numpy()
        pred = decode(ids)
        name = os.path.splitext(os.path.basename(fp))[0]
        print(f'    {name} → {pred}', flush=True)
    model.train()


# ============ 主流程 ============
def main():
    ann = sorted(glob.glob('annotations/*_enhanced.json'))
    bottles = [f for f in ann if 'bottle' in f]
    cans = [f for f in ann if 'can' in f]
    val_files = sorted(set(bottles[::5]) | set(cans[::4]))

    # PDA 真实数据：16张 × 80 repeat = 1280（强增广）
    pda_files = sorted(glob.glob('pda_eval/images/*.png'))
    pda_train = PDABandDS(pda_files, repeat=80, aug=True)

    # PDA 字库合成数据：107张（PDA 真实字符切片拼行，无额外增广——本身已有重影/洇墨）
    pda_synth_files = sorted(glob.glob('synth_pda_v2/images/*.png'))
    pda_synth = SynthDS(pda_synth_files, aug=False) if pda_synth_files else []

    # 防遗忘：合成线数据 800（无增广）
    syn_ds = SynthDS(sorted(glob.glob('synth_lines/images/*.png'))[:800], aug=False)

    # 防遗忘：iPhone 真实数据 × 10（标准增广）
    real_train = RealDS(load_real_items(ann), repeat=10, aug=True)

    datasets = [pda_train]
    if len(pda_synth):
        datasets.append(pda_synth)
        print(f'PDA字库合成 {len(pda_synth)} 张')
    datasets += [syn_ds, real_train]
    train_ds = ConcatDataset(datasets)
    loader = DataLoader(train_ds, batch_size=32, shuffle=True,
                        num_workers=0, collate_fn=collate)
    print(f'PDA真实 {len(pda_files)}×80={len(pda_train)} + PDA字库合成 {len(pda_synth)} '
          f'+ syn {len(syn_ds)} + real {len(real_train)} = {len(train_ds)}/ep, '
          f'{len(loader)} 步, device={device}')

    # 验证：iPhone 真实 val（防遗忘护栏）
    real_val = RealDS(load_real_items(val_files), repeat=1, aug=False)

    model = CRNN().to(device)
    model.load_state_dict(torch.load('crnn.pth', map_location=device))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-5)
    EPOCHS = 30
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    T = model.seq_len()

    base_r, base_re = evaluate(model, real_val, n=100)
    print(f'微调前: iPhone acc={base_r*100:.1f}%/{base_re*100:.0f}%', flush=True)
    monitor_pda(model, pda_files, n=8)

    best_loss = float('inf')
    for ep in range(EPOCHS):
        model.train()
        tot = 0.0
        for xs, ycat, ylen in loader:
            xs = xs.to(device)
            logits = model(xs)
            ilen = torch.full((xs.size(0),), T, dtype=torch.long)
            loss = ctc(logits.log_softmax(2), ycat.to(device), ilen, ylen)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item()
        sched.step()

        r_acc, r_exact = evaluate(model, real_val, n=100)
        avg_loss = tot / len(loader)
        print(f'ep{ep+1:02d}/{EPOCHS} loss={avg_loss:.4f} | iPhone {r_acc*100:.1f}%/{r_exact*100:.0f}%', flush=True)

        if (ep + 1) % 5 == 0:
            monitor_pda(model, pda_files, n=8)

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), 'crnn_pda.pth')
            print(f'  ↑ loss 新低 {avg_loss:.4f}, 保存 crnn_pda.pth', flush=True)

    print(f'\nDone. 最佳 loss={best_loss:.4f}, crnn_pda.pth 已保存')


if __name__ == '__main__':
    main()
