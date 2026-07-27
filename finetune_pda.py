"""
CRNN PDA 域适配：从生产模型 crnn.pth 低 LR 微调
训练: synth_pda(2723, aug) + synth_lines 800(防遗忘) + iPhone 真实×12(防遗忘)
验证: pda_eval 16 张真实 GT 带（纯留出，绝不参与训练）+ iPhone 真实 val（回归护栏）
保存: PDA acc 超基线才写 crnn_pda.pth
"""
import os, sys, glob
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset

PROJ = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJ)
sys.path.insert(0, PROJ)

from crnn import CRNN
from train_crnn import RealDS, SynthDS, load_real_items, collate, evaluate

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def main():
    ann = sorted(glob.glob('annotations/*_enhanced.json'))
    bottles = [f for f in ann if 'bottle' in f]
    cans = [f for f in ann if 'can' in f]
    val_files = sorted(set(bottles[::5]) | set(cans[::4]))

    pda_train = SynthDS(sorted(glob.glob('synth_pda/images/*.png')), aug=True)
    syn_ds = SynthDS(sorted(glob.glob('synth_lines/images/*.png'))[:800], aug=False)
    real_train = RealDS(load_real_items(ann), repeat=12, aug=True)
    train_ds = ConcatDataset([pda_train, syn_ds, real_train])

    pda_val = SynthDS(sorted(glob.glob('pda_eval/images/*.png')), aug=False)
    real_val = RealDS(load_real_items(val_files), repeat=1, aug=False)

    loader = DataLoader(train_ds, batch_size=32, shuffle=True,
                        num_workers=0, collate_fn=collate)
    print(f'pda合成 {len(pda_train)} + syn {len(syn_ds)} + real {len(real_train)} '
          f'= {len(train_ds)}/ep, {len(loader)} 步, device={device}')

    model = CRNN().to(device)
    model.load_state_dict(torch.load('crnn.pth', map_location=device))
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-5)
    EPOCHS = 10
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    T = model.seq_len()

    base_p, base_pe = evaluate(model, pda_val, n=100)
    base_r, base_re = evaluate(model, real_val, n=100)
    print(f'微调前: PDA acc={base_p*100:.1f}%/{base_pe*100:.0f}% | iPhone acc={base_r*100:.1f}%/{base_re*100:.0f}%', flush=True)
    best = base_p
    for ep in range(EPOCHS):
        model.train()
        tot = 0.0
        for xs, ycat, ylen in loader:
            xs = xs.to(device)
            logits = model(xs)
            ilen = torch.full((xs.size(0),), T, dtype=torch.long)
            loss = ctc(logits.log_softmax(2), ycat.to(device), ilen, ylen)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item()
        sched.step()
        p_acc, p_exact = evaluate(model, pda_val, n=100)
        r_acc, r_exact = evaluate(model, real_val, n=100)
        s_acc, _ = evaluate(model, SynthDS(sorted(glob.glob('synth_pda/images/*.png'))[:200], aug=False), n=200)
        print(f'ep{ep+1:02d} loss={tot/len(loader):.3f} | PDA {p_acc*100:.1f}%/{p_exact*100:.0f}% '
              f'| iPhone {r_acc*100:.1f}%/{r_exact*100:.0f}% | 合成 {s_acc*100:.1f}%', flush=True)
        if p_acc > best:
            best = p_acc
            torch.save(model.state_dict(), 'crnn_pda.pth')
            print(f'  ↑ PDA acc={p_acc*100:.1f}%, 保存 crnn_pda.pth', flush=True)
    print(f'\nDone. 最佳 PDA acc={best*100:.1f}% (基线 {base_p*100:.1f}%)')
    if best <= base_p:
        print('未超过基线，未生成 crnn_pda.pth')

if __name__ == '__main__':
    main()
