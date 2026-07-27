# beer-ocr-pda-tools

点阵喷码识别项目 — PDA（工业扫码终端）域适配工具

将 CRNN 模型适配到 PDA 扫摄像头（海康 MV-IDP5204）采集的图像。

## 背景

PDA 扫摄像头（Camera ID 2, hkscanner）采集的图像与 iPhone 照片存在域差异：
强补光灯、不同分辨率、弧面反光差异。纯合成数据无法跨越域差。

## 文件列表

| 文件 | 说明 |
|------|------|
| finetune_pda.py | PDA 微调脚本 v1（合成数据 + 低 LR） |
| finetune_pda_v2.py | PDA 微调脚本 v2（真实条带 + 强增广 + 防遗忘护栏） |
| diag_pda.py ~ diag_pda5.py | PDA 错误预算诊断工具（5 轮迭代） |
| prepare_pda_data.py | PDA 原始扫描 → 训练条带预处理 |
| pseudo_label.py | 伪标签生成 |

## 依赖

- Python 3.8+
- torch
- opencv-python
- numpy
