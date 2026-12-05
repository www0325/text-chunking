# -*- coding: utf-8 -*-
"""绘制"实验怎么跑、为什么 CPU 够用"的说明图。数字全部来自 runs/ 与本机实测。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/figs/fig4_how_it_ran.png"
cost = json.loads((ROOT / "runs/cost_measured.json").read_text(encoding="utf-8"))
nat = sum(cost["natural"].values())
sti = sum(cost["stitched"].values())

fig = plt.figure(figsize=(15, 7.4), dpi=200)
fig.patch.set_facecolor("white")

ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 15); ax.set_ylim(0, 7.4); ax.axis("off")

INK, MUTED, LINE = "#111111", "#5c5c5c", "#bbbbbb"

ax.text(0.45, 7.02, "一次实验的五个环节，以及它为什么在 2 核 CPU 上跑得动", fontsize=19, color=INK, weight="bold")
ax.text(0.45, 6.62, "横轴为执行顺序，方框内的数字是实测值；机器为 2 核 / 3 GB / 无 GPU，torch 线程数设为 2",
        fontsize=11, color=MUTED)

boxes = [
    ("① 语料解析", "3,148 + 2,626 篇原始", "→ 644 / 661 篇合格", "1 秒"),
    ("② 数据划分", "200 主实验 · 300 训练", "100 跨月 · 60 拼接", "0.3 秒"),
    ("③ 五策略切分", "S1–S5 × 两组文档", "统一 300 / 450 / 80 字", "秒级"),
    ("④ 向量编码", "bge-small，23.95M 参数", "块 2,000 · 句 11,600", f"{nat + sti:.0f} 秒（编码 148 秒）"),
    ("⑤ 检索评测", "余弦排序 + 按篇重采样", "2,600 次命中判定", "10 秒"),
]
w, gap, y0, h = 2.50, 0.38, 4.28, 1.72
for i, (title, l1, l2, t) in enumerate(boxes):
    x = 0.45 + i * (w + gap)
    ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc="#f5f5f5", ec=LINE, lw=1.1))
    ax.text(x + 0.16, y0 + h - 0.34, title, fontsize=13.5, color=INK, weight="bold")
    ax.text(x + 0.16, y0 + h - 0.78, l1, fontsize=10.5, color="#333333")
    ax.text(x + 0.16, y0 + h - 1.10, l2, fontsize=10.5, color="#333333")
    ax.text(x + 0.16, y0 + 0.16, t, fontsize=10.2, color=MUTED)
    if i < len(boxes) - 1:
        ax.add_patch(FancyArrowPatch((x + w + 0.04, y0 + h / 2), (x + w + gap - 0.04, y0 + h / 2),
                                     arrowstyle="-|>,head_length=7,head_width=4", color="#666666", lw=1.2))

cards = [
    ("算力需求的绝对量", [
        ("编码器 23.95M 参数，fp32 权重", "91 MB"),
        ("实测峰值内存（含解释器与批数据）", "527 MB"),
        ("机器可用内存", "3,072 MB"),
        ("CPU 核数 / torch 线程", "2 / 2"),
    ]),
    ("前向计算的总量", [
        ("11,600 句 ≈ 51 万 token", ""),
        ("2 × 23.95M × 51 万", "2.4×10¹³ FLOPs"),
        ("148 秒跑完，合 1.6×10¹¹ FLOPs/s", ""),
        ("整条管线（含边界模型与重采样）", "约 16 分钟"),
    ]),
    ("唯一被训练的模型", [
        ("九维逻辑回归，权重 9 个", ""),
        ("训练句对 8,921 个", ""),
        ("拟合 + 预测耗时", "不到 1 秒"),
        ("九维特征的消融训练次数", "6 次"),
    ]),
]
cw, cg = 4.42, 0.45
for i, (head, rows) in enumerate(cards):
    x = 0.45 + i * (cw + cg)
    ax.add_patch(FancyBboxPatch((x, 0.95), cw, 2.72, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc="white", ec="#8c8c8c", lw=1.2))
    ax.text(x + 0.22, 3.34, head, fontsize=13, color=INK, weight="bold")
    ax.plot([x + 0.22, x + cw - 0.22], [3.20, 3.20], color="#dddddd", lw=1)
    yy = 2.95
    for left, right in rows:
        ax.text(x + 0.22, yy, left, fontsize=10.2, color="#333333")
        if right:
            ax.text(x + cw - 0.22, yy, right, fontsize=10.8, color=INK, ha="right", weight="bold")
        yy -= 0.44

ax.text(0.45, 0.55, "结论：编码器小、只做前向、语料少，三件事叠加使总量落在 CPU 的处理区间；"
                    "真正的训练只有九维分类器，代价可以忽略。",
        fontsize=11.5, color=INK)
ax.text(0.45, 0.22, "数字来源：runs/cost_measured.json、data/corpus_stats.json、runs/boundary_results.json，"
                    "以及本机 torch 实测（batch 16，max_length 512）",
        fontsize=9.5, color=MUTED)

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=200, facecolor="white")
print(f"saved {OUT}  ({OUT.stat().st_size} bytes)")
