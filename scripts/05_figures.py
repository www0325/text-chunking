# -*- coding: utf-8 -*-
"""三张黑白图。论文口径: 不加彩色, 靠填充、描边、标记形状区分。"""
import os, json, importlib.util
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "runs", "figs")
os.makedirs(FIG, exist_ok=True)

spec = importlib.util.spec_from_file_location("chunkers", os.path.join(HERE, "02_chunkers.py"))
ck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ck)

plt.rcParams.update({
    "font.sans-serif": ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 9,
    "axes.linewidth": 0.8,
    "figure.dpi": 300,
    "savefig.facecolor": "white",
})

LABEL = {"S1_fixed": "S1 固定长度", "S2_sentence": "S2 句边界贪心",
         "S3_paragraph": "S3 段落优先", "S4_texttiling": "S4 TextTiling",
         "S5_semantic": "S5 语义分段"}


def load(name):
    with open(os.path.join(ROOT, "runs", name), encoding="utf-8") as f:
        return json.load(f)


def fig1(res, ci):
    strats = ck.STRATEGIES
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True)
    for ax, grp, title in zip(axes, ["natural", "stitched"],
                              ["自然文章（200 篇，段落由编辑原划）",
                               "拼接长文（60 篇，主题在 1/3、2/3 处硬切换）"]):
        r1 = [res[grp][s]["recall@1"] for s in strats]
        r3 = [res[grp][s]["recall@3"] for s in strats]
        lo = [res[grp][s]["recall@1"] - ci["natural" if grp == "natural" else "stitched"][s]["lo"]
              for s in strats]
        hi = [ci["natural" if grp == "natural" else "stitched"][s]["hi"] - res[grp][s]["recall@1"]
              for s in strats]
        x = np.arange(len(strats))
        ax.bar(x - 0.19, r1, 0.36, color="black", edgecolor="black", linewidth=0.6,
               label="Recall@1")
        ax.errorbar(x - 0.19, r1, yerr=[lo, hi], fmt="none", ecolor="black",
                    elinewidth=0.7, capsize=2.2)
        ax.bar(x + 0.19, r3, 0.36, color="white", edgecolor="black", linewidth=0.6,
               hatch="////", label="Recall@3")
        for i, s in enumerate(strats):
            ax.text(x[i] - 0.19, r1[i] + hi[i] + 0.012, f"{r1[i]:.2f}", ha="center", fontsize=6.8)
            ax.text(x[i] + 0.19, r3[i] + 0.012, f"{r3[i]:.2f}", ha="center", fontsize=6.8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{LABEL[s]}\n切坏 {res[grp][s]['damage_rate']*100:.1f}%"
                            for s in strats], fontsize=6.9)
        ax.set_title(title, fontsize=8.2, pad=8)
        ax.set_ylim(0, 1.15)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", linestyle=":", linewidth=0.5, color="0.78")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("检索命中率")
    axes[0].legend(frameon=False, fontsize=7.2, loc="upper left", ncol=1)
    fig.tight_layout()
    p = os.path.join(FIG, "fig1_retrieval.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


def _chunk_cut_idx(chunks, sents):
    cum = np.cumsum([len(s) for s in sents])
    idx, acc = [], 0
    for c in chunks[:-1]:
        acc += len(c)
        j = int(np.searchsorted(cum, acc - 1e-6))
        idx.append(min(j, len(sents) - 2))
    return idx


def fig2(res, cache):
    with open(os.path.join(ROOT, "data", "documents_jan.json"), encoding="utf-8") as f:
        docs = json.load(f)
    thr = cache["threshold"]

    best, best_gap = 0, -1
    for di, item in enumerate(cache["natural"]):
        d = docs[di]
        sents = [s["text"] for s in d["sents"]]
        if not (20 <= len(sents) <= 28):
            continue
        sims = np.array(item["sims"])
        gap = abs(len(ck.s5_semantic(d, sims, thr)) - len(ck.s3_paragraph(d)))
        if gap > best_gap:
            best_gap, best = gap, di
    d = docs[best]
    sims = np.array(cache["natural"][best]["sims"])
    sents = [s["text"] for s in d["sents"]]

    tf = ck._cohesion_vecs(sents)
    tfw = np.zeros(len(sents) - 1)
    for i in range(len(sents) - 1):
        l = tf[max(0, i - 1):i + 1].mean(axis=0)
        r = tf[i + 1:min(len(sents), i + 3)].mean(axis=0)
        nl, nr = np.linalg.norm(l), np.linalg.norm(r)
        tfw[i] = float(np.dot(l, r) / (nl * nr)) if nl and nr else 0.0

    s3c = _chunk_cut_idx(ck.s3_paragraph(d), sents)
    s5c = _chunk_cut_idx(ck.s5_semantic(d, sims, thr), sents)
    par_b = [i for i in range(len(sents) - 1) if d["sents"][i]["par"] != d["sents"][i + 1]["par"]]

    fig, ax = plt.subplots(figsize=(7.4, 3.1))
    x = np.arange(len(sents) - 1)
    l1, = ax.plot(x, sims, "-", color="black", linewidth=1.1, label="相邻句 BGE 余弦（左轴）")
    ax.set_xlabel("句子序号（句间位置 i 表示第 i 句与第 i+1 句之间）")
    ax.set_ylabel("BGE 余弦")
    ax.axhline(thr, color="0.45", linewidth=0.7, linestyle=":")
    ax.text(len(sents) * 0.55, thr + 0.035, f"P25 阈值 {thr:.2f}", fontsize=6.4, color="0.3",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.9))

    ax2 = ax.twinx()
    l2, = ax2.plot(x, tfw, "--", color="0.45", linewidth=0.9, label="TF-IDF 窗口余弦（右轴）")
    ax2.set_ylabel("TF-IDF 余弦", color="0.35")
    ax2.tick_params(axis="y", colors="0.35", labelsize=7)
    ax2.spines[["top"]].set_visible(False)

    trans = ax.get_xaxis_transform()
    for i in par_b:
        ax.plot([i, i], [1.015, 1.075], color="black", linewidth=0.9,
                transform=trans, clip_on=False)
    for i in s5c:
        ax.axvline(i, color="0.15", linewidth=0.8, linestyle=(0, (3, 2)), alpha=0.75, zorder=1)
    for i in s3c:
        ax.axvline(i, color="0.65", linewidth=0.9, linestyle="-", alpha=0.85, zorder=1)

    ax.set_xlim(-0.6, len(sents) - 1.4)
    ax.set_ylim(min(sims.min(), 0) - 0.05, 0.85)
    ax.spines[["top"]].set_visible(False)
    ax.set_title(f"切点对照：{d['doc_id']}（{d['n_sent']} 句，{d['n_par']} 个自然段）", fontsize=8.4, pad=30)
    handles = [l1, l2,
               Line2D([], [], marker="|", color="black", linestyle="None", markersize=7,
                      label="原段落边界"),
               Line2D([], [], color="0.15", linestyle=(0, (3, 2)), label="S5 语义切点"),
               Line2D([], [], color="0.65", label="S3 段落切点")]
    ax.legend(handles=handles, frameon=False, fontsize=6.6, ncol=5,
              loc="upper center", bbox_to_anchor=(0.5, -0.30))
    fig.tight_layout()
    p = os.path.join(FIG, "fig2_example.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    meta = {"doc_id": d["doc_id"], "n_sent": d["n_sent"], "n_par": d["n_par"],
            "s3_chunks": len(ck.s3_paragraph(d)), "s5_chunks": len(ck.s5_semantic(d, sims, thr)),
            "threshold": thr,
            "paragraph_boundaries": par_b, "s3_cuts": s3c, "s5_cuts": s5c,
            "sim_mean": round(float(sims.mean()), 4),
            "sim_max": round(float(sims.max()), 4), "sim_argmax": int(np.argmax(sims)),
            "tfidf_peak_idx": int(np.argmax(tfw)), "tfidf_peak_val": round(float(tfw.max()), 4),
            "sim_at_tfidf_peak": round(float(sims[int(np.argmax(tfw))]), 4),
            "sims_at_s5_cuts": [round(float(sims[i]), 4) for i in s5c]}
    with open(os.path.join(ROOT, "runs", "fig2_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("saved", p, meta)


def fig3(res, cost):
    fig, ax = plt.subplots(figsize=(4.9, 3.4))
    for grp, marker, face in [("natural", "o", "black"), ("stitched", "s", "white")]:
        for s in ck.STRATEGIES:
            x = cost[grp][s]
            y = res[grp][s]["recall@1"]
            ax.scatter(x, y, marker=marker, facecolors=face, edgecolors="black",
                       s=42, linewidths=0.9, zorder=3)
            ax.annotate(s.split("_")[0], (x, y), textcoords="offset points",
                        xytext=(5, -2), fontsize=6.4)
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, ScalarFormatter, NullLocator
    ax.xaxis.set_major_locator(FixedLocator([30, 45, 60, 90, 120]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("端到端耗时（秒，对数轴；切分＋编码＋评测）")
    ax.set_ylabel("Recall@1")
    ax.grid(linestyle=":", linewidth=0.5, color="0.82")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[Line2D([], [], marker="o", color="none", markerfacecolor="black",
                              markeredgecolor="black", markersize=5, label="自然文章"),
                       Line2D([], [], marker="s", color="none", markerfacecolor="white",
                              markeredgecolor="black", markersize=5, label="拼接长文")],
              frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    p = os.path.join(FIG, "fig3_cost.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


if __name__ == "__main__":
    res = load("retrieval_results.json")
    cache = load("chunks_cache.json")
    ci = load("bootstrap_ci.json")
    cost = load("cost_measured.json")
    fig1(res, {"natural": ci["perdoc"]["natural"], "stitched": ci["perdoc"]["stitched"]})
    fig2(res, cache)
    fig3(res, cost)
