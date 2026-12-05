# -*- coding: utf-8 -*-
"""按篇做 bootstrap, 给每个策略的 Recall@1 一个 95% 区间。

题目只有 120 道(拼接组)和 400 道(自然组), 差两三个点很可能是抽样噪声。
重采样单位是"文章"而不是"题", 因为同一篇里的两道题不独立。
"""
import os, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
B = 2000
RNG = np.random.RandomState(20261202)


def ci(hits, doc_sizes, b=B):
    per_doc, pos = [], 0
    for m in doc_sizes:
        h = hits[pos:pos + m]
        if m:
            per_doc.append(float(np.mean(h)))
        pos += m
    per_doc = np.array(per_doc)
    n = len(per_doc)
    means = np.empty(b)
    for i in range(b):
        idx = RNG.randint(0, n, n)
        means[i] = per_doc[idx].mean()
    return float(np.mean(per_doc)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    per = json.load(open(os.path.join(ROOT, "runs", "retrieval_results.json"), encoding="utf-8"))
    glo = json.load(open(os.path.join(ROOT, "runs", "retrieval_global.json"), encoding="utf-8"))
    out = {}
    for label, src in [("perdoc", per), ("global", glo)]:
        out[label] = {}
        for grp in ["natural", "stitched"]:
            out[label][grp] = {}
            for strat, v in src[grp].items():
                m, lo, hi = ci(v["hits"], v["doc_sizes"])
                out[label][grp][strat] = {"r1": round(m, 4), "lo": round(lo, 4),
                                          "hi": round(hi, 4), "width": round(hi - lo, 4)}
                print(f"[{label}|{grp}] {strat}: {m:.3f} [{lo:.3f}, {hi:.3f}] 宽 {hi-lo:.3f}")
    with open(os.path.join(ROOT, "runs", "bootstrap_ci.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("-> runs/bootstrap_ci.json")


if __name__ == "__main__":
    main()
