# -*- coding: utf-8 -*-
"""五种分段策略。统一目标长度 300 字, 硬上限 450 字, 最短 80 字。

S1 固定长度: 纯字符切, 不看任何语言结构, 作为下界。
S2 句边界贪心: 累加整句到 300 字就切。最便宜的结构化做法。
S3 段落优先: 按原文自然段累加, 超长段内部再按句切。
S4 TextTiling: 词面衔接度(字符 2-3gram TF-IDF) + 深度分数找话题转移点。
S5 语义分段: 相邻句 BGE 余弦, 低于全局 25 分位就切。
"""
import os, json, re
import numpy as np

TARGET = 300
HARD_MAX = 450
MIN_LEN = 80

CJK = re.compile(r"[\u4e00-\u9fff]")


def _hard_cut(text, limit=HARD_MAX):
    """单句就超上限时的兜底: 在标点处尽量切。"""
    out = []
    rest = text
    while len(rest) > limit:
        window = rest[:limit]
        pos = max(window.rfind("，"), window.rfind("；"), window.rfind("、"))
        if pos < limit // 2:
            pos = limit - 1
        out.append(rest[:pos + 1])
        rest = rest[pos + 1:]
    if rest:
        out.append(rest)
    return out


def enforce_limits(chunks, min_len=MIN_LEN, hard_max=HARD_MAX):
    """合并过短块, 切分超长块。所有策略共用这一步, 保证长度口径一致。"""
    merged = []
    for c in chunks:
        if not c:
            continue
        if merged and len(c) < min_len:
            merged[-1] = merged[-1] + c
        else:
            merged.append(c)
    if len(merged) >= 2 and len(merged[-1]) < min_len:
        merged[-2] = merged[-2] + merged.pop()
    out = []
    for c in merged:
        if len(c) <= hard_max:
            out.append(c)
        else:
            out.extend(_hard_cut(c))
    # 切完之后再合并一次, 避免切出碎片
    final = []
    for c in out:
        if final and len(c) < min_len:
            final[-1] = final[-1] + c
        else:
            final.append(c)
    return final


def s1_fixed(doc):
    text = "".join(doc["paragraphs"])
    chunks = [text[i:i + TARGET] for i in range(0, len(text), TARGET)]
    return enforce_limits(chunks)


def s2_sentence(doc):
    chunks, buf = [], ""
    for s in doc["sents"]:
        t = s["text"]
        if len(buf) + len(t) <= TARGET or not buf:
            buf += t
            if len(buf) >= TARGET:
                chunks.append(buf)
                buf = ""
        else:
            chunks.append(buf)
            buf = t
    if buf:
        chunks.append(buf)
    return enforce_limits(chunks)


def s3_paragraph(doc):
    chunks, buf = [], ""
    for p in doc["paragraphs"]:
        if len(p) > HARD_MAX:
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.extend(s2_sentence({"sents": [{"text": s} for s in _split(p)]}))
            continue
        if len(buf) + len(p) <= TARGET or not buf:
            buf += p
            if len(buf) >= TARGET:
                chunks.append(buf)
                buf = ""
        else:
            chunks.append(buf)
            buf = p
    if buf:
        chunks.append(buf)
    return enforce_limits(chunks)


def _split(text):
    pieces = re.split(r"(?<=[。！？!?])", text)
    return [p for p in pieces if p.strip()]


def _cohesion_vecs(sents):
    """字符 2-3gram 的 TF-IDF, 返回 L2 归一化矩阵。"""
    from sklearn.feature_extraction.text import TfidfVectorizer
    grams = []
    for s in sents:
        cs = CJK.findall(s)
        grams.append(" ".join(["".join(cs[i:i + 2]) for i in range(max(0, len(cs) - 1))] +
                              ["".join(cs[i:i + 3]) for i in range(max(0, len(cs) - 2))]))
    vec = TfidfVectorizer(token_pattern=r"\S+", min_df=1)
    m = vec.fit_transform(grams)
    from sklearn.preprocessing import normalize
    return normalize(m).toarray()


def _block(m, a, b):
    if b <= a:
        return None
    v = m[a:b].mean(axis=0)
    n = np.linalg.norm(v)
    return v / n if n else v


def texttiling_cuts(sents, k=2):
    m = _cohesion_vecs(sents)
    n = len(sents)
    scores = np.zeros(n)
    for i in range(n - 1):
        left = _block(m, max(0, i - k + 1), i + 1)
        right = _block(m, i + 1, min(n, i + 1 + k))
        if left is None or right is None:
            continue
        scores[i] = float(np.dot(left, right))
    gaps = np.where(scores > 0, 1.0 - scores, 0.0)
    depth = np.zeros(n)
    for i in range(n - 1):
        l = i
        while l > 0 and gaps[l - 1] <= gaps[i]:
            l -= 1
        r = i
        while r < n - 1 and gaps[r + 1] <= gaps[i]:
            r += 1
        depth[i] = (gaps[i] - max(gaps[l - 1] if l > 0 else 0, gaps[r + 1] if r < n - 1 else 0))
    thr = depth.mean() + depth.std() / 2
    return [i for i in range(n - 1) if depth[i] > thr], depth


def s4_texttiling(doc):
    sents = [s["text"] for s in doc["sents"]]
    if len(sents) < 3:
        return s2_sentence(doc)
    cuts, _ = texttiling_cuts(sents)
    chunks, buf = [], ""
    for i, s in enumerate(sents):
        buf += s
        if (i in cuts and len(buf) >= MIN_LEN) or len(buf) >= TARGET:
            chunks.append(buf)
            buf = ""
    if buf:
        chunks.append(buf)
    return enforce_limits(chunks)


def semantic_cuts(sims, thr):
    return [i for i, v in enumerate(sims) if v < thr]


def s5_semantic(doc, sims, thr):
    sents = [s["text"] for s in doc["sents"]]
    if len(sents) < 3 or sims is None:
        return s2_sentence(doc)
    chunks, buf = [], ""
    for i, s in enumerate(sents):
        buf += s
        if (i < len(sims) and sims[i] < thr and len(buf) >= MIN_LEN) or len(buf) >= TARGET:
            chunks.append(buf)
            buf = ""
    if buf:
        chunks.append(buf)
    return enforce_limits(chunks)


STRATEGIES = ["S1_fixed", "S2_sentence", "S3_paragraph", "S4_texttiling", "S5_semantic"]


def build_all(doc, sims, thr):
    return {
        "S1_fixed": s1_fixed(doc),
        "S2_sentence": s2_sentence(doc),
        "S3_paragraph": s3_paragraph(doc),
        "S4_texttiling": s4_texttiling(doc),
        "S5_semantic": s5_semantic(doc, sims, thr),
    }
