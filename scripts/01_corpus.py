# -*- coding: utf-8 -*-
"""从人民日报标注语料库(1998)构造文档级数据集。

原始格式: 19980101-01-001-001/m  迈向/v  充满/v  希望/n ...
ID 四段 = 日期-版面-文章号-段号, 前三段相同即同一篇文章, 每行是一个自然段。
输出: 文章 = 段落列表 + 句子列表(带段落号), 供分段与边界模型使用。
"""
import os, re, json, random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CORPUS = os.path.join(ROOT, "data", "corpus")
OUT = os.path.join(ROOT, "data")

SEED = 20261202
MIN_PAR, MAX_PAR = 3, 30
MIN_CHAR, MAX_CHAR = 800, 2500
MIN_PAR_LEN = 30
MIN_SENTS = 6

TOKEN_SPLIT = re.compile(r"\s+")
SENT_SPLIT = re.compile(r"(?<=[。！？!?])")
CLOSERS = set("”’」』）)")


def parse_line(line):
    """返回 (文章键, 段号, 纯文本)。词性标注丢弃, 只保留词面。"""
    parts = TOKEN_SPLIT.split(line.strip())
    if not parts or not parts[0]:
        return None
    head = parts[0]
    if "/" not in head:
        return None
    wid = head.split("/")[0]
    segs = wid.split("-")
    if len(segs) != 4:
        return None
    words = []
    for tk in parts[1:]:
        if not tk:
            continue
        w = tk.rsplit("/", 1)[0] if "/" in tk else tk
        if w:
            words.append(w)
    text = "".join(words)
    if not text:
        return None
    return ("-".join(segs[:3]), int(segs[3]), text)


def split_sents(text):
    """按句末标点切句, 把紧跟的引号/括号收进上一句。"""
    pieces = SENT_SPLIT.split(text)
    sents = []
    for p in pieces:
        p = p.strip()
        if not p:
            continue
        if sents and len(p) <= 2 and all(c in CLOSERS for c in p):
            sents[-1] += p
        else:
            sents.append(p)
    return sents


def load_month(path):
    docs = {}
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            r = parse_line(line)
            if not r:
                continue
            key, pidx, text = r
            docs.setdefault(key, []).append((pidx, text))
    out = []
    for key, pars in docs.items():
        pars.sort()
        para_texts = [t for _, t in pars]
        out.append((key, para_texts))
    return out


def is_good(para_texts):
    if not (MIN_PAR <= len(para_texts) <= MAX_PAR):
        return False
    total = sum(len(p) for p in para_texts)
    if not (MIN_CHAR <= total <= MAX_CHAR):
        return False
    if total / len(para_texts) < MIN_PAR_LEN:
        return False
    n_sents = sum(len(split_sents(p)) for p in para_texts)
    return n_sents >= MIN_SENTS


def to_doc(key, para_texts):
    sents = []
    for pi, p in enumerate(para_texts):
        for s in split_sents(p):
            sents.append({"text": s, "par": pi})
    return {
        "doc_id": key,
        "paragraphs": para_texts,
        "sents": sents,
        "n_char": sum(len(p) for p in para_texts),
        "n_par": len(para_texts),
        "n_sent": len(sents),
    }


def summarize(docs):
    import statistics as st
    return {
        "n_docs": len(docs),
        "char_mean": round(st.mean(d["n_char"] for d in docs), 1),
        "sent_mean": round(st.mean(d["n_sent"] for d in docs), 1),
        "par_mean": round(st.mean(d["n_par"] for d in docs), 1),
        "sent_len_mean": round(st.mean(d["n_char"] / d["n_sent"] for d in docs), 1),
    }


def main():
    jan_raw = load_month(os.path.join(CORPUS, "199801.txt"))
    feb_raw = load_month(os.path.join(CORPUS, "199802.txt"))
    jan = [to_doc(k, p) for k, p in jan_raw if is_good(p)]
    feb = [to_doc(k, p) for k, p in feb_raw if is_good(p)]

    rng = random.Random(SEED)
    rng.shuffle(jan)
    rng.shuffle(feb)
    main_set = jan[:200]
    train_set = jan[200:500]
    test_set = feb[:100]

    os.makedirs(OUT, exist_ok=True)
    for name, data in [("documents_jan", main_set), ("train_articles", train_set),
                       ("documents_feb", test_set)]:
        with open(os.path.join(OUT, name + ".json"), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        print(f"{name}: {len(data)} docs")

    stats = {
        "corpus": "人民日报标注语料库 1998 (PFR, 北大计算语言学研究所)",
        "seed": SEED,
        "raw_docs": {"jan": len(jan_raw), "feb": len(feb_raw)},
        "qualified_docs": {"jan": len(jan), "feb": len(feb)},
        "filters": {"par": [MIN_PAR, MAX_PAR], "char": [MIN_CHAR, MAX_CHAR],
                    "par_len_min": MIN_PAR_LEN, "sent_min": MIN_SENTS},
        "documents_jan": summarize(main_set),
        "train_articles": summarize(train_set),
        "documents_feb": summarize(test_set),
        "overlap_train_main": len({d['doc_id'] for d in train_set} & {d['doc_id'] for d in main_set}),
    }
    with open(os.path.join(OUT, "corpus_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
