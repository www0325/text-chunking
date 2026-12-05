# -*- coding: utf-8 -*-
"""自己写一个分段模型: 把"该不该在两句之间断开"当成二分类。

弱标签: 相邻两句如果原属不同自然段, 记 1, 否则 0。
训练用一月 300 篇, 测试用二月 100 篇, 是真跨月外推, 不是同月随机切分。

特征 9 维: 相邻句 BGE 余弦、k=2 / k=4 窗口余弦、TF-IDF k=2 窗口余弦、
            两句各自长度、相对位置、下句是否转折词起头、当前句是否闭引号收尾。
"""
import os, sys, json, time, random, importlib.util
import numpy as np

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

spec = importlib.util.spec_from_file_location("chunkers", os.path.join(HERE, "02_chunkers.py"))
ck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ck)

import importlib.util as _iu
spec2 = _iu.spec_from_file_location("retr", os.path.join(HERE, "03_retrieval.py"))
retr = _iu.module_from_spec(spec2)
spec2.loader.exec_module(retr)

TURN = ("但", "然而", "不过", "可是", "却", "因此", "所以", "此外", "同时",
        "另外", "而", "总之", "不过", "相反", "与此相对")
CLOSE_Q = ("”", "』", "」", "’")


def norm_rows(m):
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1
    return m / n


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def tfidf_mat(sents):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    grams = []
    for s in sents:
        cs = ck.CJK.findall(s)
        grams.append(" ".join(["".join(cs[i:i + 2]) for i in range(max(0, len(cs) - 1))] +
                              ["".join(cs[i:i + 3]) for i in range(max(0, len(cs) - 2))]))
    try:
        m = TfidfVectorizer(token_pattern=r"\S+", min_df=1).fit_transform(grams)
        return normalize(m).toarray()
    except ValueError:
        return np.zeros((len(sents), 1))


def doc_features(doc, vecs):
    sents = [s["text"] for s in doc["sents"]]
    n = len(sents)
    if n < 2:
        return np.zeros((0, 9)), np.zeros(0)
    tf = tfidf_mat(sents)
    F, y = [], []
    for i in range(n - 1):
        left2 = vecs[max(0, i - 1):i + 1].mean(axis=0)
        right2 = vecs[i + 1:min(n, i + 3)].mean(axis=0)
        left4 = vecs[max(0, i - 3):i + 1].mean(axis=0)
        right4 = vecs[i + 1:min(n, i + 5)].mean(axis=0)
        tl = tf[max(0, i - 1):i + 1].mean(axis=0)
        tr = tf[i + 1:min(n, i + 3)].mean(axis=0)
        F.append([
            cos(vecs[i], vecs[i + 1]),
            cos(left2, right2),
            cos(left4, right4),
            cos(tl, tr),
            len(sents[i]) / 100.0,
            len(sents[i + 1]) / 100.0,
            i / max(1, n - 1),
            1.0 if sents[i + 1].startswith(TURN) else 0.0,
            1.0 if sents[i].endswith(CLOSE_Q) else 0.0,
        ])
        y.append(1.0 if doc["sents"][i]["par"] != doc["sents"][i + 1]["par"] else 0.0)
    return np.array(F), np.array(y)


def build_dataset(docs, vecs_all):
    X, Y, groups = [], [], []
    off = 0
    for di, d in enumerate(docs):
        k = len(d["sents"])
        F, y = doc_features(d, vecs_all[off:off + k])
        off += k
        if len(y) == 0:
            continue
        X.append(F)
        Y.append(y)
        groups.append((di, len(y)))
    return np.vstack(X), np.concatenate(Y), groups


def pk_wd(ref, hyp, k):
    """ref/hyp: 边界标记序列 (长度 n-1)。k 用平均段长的一半。"""
    n = len(ref)
    if n == 0:
        return 0.0, 0.0
    k = max(1, int(round(k)))
    pk_err = wd_err = cnt = 0
    for i in range(0, n - k + 1):
        r = ref[i:i + k].sum()
        h = hyp[i:i + k].sum()
        cnt += 1
        if (r > 0) != (h > 0):
            pk_err += 1
        wd_err += abs(int(r) - int(h))
    return pk_err / cnt, wd_err / cnt


def eval_pred(Y, P, groups, docs):
    tp = int(((P == 1) & (Y == 1)).sum())
    fp = int(((P == 1) & (Y == 0)).sum())
    fn = int(((P == 0) & (Y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    # Pk / WD: 每篇单独算, 用该篇真实平均段长
    pks, wds = [], []
    pos = 0
    for di, m in groups:
        ref = Y[pos:pos + m]
        hyp = P[pos:pos + m].astype(int)
        seg = docs[di]["n_sent"] / max(1, docs[di]["n_par"])
        pk, wd = pk_wd(ref.astype(int), hyp, seg / 2)
        pks.append(pk)
        wds.append(wd)
        pos += m
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "pk": round(float(np.mean(pks)), 4), "windowdiff": round(float(np.mean(wds)), 4),
            "pos_rate": round(float(Y.mean()), 4), "n_pairs": int(len(Y))}


ABLATIONS = {
    "bge_adj_only": [0],
    "bge_k2": [0, 1],
    "bge_k4": [0, 2],
    "tfidf_k2_only": [3],
    "bge_k2+tfidf": [0, 1, 3],
    "all_features": list(range(9)),
}


def main():
    train_docs = retr.load_docs("train_articles")
    test_docs = retr.load_docs("documents_feb")
    bge = retr.BGE()
    all_sents = [s["text"] for d in train_docs + test_docs for s in d["sents"]]
    t0 = time.time()
    V = bge.encode(all_sents, cache_key="sent_boundary")
    print(f"embedded {len(all_sents)} sents in {time.time()-t0:.1f}s", flush=True)

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    ntr = sum(len(d["sents"]) for d in train_docs)
    Xtr, Ytr, gtr = build_dataset(train_docs, V[:ntr])
    Xte, Yte, gte = build_dataset(test_docs, V[ntr:])
    print(f"pairs train={len(Ytr)} test={len(Yte)} pos_rate={Ytr.mean():.3f}", flush=True)

    results = {}
    for name, cols in ABLATIONS.items():
        scaler = StandardScaler().fit(Xtr[:, cols])
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        clf.fit(scaler.transform(Xtr[:, cols]), Ytr)
        P = clf.predict(scaler.transform(Xte[:, cols]))
        results[name] = eval_pred(Yte, P, gte, test_docs)
        results[name]["secs"] = None

    # 基线 1: 全部判为不断
    P0 = np.zeros(len(Yte))
    results["baseline_all_zero"] = eval_pred(Yte, P0, gte, test_docs)
    # 基线 2: 按训练集正例率随机断
    rng = np.random.RandomState(17)
    P1 = (rng.rand(len(Yte)) < Ytr.mean()).astype(int)
    results["baseline_random_rate"] = eval_pred(Yte, P1, gte, test_docs)
    # 基线 3: 相邻余弦低于训练 P25 就断
    thr = float(np.percentile(Xtr[:, 0], 25))
    P2 = (Xte[:, 0] < thr).astype(int)
    results["baseline_s5_p25"] = eval_pred(Yte, P2, gte, test_docs)
    results["baseline_s5_p25"]["threshold"] = round(thr, 4)
    # 基线 4: TextTiling 深度阈值
    P3 = np.zeros(len(Yte))
    pos = 0
    for di, m in gte:
        d = test_docs[di]
        sents = [s["text"] for s in d["sents"]]
        if len(sents) >= 3:
            cuts, depth = ck.texttiling_cuts(sents)
        else:
            cuts = []
        cutset = set(cuts)
        for i in range(m):
            P3[pos + i] = 1.0 if i in cutset else 0.0
        pos += m
    results["baseline_texttiling"] = eval_pred(Yte, P3, gte, test_docs)

    out = {"train_docs": len(train_docs), "test_docs": len(test_docs),
           "n_train_pairs": int(len(Ytr)), "n_test_pairs": int(len(Yte)),
           "features": ["bge_adj", "bge_k2", "bge_k4", "tfidf_k2",
                        "len_cur", "len_next", "rel_pos", "next_turn_word", "cur_close_quote"],
           "model": "LogisticRegression(class_weight=balanced, max_iter=2000)",
           "results": results}
    os.makedirs(os.path.join(ROOT, "runs"), exist_ok=True)
    with open(os.path.join(ROOT, "runs", "boundary_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    for k, v in results.items():
        print(f"{k}: F1={v['f1']} P={v['precision']} R={v['recall']} "
              f"Pk={v['pk']} WD={v['windowdiff']}", flush=True)
    print("DONE -> runs/boundary_results.json", flush=True)


if __name__ == "__main__":
    main()
