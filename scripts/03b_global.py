# -*- coding: utf-8 -*-
"""全库检索口径: 候选池是整组所有块, 不是同一篇内部的几块。

03_retrieval.py 评的是"篇内找块", 候选只有 4–7 个, Recall@3 容易顶到 1.0。
这里把 200 篇(或 60 篇)的块放进同一个索引, query 要在全库排序,
更接近 RAG 里"从知识库里捞一段"的实际情况。

块向量直接复用 03 落盘的 npy, 不重新编码; 切分是确定性的, 顺序一致。
"""
import os, sys, json, random, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

spec = importlib.util.spec_from_file_location("chunkers", os.path.join(HERE, "02_chunkers.py"))
ck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ck)
spec2 = importlib.util.spec_from_file_location("retr", os.path.join(HERE, "03_retrieval.py"))
retr = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(retr)


def evaluate_global(name, docs, sims_list, sent_vecs, thr):
    out = {}
    queries = retr.fixed_queries(docs)
    for strat in ck.STRATEGIES:
        chunks_all, owner = [], []
        for di, d in enumerate(docs):
            sims = np.array(sims_list[di])
            fn = {
                "S1_fixed": lambda: ck.s1_fixed(d),
                "S2_sentence": lambda: ck.s2_sentence(d),
                "S3_paragraph": lambda: ck.s3_paragraph(d),
                "S4_texttiling": lambda: ck.s4_texttiling(d),
                "S5_semantic": lambda: ck.s5_semantic(d, sims, thr),
            }[strat]
            for c in fn():
                chunks_all.append(c)
                owner.append(di)
        vec = np.load(os.path.join(ROOT, "runs", f"vec_chunks_{name}_{strat}.npy"))
        assert vec.shape[0] == len(chunks_all), f"{strat} 块数不一致 {vec.shape[0]} vs {len(chunks_all)}"

        rng = random.Random(17)
        r1 = r3 = mrr = 0.0
        nq = dmg = 0
        hits = []
        sent_off = 0
        for di, d in enumerate(docs):
            qs = queries[di]
            for qi in qs:
                qtext = d["sents"][qi]["text"]
                cand = [ci for ci, c in enumerate(chunks_all) if owner[ci] == di and qtext in c]
                nq += 1
                if not cand:
                    dmg += 1
                    hits.append(0.0)
                    continue
                score = vec @ sent_vecs[sent_off + qi]
                order = np.argsort(-score)
                pos = order.tolist().index(cand[0]) + 1
                hits.append(1.0 if pos <= 1 else 0.0)
                r1 += 1.0 if pos <= 1 else 0.0
                r3 += 1.0 if pos <= 3 else 0.0
                mrr += 1.0 / pos if pos <= 10 else 0.0
            sent_off += len(d["sents"])
        out[strat] = {"recall@1": round(r1 / max(1, nq), 4),
                      "recall@3": round(r3 / max(1, nq), 4),
                      "mrr@10": round(mrr / max(1, nq), 4),
                      "damage_rate": round(dmg / max(1, nq), 4),
                      "n_queries": nq, "pool_size": len(chunks_all),
                      "hits": hits, "doc_sizes": [len(q) for q in queries]}
        print(f"[{name}|global] {strat}: R@1={out[strat]['recall@1']} "
              f"R@3={out[strat]['recall@3']} MRR={out[strat]['mrr@10']} "
              f"dmg={out[strat]['damage_rate']} pool={len(chunks_all)}", flush=True)
    return out


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    res = json.load(open(os.path.join(ROOT, "runs", "retrieval_results.json"), encoding="utf-8"))
    cache = json.load(open(os.path.join(ROOT, "runs", "chunks_cache.json"), encoding="utf-8"))
    thr = cache["threshold"]
    out = {"note": "候选池 = 整组全部块", "threshold": thr}

    if which in ("both", "natural"):
        docs = retr.load_docs("documents_jan")
        sims = [it["sims"] for it in cache["natural"]]
        vec = np.load(os.path.join(ROOT, "runs", "vec_sent_natural.npy"))
        out["natural"] = evaluate_global("natural", docs, sims, vec, thr)
    if which in ("both", "stitched"):
        docs = retr.load_docs("documents_jan")
        st = retr.make_stitched(retr.load_docs("train_articles"), 60, random.Random(17))
        sims_path = os.path.join(ROOT, "runs", "chunks_cache.json")
        if "stitched" in cache:
            sims = [it["sims"] for it in cache["stitched"]]
        else:
            sims = None
        vec = np.load(os.path.join(ROOT, "runs", "vec_sent_stitched.npy"))
        out["stitched"] = evaluate_global("stitched", st, sims, vec, thr)

    with open(os.path.join(ROOT, "runs", "retrieval_global.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("DONE -> runs/retrieval_global.json")


if __name__ == "__main__":
    main()
