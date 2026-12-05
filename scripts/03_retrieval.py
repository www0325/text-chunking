# -*- coding: utf-8 -*-
"""检索代理评测: 分段好坏, 用"能不能检索回来"来量。

两组文档:
  natural  —— 人民日报原文 200 篇, 段落边界是编辑手工划的。
  stitched —— 60 篇由 3 篇不同版面文章拼成的长文, 主题在中间硬切换。
               这一组对应 RAG 里最常见的"多来源拼接"文档。

每个策略切完的块统一用 bge-small-zh-v1.5 编码, 公平比较。
query 从原文随机抽 2 句, 正例 = 包含该句的块。
"""
import os, sys, json, time, random, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
THREADS = 2

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
SEED = 17

spec = importlib.util.spec_from_file_location("chunkers", os.path.join(HERE, "02_chunkers.py"))
ck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ck)


def load_docs(name):
    with open(os.path.join(ROOT, "data", name + ".json"), encoding="utf-8") as f:
        return json.load(f)


class BGE:
    """惰性加载: 向量命中缓存时完全不碰模型, 便于分批重跑。"""

    def __init__(self):
        self.tok = None
        self.model = None
        self.torch = None

    def _ensure(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoTokenizer, AutoModel
        self.torch = torch
        torch.set_num_threads(THREADS)
        self.tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModel.from_pretrained(MODEL_NAME).eval()

    def encode(self, texts, batch=16, cache_key=None):
        import hashlib
        cp = os.path.join(ROOT, "runs", f"vec_{cache_key}.npy") if cache_key else None
        if cp and os.path.exists(cp):
            arr = np.load(cp)
            if arr.shape[0] == len(texts):
                print(f"[cache hit] {cache_key} {arr.shape}", flush=True)
                return arr
        self._ensure()
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                enc = self.tok(texts[i:i + batch], padding=True, truncation=True,
                               max_length=512, return_tensors="pt")
                h = self.model(**enc).last_hidden_state[:, 0]
                h = torch.nn.functional.normalize(h, dim=-1)
                out.append(h.numpy())
        arr = np.concatenate(out, axis=0)
        if cp:
            np.save(cp, arr)
        return arr


def adjacent_sims(sents, vecs):
    if len(sents) < 2:
        return np.zeros(0)
    return np.sum(vecs[:-1] * vecs[1:], axis=1)


def make_stitched(train, n=60, rng=None):
    rng = rng or random.Random(SEED)
    idx = list(range(len(train)))
    rng.shuffle(idx)
    out = []
    for g in range(n):
        parts = [train[idx[g * 3 + k]] for k in range(3)]
        paragraphs, sents = [], []
        for p in parts:
            base = len(paragraphs)
            for pi, para in enumerate(p["paragraphs"]):
                paragraphs.append(para)
                for s in p["sents"]:
                    if s["par"] == pi:
                        sents.append({"text": s["text"], "par": base + pi})
        out.append({
            "doc_id": f"stitched_{g:03d}",
            "paragraphs": paragraphs,
            "sents": sents,
            "n_char": sum(len(x) for x in paragraphs),
            "n_par": len(paragraphs),
            "n_sent": len(sents),
            "sources": [p["doc_id"] for p in parts],
        })
    return out


def pick_queries(doc, rng, k=2):
    cand = [i for i, s in enumerate(doc["sents"]) if 20 <= len(s["text"]) <= 80]
    if not cand:
        return []
    return rng.sample(cand, min(k, len(cand)))


def evaluate_group(name, docs, bge, sent_vecs, thr, queries):
    results = {}
    cache = []
    total_queries = 0
    sent_offsets, off = [], 0
    for d in docs:
        sent_offsets.append(off)
        off += len(d["sents"])

    for strat in ck.STRATEGIES:
        t_all = time.time()
        all_chunks, per_doc, offsets = [], [], []
        t_chunk = 0.0
        for di, d in enumerate(docs):
            s0 = sent_offsets[di]
            sims = adjacent_sims(d["sents"], sent_vecs[s0:s0 + len(d["sents"])])
            fn = {
                "S1_fixed": lambda: ck.s1_fixed(d),
                "S2_sentence": lambda: ck.s2_sentence(d),
                "S3_paragraph": lambda: ck.s3_paragraph(d),
                "S4_texttiling": lambda: ck.s4_texttiling(d),
                "S5_semantic": lambda: ck.s5_semantic(d, sims, thr),
            }[strat]
            t0 = time.time()
            chunks = fn()
            t_chunk += time.time() - t0
            per_doc.append(chunks)
            offsets.append(len(all_chunks))
            all_chunks.extend(chunks)
            if strat == "S1_fixed":
                cache.append({"doc_id": d["doc_id"],
                              "sims": [round(float(x), 4) for x in sims]})
        t0 = time.time()
        chunk_vecs = bge.encode(all_chunks, cache_key=f"chunks_{name}_{strat}")
        t_index = time.time() - t0

        t0 = time.time()
        r1 = r3 = mrr = 0.0
        nq = dmg = 0
        hits = []
        for di, d in enumerate(docs):
            chunks = per_doc[di]
            mat = chunk_vecs[offsets[di]:offsets[di] + len(chunks)]
            qs = queries[di]
            for qi in qs:
                qtext = d["sents"][qi]["text"]
                pos = [ci for ci, c in enumerate(chunks) if qtext in c]
                nq += 1
                if not pos:
                    dmg += 1
                    hits.append(0.0)
                    continue
                score = mat @ sent_vecs[sent_offsets[di] + qi]
                order = np.argsort(-score)
                rank = int(np.where(order == pos[0])[0][0]) + 1
                hits.append(1.0 if rank <= 1 else 0.0)
                r1 += 1.0 if rank <= 1 else 0.0
                r3 += 1.0 if rank <= 3 else 0.0
                mrr += 1.0 / rank if rank <= 10 else 0.0
        t_eval = time.time() - t0
        lens = [len(c) for c in all_chunks]
        results[strat] = {
            "recall@1": round(r1 / max(1, nq), 4),
            "recall@3": round(r3 / max(1, nq), 4),
            "mrr@10": round(mrr / max(1, nq), 4),
            "damage_rate": round(dmg / max(1, nq), 4),
            "n_queries": nq,
            "n_chunks": len(all_chunks),
            "chunks_per_doc": round(len(all_chunks) / len(docs), 2),
            "chunk_len_mean": round(float(np.mean(lens)), 1),
            "chunk_len_std": round(float(np.std(lens)), 1),
            "chunk_secs": round(t_chunk, 2),
            "index_secs": round(t_index, 2),
            "eval_secs": round(t_eval, 2),
            "total_secs": round(time.time() - t_all, 2),
            "hits": hits,
            "doc_sizes": [len(q) for q in queries],
        }
        # 把每篇的块长记进 cache, 供画图
        for di, d in enumerate(docs):
            cache[di].setdefault("chunk_lens", {})[strat] = [len(c) for c in per_doc[di]]
        print(f"[{name}] {strat}: R@1={results[strat]['recall@1']} "
              f"R@3={results[strat]['recall@3']} MRR={results[strat]['mrr@10']} "
              f"dmg={results[strat]['damage_rate']} chunks={results[strat]['n_chunks']} "
              f"t={results[strat]['total_secs']}s", flush=True)
        total_queries = nq
    return results, cache, total_queries


def fixed_queries(docs, seed=SEED):
    """每篇固定抽 2 句, 所有策略用同一套题, 保证可比较。"""
    rng = random.Random(seed)
    return [pick_queries(d, rng) for d in docs]


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    rng = random.Random(SEED)
    natural = load_docs("documents_jan")
    train = load_docs("train_articles")
    stitched = make_stitched(train, 60, random.Random(SEED))
    print(f"natural={len(natural)} stitched={len(stitched)} which={which}", flush=True)

    bge = BGE()
    t0 = time.time()
    nat_vecs = bge.encode([s["text"] for d in natural for s in d["sents"]],
                          cache_key="sent_natural")
    nat_secs = time.time() - t0
    t0 = time.time()
    st_vecs = bge.encode([s["text"] for d in stitched for s in d["sents"]],
                         cache_key="sent_stitched")
    st_secs = time.time() - t0
    print(f"sentence embeddings: natural {nat_secs:.0f}s / stitched {st_secs:.0f}s", flush=True)

    sims_all = []
    off = 0
    for d in natural:
        v = nat_vecs[off:off + len(d["sents"])]
        sims_all.extend(adjacent_sims(d["sents"], v).tolist())
        off += len(d["sents"])
    thr = float(np.percentile(sims_all, 25))
    print(f"semantic threshold (P25 of natural adj-cos) = {thr:.4f}", flush=True)

    res_path = os.path.join(ROOT, "runs", "retrieval_results.json")
    cache_path = os.path.join(ROOT, "runs", "chunks_cache.json")
    out = json.load(open(res_path, encoding="utf-8")) if os.path.exists(res_path) else {}
    cache = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
    out.update({"model": MODEL_NAME, "seed": SEED, "threads": THREADS,
                "semantic_threshold": round(thr, 4),
                "sentence_embed_secs": {"natural": round(nat_secs, 1), "stitched": round(st_secs, 1)},
                "n_sentences": {"natural": int(len(nat_vecs)), "stitched": int(len(st_vecs))},
                "chunk_params": {"target": ck.TARGET, "hard_max": ck.HARD_MAX, "min_len": ck.MIN_LEN}})
    cache["threshold"] = round(thr, 4)

    if which in ("both", "natural"):
        qs = fixed_queries(natural)
        r, c, nq = evaluate_group("natural", natural, bge, nat_vecs, thr, qs)
        out["natural"] = r
        out["n_queries_natural"] = nq
        cache["natural"] = c
        json.dump(out, open(res_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        json.dump(cache, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False)
    if which in ("both", "stitched"):
        qs = fixed_queries(stitched)
        r, c, nq = evaluate_group("stitched", stitched, bge, st_vecs, thr, qs)
        out["stitched"] = r
        out["n_queries_stitched"] = nq
        cache["stitched"] = c
        json.dump(out, open(res_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        json.dump(cache, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False)

    print("DONE -> runs/retrieval_results.json", flush=True)


if __name__ == "__main__":
    main()
