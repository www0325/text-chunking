# 文本分段策略比较

课件 L2 Part1 第 48 页思考题「文本分段方法」的实验代码与数据。仓库只放数据与脚本，报告不在库内。

全部数字在 2 核 CPU、3 GB 内存的 Linux 环境上跑出，无 GPU。首次全流程约 16 分钟。

## 数据

语料为人民日报标注语料库 1998，仓库不存放原始文件，按下列来源获取后放入 `data/corpus/`：

```
https://github.com/chenhui-bupt/PeopleDaily1998   内含 199801.zip（解压得 199801.txt – 199806.txt）
```

`data/` 下四份 JSON 已含全部划分结果，只复现指标时可直接使用，无需下载语料。

| 文件 | 内容 |
|---|---|
| `data/documents_jan.json` | 主实验 200 篇（一月） |
| `data/train_articles.json` | 边界模型训练 300 篇（一月，与主实验不重叠） |
| `data/documents_feb.json` | 跨月测试 100 篇（二月） |
| `data/corpus_stats.json` | 筛选口径与统计 |

## 脚本

| 脚本 | 作用 |
|---|---|
| `01_corpus.py` | 语料解析与三组数据划分 |
| `02_chunkers.py` | 五种切分策略（S1 固定长度 / S2 句边界 / S3 段落优先 / S4 TextTiling / S5 语义分段） |
| `03_retrieval.py` | 篇内口径检索评测，参数 `natural\|stitched\|both` |
| `03b_global.py` | 全库口径检索评测 |
| `04_boundary_model.py` | 九维特征边界分类器、六组消融与四个基线 |
| `05_figures.py` | 绘制结果图 |
| `07_bootstrap.py` | 按篇自助重采样，2000 次 |
| `08_pipeline_figure.py` | 绘制流程与算力说明图 |

## 环境

```bash
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv/bin/pip install numpy scikit-learn matplotlib transformers
export HF_ENDPOINT=https://hf-mirror.com
```

依赖版本见 `requirements.txt`。

## 运行顺序

```bash
.venv/bin/python scripts/01_corpus.py           # 约 1 秒
.venv/bin/python scripts/03_retrieval.py both   # 约 12 分钟（首次含模型下载与编码）
.venv/bin/python scripts/03b_global.py both     # 约 1 分钟（复用块向量）
.venv/bin/python scripts/04_boundary_model.py   # 约 4 分钟
.venv/bin/python scripts/07_bootstrap.py        # 约 10 秒
.venv/bin/python scripts/05_figures.py          # 约 5 秒
```

`runs/vec_*.npy` 是句向量与块向量缓存，命中缓存时 03 不会重复编码，也不入库。想从零重算，删掉这些 npy 再跑。

## 结果文件

| 文件 | 内容 |
|---|---|
| `runs/retrieval_results.json` | 五策略 × 两组文档的篇内检索指标，含每道 query 的命中标记 |
| `runs/retrieval_global.json` | 同上的全库口径 |
| `runs/retrieval.log` | 首次运行日志 |
| `runs/chunks_cache.json` | 切分结果缓存 |
| `runs/boundary_results.json` | 六组消融与四个基线 |
| `runs/bootstrap_ci.json` | Recall@1 的 95% 区间 |
| `runs/cost_measured.json` | 首次无缓存运行的端到端耗时 |
| `runs/cut_triggers.json` | S4／S5 切点触发机制统计 |
| `runs/error_cases.json` | 切分失败的具体案例 |
| `runs/fig2_meta.json` | 示例文章的切点与相似度明细 |
| `runs/figs/` | 结果图 |

## 两个评测口径

`03_retrieval.py` 的候选池是同一篇内部的 4 到 7 块，考察块本身是否干净。
`03b_global.py` 的候选池是整组 900 块左右，更接近真实知识库的检索条件。
