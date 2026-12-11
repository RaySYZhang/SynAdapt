# 大文件外部托管与待上传清单（GitHub Release / Zenodo / HuggingFace）

为保持 GitHub 代码仓库轻量化，以下大体积模型权重、预处理特征矩阵及 78 个正式评测单元的检查点未打包在本代码归档中。请在发布开源仓库时将下列文件上传至 **Zenodo / Figshare / HuggingFace Hub**，并在 `README.md` 中补充下载链接，指导复现者按对应相对路径解压放置：

| 序号 | 文件 / 目录类别 | 建议本地放置相对路径 | 预计体积 | 用途与复现必要性 | 托管状态 |
| :---: | :--- | :--- | :---: | :--- | :---: |
| 1 | 预训练化学语言模型（MoLFormer-XL-both-10pct） | `./models/MoLFormer-XL-both-10pct/` | ~180 MB | 提取 768 维分子 SMILES 嵌入（亦可直接从 HuggingFace `ibm/MoLFormer-XL-both-10pct` 拉取） | [ ] 待附链接 |
| 2 | MoLFormer-XL 预计算嵌入缓存 | `./cache/molformer/` | ~5 MB | 跳过重复编码，加速三基准训练与零重训推理 | [ ] 待上传 |
| 3 | 三基准数据集与离线 LLM/COSMIC 特征包（ALMANAC-COSMIC、ONEIL-COSMIC、DrugComb） | `./data/benchmarks/{almanac_cosmic,oneil_cosmic,drugcomb}/` | ~1.2 GB | 包含严格实体级 OOD 划分 `splits/`、描述符 `D`、离线 Qwen-MPNet 文本嵌入 `L` 与 COSMIC 基因表达谱 `G` | [ ] 待上传 |
| 4 | 78 个正式评测单元封存权重（`base.pt`, `synadapt_full.pt`, `normalization.npz`, `meta.json`） | `./outputs/formal_run/<dataset>/units/<split>/<seed>/` | ~2.5 GB | 运行 `run_embedding_and_symmetry_vis.py` 零重训复现四阶段嵌入演化与排列不变性验证 | [ ] 待上传 |
| 5 | 78 个单元全量样本级测试预测（`predictions_test.csv.gz`，共 1,041,072 条记录） | `./outputs/formal_run/<dataset>/units/<split>/<seed>/predictions_test.csv.gz` | ~120 MB | 运行 `run_bio_discussion_analysis.py` 与 `run_extended_metrics.py` 复现生物药理分析与八项扩展指标 | [ ] 待上传 |

> **说明**：若仅需复现论文图表（图 3–图 7、表 2、表 S2–S7），本归档的 `data/` 目录已内置全部聚合与分层 CSV/JSON，**无需下载上述大文件即可直接运行绘图脚本**。
