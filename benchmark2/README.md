# Benchmark 2

本目录包含独立的输入准备、推理和评估入口。模型代码与权重通过 `BENCHMARK2_MODELS` 指向已复现的原生模型资产。原始测试文件在 `data/`，已核验的结构、特征和候选索引在 `assets/`。训练表、验证表和参考库保留原用途。

| 路径变量 | 用途 |
|---|---|
| `BENCHMARK2_DATA` | 默认使用本目录的 `data/`，含 EnzymeCAGE 内部及外部测试集和 D04 作者发布表。 |
| `BENCHMARK2_ASSETS` | 默认使用本目录的 `assets/`，包括三套 EnzymeCAGE 家族口袋特征、DEKP 的精确匹配 PDB 与嵌入、EZSpecificity 的结构候选索引。发布包可将这些资产单独提供。 |
| `BENCHMARK2_MODELS` | 默认使用项目根目录的 `public_models/`。按照模型资源清单准备对应版本的源码、权重和原生配套特征。Enzyme-405 的 EnzymeCAGE 特征和 D04 的 EZSpecificity LMDB 位于该模型资产目录。 |
| `BENCHMARK2_PRETRAINED` | 本地 ProtT5 和 ESM-2 目录的父路径。CatPred 的 fair-esm 权重使用 `TORCH_HOME/hub/checkpoints/`。 |

```bash
bash benchmark2/run_all.sh --plan
bash benchmark2/run_all.sh
```

队列默认用 GPU 0、GPU 1 和 CPU。用 `BENCHMARK2_GPU0`、`BENCHMARK2_GPU1` 改写显卡编号，用 `BENCHMARK2_RUN_ID` 指定批次名。

| 模型 | 冻结版本 | 已接入的上传测试集 |
|---|---|---|
| EzHit | 上游 `predict.py`，复现版反应标准化，通用权重 seed 40–44，离线 ProtT5 | D04 Random Fold 0、Enzyme-405、Phosphatase、P450、Terpene |
| EnzymeCAGE | 已复现的本地源码、ESM-C 600M、预训练 seed 40–44 的 `epoch_19.pth` | Enzyme-405、Phosphatase、P450、Terpene |
| EZSpecificity | Zenodo v6、`best-checkpoint-v2.ckpt`、已有 BRENDA 特征及结构筛选清单 | D04 Random Fold 0 |

D04 仅接入已核对过模型版本与划分的 Random Fold 0。EnzymeCAGE 在 D04 上还缺配套结构和特征映射，EZSpecificity 在 EnzymeCAGE 表上需要对应的复合物资产。Orphan-335 的原始文件随包归档，候选检索和真值关联仍需对应的独立协议。四个动力学模型的代理评估与两个序列模型的覆盖率评估见下文。

## 新跑推理与评估

从项目根目录运行。外层启动器和评估器只用标准库，模型使用原 conda 环境。默认环境目录为 `/data1/sjx/conda/envs`。启动器的环境位置可用 `BENCHMARK2_ENVS` 改写。NetSolP 使用已验证的 CPU 路线，其他模型需要可见 GPU。可按服务器实际分配设置 `CUDA_VISIBLE_DEVICES`。

```bash
python -B benchmark2/infer.py ezspecificity d04_random0 --run-id run01
python -B benchmark2/evaluate.py --run-id run01 --dataset d04_random0 --model ezspecificity

python -B benchmark2/infer.py ezhit enzyme405 --run-id run01
python -B benchmark2/infer.py enzymecage enzyme405 --run-id run01
python -B benchmark2/evaluate.py --run-id run01 --dataset enzyme405 --model ezhit
python -B benchmark2/evaluate.py --run-id run01 --dataset enzyme405 --model enzymecage
python -B benchmark2/evaluate.py --run-id run01 --dataset enzyme405 --compare ezhit enzymecage
```

将 `enzyme405` 换为 `phosphatase`、`p450` 或 `terpene` 可以运行相应的家族测试。EnzymeCAGE 家族流程校验原始表哈希，加载已复现的口袋和蛋白特征以及随包反应特征。Enzyme-405 读取同一版本历史复现使用的特征。分子图缓存先放入运行目录，避免原生加载器更新上传数据或旧复现资产。每个模型和数据集的推理输出、日志及溯源记录位于 `benchmark2/results/<run-id>/<dataset>/<model>/`。已有运行目录会被保护，重试使用新的运行 ID。

EzHit 在加载权重前用原版 V4 标准化参数检查反应。无法标准化的原始行及原因写入 `rejected_inputs.csv`，推理仍使用严格 DRFP。评估覆盖率以原始测试表为分母。可用 `--prepare-only` 在 CPU 上提前生成筛选结果，再用相同 run ID 加 `--resume-prepared` 启动 GPU 推理。

## 历史结果复核

```bash
python -B benchmark2/evaluate.py --history
```

脚本用上传的测试标签重新对齐和计算现有预测。生成的 [历史结果目录](results/historical) 中，Enzyme-405 有 EzHit、EnzymeCAGE 及两者共同样本的对照，D04 Random Fold 0 有 EZSpecificity。EnzymeCAGE 保留五个种子的独立指标和已归档的官方指标，统一比较使用五个种子都有分数的行，并取分数均值。

| 数据集 | 模型 | 计分行 / 原始行 | AP | AUROC |
|---|---|---:|---:|---:|
| Enzyme-405 | EzHit | 15,921 / 15,921 | 0.109585 | 0.697956 |
| Enzyme-405 | EnzymeCAGE，五种子均值 | 15,806 / 15,921 | 0.087951 | 0.648489 |
| D04 Random Fold 0 | EZSpecificity | 43,235 / 102,640 | 0.368777 | 0.802760 |

`aligned_scores.csv` 覆盖原始测试表全部行。按上传表的行号生成稳定键，缺预测的行标记 `no_prediction`。AP 和 AUROC 使用原始测试行及已有预测，同分按阈值组处理。`common_cohort_metrics.csv` 在请求比较的模型共同有结果的行上重新计分。覆盖率的分母是原始测试行。排序指标以完整反应或 D04 标注底物为查询，同一查询内按序列去重，同分按序列排序，只给同时具有正负例的组计分，同时保留原始混合组数。家族表使用发布标签上的统一评估口径。论文外部测试使用的相似性预筛选及 Top-percent 口径另有定义。

本小节的产物只由历史预测重新计分。新运行的结果按 run ID 单独保存。

## 动力学与序列模型

六个模型接入 `d04_random0`、`enzyme405`、`phosphatase`、`p450`、`terpene`。可执行的输入数量以 [输入覆盖审计](results/input_audit/coverage.csv) 为准。

全量补跑入口默认沿用 `extra_20261213_190308`，复用已有预测和指标。GPU 任务分配给 4090 的 GPU 0 和 GPU 1，NetSolP 使用 CPU。DEKP 的 Terpene 在计划中标为缺少已核验结构。

```bash
bash benchmark2/run_extra_all.sh --plan
bash benchmark2/run_extra_all.sh
```

| 模型 | 复现资源 | 当前可报告的结果 |
|---|---|---|
| DLKcat | 官方 kcat checkpoint、字典及推理入口 | 原始 kcat 预测及兼容性代理 AP、AUROC |
| UniKP | 发布的 `UniKP for kcat.pkl`、已复现的 ProtT5 和 SMILES 编码器 | 同上 |
| DEKP | 本地复现 kcat seed 3407 的 `best.pt + ET_latent.joblib` | 同上，仅使用能从 本目录的结构清单匹配到完整序列并通过文件哈希验证的样本 |
| CatPred | 1.0.1 kcat seed 0 的已复现集成 | 同上，报告单个训练种子内的成员集成 |
| TmProt | ESM-2 650M 和已复现的 seed 42 LoRA | Tm °C、原始行及唯一序列覆盖率，原生误差为 N/A |
| NetSolP | 已复现的 CPU ESM1b `S` 五折 ONNX | 可溶性概率和覆盖率，可溶性性能为 N/A |

用 D04 的作者底物表或 Phosphatase 的 `SUBSTRATES` 建立底物输入。其他反应表只接收左侧为单一、明确分子的记录。RDKit canonical SMILES 用于匹配和去重，推理使用对应键首次出现的原始化学字符串。相同序列和同一底物的重复行只形成一个预测输入，若原始标签冲突则标记并排除。DEKP 另外记录结构覆盖缺口。预测输出用原始行键回填，并保留跳过及失败原因。

动力学模型保留原生 kcat 值，以 `log10(kcat / s⁻¹)` 作为有序分数。用数据原有二元标签计算 AP、AUROC，并按底物报告 Top-k 和 NDCG@10。重复反应投影到同一底物时，每个序列–底物对只计一次。与兼容性模型比较时，先取所有模型都有预测的原始行，再在同一组行上按序列–底物聚合。其结果输出到 `common_substrate_metrics_*.csv`。没有动力学实验值的预测不计算动力学误差，也不推导 Km 或催化效率评分。TmProt、NetSolP 的覆盖率单独报告，兼容性标签不参与这两个模型的计分。

```bash
python -B benchmark2/audit_inputs.py
python -B benchmark2/infer.py dekp phosphatase --run-id proxy01 --prepare-only

# 可沿用包含此前兼容性模型结果的 run ID，便于生成共同样本对照。
run_id=proxy02
CUDA_VISIBLE_DEVICES=0 python -B benchmark2/infer.py dlkcat phosphatase --run-id "$run_id"
CUDA_VISIBLE_DEVICES=1 python -B benchmark2/infer.py unikp phosphatase --run-id "$run_id"
python -B benchmark2/evaluate.py --run-id "$run_id" --dataset phosphatase --model dlkcat
python -B benchmark2/evaluate.py --run-id "$run_id" --dataset phosphatase --model unikp
python -B benchmark2/evaluate.py --run-id "$run_id" --dataset phosphatase --compare dlkcat unikp

python -B benchmark2/infer.py netsolp phosphatase --run-id "$run_id"
python -B benchmark2/evaluate.py --run-id "$run_id" --dataset phosphatase --model netsolp
```

DEKP 的结构清单记录 PDB SHA-256，输入投影按完整蛋白序列校验结构。各数据集的嵌入快照保留原测试使用的精确序列和 SMILES 键。缺结构的样本记录在行映射中，缺嵌入的模型输入记录为预测未完成。
