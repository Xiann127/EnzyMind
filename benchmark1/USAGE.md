# Benchmark 1

这个目录包含独立的准备、推理和评估程序。从这里执行 `python -m enzbench`。数据整理与指标计算使用 Python 3.8 或更新版本。读 A14 原始 `.xls` 需安装 `xlrd`，读 B02 补充材料的表 S4 需要 Poppler 的 `pdftotext`。模型推理使用所选模型的环境和本地权重。每个入口仅用上传原表、显式配置和模型发布或复现资产。

## 准备观测

```bash
python -m pip install -r requirements-prepare.txt
python -m enzbench prepare --data . --out runs/all
python -m enzbench prepare --data . --dataset A00 A02 A11 B02 B03 --out runs/pilot
```

`--dataset` 缺省时读取 20 个数据集。A12、A14、A15 可通过 `--references references.local.csv` 提供有来源的参考序列。CSV 列为 `enzyme,sequence`，键使用作者表中的 accession 或酶名。缺少映射的记录仍保留在 `observations.csv`。A14 保留作者 train／test 字段，训练记录只用于覆盖统计。

每条观测包含来源、原始行号或实验键、标签、原单位和分组。当前主视图包括 A01/A02 的 Goldman 表及随包复现面板、A04 的作者二分类处理表，以及 A05/A06 的原始转换率工作簿。A11 使用实验标签表。A12 的未知结果与 B02 的未表达记录都保留为无可计分标签。B04 从压缩包逐实验读取原始行，只有方向明确的 fitness 类型进入代理评估。详见 [重评方案](REEVALUATION_PLAN.md)。

## 推理

全量队列可从项目根目录启动。默认使用 GPU 0、GPU 1 和 CPU，与此前队列的设备分配一致。各模型使用自身 conda 环境，日志和指标按批次写入 `benchmark1/runs/`。

```bash
bash benchmark1/run_all.sh --plan
bash benchmark1/run_all.sh
```

`--plan` 显示本轮数据集、设备和特征清单缺口。准备环境缺少 `xlrd` 时，其余数据集照常进入队列。可用 `BENCHMARK1_PYTHON` 指向已安装 `xlrd` 的 Python，也可在项目根目录安装到 Benchmark 1 的本地目录。

```bash
python -m pip install --target benchmark1/.deps -r benchmark1/requirements-prepare.txt
bash benchmark1/run_all.sh --plan
```

三种结构模型的清单分别放在 `features.local/enzymecage.csv`、`features.local/ezspecificity.csv` 和 `features.local/dekp.csv`，配套参数写入 `models.local.json`。已有参考序列可放在 `references.local.csv`。部署时将清单和配套特征目录一并提供。

`--models` 指向本地模型资产目录。复制 `models.example.json` 为 `models.local.json` 并填写使用模型需要的键。相对路径按配置文件所在目录解析。以下在 DLKcat 环境中执行。

```bash
python -m enzbench infer \
  --observations runs/pilot/observations.csv \
  --models ../public_models --model dlkcat --out runs/pilot-dlkcat

python -m enzbench evaluate \
  --observations runs/pilot/observations.csv \
  --runs runs/pilot-dlkcat --out runs/pilot-metrics.csv
```

`infer --prepare-only` 只写模型输入与观测映射，便于在 GPU 运行前审查结构和字段覆盖。一次推理对应一个新的输出目录。相同模型输入只计算一次。每个预测和每条输入缺失原因均有可追溯键。

| 模型 | 复现资源与额外输入 |
|---|---|
| EzHit | 通用 seed 40–44，配置 `prott5`。完整反应通过原版标准化和严格 DRFP 检查。 |
| DLKcat | 官方 kcat checkpoint 和配套字典。 |
| UniKP | 官方 ExtraTrees，配置 `prott5`。模型支持 kcat、Km、kcat/Km。 |
| CatPred | 1.0.1 的 seed 0 kcat／Km 集成，每个端点使用十个成员。 |
| TmProt | seed 42 ESM-2 LoRA，配置 `esm2`，结果单位为 °C。 |
| NetSolP | DTU ESM1b 五折可溶性 ONNX，CPU 原生入口。 |
| EnzymeCAGE | seed 40–44 的 epoch 19。配置 `enzymecage_feature_sets`，清单用 `sequence,reaction,feature_set,feature_id,feature_reaction` 关联实验反应和原生特征键。共享一套特征时可用 `enzymecage_features`。 |
| EZSpecificity | Zenodo v6 v2 checkpoint。设置 `ezspecificity_config` 指向原生配置。清单用 `sequence,substrate,enzyme_index,substrate_index,dock_index` 关联原生特征，并用 `feature_set` 指定 `ezspecificity_feature_sets` 中的配套数据。填写特征包中的 `native_label` 以通过原生加载器校验。基准评分读取老师原表中的实验标签。 |
| DEKP | kcat／Km 的 seed 3407 `best.pt + ET_latent.joblib`。通过 `dekp_t5_feature_sets`、`dekp_smiles_feature_sets` 按端点配置 embedding。清单用 `sequence,endpoint,substrate,pdb` 记录已核验的输入，结构路径相对于该 CSV。 |

结构和特征表以实际被预测的序列和底物为键。复用特征时应核对输入身份与构建体。三种结构模型依赖匹配特征覆盖，预处理缺口写入各模型的 `mapping.csv`。这里加载的是可信本地模型资产和特征。

## 评估口径

`evaluate --runs` 可以传入多个指向同一观测表的模型运行目录。输出按数据集、任务、实验分组，包含各模型可用结果以及共同观测对照。覆盖统计包括评估范围内缺标签的行、有标签但缺可用输入的行，以及有输入但缺预测的行。`scored_fraction_of_labeled` 以非训练且有标签的行为分母。共同对照的分子只计模型间共享的可评分观测。每条输入缺口可在 `mapping.csv` 中查询。

明确二分类用 AP 和 AUROC，连续代理用实验内 Spearman 和成对一致性。成对一致性在二分类下等于 AUROC。动力学模型对筛选任务使用 log10(kcat) 排序。B01 的双底物偏好使用同一序列的两个 log10(kcat) 分数之差。动力学原生误差在 log10 单位上计算，Tm 原生误差在摄氏温度上计算。JSON 记录输入和输出文件哈希。

## 仓库内容

提交 `enzbench/`、`USAGE.md`、样例配置和依赖声明即可。上传的原表、实验室参考序列、权重和运行产物保存在本地目录。向 GitHub 公开内容前，按各来源的数据使用条款处理数据和模型文件。
