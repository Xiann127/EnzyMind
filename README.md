# EnzyMind

九个模型，24 个测试集。当前评估使用 2026-12-18 14:41 的 A/B 结果与 D01–D04 冻结结果。A/B 的 180 个组合中，137 个至少有一项有效指标，6 个待补测，37 个受标签、输入或样本限制。部分组合仅有子集分数。

## 代码分工

| 目录 | 用途 |
|---|---|
| [models](models) | 读取模型输入、调用权重并输出预测。原表及单批次的评估保留在 models/ab/author/metrics.py 和 models/d/evaluate.py。 |
| [evaluation](evaluation) | merge.py 按样本键补充分数。ab.py 计算分类、秩相关及共同样本指标。d.py 计算配对胜率、分类和检索指标。run.py 统一调度，report.py 汇总为 CSV 和 Excel。 |
| [results](results) | benchmark1、benchmark2 保存重算输入，native 和 reproduction 保存原生及论文复现报告，summary 保存当前汇总。 |

## 复核结果

从仓库根目录使用 Python 3.10。以下步骤只依赖仓库内的计分文件与评估依赖，使用 CPU。

```bash
python -m pip install -r requirements.txt
python scripts/verify.py
```

验证程序校验输入文件，在临时目录重算主要评估并比对 CSV。需要重新生成详细报告时按顺序运行以下命令。

```bash
python -m evaluation.run
python -m evaluation.report
```

这两步更新 [汇总目录](results/summary)，不会改动 docs 中的交付文件。原始论文复现指标及部分原生任务统计沿用归档报告。D03 两个序列模型从逐查询结果汇总。详情见 [评估口径](docs/protocol.md)。

| 文件 | 内容 |
|---|---|
| [指标长表](results/summary/all_metrics.csv) | 当前数值与来源 |
| [结果矩阵及详细统计](results/summary/EnzyMind_snapshot.xlsx) | 各项指标、分母与缺项 |
| [已交付的单表](docs/测评结果矩阵（最终）.xlsx) | 九个模型的单表结果，含 A05、A06 补测 |
| [论文复现证据](docs/模型论文性能复现证据明细.md) | 历史核验说明，含未纳入评估的 AlphaEnzyme |
| [新增记录](results/benchmark1/changes.csv) | 相对 fda902b 新增的计分视图，同一观测可对应多个视图 |

## 重新推理的边界

每个模型使用 models 下同名脚本。下列命令只打印执行计划，不加载权重。

```bash
python models/catpred.py --dry-run ab --help
python models/catpred.py --dry-run d enzyme405
python models/catpred.py --dry-run prepared work/example
bash scripts/direct_d.sh --plan
```

- ab 接收经过 V4 协议处理的 A/B 输入。author 只用于作者原表补测，准备模块为 models.ab.author。原表视图与 V4 的筛选和去重不同，不能直接互换。A03 和 A13 复用的历史预测按样本身份对齐。
- d 用于 D02、D04 的直接适配组合。批量脚本只覆盖直接适配任务。prepared 用于已准备的输入。D01、D03 和补测逻辑位于 models/d。D02–D04 的外部测试数据和特征分别通过 BENCHMARK2_DATA 和 BENCHMARK2_ASSETS 指定，默认路径为 benchmark2/data 和 benchmark2/assets。D01 原始数据默认放在 data/ReactZyme。当前仓库不含这些原始数据。
- 模型环境、源码、缓存和 A/B 工作目录分别用 ENZYMIND_ENVS、ENZYMIND_MODELS、ENZYMIND_CACHE、ENZYMIND_WORK 配置。查看 [模型资源](public_models/README.md) 和 [代码来源](docs/source_map.csv)。来源清单中的历史路径用于追溯。
- 完整推理还需要外部 A/B 原表及 V4 输入、ReactZyme 源数据、模型环境、权重和匹配特征。仓库未附全部原始资源与生成步骤。命令解析测试不能证明从原始数据重新推理可复现全部结果。

旧实验脚本及按批次保存的报告可在 Git 提交 1fdeed5 中查阅。当前代码的结果重算无需检出旧提交。
