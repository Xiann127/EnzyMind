# EnzyMind

九个酶模型的复现与跨任务测评。2026-12-18 阶段快照覆盖 A00–A15、B01–B04 和 D01–D04。A/B 共 180 个组合，134 个至少有一个有效指标，9 个尚在补测范围，37 个受输入、标签或样本限制。不同模型的有效样本可能不同。

- [测评结果矩阵与明细](results/summary/EnzyMind_snapshot.xlsx)
- [指标长表](results/summary/all_metrics.csv) 和 [缺项说明](results/benchmark1/gaps.csv)
- [原论文复现实验](results/reproduction) 和 [历史任务报告](results/native)
- [评估口径及合并记录](docs/protocol.md) 和 [代码来源与校验值](docs/source_map.csv)

## 重算测评

在独立 Python 3.10 环境，从本目录执行。评估只读取仓库中的结果文件，无需 GPU、外部权重或原始工作目录。

```bash
python -m pip install -r requirements.txt
python -m unittest evaluation.test_merge
python scripts/verify.py
```

校验程序在临时目录重算并对照已发布 CSV。下列命令会更新本目录的结果汇总。

```bash
python -m evaluation.run
python -m evaluation.report
```

原生报告为归档值。逐样本重算适用于 A/B 辅助评估和 D 系列的主要协议。D03 的两个序列模型从逐查询结果汇总。DEKP 额外的非重叠及完整反应统计来自原报告。

## 模型代码

每个模型一个命令入口，调度器在 models/runner.py。模型名为 ezhit、enzymecage、ezspecificity、dlkcat、unikp、dekp、catpred、tmprot、netsolp。以下示例只显示命令。

```bash
python models/catpred.py --dry-run ab --help
python models/catpred.py --dry-run d enzyme405
python models/catpred.py --dry-run prepared work/example
```

ab 使用 A/B 预处理后的模型输入。d 支持原 D02/D04 直接适配的组合。prepared 接收已准备的工作目录，EnzymeCAGE 还需要指定阶段。D01、D03 和特殊结构子集的准备模块在 models/d 下。不同协议使用独立适配器，保留各自的检查点、单位和输入限制。不要将 D 的 CatPred seed0 与 A/B 的多种子结果合并。

推理需要外部模型源码、权重、原复现环境和相应特征。本快照没有打包原始 A/B 数据、模型资产或生成中的结构。ENZYMIND_MODELS、ENZYMIND_ENVS、ENZYMIND_CACHE 和 ENZYMIND_WORK 分别指定模型根目录、环境根目录、缓存和 A/B 工作目录。D 数据和特征默认在 data 与 assets 中。入口已作命令解析测试，尚未在新目录完整重跑推理。请勿将快照视为已完成的全流程复现发行版。

## 版本与数据位置

本次更新沿用原仓库的提交历史。新实验请从上方的统一入口开始。原版 benchmark1、benchmark2 目录及以运行批次命名的历史结果保留供查验。当前合并指标见 results/summary，历史表与新表不可相加。已发布的 D02 和 D04 数据仍位于 benchmark2/data，使用这些数据时可设置以下变量。

```bash
export BENCHMARK2_DATA="$PWD/benchmark2/data"
export BENCHMARK2_ASSETS="$PWD/benchmark2/assets"
```

[模型来源及权重说明](public_models/README.md) · [新增计分行](results/benchmark1/changes.csv) · [D01 批次差异](results/benchmark2/overlap_D01.csv.gz)
