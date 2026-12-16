# EnzyMind

本仓库归档 Benchmark 1、Benchmark 2 的推理与评估代码和已完成的复现结果，并随仓库提供 Benchmark 2 测试数据。

| 目录 | 内容 |
|---|---|
| `benchmark1/` | A00–A15、B01–B04 的推理、评估和数据说明。运行时从本地提供原始数据。 |
| `benchmark2/` | EnzymeCAGE 内部和外部测试集、完整的 D04 作者表、独立的推理和评估入口。 |
| `results/benchmark1/` | 9 个模型在 19 个数据集上的汇总指标、单模型报表和运行清单。A14 当前待测。 |
| `results/benchmark2/` | 五个已评估数据集的模型指标、共同样本指标、历史复核结果和输入覆盖。完整 D04 的评估范围为 BRENDA Random Fold 0。Orphan-335 随原表归档。 |
| `results/reproduction/` | 各模型在原复现任务上的指标。AlphaEnzyme 当前缺完整复现结果。 |
| `public_models/` | 官方来源、模型版本和权重清单。运行前按清单准备原生源码、权重和特征。 |

## 运行

准备各模型的 Conda 环境和原生模型资产。源码和权重目录可通过 `BENCHMARK1_MODELS` 或 `BENCHMARK2_MODELS` 指定。部署配套特征时，将 `EnzyMind-model-features.tar` 解压到仓库根目录。Benchmark 1 按样例填写 `benchmark1/models.local.json`，Benchmark 2 默认读取 `benchmark2/assets/` 和 `benchmark2/data/`。基座缓存路径及环境变量见各自的运行说明。

```bash
bash benchmark1/run_all.sh --plan
bash benchmark2/run_all.sh --plan
```

- [Benchmark 1 运行说明](benchmark1/USAGE.md)
- [Benchmark 2 运行说明](benchmark2/README.md)
- [Benchmark 1 九模型汇总](results/benchmark1/metrics_all9.csv)
- [模型和数据来源](public_models/README.md)
