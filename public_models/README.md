# 公开训练模型

核对日期为 2026 年 12 月 4 日。覆盖 10 个项目、11 个指定预测任务。AlphaEnzyme 的酶—反应特异性和动力学共用一份源码，各自的输入与权重按任务保存。

- `模型与文献.tsv` 列出任务、原始论文 DOI、官方代码、训练数据与权重入口。
- `资源文件清单.tsv` 的「状态」说明文件是否已收入本包。包内文件附下载来源、提交或校验值。多个资源在同一作者归档里时，保留了相对路径。
- 本包保留作者的划分、特征和标签口径。不同模型之间有共享数据来源，独立测试前仍应核对训练暴露。
- 论文优先链接期刊或作者的原始版本。预印本的论文状态在清单中单列。
- 包内文件经过格式或校验值核对。本阶段整理复现材料，指标与运行日志由后续的本地复现实验产生。

## 酶—反应及底物特异性

### EzHit

2026 年 bioRxiv 预印本 DOI [10.64898/2026.10.15.759509](https://doi.org/10.64898/2026.10.15.759509)。作者在 Zenodo [20278477](https://zenodo.org/records/20278477) 单独提供 `csv.tar.gz`（训练表）和 `data.tar.gz`（配套大归档）。公开模型卡见 [deanluo/EzHit](https://huggingface.co/deanluo/EzHit)，区分通用种子和按酶家族微调的权重。基础序列表征依赖作者项目指定的 ProtT5 版本。大规模预测发布是模型输出。

### EnzymeCAGE

2026 年 Nature Catalysis 正式论文 DOI [10.1038/s41929-026-01478-y](https://doi.org/10.1038/s41929-026-01478-y)。官方 [dataset.zip](https://drive.google.com/file/d/1MKNlF5DbaETJcWjVdXy3dh2sgGTHpmpM/view) 含 Rhea 历史快照、作者训练/验证表、Orphan-335、Enzyme-405、外部评测集及分子和结构文件。作者以 [Hugging Face](https://huggingface.co/GENTEL-Lab/EnzymeCAGE) 发布种子 40–44 的第 19 轮权重。推理示例优先对照官方仓库 seed 42 的配置。若包内提供的是分离提取的表格，完整结构和特征仍在上游 ZIP 内。

### AlphaEnzyme · Specificity 和 Kinetics

2026 年 bioRxiv 预印本 DOI [10.64898/2026.11.04.764416](https://doi.org/10.64898/2026.11.04.764416)。GitHub README 里的两个旧 ZIP 名称曾用于合并分发。当前 [数据仓库](https://huggingface.co/datasets/GENTEL-Lab/AlphaEnzyme-data) 提供 `inputs/specificity/` 和 `inputs/kinetics/`，[模型仓库](https://huggingface.co/GENTEL-Lab/AlphaEnzyme) 提供各任务独立检查点及 SHA-256。动力学任务的原始评测用三个种子的平均预测，指标对应 log10 变换后的 kcat 与 Km。完整特征生成仍依赖作者指定的 Protenix、ESMC、CCD 和结构处理环境。代码、权重和数据受作者定制的非商业研究许可约束。

### EZSpecificity

2025 年 Nature 论文 DOI [10.1038/s41586-025-09697-2](https://doi.org/10.1038/s41586-025-09697-2)。[Zenodo 17981381](https://zenodo.org/records/17981381) 发布源码、示例及依赖、检查点三个版本化文件。论文的 [ESIBank 发布目录](https://drive.google.com/drive/folders/1-lfpKPhmf_P837UBfgUt_7R00_f45DtA) 提供 BRENDA 及各家族数据。本包的 ESIBank 表包括随机、留出酶、留出反应、双留出各四组划分，每组保留训练、验证、测试三张表，合计 48 张。HaloS 是论文验证数据。各家族的额外特征和结构原始发布入口见资源清单。

## 催化动力学

### DLKcat

2022 年 Nature Catalysis 论文 DOI [10.1038/s41929-022-00798-z](https://doi.org/10.1038/s41929-022-00798-z)。原仓库含 `DeeplearningApproach/Data/database/` 数据、`Data/input.zip` 以及预测代码与检查点。作者在仓库更新了论文补充表，引用时以项目说明对应版本为准。

### UniKP

2023 年 Nature Communications 论文 DOI [10.1038/s41467-023-44113-1](https://doi.org/10.1038/s41467-023-44113-1)。训练来源及数据位于 [作者仓库](https://github.com/Luo-SynBioLab/UniKP) 的 `datasets/`，三个预测头的成品回归器发布于 [作者模型仓库](https://huggingface.co/HanselYu/UniKP)。仓库包含分子表征权重，ProtT5 属于上游序列表征依赖。

### DEKP

2025 年 Briefings in Bioinformatics 论文 DOI [10.1093/bib/bbaf187](https://doi.org/10.1093/bib/bbaf187)。官方 kcat 和 Km 文件分别为 13,401、19,847 条，原扩展名为 CSV，内容以制表符分隔。配套 [结构归档](https://zenodo.org/records/15081759) 用于重建图特征。作者代码说明了数据处理与训练；成品权重的取得情况见资源清单。

### CatPred

2025 年 Nature Communications 论文 DOI [10.1038/s41467-025-57215-9](https://doi.org/10.1038/s41467-025-57215-9)。[CatPred-DB](https://github.com/maranasgroup/CatPred-DB) 含 kcat、Km、Ki 的处理数据、训练/验证/测试和低相似度子集。[Hugging Face 数据卡](https://huggingface.co/datasets/RosettaCommons/CatPred-DB) 补充字段定义与划分说明。作者在主仓库另发布约 10.2 GB 的复现归档，内容包括多个运行变体和模型资源。

## 热稳定性与可溶表达

### TmProt

2026 年 bioRxiv 预印本 DOI [10.64898/2026.05.07.723192](https://doi.org/10.64898/2026.05.07.723192)。原始 [ProMelt 发布版 20067528](https://zenodo.org/records/20067528) 与新版 [24504578](https://zenodo.org/records/24504578) 分开保存。新版发布方式和训练数据文件名有所变化，并提供 LoRA 适配器和作者预测。复现时应与所选版本对应。

### NetSolP 1.0

Bioinformatics 卷期年 2022，论文于 2021 年在线，DOI [10.1093/bioinformatics/btab801](https://doi.org/10.1093/bioinformatics/btab801)。DTU 的 PSI:Biology 11,226 条用于可溶性交叉验证，Price 7,259 条用于可用性交叉验证，NESG 1,323 条用于独立可溶性测试。原版集成和蒸馏配置见上游源码，含权重的 [DTU 完整归档](https://services.healthtech.dtu.dk/services/NetSolP-1.0/netsolp-1.0.ALL.tar.gz) 约 5.63 GB。
