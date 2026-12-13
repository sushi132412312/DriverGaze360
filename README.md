# DriverGaze360 Table 6 消融实验复现

本项目为课程 **MACHINE LEARNING 2609** 的论文复现作业，基于 CVPR 2026 论文 **DriverGaze360: Omnidirectional Driver Attention with Object-Level Guidance**（Govil, Stricker, Rambach）的官方开源代码，围绕 **Table 6** 消融实验开展受控子集复现，检验在全景驾驶员注意力预测中引入**被注视对象分割监督（Attended-Object Supervision）**的效果与边界。

## 课程与团队信息

- **课程**：`MACHINE LEARNING 2609`
- **团队成员（Team Members）**：

| 姓名 | 学号 |
|---|---|
| 郑子俊 | `2260032070` |
| 孙致远 | `2260031801` |
| 陈则霖 | `2260032138` |

---

## 核心研究问题与实验范围

- **核心问题**：在同一份约 10% 完整录制驾驶视频子集、相同单卡训练配置与固定 5 轮训练下，在纯注意力预测基线（**A 组：`Attention`**）基础上增加 7 类被注视对象分割辅助头（**B 组：`+ AttObjSeg.`**），能否改善驾驶员 360° 全景注意力预测？
- **数据版本与抽样**：锁定 Hugging Face 数据集 [`dfki-av/drivergaze360`](https://huggingface.co/datasets/dfki-av/drivergaze360) commit `9c25c0e33f259ffb247829b290d289f63bf48c17`，保留官方地图划分并在各划分内部按完整录制随机抽样（种子 `123`），压缩媒体约 `35.67 GB`：
  - `train`：29 / 306 段录制，6,066 / 61,784 片段（`9.82%`）
  - `val`：5 / 71 段录制，6,138 / 60,002 片段（`10.23%`）
- **关键训练设置**：Video Swin-S（Kinetics-400 预训练）+ 共享 3D 卷积解码器，16 帧 × 224 × 1120 全景 RGB 输入（跳过前 30 帧，滑窗步长 8 帧、重叠 8 帧），AdamW（`lr=1e-4`），AMP 混合精度，单卡 RTX 5090 32 GB，`batch size = 2`（原论文 `batch size = 4` 在单卡 B 组显存不足，两组统一调整为 2 重跑），固定训练 5 轮并预先锁定评估第 5 轮权重（`model_ep_4.pt`）。
- **范围边界**：本次未训练原论文 Table 6 中间的 `+ ObjSeg.`（全对象分割）对照组，因此结论严格限定在当前约 10% 子集、单种子、5 轮训练下比较 A 与 B 的相对变化方向。

---

## 核心实验结果

### 1. 第 5 轮配对评估（N = 6,138 验证片段）

| 指标 | 原论文 `Attention` | 原论文 `+ AttObjSeg.` | 本次 A 组 (`Attention`) | 本次 B 组 (`+ AttObjSeg.`) | B − A（相对变化） | 与论文方向 |
|---|---:|---:|---:|---:|---:|---|
| **KLD ↓** | 1.127 | 1.067 | 2.0047 | **1.6752** | **−0.3295** (−16.44%) | 一致（B 优） |
| **CC ↑** | 0.654 | 0.667 | 0.5539 | **0.5623** | **+0.0085** (+1.53%) | 一致（B 优） |
| **SIM ↑** | 0.510 | 0.515 | **0.4535** | 0.4417 | −0.0118 (−2.60%) | 相反（A 优） |
| **NSS ↑** | 6.158 | 6.309 | **5.4073** | 5.2121 | −0.1951 (−3.61%) | 相反（A 优） |

> 注：`CC` 差值 `+0.0085` 由未舍入原始均值（`0.56234537 − 0.55389155`）计算得出；B 组第 5 轮被注视对象分割头验证指标为 `IoU = 0.6649`、`Dice = 0.6765`。

### 2. 多层级与跨轮次分析

- **结论概括**：在当前受控条件下，实验**部分复现了原论文 Table 6 报告的改善趋势**（KLD 降低 16.44%、CC 提升 0.0085；但 SIM 与 NSS 出现下降）。
- **逐轮动态**：两组最低验证 KLD 均出现在第 1 轮（A `1.4918` vs B `1.4927`），第 3 轮起 B 的 KLD 持续低于 A；SIM 在前 4 轮由 B 领先，第 5 轮发生反转。
- **跨录制稳健性**：5 段验证录制的平均 ΔKLD 均为负值，按 5 段录制等权重复算的四项指标方向与按片段等权一致（KLD `2.1264 → 1.7954`，CC `0.5340 → 0.5371`，SIM `0.4345 → 0.4151`，NSS `5.1959 → 4.9341`）；但逐片段统计仅 `3,402 / 6,138`（`55.43%`）由 B 改善，全片段中位数 ΔKLD 为 `−0.0475`，且最长两段录制合计占 `85.17%` 的验证片段，最短录制 `C003/012/001-2` 仅含 14 个片段。

### 3. 可视化结果预览

#### 五轮验证指标变化与跨录制 ΔKLD 分布

![五轮验证 KLD 与 SIM 变化曲线](results/figures/fig01_epochs_kld_sim.png)

![五段验证录制平均 ΔKLD](results/figures/fig03_recordings_delta_kld.png)

#### 真实预测热力图对照（正例 vs 反例）

- **正例（`C004/004/001`，帧 `016518`）**：KLD `2.3560 → 1.9508`，NSS `2.7633 → 3.9286`，B 组在黑色 SUV 左尾侧的响应更接近真值热点。

![正向案例 case-04](results/batch-2/comparison/case-04.png)

- **反例（`C004/004/001`，帧 `006702`）**：KLD `0.5100 → 0.8995`，SIM `0.6363 → 0.4477`，B 组热点覆盖前车但空间分布偏宽，导致分布重叠度与峰值响应下降。

![反向案例 case-03](results/batch-2/comparison/case-03.png)

---

## 仓库结构

```text
.
├── main.py                      # 训练与推理入口
├── train.py                     # 训练与验证主循环
├── losses.py                    # 显著性损失（KLD + 1 - CC）与分割损失（Weighted CE + Jaccard + Dice）
├── dataset/                     # 全景数据加载与单进程 RGB 缩放缓存
├── models/                      # DriverGaze360 网络（Video Swin-S + 共享 3D 解码器 + 双任务头）
├── utils/                       # 数据读取、评价指标（KLD/CC/SIM/NSS/IoU/Dice）与日志工具
├── scripts/
│   ├── prepare_dataset.sh       # 上游全量数据集解包脚本
│   ├── prepare_repro_subset.py  # 约 10% 完整录制子集抽样、下载、解包与校验
│   ├── align_repro_frames.py    # 按 sim_gaze_df.csv 对齐视频帧并剥离无标注尾帧
│   ├── run_repro.sh             # A/B 两组单卡 5 轮统一复现脚本
│   ├── compare_repro.py         # 第 5 轮配对评估与案例对比图导出
│   ├── verify_results.py        # 零第三方依赖，校验 SHA-256 与 6,138 配对数据并重建汇总表
│   └── plot_figures.py          # 从 results/tables/*.csv 绘制统计图表
├── docs/
│   └── REPRODUCTION_GUIDE.md    # 详细环境安装、子集准备、训练与评估指南
└── results/
    ├── environment.txt          # 实际训练机 Python 依赖清单
    ├── subset_manifest.json     # 数据集版本与 29 训练 / 5 验证录制清单
    ├── batch-2/                 # 真实训练日志（A.log / B.log）、SHA-256 与 comparison 配对结果
    ├── tables/                  # 01_split.csv ~ 05_cases.csv 统计汇总表
    └── figures/                 # 5 张高分辨率统计分析图
```

> 注：单轮模型权重（约 693 MB/个）、TensorBoard 原始事件文件及原始视频数据未纳入 Git 版本控制，可通过下方流程完整重现。

---

## 快速验证与复现

### 1. 一键复算与校验归档实验数据（无需 GPU）

```bash
python scripts/verify_results.py
python scripts/plot_figures.py
```

### 2. 从头复现训练与配对评估（需 NVIDIA GPU 与 Hugging Face 数据权限）

完整步骤请参阅 [docs/REPRODUCTION_GUIDE.md](docs/REPRODUCTION_GUIDE.md)，核心命令如下：

```bash
export DG_WORK=/data/drivergaze360-repro
python scripts/prepare_repro_subset.py plan "$DG_WORK"
python scripts/prepare_repro_subset.py fetch "$DG_WORK"
BATCH_SIZE=2 bash scripts/run_repro.sh "$DG_WORK"
python -m scripts.compare_repro "$DG_WORK" --training-batch-size 2
```

---

## 局限性与后续工作

1. **缺少 `+ ObjSeg.` 对照组**：当前仅对比 `Attention` 与 `+ AttObjSeg.`，后续优先补跑全对象分割组以区分“任意多任务分割”与“仅监督被注视对象”的净贡献。
2. **训练轮数与样本自由度**：受显存与计算预算限制，本次采用 `batch size = 2`、单随机种子、5 轮短训练及 5 段验证录制，后续计划扩展多种子、20 轮训练与更多验证录制以检验跨场景稳健性。

---

## 引用与开源许可

本仓库模型与基础训练框架修改自上游官方仓库 [`dfki-av/drivergaze360`](https://github.com/dfki-av/drivergaze360)，沿用其 **CC BY-SA 4.0** 许可协议（详见 [LICENSE](LICENSE)）。如使用相关代码或数据，请引用原论文：

```bibtex
@InProceedings{Govil_2026_CVPR,
    author    = {Govil, Shreedhar and Stricker, Didier and Rambach, Jason},
    title     = {DriverGaze360: OmniDirectional Driver Attention with Object-Level Guidance},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2026},
    pages     = {39786-39795}
}
```
