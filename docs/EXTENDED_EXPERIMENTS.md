# 复现 ObjSeg、DriverGaze360-PG 与扩展评估

[项目首页](../README.md) · [英文汇报](slides/DriverGaze360_Core_Ablations_and_Improvements_EN.pptx) · [首轮 A/B 复现](REPRODUCTION_GUIDE.md) · [实验代码](../experiments/) · [原始汇总](../results/final/metrics.csv)

以下命令在仓库根目录执行。推荐 Linux、Python 3.12 和单张支持 CUDA 12.8 的 GPU。原实验使用 RTX 5090，批量大小 2。首次训练会由 torchvision 下载 Kinetics-400 的 Video Swin-S 预训练权重。脚本通过工作目录定位数据和输出。

| 想完成的任务 | 需要的输入 | 主要命令 |
|---|---|---|
| 核对已发布的汇报数字 | Python 3.12 标准库 | `python -m experiments verify` |
| 试跑三种真实模型 | 安装依赖，无需 GPU 或数据集 | `python -m experiments smoke` |
| 训练三组新模型并复算 8 行结果 | 数据集访问权和训练 GPU | `python -m experiments reproduce "$EXT" --download` |
| 复算 PPT 的全部 24 行指标 | 再加首轮 A/B 的 10 个检查点 | 见第 4 节 |
| 复测共享解码性能 | CUDA 设备和 B 第 5 轮权重 | 见第 6 节 |

## 1. 不下载数据的核查

```bash
python scripts/verify_results.py --check
python -m experiments verify
```

第一条检查首轮 A/B 的逐片段归档。第二条检查三个固定划分、[15 条按轮训练记录](../results/final/training/)和 [132 条按录制统计](../results/final/per_recording.csv)。对同一方法按各段片段数加权，得到 12 种方法 × 两个验证集的 [24 行指标](../results/final/metrics.csv)。KLD、CC、SIM、NSS 取四位小数，高误差数使用严格的 `KLD > 5`。这一步检验汇总过程，不会重新运行模型。

## 2. 安装与离线试跑

```bash
python3.12 -m venv .venv
source .venv/bin/activate

# 有 GPU 的训练环境
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r experiments/requirements.txt
python -m pip check
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
```

仅在 CPU 上试跑时，将第一条安装命令中的 `cu128` 换成 `cpu`，跳过查询 GPU 名称的命令。依赖版本见 [requirements.txt](../experiments/requirements.txt)。数据准备和打包媒体测试还需要能在终端直接运行的 `ffmpeg`。

```bash
python -m unittest discover -s tests -v
python -m experiments smoke
```

`smoke` 使用临时目录、小尺寸合成录制和未预训练的完整网络。它会生成两类分割掩码，对 ObjSeg、PG 和 PG w0 分别执行一次反向传播及 AdamW 更新，验证两个划分的评估输出、检查点与门控投影。结束后自动清理临时文件。请预留约 3 GB 临时磁盘空间。合成样本的得分只用于检查流程。

## 3. 仅复现新增训练

取得 [dfki-av/drivergaze360](https://huggingface.co/datasets/dfki-av/drivergaze360) 的访问权限后，在本机完成登录。`--download` 从固定版本下载缺少的文件。个人访问令牌由 Hugging Face 客户端管理。

```bash
hf auth login
export EXT="$HOME/dg360-extended"
python -m experiments reproduce "$EXT" --download
```

这条命令依次生成紧凑缓存、训练三组模型、对两个 PG 版本计算最后三轮和五轮权重平均，并从逐片段 CSV 重建 [汇报表](../results/final/metrics.csv)中与新训练直接对应的 **8 行**。它们是 ObjSeg 第 5 轮、PG w0 avg3、PG w0.05 avg3、PG w0 avg5 在两个验证集上的结果。其余 16 行依赖首轮 A/B 的权重。

- 若已有原始媒体或首轮解包文件，可追加 `--raw-root "$DG_WORK/subset/dataset"`。传入目录的下一层应是 `train/` 和 `val/`。已有文件不会被删除，未提供 `--download` 时不会向数据集服务器请求缺失文件。
- 准备过程每次只解包一段录制，成功后保留缩放后的缓存及 `cache.json`。请为缓存、最大一段的解包文件、检查点及临时文件留足空间。三个训练目录合计约需 5 GB 的权重与优化器状态，另计数据、图像、依赖及下载缓存。
- 默认 `--workers 6`。容器共享内存不足时换用 `--workers 0` 或增大共享内存。中断后在原命令末尾加 `--resume`，保持相同的运行参数和缓存。脚本从最近完整轮次恢复，重跑未完成的轮次。两项平均都需要完整的对应检查点。
- 默认实验入口使用 CUDA。CPU 可用于测试。`--device cpu` 的精度、速度和解码结果可能与 CUDA 不同。

## 4. 从零复现完整汇报表

如果已有按[首轮指南](REPRODUCTION_GUIDE.md)训练的两个模型和全部 10 个检查点，可跳过第一段命令。首次运行请使用新的工作目录。

```bash
export DG_WORK="$HOME/dg360-ab"
mkdir -p "$DG_WORK"
cp -n results/subset_manifest.json "$DG_WORK/subset_manifest.json"
cmp results/subset_manifest.json "$DG_WORK/subset_manifest.json" && \
  python scripts/prepare_repro_subset.py fetch "$DG_WORK"
BATCH_SIZE=2 bash scripts/run_repro.sh "$DG_WORK"
```

从零运行前请按第 3 节执行登录。原训练脚本还需要 Linux 的 `tar`、`flock` 和 `sha256sum`。`"$DG_WORK/runs/batch-2"` 应包含 `subset.sha256` 以及 `repro_A/` 和 `repro_B/` 下的 `model_ep_0.pt` 至 `model_ep_4.pt`。使用仓库固定清单，避免 `plan` 重新抽样。首轮解包和训练需要额外空间，详见首轮指南。

```bash
export EXT="$HOME/dg360-extended"
export AB="$DG_WORK/runs/batch-2"
python -m experiments reproduce "$EXT" --download \
  --raw-root "$DG_WORK/subset/dataset" --ab-runs "$AB"
```

若已完成第 3 节，直接运行以下两条命令即可补齐 A/B 相关指标，无需再次训练 PG。

```bash
python -m experiments baselines "$EXT" --ab-runs "$AB"
python -m experiments report "$EXT"
```

`baselines` 会从原始检查点导出 6 个推理文件，仅用 train29 拟合车辆状态先验，并在每段录制开始时重置时序状态。单段视频末尾不足一个批次时不会和下一段拼接。`report` 逐一核对录制名和末帧编号，遇到缺片、重复、非有限数值会报错。对照重训结果请查看 `$EXT/report/delta_vs_reference.csv`。差值等于新值减去归档值，正负号不代表统一的优劣方向。

## 5. 模型与对照

| 运行名 | 辅助监督 | 解码器 | 学习率 | NSS 损失权重 |
|---|---|---|---|---:|
| `objseg` | 全部目标对象 | 共享一次解码 | 固定 | 0 |
| `pg` | 被注视对象 | 共享解码、门控、水平环形卷积 | 余弦退火 | 0.05 |
| `pg_w0` | 被注视对象 | 与 PG 相同 | 余弦退火 | 0 |
| `b_train` | 被注视对象 | 仅共享解码 | 余弦退火 | 0.05 |
| `b_gated` | 被注视对象 | 共享解码、门控 | 余弦退火 | 0.05 |

前 3 行是本次汇报的追加训练，后 2 行是可选结构对照，不计入汇报的实测结论。所有组使用随机种子 123、AdamW、初始学习率 `1e-4`、批量大小 2、5 轮训练。CUDA 下前向使用 FP16 AMP，损失使用 FP32。原训练将平均损失乘以当前有效片段数。PG 的余弦退火以有效批次为步数，最低学习率 `1e-6`。为复现原实验，AMP 因溢出跳过更新时调度器仍前进一步，跳过次数写入 `amp_skipped_updates`。这可能触发调度顺序警告。

- [模型实现](../models/drivergaze360_pg.py)沿用 Video Swin-S。ObjSeg 有 55,571,934 个参数。PG 加入 3,136 个门控参数，初始投影为零。水平环形填充不增加参数。
- [训练循环](../experiments/fast_train_pg.py)使用原仓库的[损失](../losses.py)和[指标](../utils/metrics.py)。[缓存生成](../experiments/prepare.py)调用与首轮一致的七类对象映射，被注视对象使用显著性阈值 0.225。训练和验证都跳过开头 30 帧，每个窗口 16 帧，起点步长 8，首个末帧编号为 46。
- [权重平均](../experiments/averaging.py)对浮点参数做算术平均，缓冲区沿用选中首轮。`avg3` 对应索引 2、3、4，`avg5` 对应 0 至 4。原 PG w0.05 归档缺少第 2 轮权重，报告只用它的 avg3。新脚本保留全部轮次，也会额外生成该组 avg5。
- [车辆状态先验](../experiments/priors.py)仅使用 29 段训练录制。每个输入窗口按 16 帧的平均方向盘转角和速度划入 15 组。注视标签覆盖输入的 16 帧及其后最多 16 帧，未来注视点只用于监督或评分。`hard12` 在第 12 组用先验替代 B，`soft12` 在该组融合 15% 先验，`softAll` 对所有组同样融合。车辆状态是额外输入。

## 6. 分步运行与输出

以下是单独运行各阶段的例子。需要平均的模型应先完成训练。训练目录已有结果时，加 `--resume` 复用完整轮次，或为不同实验指定新工作目录。

```bash
python -m experiments prepare "$EXT" --download
python -m experiments check "$EXT"
python -m experiments train "$EXT" --run objseg
python -m experiments train "$EXT" --run pg
python -m experiments train "$EXT" --run pg_w0
python -m experiments average "$EXT" --run pg
python -m experiments average "$EXT" --run pg_w0
python -m experiments report "$EXT" --new-only

python -m experiments prior "$EXT"
python -m experiments export-ab "$EXT" --ab-runs "$AB"
python -m experiments baselines "$EXT"
python -m experiments report "$EXT"
python -m experiments benchmark "$EXT"
```

| 相对 `$EXT` 的路径 | 内容 |
|---|---|
| `compact/{train,val}/` | 缩放 RGB、显著图、训练用的两类掩码、标注和处理参数 |
| `results/train_objseg/`、`results/train_b_pg/`、`results/train_b_pg_w0/` | 运行配置、5 份模型检查点、最近一次优化器状态、`epochs.csv`、两组逐片段输出、案例图和汇总 |
| `results/train_b_pg*/soup_*` | 权重平均后的逐片段结果和 `soup_summary.json` |
| `weights/`、`priors/`、`results/zero_retrain/` | A/B 导出权重、训练集拟合的先验、A/B 及其控制方法的评估结果 |
| `report/` | `per_recording.csv`、`metrics.csv`、`delta_vs_reference.csv` |
| `results/gpu_shared_benchmark.json` | 同一组 B 权重下的原解码器和共享解码器对照 |

[GPU 基准](../experiments/gpu_shared_benchmark.py)用合成输入比较 B 的原始解码方式与共享一次解码的数值误差、推理延迟和训练步显存。该测试不计视频 I/O，不计入 PG 的训练。批量大小 4 的训练测试可能触发显存不足。可用 `--weights "$AB/repro_B/model_ep_4.pt"` 直接指定权重。

## 7. 复现范围

[原清单](../results/subset_manifest.json)固定数据集版本 `9c25c0e33f259ffb247829b290d289f63bf48c17`，包含 train29（6,066 个片段）与 main5（6,138 个片段）。[额外清单](../experiments/extra6.csv)给出 extra6 的 6 段录制（2,508 个片段）。两个验证集共 8,646 个不同片段。extra6 的驾驶员均未参与子集训练，但其中 2 人也出现在 main5。

原来的串行缓存脚本写 JPEG Q98，并行训练缓存脚本写 Q96。由于缺少逐段日志，这里默认训练 Q96、验证 Q98，作为明确可重建的配置。用 `--train-quality 98 --val-quality 98` 可检查另一种配置。切换质量时使用新的工作目录。显著图与分割标签使用无损 PNG。编码器、设备、AMP 和随机训练会使重新训练的结果有差异。`report --exact` 适合核对原始逐片段归档，常规复现请保留差值表。

仓库公开训练代码、按轮记录、按录制指标和汇报表。数据集视频、个体逐帧标注、访问凭据和大体积训练权重不随仓库分发。
