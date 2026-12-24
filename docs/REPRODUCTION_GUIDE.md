# 首轮 A/B 实验复现指南

[项目首页](../README.md) · [首轮结果与案例](ARCHIVED_AB.md) · [英文汇报](slides/DriverGaze360_Core_Ablations_and_Improvements_EN.pptx)

以下命令从仓库根目录执行。**本指南对应原始缓存的 A/B 实验。** 最终汇报还包含紧凑缓存重评、ObjSeg、PG 和第二个验证集。请按[扩展实验指南](EXTENDED_EXPERIMENTS.md)重建[最终汇总表](../results/final/metrics.csv)。复现全表时请保留本页训练生成的十个检查点。

## 1. 离线检查已归档结果

使用 Python 3.12 即可，无需 CUDA、数据集或第三方库。只读检查不会覆盖已有 CSV。

```bash
python scripts/verify_results.py --check
```

预期输出包括 `Checked 5 summary tables`、`10 epoch rows, 6138 paired clips, 5 recordings` 和 `B lower KLD: 3402/6138`。脚本比对数据清单指纹、验证片段编号、逐片段差值、第五轮日志和五张归档表。

若需要重新生成文件，可运行下面的命令。第一条会重写 [results/tables](../results/tables/)，第三条会重绘 [results/figures](../results/figures/)。绘图需要 Matplotlib 和支持中文的字体，例如微软雅黑或 Noto Sans CJK SC。

```bash
python scripts/verify_results.py
python -m pip install "matplotlib>=3.10.6"
python scripts/plot_figures.py
```

## 2. 从头训练所需环境

| 组别 | 预测任务 | 分割损失权重 (`--w-ss`) | 总参数量 |
|---|---|---:|---:|
| A (`Attention`) | 全景注意力图 | 0 | 55,276,791 (210.86 MB) |
| B (`+ AttObjSeg.`) | 全景注意力图 + 7 类被注视对象分割 | 1 | 55,571,934 (211.99 MB) |

两组均使用 Kinetics-400 预训练的 Video Swin-S 主干、16 帧 × 224 × 1120 全景输入、帧步长 1、窗口重叠 8 帧（有效滑窗步长 8 帧）、AdamW（`lr=1e-4`）、混合精度（AMP）与固定随机种子 `123`，各训练 5 轮并在同一份验证集配对评估第 5 轮权重（`model_ep_4.pt`）。

以下步骤使用 Linux、NVIDIA GPU、Python 3.12、uv、FFmpeg、GNU tar 与 flock。建议预留 150–200 GB 磁盘空间。压缩媒体约占 35.67 GB，解包后的逐帧图像和训练权重会额外占用空间。选择一个新的、可写的工作目录。

```bash
nvidia-smi
command -v ffmpeg tar flock uv
export DG_WORK="$HOME/drivergaze360-repro"
mkdir -p "$DG_WORK"
uv venv --python 3.12 "$DG_WORK/venv"
source "$DG_WORK/venv/bin/activate"

uv pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r pyproject.toml "numpy==1.26.4" "opencv-python==4.11.0.86" "huggingface_hub==0.36.2"
python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))'
```

上述版本对应[训练机环境快照](../results/environment.txt)中的主要依赖。快照记录了整台训练机的包，其他传递依赖可能随安装时间变化。

## 3. 复用原始数据子集

先取得 [Hugging Face 数据集](https://huggingface.co/datasets/dfki-av/drivergaze360)的访问权限。复现归档时直接复制锁定的[子集清单](../results/subset_manifest.json)，保留版本 `9c25c0e33f259ffb247829b290d289f63bf48c17` 和 29 段训练、5 段验证录制。请勿用编辑器重新保存清单，换行符改变也会改变 SHA-256。

```bash
hf auth login
cp -n results/subset_manifest.json "$DG_WORK/subset_manifest.json"
cmp results/subset_manifest.json "$DG_WORK/subset_manifest.json" && \
  python scripts/prepare_repro_subset.py fetch "$DG_WORK"
python scripts/prepare_repro_subset.py check "$DG_WORK"
```

若 `cmp` 报告差异，说明工作目录里已有另一份清单。请为这次实验选用新的工作目录。`fetch` 会按清单下载、解包，按 `sim_gaze_df.csv` 的 `Frame` 列对齐视频帧，并将无标注尾帧移到工作目录的 `unannotated/`。

如需研究重新抽样，在另一个空目录运行 `python scripts/prepare_repro_subset.py plan 新目录`。没有既存清单时，`plan` 会查询数据集当时的最新版本，在官方地图划分内按种子 123 打乱整段录制，选择累计片段数最接近 10% 的前缀。数据集版本变化可能改变样本。

## 4. 单卡训练

```bash
bash scripts/run_repro.sh "$DG_WORK"
```

默认先训练 B 再训练 A，两组均使用 `BATCH_SIZE=2`。本次 RTX 5090 上，B 使用批量大小 4 时显存不足。若修改批量大小，评估时也要用相同的 `--training-batch-size`。已完成的组会跳过，中断后可用相同命令从最近的完整轮次继续。

运行产物位于 `$DG_WORK/runs/batch-2/`：
- `subset.sha256`：`subset_manifest.json` 的 SHA-256 指纹；
- `A.log`、`B.log`：两组完整训练与逐轮验证日志；
- `repro_A/model_ep_{0..4}.pt`、`repro_B/model_ep_{0..4}.pt`：各轮次权重（本仓库未提交大体积 `.pt` 权重文件）。

## 5. 第 5 轮配对评估

使用预定义的第 5 轮权重（`model_ep_4.pt`）在全部 6,138 个验证片段上执行逐一配对评估：

```bash
python -m scripts.compare_repro "$DG_WORK" --training-batch-size 2
```

输出位于 `$DG_WORK/runs/batch-2/comparison/`，包括 `summary.md`、`per_clip.csv`、固定间隔对照图 `case-01.png`–`case-05.png` 及极端差值样本 `worst-kld.png`。

与[首轮汇总](../results/batch-2/comparison/summary.md)对照。首轮 A 和 B 的平均 KLD 分别为 2.0047 和 1.6752。重新训练受运行环境和数值误差影响，实际得分可能有小幅差异。离线校验默认读取仓库的 `results/`，不会改写工作目录里的新训练结果。
