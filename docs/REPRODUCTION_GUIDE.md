# DriverGaze360 小规模消融复现指南

本文档记录在受控约 10% 完整录制子集上复现原论文 Table 6 中 `Attention`（A 组）与 `+ AttObjSeg.`（B 组）两组对照实验的完整流程。

| 组别 | 预测任务 | 分割损失权重 (`--w-ss`) | 总参数量 |
|---|---|---:|---:|
| A (`Attention`) | 全景注意力图 | 0 | 55,276,791 (210.86 MB) |
| B (`+ AttObjSeg.`) | 全景注意力图 + 7 类被注视对象分割 | 1 | 55,571,934 (211.99 MB) |

两组均使用 Kinetics-400 预训练的 Video Swin-S 主干、16 帧 × 224 × 1120 全景输入、帧步长 1、窗口重叠 8 帧（有效滑窗步长 8 帧）、AdamW（`lr=1e-4`）、混合精度（AMP）与固定随机种子 `123`，各训练 5 轮并在同一份验证集配对评估第 5 轮权重（`model_ep_4.pt`）。

---

## 1. 环境准备

在配备 NVIDIA GPU 的 Linux 环境中执行（建议预留 150–200 GB 磁盘空间存放约 35.67 GB 压缩媒体及解包后的逐帧图像），确认系统已安装 `ffmpeg`、`tar`、`flock` 及 Python 3.12：

```bash
nvidia-smi
command -v ffmpeg tar flock

export DG_WORK=/data/drivergaze360-repro
mkdir -p "$DG_WORK"

# 使用 uv 或 conda/pip 安装依赖（实际训练环境快照见 results/environment.txt）
uv venv --python 3.12 "$DG_WORK/venv"
source "$DG_WORK/venv/bin/activate"
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install -r pyproject.toml 'huggingface_hub>=0.34,<2'
```

检查 CUDA 是否可用：

```bash
python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))'
```

---

## 2. 数据子集抽样与对齐

在 Hugging Face 登录并同意 [dfki-av/drivergaze360](https://huggingface.co/datasets/dfki-av/drivergaze360) 数据集使用条款，随后执行登录与数据准备：

```bash
hf auth login
python scripts/prepare_repro_subset.py plan "$DG_WORK"
python scripts/prepare_repro_subset.py fetch "$DG_WORK"
python scripts/prepare_repro_subset.py check "$DG_WORK"
```

说明：
- 若希望严格复用本次实验的 29 段训练录制与 5 段验证录制，可直接将 `results/subset_manifest.json` 复制到 `$DG_WORK/subset_manifest.json` 后运行 `fetch` 与 `check`；
- `plan` 保留官方按地图划分的 `train` / `val`，仅在各划分内部使用种子 `123` 派生序列打乱完整录制，截取累计滑窗片段数最接近 10% 的前缀；
- `fetch` 与 `scripts/align_repro_frames.py` 按 `sim_gaze_df.csv` 的 `Frame` 列对齐帧序列，剥离无标注尾帧，并校验帧号连续性。

---

## 3. 单卡训练（A / B 两组）

默认命令以 `batch size = 4` 先运行 B 组再运行 A 组（每组固定 5 轮）：

```bash
bash scripts/run_repro.sh "$DG_WORK"
```

在单卡 32 GB 显存（如 RTX 5090）环境下，B 组在 `batch size = 4` 时会触发显存不足（OOM），因此本次实验将两组统一调整为 `BATCH_SIZE=2` 并在同一子集清单下独立重跑：

```bash
BATCH_SIZE=2 bash scripts/run_repro.sh "$DG_WORK"
```

运行产物位于 `$DG_WORK/runs/batch-2/`：
- `subset.sha256`：`subset_manifest.json` 的 SHA-256 指纹；
- `A.log`、`B.log`：两组完整训练与逐轮验证日志；
- `repro_A/model_ep_{0..4}.pt`、`repro_B/model_ep_{0..4}.pt`：各轮次权重（本仓库未提交大体积 `.pt` 权重文件）。

---

## 4. 第 5 轮配对评估与结果核验

使用预定义的第 5 轮权重（`model_ep_4.pt`）在全部 6,138 个验证片段上执行逐一配对评估：

```bash
python -m scripts.compare_repro "$DG_WORK" --training-batch-size 2
```

输出位于 `$DG_WORK/runs/batch-2/comparison/`，包括 `summary.md`、`per_clip.csv`、固定间隔对照图 `case-01.png`–`case-05.png` 及极端差值样本 `worst-kld.png`。

对于本仓库已归档的实验结果，无需 GPU 或原始数据集，直接运行以下命令即可完成 SHA-256 校验、6,138 片段复算并重绘统计图：

```bash
python scripts/verify_results.py
python scripts/plot_figures.py
```
