# DriverGaze360 复现与改进

**MACHINE LEARNING 2609 · Team 404notfound**

郑子俊、孙致远、陈则霖

**[下载英文汇报 PPT（18 页，含演讲者备注）](https://github.com/sushi132412312/DriverGaze360/raw/refs/heads/main/docs/slides/DriverGaze360_Core_Ablations_and_Improvements_EN.pptx)** · [查看文件](docs/slides/DriverGaze360_Core_Ablations_and_Improvements_EN.pptx) · [最终指标 CSV](results/final/metrics.csv) · [首轮 A/B 归档](docs/ARCHIVED_AB.md) · [复现指南](docs/REPRODUCTION_GUIDE.md)

我们在约 10% 的训练子集上复现了 CVPR 2026 论文 *DriverGaze360* 的 Table 6，比较三种监督方式。**预测被注视对象的 B 组在两个验证集上均优于全对象分割组 ObjSeg。** 与仅预测注意力的 A 组相比，B 在主验证集上改善了 KLD 和 CC，在补充验证集上改善了四项指标。

## 最终汇报结果

A 只预测注意力图。ObjSeg 增加全对象分割监督，B 只对被注视对象增加分割监督。三组均取第 5 轮权重，按片段等权计算均值。KLD 越低越好，其他三项越高越好。

| 验证集 | 模型 | KLD ↓ | CC ↑ | SIM ↑ | NSS ↑ |
|---|---|---:|---:|---:|---:|
| main5 | A | 2.0136 | 0.5522 | **0.4524** | **5.3958** |
| main5 | ObjSeg | 2.2770 | 0.5221 | 0.4335 | 4.9529 |
| main5 | B | **1.6828** | **0.5628** | 0.4419 | 5.2107 |
| extra6 | A | 1.3783 | 0.6730 | 0.5556 | 6.8942 |
| extra6 | ObjSeg | 1.5134 | 0.6693 | 0.5504 | 6.7651 |
| extra6 | B | **1.1694** | **0.6956** | **0.5626** | **7.0256** |

训练使用 29 段完整录制（6,066 个片段）、单张 RTX 5090、随机种子 123 和 5 轮训练。main5 有 5 段录制、6,138 个片段，最长两段占 85.17%。extra6 有 6 段录制、2,508 个片段，6 名驾驶员都未出现在训练子集中，其中 2 人也出现在 main5。两组合计 8,646 个不同片段。extra6 曾用于车辆状态实验，不能视为完全独立的盲测集。

### 改进实验

| PPT 页码 | 比较 | 主要结果 |
|---|---|---|
| 7 | 两个任务头共用一次解码 | RTX 5090 上，B 的 FP16 整网推理延迟下降 3.23%–3.47%。不计视频读取和解码时间。 |
| 8–9 | B 的 5 轮权重平均与第 5 轮单独权重 | 11 段录制的 KLD 均下降。按片段计算，main5 下降 12.47%，extra6 下降 11.68%，但 extra6 的 SIM 和 NSS 也下降。 |
| 10–12 | PG 固定平均最后 3 轮权重，NSS 损失权重从 0 调至 0.05 | 两个验证集的 NSS 分别提高 10.19% 和 10.31%，KLD 降低，CC 和 SIM 下降。 |
| 13 | 用 85% 的视觉预测融合 15% 的车辆状态先验 | 两个验证集的 KLD 均降低。该方法需要额外车辆状态输入，应与纯 RGB 方案分开比较。 |

[最终指标表](results/final/metrics.csv)列出汇报所涉及的主要方法。A 和 B 的 `ep4` 从 0 计数，ObjSeg 的 `ep5` 从 1 计数，均指训练第 5 轮。`avg3` 和 `avg5` 分别表示平均最后 3 轮和全部 5 轮的模型参数。`PG_w005` 的 NSS 损失权重为 0.05。

## 为什么首轮归档与 PPT 的数值不同？

两次评估使用相同的 A、B 权重和相同的 6,138 个 main5 片段。最终汇报改用紧凑缓存重评，统计时应在同一行内比较 A 和 B。PPT 第 4、9、15 页给出了校准与阈值变化。

| 评估版本 | A 的 KLD | B 的 KLD | KLD > 5 的片段数（A → B） | 可查材料 |
|---|---:|---:|---:|---|
| 首轮归档 | 2.0047 | 1.6752 | 669 → 391 | [逐片段结果](results/batch-2/comparison/per_clip.csv) · [图表与案例](docs/ARCHIVED_AB.md) |
| 最终汇报 | 2.0136 | 1.6828 | 693 → 386 | [汇总指标](results/final/metrics.csv) · [英文 PPT](docs/slides/DriverGaze360_Core_Ablations_and_Improvements_EN.pptx) |

B 组有 21 个片段从阈值以上降到阈值以内，另有 16 个片段跨到阈值以上。因此高误差片段总数净减少 5 个。

## 如何验证

仓库提供首轮 A/B 的训练、评估代码和归档数据。最终阶段提供汇报和汇总指标。新增的 ObjSeg、PG、权重平均与车辆先验实验没有随仓库提供完整训练和评估流程。原始视频和模型权重也未上传。

在仓库根目录使用 Python 3.12 执行下面的只读检查，无需 GPU、外部数据或第三方库。

```bash
python scripts/verify_results.py --check
```

脚本校验[子集清单](results/subset_manifest.json)的 SHA-256，从[两组训练日志](results/batch-2/)和配对结果复算 10 条轮次记录、6,138 个片段、5 段录制，并与[五张归档表](results/tables/)逐一对照。检查范围限于首轮 A/B。

如需重建表格、绘图或从头训练，请参阅[复现指南](docs/REPRODUCTION_GUIDE.md)。训练入口为 [run_repro.sh](scripts/run_repro.sh)，配对评估入口为 [compare_repro.py](scripts/compare_repro.py)。两者默认采用归档实验的批量大小 2。

## 来源与许可

模型与基础训练框架修改自 [dfki-av/drivergaze360](https://github.com/dfki-av/drivergaze360)。仓库 [LICENSE](LICENSE) 标注为 **CC BY-NC-SA 4.0**。数据集与访问条件见 [Hugging Face 数据集页面](https://huggingface.co/datasets/dfki-av/drivergaze360)。

<details>
<summary>原论文引用（BibTeX）</summary>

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

</details>
