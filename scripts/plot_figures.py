"""Generate publication-ready plots from `results/tables/*.csv`."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

TEAL = "#0F5C5C"
BLUE = "#2563A6"
ORANGE = "#C95C16"
MUTED = "#5B6572"


def read_table(name: str) -> list[dict]:
    with (TABLES_DIR / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    epochs = read_table("02_epochs.csv")
    ep_a = [r for r in epochs if r["group"] == "A"]
    ep_b = [r for r in epochs if r["group"] == "B"]
    xs = [1, 2, 3, 4, 5]

    recs = sorted(
        [r for r in read_table("03_recordings.csv") if r["recording"] != "all_clips"],
        key=lambda r: int(r["n"]),
    )
    final = {r["metric"]: r for r in read_table("04_final.csv")}

    # 1. Validation KLD & SIM across epochs
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=220)
    for ax, key, title, ylim in [
        (axes[0], "kld", "验证集 KLD ↓（越低越好）", (1.38, 2.18)),
        (axes[1], "sim", "验证集 SIM ↑（越高越好）", (0.395, 0.468)),
    ]:
        ya = [float(r[key]) for r in ep_a]
        yb = [float(r[key]) for r in ep_b]
        ax.plot(xs, ya, "-o", color=BLUE, lw=2.4, ms=7.5, label="A 仅注意力")
        ax.plot(xs, yb, "-s", color=ORANGE, lw=2.4, ms=7.5, label="B 联合监督")
        for idx in (0, 4):
            va_off = 0.032 if key == "kld" else (0.004 if idx == 4 else -0.006)
            vb_off = -0.048 if key == "kld" else (-0.006 if idx == 4 else 0.004)
            ax.annotate(f"{ya[idx]:.4f}", (xs[idx], ya[idx] + va_off), color=BLUE, fontsize=10, fontweight="bold", ha="center")
            ax.annotate(f"{yb[idx]:.4f}", (xs[idx], yb[idx] + vb_off), color=ORANGE, fontsize=10, fontweight="bold", ha="center")
        ax.set_title(title, fontsize=13, fontweight="bold", color=TEAL, pad=10)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"第{i}轮" for i in xs], fontsize=11)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=10.5, loc="upper left")
    fig.suptitle("DriverGaze360 复现：五轮验证指标核心变化曲线（02_epochs.csv）", fontsize=14, fontweight="bold", color=TEAL)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig01_epochs_kld_sim.png", dpi=220)
    plt.close(fig)

    # 2. Full 2x3 trajectory (train/val losses + 4 saliency metrics)
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.2), dpi=220)
    panels = [
        ("train_loss", "训练损失 Train Loss（任务项不同，勿横比）"),
        ("val_loss", "验证损失 Val Loss（任务项不同，勿横比）"),
        ("kld", "验证 KLD ↓（越低越好）"),
        ("cc", "验证 CC ↑（越高越好）"),
        ("sim", "验证 SIM ↑（越高越好）"),
        ("nss", "验证 NSS ↑（越高越好）"),
    ]
    for ax, (key, title) in zip(axes.flat, panels):
        ya = [float(r[key]) for r in ep_a]
        yb = [float(r[key]) for r in ep_b]
        ax.plot(xs, ya, "-o", color=BLUE, lw=2.2, ms=6.5, label="A 仅注意力")
        ax.plot(xs, yb, "-s", color=ORANGE, lw=2.2, ms=6.5, label="B 联合监督")
        ax.set_title(title, fontsize=11.5, fontweight="bold", color=TEAL)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"E{i}" for i in xs], fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=10)
    fig.suptitle("五轮训练/验证损失与四项注意力指标完整轨迹（02_epochs.csv）", fontsize=14, fontweight="bold", color=TEAL)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig02_epochs_all_metrics.png", dpi=220)
    plt.close(fig)

    # 3. Recording-level mean Delta KLD
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=220)
    labels = [f"{r['recording']}\n(n={int(r['n']):,}, {float(r['share_pct']):.1f}%)" for r in recs]
    vals = [float(r["delta_kld"]) for r in recs]
    colors = ["#E8A87C" if int(r["n"]) == 14 else ORANGE for r in recs]
    bars = ax.barh(labels, vals, color=colors, height=0.58)
    ax.axvline(0, color="#334155", lw=1.2)
    ax.set_xlim(-0.54, 0.04)
    ax.yaxis.tick_right()
    for bar, v in zip(bars, vals):
        ax.text(v - 0.012, bar.get_y() + bar.get_height() / 2, f"{v:+.4f}", va="center", ha="right", fontsize=11, fontweight="bold", color="#1F2937")
    ax.set_title("5 段验证录制平均 ΔKLD (B − A)（向左表示 B 降低更多；浅色条仅 14 片段）", fontsize=12.5, fontweight="bold", color=TEAL, pad=10)
    ax.set_xlabel("平均 ΔKLD（B − A）", fontsize=11, color=MUTED)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig03_recordings_delta_kld.png", dpi=220)
    plt.close(fig)

    # 4. Epoch 5 relative change direction
    fig, ax = plt.subplots(figsize=(9.2, 4.3), dpi=220)
    m_labels = ["NSS ↑", "SIM ↑", "CC ↑", "KLD ↓"]
    improve_pcts = [
        float(final["NSS"]["relative_pct"]),
        float(final["SIM"]["relative_pct"]),
        float(final["CC"]["relative_pct"]),
        -float(final["KLD"]["relative_pct"]),
    ]
    bar_cols = [BLUE if v < 0 else ORANGE for v in improve_pcts]
    bars = ax.barh(m_labels, improve_pcts, color=bar_cols, height=0.52)
    ax.axvline(0, color="#334155", lw=1.2)
    ax.set_xlim(-14.5, 25.0)
    for bar, m, v in zip(bars, m_labels, improve_pcts):
        if m == "KLD ↓":
            raw_txt = f"B 降 {v:.2f}%（B 优）"
        elif v > 0:
            raw_txt = f"B 升 +{v:.2f}%（B 优）"
        else:
            raw_txt = f"B 降 {abs(v):.2f}%（A 优）"
        if v >= 0:
            ax.text(v + 0.5, bar.get_y() + bar.get_height() / 2, raw_txt, va="center", ha="left", fontsize=11, fontweight="bold", color=ORANGE)
        else:
            ax.text(v - 0.5, bar.get_y() + bar.get_height() / 2, raw_txt, va="center", ha="right", fontsize=11, fontweight="bold", color=BLUE)
    ax.set_title("第 5 轮四项指标相对改善方向（向右 = 与论文表 6 一致；向左 = 相反）", fontsize=12.5, fontweight="bold", color=TEAL, pad=10)
    ax.set_xlabel("相对 A 组改善方向与幅度（%）", fontsize=11, color=MUTED)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig04_final_direction.png", dpi=220)
    plt.close(fig)

    # 5. Reproduction workflow overview
    fig, ax = plt.subplots(figsize=(12.5, 4.2), dpi=220)
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    def draw_box(x, y, w, h, txt, fc, ec, tc="#1F2937", ls="-", fs=10):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12", facecolor=fc, edgecolor=ec, linewidth=1.6, linestyle=ls)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc)

    def draw_arr(x1, y1, x2, y2, col=TEAL, ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.4", color=col, lw=1.6, ls=ls))

    draw_box(0.2, 1.85, 1.9, 1.15, "官方地图划分\n完整录制 ~10%\n29 训练 / 5 验证段", "#F5FAFA", TEAL)
    draw_arr(2.16, 2.42, 2.58, 2.42)
    draw_box(2.64, 1.85, 1.95, 1.15, "16 帧全景 RGB\n步长 8 帧（重叠 8）\n种子 123 锁定清单", "#F5FAFA", TEAL)

    draw_arr(4.65, 2.65, 5.20, 3.15, BLUE)
    draw_box(5.26, 2.75, 2.45, 0.95, "A 组 · 仅注意力\nVideo Swin-S + Sal Head\nw_ss=0 · 独立训练 5 轮", "#EAF2FA", BLUE, BLUE)

    draw_arr(4.65, 2.18, 5.20, 1.72, ORANGE)
    draw_box(5.26, 1.25, 2.45, 1.00, "B 组 · 联合监督\n+ 被注视对象分割头\nw_ss=1 · 独立训练 5 轮", "#FDF1E8", ORANGE, ORANGE)

    draw_box(2.64, 0.25, 2.45, 0.85, "末帧显著图 ∩ 实例掩码\n构造 7 类被注视对象标签", "#FFF7F0", ORANGE, ORANGE, ls="--", fs=9.5)
    draw_arr(5.15, 0.68, 6.45, 1.18, ORANGE, ls="--")

    draw_arr(7.78, 3.22, 8.38, 2.68, BLUE)
    draw_arr(7.78, 1.75, 8.38, 2.25, ORANGE)
    draw_box(8.44, 1.85, 1.90, 1.15, "固定第 5 轮权重\n6,138 验证片段\n逐一配对计算 B − A", "#FFFFFF", TEAL, TEAL)

    draw_arr(10.40, 2.42, 10.75, 2.42)
    draw_box(10.81, 1.85, 1.50, 1.15, "多层级复核\n逐轮曲线\n录制等权\n真实案例", TEAL, TEAL, "#FFFFFF", fs=9.5)

    ax.text(6.25, 3.95, "DriverGaze360 表 6 消融实验整体复现流程", ha="center", va="center", fontsize=14, fontweight="bold", color=TEAL)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig05_pipeline_overview.png", dpi=220)
    plt.close(fig)
    print(f"Saved 5 figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
