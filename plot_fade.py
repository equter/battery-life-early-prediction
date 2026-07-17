# -*- coding: utf-8 -*-
"""容量衰减曲线族图: 每条曲线一颗电芯, 颜色映射循环寿命"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

frames = [pd.read_csv(p) for p in sys.argv[1:]] or [pd.read_csv("features_curves.csv")]
df = pd.concat(frames, ignore_index=True)
# 多批次合并时 cell 索引会重复, 用 (文件序号, cell) 区分
df["uid"] = sum(([i] * len(f) for i, f in enumerate(frames)), [])
df["uid"] = df["uid"].astype(str) + "-" + df["cell"].astype(str)

norm = mcolors.Normalize(vmin=df.cycle_life.min(), vmax=df.cycle_life.max())
cmap = cm.viridis

fig, ax = plt.subplots(figsize=(9, 6))
for uid, g in df.groupby("uid"):
    ax.plot(g.cycle, g.qd, lw=0.9, alpha=0.8, color=cmap(norm(g.cycle_life.iloc[0])))
ax.axhline(0.88, color="crimson", ls="--", lw=1.2)
ax.text(df.cycle.max() * 0.72, 0.885, "寿命终点 (80% 标称容量)", color="crimson", fontsize=9)
ax.axvline(100, color="gray", ls=":", lw=1.2)
ax.text(105, df.qd.max() * 0.999, "预测模型仅使用\n前100圈数据 →", fontsize=9, color="gray", va="top")
sm = cm.ScalarMappable(norm=norm, cmap=cmap)
fig.colorbar(sm, ax=ax, label="循环寿命 (圈)")
ax.set_xlabel("循环圈数")
ax.set_ylabel("放电容量 (Ah)")
n = df.uid.nunique()
ax.set_title(f"{n} 颗磷酸铁锂电芯容量衰减曲线族 (公开数据集)\n早期曲线几乎重叠, 但寿命相差数倍 —— 这正是早期特征预测的价值")
fig.tight_layout()
fig.savefig("fade_curves.png", dpi=200, bbox_inches="tight")
print(f"已保存 fade_curves.png ({n} 颗电芯)")
