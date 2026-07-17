# -*- coding: utf-8 -*-
"""
电芯寿命预测回测: 仅用前 100 圈特征预测全寿命 (循环寿命), 留出法评估。

模型: ElasticNet (log10 寿命空间) —— 复现 Severson et al. 2019 方法论
输出: 预测 vs 真实散点图 + 容量衰减曲线族 + 误差指标
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import ElasticNetCV, LinearRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

paths = sys.argv[1:] or ["features.csv"]
df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
df = df.dropna()
print(f"有效电芯: {len(df)} 颗, 寿命范围 {df.cycle_life.min():.0f} ~ {df.cycle_life.max():.0f} 圈")

FEATS_FULL = ["var_dQ", "min_dQ", "slope_2_100", "intercept_2_100", "qd_2",
              "qd_max_diff", "avg_chargetime_5", "ir_2", "min_ir_2_100",
              "ir_diff_100_2", "t_integral"]
X_full = df[FEATS_FULL].values
X_var = df[["var_dQ"]].values
y = np.log10(df["cycle_life"].values)

def loo_eval(X, y, model_ctor):
    """留一法回测: 每次留出1颗电芯做盲测, 其余训练"""
    preds = np.zeros_like(y)
    scaler = StandardScaler()
    for tr, te in LeaveOneOut().split(X):
        Xs = scaler.fit_transform(X[tr])
        m = model_ctor().fit(Xs, y[tr])
        preds[te] = m.predict(scaler.transform(X[te]))
    return preds

results = {}
results["单特征模型 (方差特征)"] = loo_eval(X_var, y, LinearRegression)
results["全特征模型 (ElasticNet)"] = loo_eval(
    X_full, y, lambda: ElasticNetCV(l1_ratio=[.1, .5, .9, 1], cv=5, max_iter=50000))

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, (name, pred_log) in zip(axes, results.items()):
    true_cl = 10 ** y
    pred_cl = 10 ** pred_log
    mape = np.mean(np.abs(pred_cl - true_cl) / true_cl) * 100
    rmse = np.sqrt(np.mean((pred_cl - true_cl) ** 2))
    print(f"{name}: MAPE={mape:.1f}%  RMSE={rmse:.0f} 圈")
    ax.scatter(true_cl, pred_cl, s=48, alpha=0.75, edgecolors="k", linewidths=.5,
               c=true_cl, cmap="viridis")
    lim = [true_cl.min() * 0.8, true_cl.max() * 1.2]
    ax.plot(lim, lim, "k--", lw=1, label="理想预测线 y=x")
    ax.fill_between(lim, [l * 0.85 for l in lim], [l * 1.15 for l in lim],
                    alpha=0.12, color="gray", label="±15% 误差带")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("真实循环寿命 (圈)")
    ax.set_ylabel("预测循环寿命 (圈)")
    ax.set_title(f"{name}\n留一法盲测  MAPE={mape:.1f}%  RMSE={rmse:.0f}圈")
    ax.legend(loc="upper left", fontsize=9)
fig.suptitle("仅用前100圈数据预测电芯全寿命 —— 公开数据集回测 (A123 磷酸铁锂电芯)", fontsize=13)
fig.tight_layout()
fig.savefig("pred_vs_true.png", dpi=200, bbox_inches="tight")
print("已保存 pred_vs_true.png")

# 保存预测明细
out = df[["cell", "policy", "cycle_life"]].copy()
for name, pred_log in results.items():
    out[name] = (10 ** pred_log).round(0)
out.to_csv("predictions.csv", index=False, encoding="utf-8-sig")
print("已保存 predictions.csv")
