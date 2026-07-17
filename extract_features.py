# -*- coding: utf-8 -*-
"""
从 Severson et al. (Nature Energy, 2019) 电芯循环数据 (.mat, HDF5 v7.3) 中提取早期循环特征。

数据: 124 颗 A123 磷酸铁锂 18650 电芯快充循环至 80% SOH (数据集分3批, 本脚本处理单批)
特征: 复现论文 "discharge model" 的核心特征 —— 仅使用前 100 圈数据
目标: 循环寿命 (cycle life, 容量衰减到 80% 标称容量的圈数)

用法: python extract_features.py data/batch2_2017-06-30.mat features.csv
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import h5py
import numpy as np
import pandas as pd

MAT_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/batch2_2017-06-30.mat"
OUT_CSV = sys.argv[2] if len(sys.argv) > 2 else "features.csv"

# batch2 中这5个索引是 batch1 实验的延续 (官方数据说明), 其 cycle_life 不完整, 剔除
BATCH2_CARRYOVER = {7, 8, 9, 15, 16}
# batch1 中官方标注的问题电芯 (未循环至80%容量或数据异常), 剔除
BATCH1_BAD = {8, 10, 12, 13, 22}
IS_BATCH2 = "2017-06-30" in MAT_PATH
IS_BATCH1 = "2017-05-12" in MAT_PATH

f = h5py.File(MAT_PATH, "r")
batch = f["batch"]
n_cells = batch["summary"].shape[0]
print(f"共 {n_cells} 颗电芯")

rows = []
curve_rows = []
for i in range(n_cells):
    if IS_BATCH2 and i in BATCH2_CARRYOVER:
        print(f"  cell {i}: batch1 延续实验, 跳过")
        continue
    if IS_BATCH1 and i in BATCH1_BAD:
        print(f"  cell {i}: 官方标注问题电芯, 跳过")
        continue
    try:
        cl = float(f[batch["cycle_life"][i, 0]][()].squeeze())
        policy = f[batch["policy_readable"][i, 0]][()].tobytes()[::2].decode()
        summ = f[batch["summary"][i, 0]]
        QD = np.hstack(summ["QDischarge"][0, :].tolist())   # 每圈放电容量
        IR = np.hstack(summ["IR"][0, :].tolist())           # 每圈内阻
        CT = np.hstack(summ["chargetime"][0, :].tolist())   # 每圈充电时长
        Tavg = np.hstack(summ["Tavg"][0, :].tolist())       # 每圈平均温度

        if np.isnan(cl) or len(QD) < 101:
            print(f"  cell {i}: 数据不足 (cycle_life={cl}, len={len(QD)}), 跳过")
            continue

        cycles = f[batch["cycles"][i, 0]]
        # Qdlin: 放电容量在电压轴上的线性插值 (1000 点), 取第 10 / 100 圈
        Qd_10 = f[cycles["Qdlin"][10, 0]][()].squeeze()
        Qd_100 = f[cycles["Qdlin"][100, 0]][()].squeeze()
        dQ = Qd_100 - Qd_10

        # --- 论文核心特征 (全部只用前 100 圈) ---
        var_dQ = np.log10(np.abs(np.var(dQ)))          # ΔQ100-10(V) 的方差 (最强单特征)
        min_dQ = np.log10(np.abs(np.min(dQ)))          # ΔQ 最小值
        # 容量衰减曲线 2~100 圈线性拟合
        cyc = np.arange(2, 101)
        slope, intercept = np.polyfit(cyc, QD[2:101], 1)
        qd_2 = QD[2]                                    # 第2圈放电容量
        qd_max_diff = np.max(QD[:101]) - qd_2           # 前100圈容量峰值-初值
        avg_ct_5 = np.mean(CT[1:6])                     # 前5圈平均充电时间
        ir_2 = IR[2]
        min_ir = np.min(IR[2:101][IR[2:101] > 0]) if np.any(IR[2:101] > 0) else np.nan
        ir_diff = IR[100] - IR[2]
        t_integral = np.sum(Tavg[2:101])                # 温度累计

        rows.append(dict(
            cell=i, policy=policy, cycle_life=cl,
            var_dQ=var_dQ, min_dQ=min_dQ,
            slope_2_100=slope, intercept_2_100=intercept,
            qd_2=qd_2, qd_max_diff=qd_max_diff,
            avg_chargetime_5=avg_ct_5,
            ir_2=ir_2, min_ir_2_100=min_ir, ir_diff_100_2=ir_diff,
            t_integral=t_integral,
        ))
        print(f"  cell {i}: cycle_life={cl:.0f}, policy={policy}")
        # 衰减曲线 (每5圈采样一点, 供绘图)
        for c in range(1, min(len(QD), int(cl)), 5):
            curve_rows.append(dict(cell=i, cycle=c, qd=QD[c], cycle_life=cl))
    except Exception as e:
        print(f"  cell {i}: 解析失败 ({e}), 跳过")

df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
pd.DataFrame(curve_rows).to_csv(OUT_CSV.replace(".csv", "_curves.csv"), index=False, encoding="utf-8-sig")
print(f"\n有效电芯 {len(df)} 颗, 特征已保存至 {OUT_CSV} (衰减曲线: {OUT_CSV.replace('.csv', '_curves.csv')})")
print(df[["cycle_life", "var_dQ"]].describe())
