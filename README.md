# 电芯寿命早期预测 · 方法验证（开题补充材料）

> 2026 AI先锋未来人才大赛 · 海辰储能命题《AI驱动的电芯寿命预测引擎》
> 队伍：电芯算命局

## 我们验证了什么

命题的核心矛盾是**用有限的短期数据外推超长生命周期**。在正式开题前，我们用公开数据集完成了方法论的可行性验证：

**仅使用电芯前 100 圈循环数据，预测其全寿命（循环寿命），留一法盲测误差 MAPE ≈ 13.5%。**

| 模型 | 特征 | MAPE | RMSE |
|---|---|---|---|
| 单特征线性模型 | ΔQ₁₀₀₋₁₀(V) 方差 | 18.0% | 169 圈 |
| ElasticNet 全特征模型 | 11 个早期循环特征 | **13.5%** | 130 圈 |

- 数据：MIT/Stanford/Toyota Research Institute 公开数据集（Severson et al., *Nature Energy*, 2019），84 颗 A123 磷酸铁锂 18650 电芯（batch1+batch2，剔除官方标注的问题电芯与跨批次延续实验），循环寿命跨度 148–1227 圈
- 评估：留一法（Leave-One-Out）——每颗电芯被预测时，模型从未见过它的任何数据
- 与磷酸铁锂储能场景同化学体系，方法可迁移

## 结果图

| 文件 | 说明 |
|---|---|
| `pred_vs_true.png` | 预测 vs 真实循环寿命散点图（双模型对比，±15% 误差带） |
| `fade_curves.png` | 84 颗电芯容量衰减曲线族——前 100 圈曲线几乎重叠，寿命却相差数倍，直观展示早期特征预测的价值 |
| `predictions.csv` | 每颗电芯的预测明细 |

## 复现步骤

```bash
pip install -r requirements.txt
# 数据下载（约5GB）: https://data.matr.io/1/ → batch 2017-05-12 与 2017-06-30 的 .mat
python extract_features.py data/batch1_2017-05-12.mat features_b1.csv
python extract_features.py data/batch2_2017-06-30.mat features_b2.csv
python train_model.py features_b1.csv features_b2.csv
python plot_fade.py features_b1_curves.csv features_b2_curves.csv
```

## 特征说明（全部只用前 100 圈）

| 特征 | 物理含义 |
|---|---|
| `var_dQ` | log₁₀ var(ΔQ₁₀₀₋₁₀(V))，第100圈与第10圈放电电压-容量曲线之差的方差，衰减模式的最强早期指纹 |
| `min_dQ` | ΔQ 曲线最小值 |
| `slope_2_100` / `intercept_2_100` | 容量衰减曲线 2–100 圈线性拟合斜率/截距 |
| `qd_2` / `qd_max_diff` | 初始放电容量 / 前100圈容量爬升幅度 |
| `avg_chargetime_5` | 前5圈平均充电时长 |
| `ir_2` / `min_ir_2_100` / `ir_diff_100_2` | 内阻初值 / 最小值 / 漂移量 |
| `t_integral` | 前100圈平均温度累计 |

## 下一步（正式参赛方案的方向）

1. **机理+数据融合**：以经验衰减方程为物理先验，ML 学习残差，保证 15–25 年尺度外推不发散
2. **储能工况域适配**：浅充浅放、温度多变的碎片化工况下的特征重建与迁移学习
3. **贝叶斯动态修正**：电站运行数据持续到达时在线校正衰减轨迹，输出带置信区间的 SOH 预测
4. **飞书AI落地**：预测看板（多维表格AI）+ 异常电芯周报（Aily）构成"预测—预警—决策"闭环

## 数据与引用

- 数据集：[data.matr.io](https://data.matr.io/1/)（CC BY 4.0）
- Severson, K.A., Attia, P.M., et al. *Data-driven prediction of battery cycle life before capacity degradation.* Nature Energy 4, 383–391 (2019).
