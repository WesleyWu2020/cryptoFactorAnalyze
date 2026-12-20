# -*- coding: utf-8 -*-
"""按《因子挖掘与自动筛选防过拟合全指南》审计已有因子证据。

数据：reports/ 下 2024-01-01~2026-10-03 的分层稳定性、年度绩效、成本诊断。
判定维度（对应指南章节）：
  §4.2 分阶段一致性   -> 跨年 RankIC 符号翻转 / 2026 衰减比 / 正IC月占比
  §4.2 分位单调性     -> 分组排序系数跨年崩塌
  §4.2 换手与衰减     -> 成本诊断毛盈净亏 / 换手
  §4.1 显著性门槛     -> t-proxy = RankICIR*sqrt(N)，Harvey-Liu 动态门槛 t>=3
  §5.3 衰减比         -> OOS(2026)/IS(2024-25) 绩效留存
不重新跑回测，只做事后证据审计；无证据项标记 unknown。
"""
import pandas as pd
import numpy as np

pd.set_option("display.width", 250)

R = "reports/"
lay = pd.read_csv(R + "minute_factor_layering_stability_20240101_20261003.csv")
cost = pd.read_csv(R + "minute_factor_cost_diagnosis_20240101_20261003_summary.csv")
yr = pd.read_csv(R + "minute_factor_yearly_metrics_20240101_20261003.csv")

lay = lay[lay["analysis_status"] == "complete"]

# --- 逐年透视 ---
def pivot(col):
    return lay[lay["period"].isin(["2024", "2025", "2026"])].pivot_table(
        index="factor", columns="period", values=col, aggfunc="first")

ic = pivot("directional_rankic")
icir = pivot("directional_rankicir")
ndates = pivot("rankic_dates")
posm = pivot("positive_ic_months")
icm = pivot("ic_months")
rho = pivot("group_mean_order_rho")
net = pivot("net_return")

tstat = icir * np.sqrt(ndates)  # 年度 t 代理

factors = ic.index
rows = []
for f in factors:
    r = {"factor": f}
    flags = []
    # A. 跨年符号翻转（剔除数值过小）
    ics = ic.loc[f, ["2024", "2025", "2026"]].astype(float)
    sig = ics[ics.abs() > 0.005]
    if len(sig) >= 2 and (sig > 0).sum() > 0 and (sig < 0).sum() > 0:
        flags.append("IC符号跨年翻转")
    # B. 2026 衰减比（前两年均值 vs 2026）
    base = ics[["2024", "2025"]].mean()
    cur = ics["2026"]
    if base > 0.01 and pd.notna(cur):
        ret = cur / base
        r["ic_retention_26"] = ret
        if ret < 0.3:
            flags.append("2026 IC衰减>70%")
        elif ret < 0.6:
            flags.append("2026 IC衰减>40%")
    # C. 正IC月占比
    pm = (posm.loc[f] / icm.loc[f]).astype(float)
    r["pos_month_frac_min"] = pm.min()
    if pm.min() < 0.5:
        flags.append(f"某年正IC月占比{pm.min():.0%}")
    # D. 分层单调性崩塌
    rhos = rho.loc[f].astype(float)
    if rhos[["2024", "2025"]].mean() >= 0.6 and rhos["2026"] <= 0.2:
        flags.append("2026分层单调性崩塌")
    # E. 净收益年度崩塌
    nets = net.loc[f].astype(float)
    if nets[["2024", "2025"]].mean() > 0 and nets["2026"] < 0 and nets[["2024","2025"]].min() > 0:
        flags.append("前两年净盈2026转亏")
    # F. 显著性
    ts = tstat.loc[f].astype(float)
    r["t_min"] = ts.min()
    if ts.max() >= 3 and ts.min() < 3:
        flags.append("显著性不稳定(部分年份t<3)")
    elif ts.max() < 3:
        flags.append("全程t<3(证据不足)")
    r["ic_mean"] = ics.mean()
    r["net_mean"] = nets.mean()
    r["flags"] = "; ".join(flags)
    r["n_flags"] = len(flags)
    rows.append(r)

audit = pd.DataFrame(rows)

# --- 成本诊断合并 ---
c = cost.set_index("factor")
for col in ["gross_sharpe", "trading_net_sharpe", "gross_total_return",
            "trading_net_total_return", "gross_daily_turnover",
            "cost_failed_1p0", "slippage_decisive_1p0", "slippage_decisive_0p5",
            "net_positive_years", "gross_positive_years"]:
    if col in c.columns:
        audit[col] = audit["factor"].map(c[col])

mask_cost = audit["cost_failed_1p0"].fillna(False).astype(bool)
audit.loc[mask_cost, "flags"] = audit.loc[mask_cost, "flags"].apply(
    lambda s: s + "; 毛盈净亏(1p0成本下失效)" if s else "毛盈净亏(1p0成本下失效)")
audit.loc[mask_cost, "n_flags"] += 1
mask_slip = audit["slippage_decisive_0p5"].fillna(False).astype(bool)
audit.loc[mask_slip, "flags"] = audit.loc[mask_slip, "flags"].apply(
    lambda s: s + "; 滑点决定性(0.5p下转负)" if s else "滑点决定性(0.5p下转负)")
audit.loc[mask_slip, "n_flags"] += 1

audit = audit.sort_values(["n_flags", "ic_mean"], ascending=[False, False])

# --- 分类 ---
def cls(r):
    if r["n_flags"] >= 4:
        return "高危(疑似过拟合/不可交易)"
    if r["n_flags"] >= 2:
        return "中危(需复核)"
    return "低危"
audit["verdict"] = audit.apply(cls, axis=1)

out = R + "overfitting_audit_20261217.csv"
audit.to_csv(out, index=False, encoding="utf-8-sig")
print(f"factors audited: {len(audit)}")
print(audit["verdict"].value_counts())
print(f"\nwrote {out}")
print("\n===== 高危 =====")
hi = audit[audit["verdict"].str.startswith("高危")]
print(hi[["factor", "ic_mean", "net_mean", "ic_retention_26", "t_min",
            "pos_month_frac_min", "flags"]].to_string(index=False))
print("\n===== 中危（前 25）=====")
mid = audit[audit["verdict"] == "中危(需复核)"].head(25)
print(mid[["factor", "ic_mean", "net_mean", "ic_retention_26", "t_min",
           "flags"]].to_string(index=False))
