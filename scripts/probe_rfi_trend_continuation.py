"""探针：Retail_Friction_Illiquidity_Factor 分组 × 趋势突破延续性。

问题：该因子（direction=-1，低摩擦=散户不拥挤=优选多头）能否区分
「20 日突破」信号的真假？若低摩擦组的突破延续性显著更好，则它适合
作为 CTA 趋势框架（BtcSwingBreakout）的截面选品/闸门。

口径（与因子评估对齐的信号纪律）：
- 信号日 t：因子值、突破判定只用 <= t 的数据；
- 标签：t+1 开盘买入 → t+5 收盘卖出（未来标签仅用于本诊断探针，计 label_look）；
- IS 2024-01-01 ~ 2025-12-31 为主证据；OOS 2026+ 单列作对照观察。
"""

import numpy as np
import pandas as pd

H5 = "data/crypto_quant.h5"
FACTOR = "data/factor_results/retail_friction_illiquidity_factor.parquet"
CTA5 = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "DOGEUSDT"]
BRK_LEN = 20
FWD_DAYS = 5

panel = pd.read_hdf(H5, key="research_panel_daily")
close = panel.pivot(index="date", columns="binance_symbol", values="close").sort_index()
high = panel.pivot(index="date", columns="binance_symbol", values="high").sort_index()
open_ = panel.pivot(index="date", columns="binance_symbol", values="open").sort_index()

fac = pd.read_parquet(FACTOR)
fmat = fac.pivot(index="date", columns="instrument", values="factor").sort_index()

# 对齐
idx = close.index.intersection(fmat.index)
cols = close.columns.intersection(fmat.columns)
close, high, open_, fmat = close.loc[idx, cols], high.loc[idx, cols], open_.loc[idx, cols], fmat.loc[idx, cols]

# 突破事件：close_t > 前 20 日 high 最大值（shift(1) 排除当日，无未来函数）
brk = close > high.rolling(BRK_LEN).max().shift(1)
# 前向收益：t+1 开盘 → t+5 收盘
fwd = close.shift(-FWD_DAYS) / open_.shift(-1) - 1
# 截面五分位（每日 rank；Q1=因子最低=优选方向）
q = fmat.rank(axis=1, pct=True)
quint = np.ceil(q * 5).clip(1, 5)

ev = brk & fmat.notna() & fwd.notna() & open_.shift(-1).notna()


def report(mask_events, label, sub=None):
    rows = []
    for k in range(1, 6):
        m = mask_events & (quint == k)
        if sub is not None:
            m = m & sub
        vals = fwd[m].stack(future_stack=True).dropna()
        rows.append({
            "组": f"Q{k}" + ("(低摩擦)" if k == 1 else ("(高摩擦)" if k == 5 else "")),
            "事件数": len(vals),
            "平均5日收益": f"{vals.mean():+.2%}" if len(vals) else "-",
            "延续率(收阳)": f"{(vals > 0).mean():.1%}" if len(vals) else "-",
            "中位数": f"{vals.median():+.2%}" if len(vals) else "-",
        })
    df = pd.DataFrame(rows)
    print(f"\n=== {label} ===")
    print(df.to_string(index=False))
    return rows


is_mask = pd.DataFrame(False, index=idx, columns=cols)
is_mask.loc["2024-01-01":"2025-12-31"] = True
oos_mask = pd.DataFrame(False, index=idx, columns=cols)
oos_mask.loc["2026-01-01":] = True
sub5 = pd.DataFrame(False, index=idx, columns=cols)
sub5[CTA5] = True

report(ev & is_mask, "IS 2024-2025：全截面（top50）20日突破事件 × 因子五分位")
report(ev & is_mask & sub5, "IS 2024-2025：仅 CTA 五币（BTC/ETH/BNB/SOL/DOGE）", sub5)
report(ev & oos_mask, "OOS 2026 至今（对照观察，不用于设计）", None)
report(ev & oos_mask & sub5, "OOS 2026：仅 CTA 五币", sub5)

# 补充：趋势平滑度——日收益 lag-1 自相关（按因子分组，IS）
print("\n=== IS：日收益一阶自相关（趋势惯性代理，按事件日分组） ===")
ret = close.pct_change()
for k in [1, 5]:
    m = (quint == k) & is_mask & ret.notna()
    r0 = ret[m].stack(future_stack=True)
    r1 = ret.shift(-1)[m].stack(future_stack=True)  # t+1 收益与 t 收益的配对
    both = pd.concat([r0, r1], axis=1).dropna()
    both.columns = ["r_t", "r_t1"]
    print(f"Q{k}: n={len(both)}, corr(r_t, r_t+1)={both['r_t'].corr(both['r_t1']):+.4f}")
