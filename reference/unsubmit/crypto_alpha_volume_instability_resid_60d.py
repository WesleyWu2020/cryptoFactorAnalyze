"""
SEMANTIC_PLAN (继承自 crypto_alpha_volume_instability_resid_20d, 五维无实质变化, 仅窗口参数 20d→60d)
  event:     volume_instability
  context:   -
  qualities: intraday_structure
  direction: premium   (高纯量能阵发=负溢价, 实测符号: RankIC 为负)
  output:    residualized
  semantic_key: volume_instability | - | intraday_structure | premium | residualized
  invalidation: (1) |RankIC| < 0.01 → 长窗压掉信号, 回退 20d; (2) prod_corr ≥ 0.85 → REDUNDANCY;
                (3) 2023 仍负且 ICIR 仍 < 2 → 残差族全样本统计上不可变现, 关闭分支

ITER_NOTE
  op_type: modify_factor  (窗口参数变体, 非 semantic mutation)
  parent_factor_id: crypto_alpha_volume_instability_resid_20d (RankIC -0.0111/ICIR -1.97/ls 0.192/IR 1.53,
    2023 -0.018, ρ 0.834 WARN)
  hypothesis: 量能阵发的"习惯性"是慢变量(慢变 premium 范式, 元规则④); 20d 窗对单周事件过敏,
    是 ICIR 噪声(1.97 压线)和 2023 年抖动(-0.018)的来源。60d 窗更贴近稳态特征, ICIR 与
    2023 稳定性应同时改善, 换手进一步降低。风险: 长窗向 w=120 的 GP 邻居收敛, ρ 破 0.85 即拒。
  change: WINDOW_DAYS 20→60 (滚动窗 86400 分钟, min_periods 3*1440), 波动态代理同步 60d;
    其余(符号、残差化、广播、字段)与 20d 版完全一致。
  expected: |RankIC| ≥ 0.010, |RankICIR| > 2.0, ls_netir > 1.5, ls_netret_ann > 0.20,
    2023 ≥ 0, 换手 < 0.06, prod_corr < 0.85。
  result: REJECTED / STATISTICAL_REJECT (2026-08-14, 唯一 FAIL=ls_netret)。RankIC -0.0156、ICIR -2.73 PASS、
    ls_netir 1.24 PASS、ls_netret 0.153(门 0.20)、分年全正(2023 修复 +0.087)、换手 0.045、
    ρ 0.8165 WARN vs gp_auto_20260518_161501_seed292_r01。窗口假设部分兑现:稳定性全修,
    但厚度 0.192→0.153,稳定与厚度不可兼得于单窗。
"""

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = 60
MINUTES_PER_DAY = 1440
WINDOW_BARS = WINDOW_DAYS * MINUTES_PER_DAY
MIN_PERIODS = 3 * MINUTES_PER_DAY
CHUNK_SIZE = 8

META = {
    "factor_name": "crypto_alpha_volume_instability_resid_60d",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "volume_instability",
    "category": "liquidity",
}


SETTING = {
     "data_needed": ["close", "volume", "high", "low"],
     "universe": "tradable_mask",
     "pasteurization": True,
     "warmup_bars": WINDOW_BARS,
}


def _chunk_columns(columns: list[str], chunk_size: int):
     chunk_size = max(int(chunk_size), 1)
     for i in range(0, len(columns), chunk_size):
          yield columns[i:i + chunk_size]


def _daily_last(x: pd.DataFrame) -> pd.DataFrame:
     return x.groupby(x.index.normalize()).last()


def _cs_resid(f: pd.DataFrame, v: pd.DataFrame, min_n: int = 30) -> pd.DataFrame:
     """逐日截面 rank-rank OLS 残差: f ~ v, 每日独立估计, 无未来函数。"""
     fr = f.rank(axis=1, pct=True)
     vr = v.rank(axis=1, pct=True)
     out = pd.DataFrame(np.nan, index=f.index, columns=f.columns)
     fvals = fr.to_numpy(); vvals = vr.to_numpy()
     ovals = out.to_numpy()
     for i in range(len(out.index)):
          a = fvals[i]; b = vvals[i]
          m = ~(np.isnan(a) | np.isnan(b))
          if m.sum() < min_n:
               continue
          x = b[m] - b[m].mean()
          y = a[m] - a[m].mean()
          beta = float((x * y).sum() / max((x * x).sum(), 1e-18))
          ovals[i, m] = y - beta * x
     return pd.DataFrame(ovals, index=f.index, columns=f.columns)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
     close = data_ctx["close"].astype(np.float32, copy=False)
     volume = data_ctx["volume"].replace(0, np.nan).astype(np.float32, copy=False)
     high = data_ctx["high"].astype(np.float32, copy=False)
     low = data_ctx["low"].astype(np.float32, copy=False)

     x = np.log1p(close * volume)
     rng = ((high - low) / close).replace([np.inf, -np.inf], np.nan)

     cv = pd.DataFrame(index=close.index, columns=close.columns, dtype=np.float32)
     volp = pd.DataFrame(index=close.index, columns=close.columns, dtype=np.float32)
     for cols in _chunk_columns(list(close.columns), CHUNK_SIZE):
          xc = x.loc[:, cols]
          m = xc.rolling(WINDOW_BARS, min_periods=MIN_PERIODS).mean()
          sd = xc.rolling(WINDOW_BARS, min_periods=MIN_PERIODS).std()
          cv.loc[:, cols] = (sd / m.abs().replace(0, np.nan)).astype(np.float32)
          volp.loc[:, cols] = rng.loc[:, cols].rolling(
               WINDOW_BARS, min_periods=MIN_PERIODS).mean().astype(np.float32)

     resid_daily = _cs_resid(_daily_last(cv), _daily_last(volp)).shift(1)
     day_index = close.index.normalize()
     factor = resid_daily.reindex(day_index)
     factor.index = close.index
     return factor.astype(np.float32)
