"""
SEMANTIC_PLAN
  event:     volume_instability   (T1, 成交额分钟序列时序离散度 CV)
  context:   -
  qualities: intraday_structure
  direction: premium   (无方向预测: 高残差=纯量能阵发(非价格波动驱动), 沿用 seed 正号先验)
  output:    residualized   (逐日截面对分钟价格波动态回归取残差)
  semantic_key: volume_instability | - | intraday_structure | premium | residualized
  invalidation: (1) 残差 |RankIC| < 0.01 → seed 的 alpha 即低波/波动态代理, 整条 volume_instability
                分支关闭; (2) 与 seed prod_corr ≥ 0.85 → 残差化无增量(REDUNDANCY);
                (3) ls_netret 仍 < 0.20 且分年出现负值 → 残差化不能修复组合端, 改走宇宙层而非因子层

ITER_NOTE
  op_type: modify_factor
  parent_factor_id: crypto_alpha_volume_stability (delay=1 基线: RankIC 0.0225/ICIR 2.94/ls 0.149/IR 0.87,
    2023 持平, 2025 后 NAV 衰减)
  hypothesis: seed 的分钟成交额 CV 与分钟价格波态势 ((H-L)/C 20d 均值) 天然耦合——价格波动大的币
    成交额也更散; 历史记录 range_level 类因子与 seed ρ0.77。seed 近期衰减 + 2023 持平可能正是
    波动态成分失效所致。逐日截面回归剥离波动态后, 残差=纯量能阵发(成交组织方式的信息),
    若截面单调性保住则组合端应更干净(2023 修复、衰减放缓); 若 IC 崩塌则证明 seed 只是低波代理。
  change: 复用 seed 已入库的分钟级因子值(factor_base parquet)作为被解释变量; 解释变量 =
    (high-low)/close 的 28800 分钟滚动均值(min_periods=1440); 两者取日级 decision-bar 末值后
    逐日截面 rank-rank OLS 取残差(每日独立, 无未来函数), shift(1) 后广播回分钟级。
  expected: RankIC ≥ 0.015 (剥离后允许损失 1/3), |RankICIR| > 2, ls_netir > 1.0, ls_netret_ann > 0.20,
    2023 年转正, 换手 < 0.10, 与 seed prod_corr 0.5~0.8; 若 RankIC < 0.01 则为分支终止信号。
  result: REJECTED / STATISTICAL_REJECT (2026-08-14, 边际)。RankIC -0.0111(符号翻转:高纯阵发=负溢价)、
    ICIR -1.97(门 2.0)、ls_netir 1.53 PASS、ls_netret 0.192(门 0.20)、2023 -0.018(唯一负年)、
    ρ 0.834 WARN vs gp_auto_20260507_111502_seed164_r06(range/turnover amihud 类)。
    残差化试金石成功:纯量能阵发有独立 alpha; seed 本质≈低波代理(与波动态 rank 耦合 -0.89)。
    下一轮: 60d 窗变体压 ICIR 噪声、修 2023。
"""

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = 20
MINUTES_PER_DAY = 1440
WINDOW_BARS = WINDOW_DAYS * MINUTES_PER_DAY
CHUNK_SIZE = 8

META = {
    "factor_name": "crypto_alpha_volume_instability_resid_20d",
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
     for t in f.index:
          a = fr.loc[t]
          b = vr.loc[t]
          m = a.notna() & b.notna()
          if m.sum() < min_n:
               continue
          x = b[m].to_numpy()
          y = a[m].to_numpy()
          x = x - x.mean()
          y = y - y.mean()
          beta = float((x * y).sum() / (x * x).sum())
          out.loc[t, m] = y - beta * x
     return out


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
          m = xc.rolling(WINDOW_BARS, min_periods=MINUTES_PER_DAY).mean()
          sd = xc.rolling(WINDOW_BARS, min_periods=MINUTES_PER_DAY).std()
          cv.loc[:, cols] = (sd / m.abs().replace(0, np.nan)).astype(np.float32)
          volp.loc[:, cols] = rng.loc[:, cols].rolling(
               WINDOW_BARS, min_periods=MINUTES_PER_DAY).mean().astype(np.float32)

     resid_daily = _cs_resid(_daily_last(cv), _daily_last(volp)).shift(1)
     day_index = close.index.normalize()
     factor = resid_daily.reindex(day_index)
     factor.index = close.index
     return factor.astype(np.float32)
