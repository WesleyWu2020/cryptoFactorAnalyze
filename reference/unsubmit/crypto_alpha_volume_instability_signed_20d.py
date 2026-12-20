"""
SEMANTIC_PLAN
  event:     volume_instability   (T1, 词表新增 2026-08-14: 成交额分钟序列时序离散度)
  context:   -
  qualities: intraday_structure
  direction: premium   (符号由先验固定: 上涨分钟阵发=追涨关注=正溢价; 下跌分钟阵发=恐慌抛售=负溢价)
  output:    rank
  semantic_key: volume_instability | - | intraday_structure | premium | rank
  invalidation: (1) |RankIC| < 0.01 → 符号拆分无截面信息;
                (2) 与 seed crypto_alpha_volume_stability 的 prod_corr ≥ 0.85 → 无增量(REDUNDANCY);
                (3) IC 符号与先验相反且 |IC| 过门 → 先验错误, 翻转需重立项

ITER_NOTE
  op_type: add_factor
  parent_factor_id: crypto_alpha_volume_stability (submit/20260514, RankIC 0.024/ICIR 3.14/换手 0.054)
  hypothesis: seed 的无符号成交额 CV 把两种经济方向相反的量能阵发混在一个值里——
    上涨分钟放量阵发是追涨关注流入(C1 taker_attention 已验证为多头溢价),
    下跌分钟放量阵发是恐慌抛售/清算链、持有人结构恶化(负溢价)。
    两者相加会互相抵消截面区分度; 拆成 log(CV_up/CV_down) 的有符号离散度后,
    高分=关注流入主导(多), 低分=恐慌主导(空), 应比无符号 CV 有更强的截面单调性。
  change: 基于 seed 的分钟级 20d 滚动 CV 机器, 把 log1p(close*volume) 按当分钟收益符号拆成
    up/down 两个 NaN 掩码序列分别滚动求 CV, 因子 = log(CV_up) - log(CV_down)。
    输入字段集 {close, volume}、窗口 20d、min_periods、CHUNK 全部与 seed 一致, 唯一变化是符号拆分。
  expected: RankIC ≥ 0.025 (不低于 seed 0.024), |RankICIR| > 3, ls_netir > 1.0 (seed 0.88 未过门),
    ls_netret_ann > 0.20, 换手 < 0.15 (seed 0.054, 同为慢变特征), 与 seed prod_corr 0.4~0.75
    (共享机器与字段, 但符号拆分应带来实质增量; ≥0.85 则 REDUNDANCY_REJECT)。
  result: REJECTED / STATISTICAL_REJECT (2026-08-14)。|RankIC| 0.0046、ICIR 0.88、ls_netret -0.126、
    maxdd 0.47; prod_corr max 0.5283 PASS(与 seed 确实不同源)。符号拆分摧毁信号:seed 的 alpha
    在无符号阵发水平(空稳定量尾), 不在方向不对称; IC cumsum 2022-23 负 / 2024-26 正 = regime 依赖。
    关闭 signed volume CV 分支。
"""

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = 20
MINUTES_PER_DAY = 1440
WINDOW_BARS = WINDOW_DAYS * MINUTES_PER_DAY
CHUNK_SIZE = 8

META = {
    "factor_name": "crypto_alpha_volume_instability_signed_20d",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "volume_instability",
    "category": "liquidity",
}


SETTING = {
     "data_needed": ["close", "volume"],
     "universe": "tradable_mask",
     "pasteurization": True,
     "warmup_bars": WINDOW_BARS,
}


def _chunk_columns(columns: list[str], chunk_size: int):
     chunk_size = max(int(chunk_size), 1)
     for i in range(0, len(columns), chunk_size):
          yield columns[i:i + chunk_size]


def _rolling_cv(x: pd.DataFrame) -> pd.DataFrame:
     rolling_mean = x.rolling(WINDOW_BARS, min_periods=MINUTES_PER_DAY).mean()
     rolling_std = x.rolling(WINDOW_BARS, min_periods=MINUTES_PER_DAY).std()
     rolling_mean = rolling_mean.abs().replace(0, np.nan)
     return rolling_std / rolling_mean


def _calc_chunk(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
     close = close.astype(np.float32, copy=False)
     volume = volume.replace(0, np.nan).astype(np.float32, copy=False)

     x = np.log1p(close * volume)
     minute_ret = close.pct_change()
     x_up = x.where(minute_ret > 0)
     x_down = x.where(minute_ret < 0)

     cv_up = _rolling_cv(x_up)
     cv_down = _rolling_cv(x_down)

     factor = np.log(cv_up) - np.log(cv_down)
     return factor.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
     close = data_ctx["close"]
     volume = data_ctx["volume"]

     factor = pd.DataFrame(index=close.index, columns=close.columns, dtype=np.float32)

     for cols in _chunk_columns(list(close.columns), CHUNK_SIZE):
          factor.loc[:, cols] = _calc_chunk(close.loc[:, cols], volume.loc[:, cols])

     return factor
