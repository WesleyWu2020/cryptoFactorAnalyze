"""UTD 换手率分布均匀度因子 (Uniformity of Turnover Rate Distribution), crypto perp 适配版.

原始构造 (A股研报):
  (1) 每日: TurnVol_daily = 当日分钟换手率 std, 分钟换手率 = 分钟成交量 / 流通股本
  (2) 20 日窗口: std(TurnVol_daily) / mean(TurnVol_daily) = UTD_raw
  (3) 市值中性化

本地化说明:
  - crypto 无流通股本, 但单标的流通股本在 20 日窗口内为常数, 在 std/mean 比值中
    完全约掉, 故 TurnVol_daily 直接用分钟成交量 std 计算, 与原始定义严格等价.
  - round-1 按原始定义做了 size 中性化 (log 20d 美元成交额 rank-rank OLS 残差),
    IS 评估显示 quintile 尾部被残差化打乱 (demeaned 分组非单调), round-2 起移除,
    输出带符号原始值 -UTD_raw (premium 方向先验: 高 UTD = 负溢价).
  - 信号轴: 日级统计量 shift(1) 后广播回分钟轴, 保证任意 t 时刻因子值只含
    <= t 的信息 (perp_1d profile 取每日 last 采样).
"""

import numpy as np
import pandas as pd

TYPE = "regular"

WINDOW_DAYS = 20            # UTD 回望窗口 (原始定义: 每月回溯 20 个交易日)
MIN_PERIODS_DAYS = 15       # 20 日滚动窗口最少有效日数
MIN_MINUTES_PER_DAY = 240   # 当日有效分钟数下限, 不足则 TurnVol_daily 记 NaN
MINUTES_PER_DAY = 1440
WARMUP_BARS = (WINDOW_DAYS + 5) * MINUTES_PER_DAY
CHUNK_COLS = 32             # 列分块, 控制分钟矩阵内存峰值

META = {
    "factor_name": "crypto_alpha_utd_turnover_uniformity_20d",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "utd_turnover_distribution_uniformity",
    "category": "liquidity",
}

SETTING = {
    "data_needed": ["volume"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}

SEMANTIC_PLAN: dict = {
    "event": {"id": "volume_instability",
              "statement": "日内换手离散度的日间不稳定度 (两阶段 CV: std/mean of daily "
                           "minute-volume std), 高 = 阵发型事件驱动交易"},
    "context": {"id": "-", "statement": "无条件状态"},
    "qualities": [{"id": "intraday_structure",
                   "statement": "信息来自日内分钟成交结构, 而非日频聚合"}],
    "direction": {"id": "premium",
                  "statement": "无方向预测, 符号由先验固定: 高 UTD = 投机/事件驱动拥挤 "
                               "= 负溢价; 低 UTD = 交易组织稳定 = neglect 溢价"},
    "output": {"id": "rank",
               "statement": "带符号原始值 (-UTD), 截面 rank 由引擎处理"},
    "mechanism": "日内成交阵发且日间不稳定 (高 UTD) 的币 = 散户关注/事件驱动投机标的, "
                 "彩票偏好推高价格后回落 → 负溢价; 成交组织持续稳定的币被忽视 → 正溢价",
    "fields": ["volume"],
    "expected_horizon": "1d",
    "invalidation": "(1) |RankIC| < 0.01 → 日间稳定性层无信息, UTD 分支关闭; "
                    "(2) 与 volume_instability_resid 族或库内 amihud 类 GP prod_corr "
                    ">= 0.85 → 无增量 (REDUNDANCY); "
                    "(3) RankIC 为正且显著 → 方向先验错误, 需重审机制",
    "search_mode": "mutate",
    "semantic_key": "volume_instability|-|intraday_structure|premium|rank",
}

ITER_NOTE: dict = {
    "op_type": "modify_factor",
    "factor_family": "liq",
    "semantic_mutation": "volume_instability|-|intraday_structure|premium|residualized -> "
                         "volume_instability|-|intraday_structure|premium|rank "
                         "(去掉 size 中性化, output residualized -> rank; 核心机制不变, 不构成身份漂移)",
    "hypothesis": "Round-1 IS 六图证据: RankIC -0.0182/IR 3.4 稳定为负 (排序信息真实), 但 "
                  "demeaned 分组非单调 (0>8>7>...>9>5>6, 中段 5/6 最差, 次高组 7/8 翘起), "
                  "quintile 价差 gross 仅 ~6.5%/年 < 13%/年成本. 管道中唯一重排截面的步骤是 "
                  "size 中性化 (rank-rank OLS on log 美元成交额) —— 原始 UTD 高值尾部同时载荷 "
                  "size/非流动性溢价, 残差化把这部分溢价从尾部剥掉, 可能正是尾部错序的来源. "
                  "去掉中性化让因子保留 size 载荷, 尾部单调性有望恢复.",
    "change": "删除 _cs_resid 中性化步骤与 size 代理 (data_needed 去掉 turnover); "
              "输出 = -UTD_raw (符号由 premium 方向先验固定, round-1 RankIC<0 已确认), "
              "shift(1) 广播不变.",
    "expected": "若尾部恢复单调 (8/9 组同向走差): RankIC 维持 -0.015 ~ -0.03, "
                "ls_netret_ann 从 -0.10 升至 0.10~0.30 (取决于 size 溢价贡献), "
                "turnover 仍 < 0.3, coverage > 0.9. 风险: prod_corr 升至 0.6~0.85 "
                "(size 载荷与库内 amihud/dollar_volume 类 GP 重合). "
                "若仍 FAIL → 两阶段构造无增量, UTD 分支关闭.",
    "reasoning": "Round-1 (factor_mine_log 2026-08-20 IS 记录): REJECTED / STATISTICAL_REJECT. "
                 "demeaned 图显示收益结构为「中段塌陷、两端翘起」, 非尾部单调; "
                 "中性化是唯一可能打乱尾部排序的环节 (20d 滚动与 shift 保序). "
                 "本轮是关闭该分支前的最后一个结构性检验: 若原始 UTD 的尾部也不单调, "
                 "则两阶段构造在 crypto 上的 payoff 结构性不适配 quintile LS 引擎, "
                 "继续迭代无意义.",
    "parent_iter": 1,
    "result": "REJECTED / STATISTICAL_REJECT (2026-08-20, IS). RankIC 0.0136/IR 2.40 PASS, "
              "maxdd 0.206 修复 PASS, 2023 转正 (+0.09); 但 ls_netret_ann -0.042 / ls_netir -0.33, "
              "2022/2024 为负. 去中性化方向正确 (ls -0.103→-0.042) 但尾部依旧非单调, "
              "quintile gross ≈ 9%/年 << 20% 净门. 两构造共同证明: UTD 日间稳定性 alpha 在 "
              "中段秩梯度, 不在 quintile 尾部, 单因子口径结构性不可行. 分支关闭, "
              "留档为组合层素材 (稳定正交 IC, ρ 0.43~0.55). IS 未过门, OOS 未跑 (预算未消耗).",
}
"""
备注: round-1 的 semantic_key (residualized) 与 2026-08-14 已 2 次 STATISTICAL_REJECT 的
volume_instability 残差族相同; round-2 的 key (rank) 与同日的 signed_20d 相同.
词表无法区分单尺度 CV 与两阶段日间 CV 的构造差异, 不为此临时造词; 构造差异与
增量论证已写入 hypothesis/reasoning. 若 round-2 仍 STATISTICAL_REJECT, 两个 key
均累计多次失败, 按 semantic-memory 纪律关闭整条 volume_instability 区域.
"""


def _chunk_columns(columns: list[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i:i + chunk_size]


def _daily_reduce(volume: pd.DataFrame, day_key: pd.DatetimeIndex) -> pd.DataFrame:
    """把分钟成交量矩阵聚合成日级 TurnVol_daily (= 当日有效分钟成交量的时序 std, ddof=1)。"""
    codes, day_labels = pd.factorize(day_key, sort=True)
    codes = np.asarray(codes)
    starts = np.flatnonzero(np.concatenate(([True], codes[1:] != codes[:-1])))
    n_days = len(day_labels)

    tv_daily = pd.DataFrame(np.nan, index=day_labels, columns=volume.columns,
                            dtype=np.float32)
    for cols in _chunk_columns(list(volume.columns), CHUNK_COLS):
        v = volume[cols].to_numpy(dtype=np.float32, copy=False)
        valid = np.isfinite(v)
        v0 = np.where(valid, v, np.float32(0.0))
        s1 = np.add.reduceat(v0, starts, axis=0, dtype=np.float64)
        s2 = np.add.reduceat(v0.astype(np.float64) ** 2, starts, axis=0)
        n = np.add.reduceat(valid.astype(np.float32), starts, axis=0,
                            dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = s1 / n
            var = (s2 - s1 * mean) / np.maximum(n - 1.0, 1.0)  # ddof=1
        std = np.sqrt(np.where(var > 0, var, np.nan))
        std[n < MIN_MINUTES_PER_DAY] = np.nan
        tv_daily.loc[:, cols] = std.astype(np.float32)

    return tv_daily


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    volume = data_ctx["volume"].astype(np.float32, copy=False)

    day_key = volume.index.normalize()

    # (1) 每日分钟换手率波动 TurnVol_daily (流通股本常数在 std/mean 中约掉, 用成交量等价)
    tv_daily = _daily_reduce(volume, day_key)

    # (2) UTD_raw = std(20d TurnVol_daily) / mean(20d TurnVol_daily)
    roll_mean = tv_daily.rolling(WINDOW_DAYS, min_periods=MIN_PERIODS_DAYS).mean()
    roll_std = tv_daily.rolling(WINDOW_DAYS, min_periods=MIN_PERIODS_DAYS).std()
    utd_raw = roll_std / roll_mean.replace(0, np.nan)
    utd_raw = utd_raw.replace([np.inf, -np.inf], np.nan)

    # (3) premium 方向先验: 高 UTD = 负溢价 → 取负号, 高因子值 = 低 UTD = 多头侧
    signal = -utd_raw.shift(1)

    # 广播回分钟轴: 日级值 shift(1) 后, 任意 t 时刻只含 <= t 的信息
    factor = signal.reindex(day_key)
    factor.index = volume.index
    return factor.astype(np.float32)
