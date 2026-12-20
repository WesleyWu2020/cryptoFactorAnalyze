import os

import numpy as np
import pandas as pd


SEMANTIC_PLAN: dict = {
    "event":     {"id": "path_noisy", "statement": "日内路径杂乱：1m |log ret| 求和 / |日净位移|，高=反复拉锯，低=单边干净"},
    "context":   None,
    "qualities": [
        {"id": "persistence", "statement": "10d 滚动均值，滤掉单日异动，取稳定的路径风格"},
    ],
    "direction": {"id": "mean_reversion", "statement": "高路径噪声=散户 churn/不确定性溢价，价格被噪声交易推离均衡后回归（跑输）；低噪声=知情单边，跑赢"},
    "output":    {"id": "rank", "statement": "截面 rank 打分（高噪声=做空侧）"},
    "mechanism": "Σ|1m 收益| 只能由分钟数据计算，日频 OHLCV 不可见。路径噪声比与波动率水平不同："
                 "它量的是'单位净位移付出多少拉锯'——同样涨 2%，一路单边与反复震荡的信息含量相反。"
                 "高噪声标的承载 lottery/散户溢价（vol_squeeze 轮的中段低波溢价是它的低分辨率倒影，"
                 "该轮 |RankIC|=0.025/|ICIR|=4.1 是六轮最强 IC 资产），噪声定价偏离均衡后均值回归。",
    "fields":    ["close"],
    "expected_horizon": "1d",
    "invalidation": "(1) |RankIC| < 0.01（路径噪声截面假说被否定）；"
                    "(2) prod_corr vs vol/liq 族 >= 0.85（退化为日频 std/amihud 换皮）；"
                    "(3) turnover > 0.5（10d 平滑失效）；"
                    "(4) demeaned 图复现极端尾部毒性（组9/组0 同向崩塌=tail 结构第六次复现，分支关闭）",
    "search_mode": "explore",
    "semantic_key": "path_noisy|-|persistence|mean_reversion|rank",
}

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "factor_family": "vol/path",
    "hypothesis": "分钟级第二弹。session 轮证明'状态描述'变量若无截面排序结构就是零；path_noisy "
                  "不同——vol_squeeze 轮已验证低波溢价在中段真实存在（|RankIC|=0.025），本构造是"
                  "同一经济机制的分钟级高分辨率版本：日频 std 看不到日内拉锯次数，1m 路径比可以。"
                  "方向 mean_reversion（噪声溢价回归），与 vol 族低波异象同向，先验有支撑。",
    "change": "新建分钟级因子：lr=1m log ret；日路径长=Σ|lr|；日净位移=|Σ lr|；"
              "噪声比=log1p(路径长/净位移)；10d 滚动均值，shift(1) 广播到分钟。只用 close。",
    "expected": "|RankIC| 0.015~0.030（对标 vol_squeeze 轮 IC 资产）, |RankICIR| > 2.5, "
                "turnover 0.15~0.30, coverage > 0.6, ls_netret_ann 0.0~0.15（vol_squeeze 轮教训："
                "IC 资产可能被尾部毒性拖垮，诚实预期不过门槛）, prod_corr vs vol/liq 族预期 "
                "0.4~0.7（经济表亲，分辨率不同）, >= 0.85 按 REDUNDANCY_REJECT 记。",
    "result": "REJECTED (STATISTICAL_REJECT, 倒U形无单调信号+高语义邻近): RankIC=+0.0024(≈0), delay=0 "
              "相同——非衰减问题; prod_corr=0.679 WARN(vs gp_auto_seed217_r01, 与 vol_squeeze 同一最近邻"
              "家族)——'分钟分辨率提供增量'的前提基本证伪, 日频聚合已携带大部分路径信息; "
              "ls_netret_ann=-22.0%, 所有完整年度为负, maxdd=0.69。结构: demeaned 呈倒U——组9(最噪声)"
              "-0.8 与组0(最干净)同为负, 中段(5~7)为正; IC≈0 是非单调的算术结果, ls 双腿恰好各踩一个"
              "有毒极端。IC CumSum 2025 后转正(+4)但 2022-24 全负, regime 不稳。结论: 路径噪声是"
              "hump 型状态变量不是排序变量; 对 path/vol 族, 日频压平论不成立, 分钟级第二层关闭。",
}


TYPE = "regular"

ROLL_DAYS = 10
MINUTES_PER_DAY = 1440
WARMUP_BARS = (ROLL_DAYS + 2) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
EPS = 1e-12

META = {
    "factor_name": "crypto_alpha_intraday_path_noise_10d",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "intraday_path_noise",
    "category": "path",
}

SETTING = {
    "data_needed": ["close"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _chunk_columns(columns: list[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i:i + chunk_size]


def _calc_chunk(close: pd.DataFrame) -> pd.DataFrame:
    logret = np.log(close).diff()
    day = close.index.normalize()

    # event path_noisy: 日路径长 Σ|1m ret| / |日净位移|，高=拉锯，低=单边
    path_len = logret.abs().groupby(day).sum()
    net_move = logret.groupby(day).sum().abs()
    noise_ratio = np.log1p(path_len / (net_move + EPS))

    # quality persistence: 10d 滚动均值取稳定路径风格
    factor_daily = noise_ratio.rolling(ROLL_DAYS, min_periods=ROLL_DAYS).mean().shift(1)

    factor = factor_daily.reindex(day)
    factor.index = close.index

    return factor.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx["close"]
    factor = pd.DataFrame(index=close.index, columns=close.columns, dtype=np.float32)

    for cols in _chunk_columns(list(close.columns), CHUNK_SIZE):
        factor.loc[:, cols] = _calc_chunk(close.loc[:, cols])

    return factor
