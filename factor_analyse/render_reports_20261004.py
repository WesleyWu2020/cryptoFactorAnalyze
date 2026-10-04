"""为指定因子列表渲染完整 HTML 报告（10 分组、3 日调仓、2024-01-01~2026-10-03）。

用法: python factor_analyse/render_reports_20261004.py <list_file> <slice>
list_file 每行一个因子 .py 绝对路径；slice 形如 0/3（第 0 份，共 3 份）。
报告写入项目默认 reports/ 目录，文件名与 main.py 规范一致。
"""

import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "factor_analyse")):
    if p not in sys.path:
        sys.path.insert(0, p)

import importlib.util

# batch_screen_yearly 在模块级解析 sys.argv，导入前需清掉本脚本的参数
_orig_argv = sys.argv
sys.argv = [_orig_argv[0]]
_spec = importlib.util.spec_from_file_location(
    "bs", PROJECT_ROOT / "factor_analyse" / "batch_screen_yearly.py"
)
bs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bs)
sys.argv = _orig_argv

from factor_common import FactorManager  # noqa: E402


def main():
    list_file, slice_spec = sys.argv[1], sys.argv[2]
    idx, of = (int(x) for x in slice_spec.split("/"))
    files = [ln.strip() for ln in open(list_file) if ln.strip()]
    files = [f for i, f in enumerate(files) if i % of == idx]

    manager = FactorManager(persist_evaluations=False)  # 默认 reports/ 与 data/factor_results
    bs.install_read_cache(manager)
    for f in files:
        t0 = time.time()
        try:
            result = manager.evaluate(f, params=dict(bs.PARAMS), plot=True)
            report = result["paths"]["report_path"]
            print(f"[render] {Path(f).name} -> {report} ({time.time()-t0:.0f}s)", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[render] {Path(f).name} ERROR {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
