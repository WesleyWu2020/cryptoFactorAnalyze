from pathlib import Path
import json

import pandas as pd
import pytest

from Reinforcement_Learning import dfq_b1_preflight as cli
from Reinforcement_Learning.dfq_b1_controls import event_controls
from test_dfq_b1_factor import bars

DESIGN = Path("Reinforcement_Learning/runs/dfq_b1_label_free_design_20261212_200754/prereg.json")


def test_locked_cli_never_calls_row_reader_even_with_opt_in(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected row reader access")
    monkeypatch.setattr(cli.ds, "dataset", forbidden)
    monkeypatch.setattr(pd, "read_hdf", forbidden)
    monkeypatch.setattr(cli, "metadata_audit", lambda: {"decision": cli.TIMING_STATUS})
    auth = tmp_path/"auth.json"
    auth.write_text(json.dumps({name: True for name in ("authorized_by","authorization_scope",
        "source_manifest_sha256","allowed_fields","allowed_dates","allowed_input_paths","forbidden_calls","budget",
        "preconditions","batch_id")} | {"design_sha256": cli.DESIGN_SHA}))
    assert cli.main(["--mode","real-label-free","--design",str(DESIGN),"--out",str(tmp_path/"blocked"),
                     "--authorization",str(auth)]) == 2
    assert cli.TIMING_STATUS in (tmp_path/"blocked"/"decision.json").read_text()


def test_synthetic_mode_writes_serializable_loader_receipt(tmp_path):
    assert cli.main(["--design",str(DESIGN),"--out",str(tmp_path/"synthetic")]) == 0
    result = json.loads((tmp_path/"synthetic"/"decision.json").read_text())
    assert result["setting"]["params"]["response_bars"] == 6


def test_bounded_parquet_cutoff_and_knowledge_time(tmp_path):
    ctx = bars()
    panel = pd.DataFrame({name: frame.iloc[:,0] for name,frame in ctx.items()}).rename_axis("date").reset_index()
    panel["close_time"] = panel.date + pd.Timedelta(minutes=5, milliseconds=-1)
    clock = pd.Timestamp("2024-07-01")
    panel["available_at"] = panel.close_time
    panel.loc[287, "available_at"] = clock + pd.Timedelta(milliseconds=300)
    late = panel.iloc[[-1]].assign(date=pd.Timestamp("2026-01-01"))
    p = tmp_path/"synthetic.parquet"
    pd.concat([panel, late]).to_parquet(p)
    opts = dict(allowed_paths={p}, allowed_fields=set(ctx), allowed_dates=["2024-06-30","2024-07-01"],
                fields=list(ctx), start="2024-06-30", end="2024-07-01")
    for knowledge, count in [(clock-pd.Timedelta(milliseconds=2),287), (clock,287),
                             (clock+pd.Timedelta(milliseconds=300),288)]:
        frame = cli.bounded_bars(p,knowledge_at=knowledge,**opts)
        known = {f:frame.set_index("date")[[f]].set_axis(["coin"], axis=1) for f in ctx}
        assert len(frame) == count
        assert event_controls(known).C_status.iloc[0] == ("eligible_not_triggered" if count == 288 else "input_missing")
    with pytest.raises(ValueError,match="authorization"):
        cli.bounded_bars(p,knowledge_at=clock,**(opts|{"end":"2026-01-02"}))
    panel.loc[50, "close_time"] -= pd.Timedelta(milliseconds=1)
    panel.to_parquet(p)
    with pytest.raises(ValueError,match="Invalid event"):
        cli.bounded_bars(p,knowledge_at=clock,**opts)
