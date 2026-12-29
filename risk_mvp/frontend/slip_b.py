"""slip-B：连续使用最近五帧，预警未来十帧内的接触丢失。"""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from risk_mvp.frontend import slip_a as A

OUT = Path("outputs/risk_mvp/slip_B")
BASE = Path("tmp-slip-A-results/slip_A/predictions.csv")
HORIZON = 10
THRESHOLD = 0.5


def windows(phase, has, fn, ft):
    # 从提起开始到首次失联前，每帧产生一个只含当前和过去观测的窗口。
    start = int(np.flatnonzero(phase == 1)[0])
    valid = (phase[start:] > 0) & has[start:].all(axis=1)
    bad = np.flatnonzero(~valid)
    stop = start + (int(bad[0]) if len(bad) else len(valid))
    return np.array([A.features(fn[t - A.N : t], ft[t - A.N : t]) for t in range(start + A.N, stop + 1)])


def labels(row, n):
    y = np.zeros(n, dtype=np.int8)
    if row["lost"]:
        if row["lead_ticks"] != n:
            raise ValueError("失联时刻不匹配")
        y[-HORIZON:] = 1
    return y


def inputs():
    rows, x, audit = A.inputs(rolling=windows)
    with BASE.open(encoding="utf-8-sig") as f:
        old = list(csv.DictReader(f))
    keys = ("object", "layout", "mode", "outcome")
    if len(old) != len(rows) or any(str(r[k]) != o[k] for r, o in zip(rows, old) for k in keys):
        raise ValueError("未能与 slip-A 逐条配对")
    lengths = [len(a) for a in x]
    y = np.concatenate([labels(r, n) for r, n in zip(rows, lengths)])
    owner = np.repeat(np.arange(len(rows)), lengths)
    return rows, np.concatenate(x), y, owner, audit


def decision(row, scores):
    # 只信第一次连续两帧过线的报警。过早报警不能靠后续重复报警变为命中。
    high = scores >= THRESHOLD
    fires = np.flatnonzero(high[1:] & high[:-1]) + 1
    first = int(fires[0]) if len(fires) else None
    lead = len(scores) - first if row["lost"] and first is not None else None
    if first is None:
        result = "miss" if row["lost"] else "quiet"
    elif not row["lost"]:
        result = "false"
    else:
        result = "hit" if lead <= HORIZON else "early"
    return dict(
        **row,
        windows=len(scores),
        alarm_frame=None if first is None else first + A.N,
        warning_lead=lead,
        result=result,
    )


def metrics(rows):
    counts = {k: sum(r["result"] == k for r in rows) for k in ("hit", "early", "miss", "false", "quiet")}
    lost = sum(r["lost"] for r in rows)
    held = len(rows) - lost
    alerts = counts["hit"] + counts["early"] + counts["false"]
    leads = [r["warning_lead"] for r in rows if r["result"] == "hit"]
    return dict(
        **counts,
        lost=lost,
        held=held,
        recall=counts["hit"] / lost if lost else None,
        false_rate=counts["false"] / held if held else None,
        precision=counts["hit"] / alerts if alerts else None,
        median_lead=float(np.median(leads)) if leads else None,
    )


def report(rows, audit, out):
    groups = {"all": metrics(rows)}
    for field in ("mode", "object"):
        for name in sorted({r[field] for r in rows}):
            groups[name] = metrics([r for r in rows if r[field] == name])
    lines = ["每次首抓只计首次报警。过早报警单列，不计命中。三种控制方式共享布局。", "分组 命中/失稳 过早 未报警失稳 误报/拿稳 报警准确率 命中提前帧数中位数"]
    for name, m in groups.items():
        precision = "-" if m["precision"] is None else f"{m['precision']:.1%}"
        lines.append(
            f"{name} {m['hit']}/{m['lost']} {m['early']} {m['miss']} "
            f"{m['false']}/{m['held']} {precision} {m['median_lead']}"
        )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    data = dict(
        archive=A.C.REV,
        features=A.FIELDS,
        window=A.N,
        horizon=HORIZON,
        threshold=THRESHOLD,
        consecutive=2,
        groups=groups,
        audit=audit,
    )
    (out / "metrics.json").write_text(json.dumps(data, indent=2) + "\n")
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    print(A.C.require_5090())
    rows, x, y, owner, audit = inputs()
    data = torch.tensor(x, dtype=torch.float64, device="cuda:0")
    target = data.new_tensor(y)
    scores = np.full(len(y), np.nan)
    for train, test in A.folds(rows):
        tr = np.flatnonzero(np.isin(owner, train))
        te = np.flatnonzero(np.isin(owner, test))
        scores[te] = A.classify(data[tr], target[tr], data[te]).cpu().numpy()
        print(rows[test[0]]["object"], len(test), len(te), flush=True)
    if not np.isfinite(scores).all():
        raise ValueError("窗口预测不完整")
    chunks = np.split(scores, np.flatnonzero(np.diff(owner)) + 1)
    report([decision(r, s) for r, s in zip(rows, chunks)], audit, OUT)


if __name__ == "__main__":
    main()
