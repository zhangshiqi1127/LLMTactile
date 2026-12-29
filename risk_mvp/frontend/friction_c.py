"""只回放可确认的首次抓取。仿真参数和结果仅用于评分。"""
import csv
import io
import json
from pathlib import Path
import subprocess

import numpy as np

from risk_mvp.frontend.censor_p import require_5090

REV = "7dfe20b4638cdeeaf292c77bf8e7c9041a345cb3"
SOURCE = Path("tmp-friction-A-results/friction_A/predictions.csv")
OUT = Path("outputs/risk_mvp/friction_C")
WINDOW = 5
MIN_FORCE = 0.2


def archive(run, file):
    return subprocess.check_output(["git", "show", f"{REV}:tmp-grasp-results/frontend_AL/{run}/{file}"])


def update(prior, fn, ft):
    # 取每指最近五帧的中位数，选择切向负荷占比最高的手指。
    ok = ((fn >= MIN_FORCE) & (ft >= 0) & np.isfinite(fn) & np.isfinite(ft)).all(axis=0)
    if not ok.any():
        return prior
    normal = fn[:, ok]
    ratio = ft[:, ok] / normal
    med = np.median(ratio, axis=0)
    j = int(np.argmax(med))
    m = float(med[j])
    # 未确认滑动时只上调。法向力明显变化但比值仍稳定，作为可能滑动的启发式信号。
    if m >= prior:
        return m
    if m > 0 and np.ptp(normal[:, j]) >= 0.2 * np.mean(normal[:, j]) and np.ptp(ratio[:, j]) <= 0.1 * m:
        return (prior + m) / 2
    return prior


def replay(prior, phase, has, fn, ft):
    # 第一次失去任一抓取指接触即停止，不读取失联帧上的力或后续重接触。
    ticks = np.flatnonzero((phase == 1) | (phase == 2))
    lost = np.flatnonzero(~has[ticks].all(axis=1))
    stop = int(lost[0]) if len(lost) else len(ticks)
    current = prior
    first_down = None
    for i in range(WINDOW, stop + 1):
        idx = ticks[i - WINDOW : i]
        # 滑窗始终由相同视觉初值修正，避免重叠帧被重复累加。
        proposal = update(prior, fn[idx], ft[idx])
        if proposal != prior:
            current = proposal
        if first_down is None and current < prior:
            first_down = i - 1
    return dict(corrected=current, frames=stop, loss_tick=stop if len(lost) else None, down_tick=first_down)


def records(run, prior):
    raw = json.loads(archive(run, "results.json"))["records"]
    lookup = {(r["object"], r["layout"]): r for r in raw}
    with np.load(io.BytesIO(archive(run, "signals.npz")), allow_pickle=False) as data:
        a = dict(data)
    keys = list(zip(a["object"], a["layout"]))
    if len(keys) != len(raw) or set(keys) != set(lookup):
        raise ValueError(run)
    for i, key in enumerate(keys):
        r = lookup[key]
        if r["n_attempts"] != 1:
            continue
        oid, layout = key
        if a["final"][i] != r["first"] or r["first"] != r["final"]:
            raise ValueError(key)
        n = len(a["fingers"][i].split(","))
        result = replay(prior[oid], a["phase"][i], *(a[k][i, :, :n] for k in ("has", "fn", "ft")))
        yield dict(
            run=run,
            object=oid,
            layout=int(layout),
            outcome=r["first"],
            sim_mu=r["mu"],
            visual=prior[oid],
            **result,
        )


def scores(rows):
    result = {"n": len(rows)}
    if not rows:
        return result
    for key in ("visual", "corrected"):
        delta = np.array([r[key] - r["sim_mu"] for r in rows])
        result[key] = dict(
            mae=float(np.mean(abs(delta))),
            over=int((delta > 0).sum()),
            over_rate=float(np.mean(delta > 0)),
            over_50pct=int(sum(r[key] >= 1.5 * r["sim_mu"] for r in rows)),
        )
    return result


def summary(rows):
    lost = [r for r in rows if r["outcome"] in ("lost_lift", "lost_hold") and r["visual"] > r["sim_mu"]]
    held = [r for r in rows if r["outcome"] == "held" and r["visual"] <= r["sim_mu"]]
    early = [r for r in lost if r["loss_tick"] is not None and r["down_tick"] is not None]
    return dict(
        all=scores(rows),
        objects=len({r["object"] for r in rows}),
        short=sum(r["frames"] < WINDOW for r in rows),
        initial_over=scores([r for r in rows if r["visual"] > r["sim_mu"]]),
        lost_over=scores(lost),
        early_down=len(early),
        early_closer=sum(abs(r["corrected"] - r["sim_mu"]) < r["visual"] - r["sim_mu"] for r in early),
        lead_ticks=[r["loss_tick"] - r["down_tick"] for r in early],
        held_without_over=len(held),
        held_false_down=sum(r["down_tick"] is not None for r in held),
    )


def main():
    device = require_5090()
    with SOURCE.open(encoding="utf-8-sig") as f:
        prior = {r["id"]: float(r["predicted"]) for r in csv.DictReader(f)}
    groups = {}
    rows = []
    for mode in ("fb", "fb_slip", "fb_finger"):
        part = [r for split in ("train", "test") for r in records(f"{mode}_{split}", prior)]
        groups[mode] = summary(part)
        rows.extend(part)
    if len(rows) != 841 or len({r["object"] for r in rows}) != 15:
        raise ValueError("历史首抓数量异常")
    groups["total"] = summary(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "replay.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(device=device, archive=REV, prior=str(SOURCE), groups=groups)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "旧仿真随机摩擦参数，按首次轨迹统计，三种控制方式共享布局。不能推断实物精度或抓取成功率。",
        "组别 条数 视觉MAE 修正MAE 高估数(前/后) 高估且掉落数 失联前下调数 其中误差减小数 无高估且拿稳时误下调数/总数",
    ]
    for name, g in groups.items():
        a = g["all"]
        v, c = a["visual"], a["corrected"]
        lines.append(
            f"{name} {a['n']} {v['mae']:.4f} {c['mae']:.4f} {v['over']}/{c['over']} "
            f"{g['lost_over']['n']} {g['early_down']} {g['early_closer']} {g['held_false_down']}/{g['held_without_over']}"
        )
    print("\n".join(lines))
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
