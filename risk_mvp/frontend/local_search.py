"""独立提出局部和常规候选。抓姿参数及排序代价来自策略，物理诊断单独保存。"""
import json
import numpy as np

from risk_mvp.frontend import api, grasp_need, kin, local_regions
from risk_mvp.frontend.hundred_g_contacts import local_pairs


def inspect_plan(obs, plan):
    r = kin.check(obs, plan, return_contact_pose=True)
    center = obs["center"]
    touch = {
        f: dict(point=(np.asarray(t["point"]) - center).tolist(), normal_in=t["normal_in"], tick=t["tick"])
        for f, t in r["touch"].items()
    }
    reasons = []
    if r["predicted"] != "ok":
        reasons.append(r["predicted"])
    if r["descend_touch_bodies"]:
        reasons.append("entry_blocked")
    if r["table_while_closing"]:
        reasons.append("closing_blocked")
    if r["never_touched"] and "never_touched" not in reasons:
        reasons.append("never_touched")
    # 不能把局部片区当成整件物体的重心。无静力解也必须如实记录。
    need = None
    if not r["never_touched"]:
        val = grasp_need.grasp_need(r["touch"], center + np.mean(obs["points"], axis=0))
        if np.isfinite(val):
            need = float(val)
        else:
            reasons.append("no_static_balance")
    return dict(
        reasons=reasons,
        static_need=need,
        touch=touch,
        opposing_pairs=local_pairs(touch),
        missing=r["never_touched"],
        path_hits=r["descend_touch_bodies"],
        env_gap=r["gap_table_m"],
        closing_gap=r["gap_closing_m"],
    )


def evaluate(obs, search, propose_local, propose_general, cost):
    """两个生成器均在同一观测上运行。排序前收集全部输出，分支名不等于实际接触。"""
    patches = local_regions.regions(obs)
    log = []
    eligible = []
    seen = set()
    for source, proposals in (
        ("local", propose_local(search, patches)),
        ("general", propose_general(search)),
    ):
        for plan in proposals:
            entry = dict(source=source, plan=plan, score=None)
            pos = len(log)
            log.append(entry)
            _, error = api.validate(plan)
            if error or "forces" in plan:
                entry.update(status="invalid", reason=error or "不能设置力度")
                continue
            signature = json.dumps(plan, sort_keys=True, default=lambda x: np.asarray(x).tolist())
            if signature in seen:
                entry.update(status="duplicate")
                continue
            seen.add(signature)
            diagnostic = inspect_plan(obs, plan)
            entry.update(diagnostic)
            # 排名可以反映实际试抓反馈。它与静力估计分开，不作为施力指令。
            score = float(cost(search, plan, source, diagnostic))
            if np.isnan(score) or score == -np.inf:
                raise ValueError("无效的候选代价")
            if np.isfinite(score):
                entry["score"] = score
            entry["status"] = "not_selected" if np.isfinite(score) else "rejected"
            eligible.append((score, pos))
    eligible.sort()
    if len(eligible) < 4:
        raise ValueError("不足 4 个不同的合法计划")
    # 保留两条分支各自的最佳候选。最终胜者仍完全由策略给出的代价决定。
    kept = eligible[:8]
    if len(eligible) > 8 and len({log[i]["source"] for _, i in kept}) == 1:
        other = next(
            (row for row in eligible[8:] if log[row[1]]["source"] != log[kept[0][1]]["source"]), None
        )
        if other is not None:
            kept[-1] = other
    for rank, (_, i) in enumerate(kept):
        log[i]["rank"] = rank
    best = kept[0][1]
    log[best]["status"] = "selected" if log[best]["score"] is not None else "all_rejected_fallback"
    ranked = [(log[i]["plan"], score) for score, i in kept]
    return ranked, dict(regions=patches, proposals=log, selected=best)


def candidates(obs, search, propose_local, propose_general, cost):
    return evaluate(obs, search, propose_local, propose_general, cost)[0]
