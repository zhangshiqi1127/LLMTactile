"""hundred-G：两个训练物体共同迭代一个程序，不冻结或替换正式策略。"""
import argparse
import ast
from collections import Counter
from pathlib import Path
import re
import shutil
import subprocess
from unittest.mock import patch

from risk_mvp.frontend import hundred_f as F, hundred_g_jobs as G, hundred_g_assets as A
from risk_mvp.frontend import hundred_g_contacts as contacts, local_regions, local_search, censor_k as K
from risk_mvp.frontend.hundred_g_jobs import ROOT, IDS, W, DEV, N, J
from risk_mvp.astra_model import POSE_E_MODEL, POSE_E_EFFORT

PARENT = G.ARCHIVE / "v2"
PARENT_SHA = "594b0fbdae8be9daccc8fd7ba8f704a737bb702afc2ef54a0b5b4881121db056"
EDITOR = ROOT / "editor"
LAUNCH = Path("risk_mvp/run_hundred_g.sh")
PROMPT = Path("risk_mvp/frontend/AGENT_hundred_g.md")
ROUNDS = 5
COUNT = N * len(DEV)


def seed_source():
    """把 F 的生成、打分和截断分开。只改 G 的工作副本，不改变已归档的程序。"""
    src = PARENT / "policy.py"
    if K.digest(src) != PARENT_SHA or K.read(PARENT / "feedback.json")["sha"] != PARENT_SHA:
        raise ValueError("必须从 F 完整第 2 轮继续")
    text = src.read_text().split("    # 稳定排序，平分保留原先后次序")[0]
    text = text.replace("def candidates(obs):\n    search = Search(obs)", "def propose_general(search):")
    text = text.replace(
        "def local_options(search, *, inclined=False):",
        "def local_options(search, *, inclined=False, pairs=None):",
    )
    text = text.replace(
        "    pairs = list(surface_pairs(search, inclined=inclined))",
        "    if pairs is None:\n        pairs = list(surface_pairs(search, inclined=inclined))",
    )
    text = text.replace(
        """    if weak_contact(search, preferred):
        for p in local_options(search):
            add(p)
""",
        "",
    )
    text = text.replace(
        """        if not any(np.isfinite(search.need(p)) for p in plans.values()):
            for p in local_options(search, inclined=True):
                add(p)
""",
        "",
    )
    return (
        text
        + """    return list(plans.values())


def propose_local(search, patches):
    # 通用起点。把局部拟合的切面交给原有的合拢曲线搜索，不指定哪根手指朝内。
    pairs = []
    for r in patches:
        axis = r['axis'] - r['slope'] * np.array([0.,0.,1.])
        axis /= np.linalg.norm(axis)
        span = r['span'] / np.hypot(1., r['slope'])
        pairs.append((r['uncertainty'] * (1. - r['confidence']), r['center'], axis, span))
    yield from local_options(search, inclined=True, pairs=pairs)
    yield from local_options(search, inclined=True)
    yield from local_options(search)


def cost(search, p, source, diagnostic):
    # 静力计算包含相对整体质心的力矩；排序不再重复按离中心的距离乘罚。
    return search.need(p)


def candidates(obs):
    from risk_mvp.frontend import local_search
    return local_search.candidates(obs, Search(obs), propose_local, propose_general, cost)


def plan(obs):
    return candidates(obs)[0][0]


def retry(obs, report):
    return None
"""
    )


def prepare():
    import genesis as gs

    F.E.X.verify()
    seed_source()
    A.restore()
    items = {o: A.inputs(o) for o in IDS}
    # 旧版的力学口径、观测、引擎都相同才可复用命中的历史计划。
    parent = K.read(F.ROOT / "protocol.json")
    if (
        parent["engine"] != str(gs.__version__)
        or parent["seeds"] != list(DEV)
        or parent["meshes"] != K.digest(J.ROOT / "prepare.json")
        or parent["inputs"] != K.digest(J.ROOT / "protocol.json")
        or parent["per_seed"] != N
        or parent["k"] != 8
        or parent["damage"]
        or parent["attempts"] != 1
    ):
        raise ValueError("与 F 已有场景不符")
    files = [
        __file__,
        G.__file__,
        A.__file__,
        contacts.__file__,
        local_regions.__file__,
        local_search.__file__,
        G.F.__file__,
        W.__file__,
        F.surface_cloud.__file__,
        F.surface_check.__file__,
        LAUNCH,
        PROMPT,
        A.META,
        "risk_mvp/codex_agent.sh",
        "risk_mvp/astra_model.py",
    ]
    digests = {Path(p).name: K.digest(p) for p in files}
    if any(
        parent["files"][Path(p).name] != K.digest(p)
        for p in [G.F.__file__, W.__file__, F.surface_cloud.__file__, F.surface_check.__file__]
    ):
        raise ValueError("F 执行器版本变化")
    K.freeze(
        ROOT / "protocol.json",
        dict(
            model=POSE_E_MODEL,
            effort=POSE_E_EFFORT,
            parent=PARENT_SHA,
            seeds=list(DEV),
            per_seed=N,
            k=8,
            attempts=1,
            damage=False,
            engine=str(gs.__version__),
            files=digests,
            previous=K.digest(F.ROOT / "protocol.json"),
            objects={
                o: dict(mesh=K.digest(p), mass_kg=it[o]["mass_kg"], mu=it[o]["mu"])
                for o, (it, p) in items.items()
            },
        ),
    )
    print("已核对两件训练资产与 F 第 2 轮，白瓷碗标称质量（估算 kg）", items[A.CHINA][0][A.CHINA]["mass_kg"], flush=True)


def winner(history):
    # 先看两件中较差的局部拿稳数，不能用单件进步或跨口成功代替。
    def key(r):
        s = [b["local_held"] for b in r["objects"].values()]
        return min(s), sum(s), r["held"], r["local_lift"], r["local_close"]

    return max(history, key=key, default=None)


def feedback_copy(report):
    # 不向策略编辑进程提供真实名称、编号、物性、资产或固定摆放。
    return {str(i): report["objects"][oid] for i, oid in enumerate(IDS, 1)}


def edit(folder, history):
    EDITOR.mkdir(parents=True, exist_ok=True)
    best = winner(history)
    code = (Path(best["path"]) / "policy.py").read_text() if best else seed_source()
    policy = EDITOR / "policy.py"
    policy.write_text(code)
    shutil.copyfile(PROMPT, EDITOR / "AGENTS.md")
    for name in [
        *F.INTERFACES,
        "frontend/local_regions.py",
        "frontend/local_search.py",
        "frontend/hundred_g_contacts.py",
    ]:
        p = Path("risk_mvp") / name
        (EDITOR / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, EDITOR / p)
    J.save(
        EDITOR / "history.json",
        dict(
            current=best["round"] if best else "F-v2",
            next_round=len(history) + 1,
            rounds=[{k: r[k] for k in ("round", "local_held", "held", "note")} for r in history],
        ),
    )
    if history:
        J.save(EDITOR / "best.json", feedback_copy(best))
        J.save(EDITOR / "last.json", feedback_copy(history[-1]))
        shutil.copyfile(Path(history[-1]["path"]) / "policy.py", EDITOR / "last.py")
    else:
        J.save(
            EDITOR / "best.json",
            {"1": K.read(PARENT / "feedback.json")["objects"][A.PLASTIC], "2": dict(status="本轮加入，暂无反馈")},
        )
    for f in ("notes.txt", "STOP"):
        (EDITOR / f).unlink(missing_ok=True)
    log = folder / "agent.log"
    with log.open("w") as out:
        subprocess.run(["bash", str(LAUNCH), "edit"], stdout=out, stderr=subprocess.STDOUT, check=True)
    head = log.read_text(errors="replace").splitlines()[:20]
    if not any(f"model {POSE_E_MODEL}, reasoning effort {POSE_E_EFFORT}" in line for line in head):
        raise ValueError("模型配置不符")
    for line in head:
        field = re.match(r"^(model|reasoning effort):\s*(\S+)", line.strip(), re.I)
        if field and field[2] != (POSE_E_MODEL if field[1].lower() == "model" else POSE_E_EFFORT):
            raise ValueError("禁止模型降级")
    if len(history) >= 2 and (EDITOR / "STOP").exists():
        return False
    note = (EDITOR / "notes.txt").read_text().strip()
    tree = ast.parse(policy.read_text())
    funcs = {x.name for x in tree.body if isinstance(x, ast.FunctionDef)}
    if not {"cost", "propose_local", "propose_general", "candidates", "plan"} <= funcs:
        raise ValueError("缺少独立候选和打分接口")
    if (
        not note
        or ast.dump(tree) == ast.dump(ast.parse(code))
        or any(name in policy.read_text() for name in (A.CHINA, *A.NAMES.values()))
    ):
        raise ValueError("缺少通用策略改动或依据")
    F.E.check_edit(policy, history)
    shutil.copyfile(policy, folder / "policy.py")
    (folder / "notes.txt").write_text(note)
    J.save(folder / "version.json", dict(sha=K.digest(policy), parent=best["sha"] if best else PARENT_SHA))
    return True


def summarize_object(folder, oid):
    counts = Counter()
    reasons = Counter()
    count = Counter()
    examples = {}
    for seed in DEV:
        batch = G.batch_folder(folder, oid, seed)
        data = K.read(batch / "plans.json")
        with patch.object(W, "ROOT", ROOT):
            rows, _, origin = W.results(folder, oid, seed)
        if len(data["audits"]) != N:
            raise ValueError("候选审计缺失")
        if origin != folder.name:
            count["reused"] += N
        for row, log in zip(rows, data["audits"], strict=True):
            candidates = log["proposals"]
            chosen = candidates[log["selected"]]
            local = [c for c in candidates if c["source"] == "local"]
            count["regions"] += bool(log["regions"])
            count["proposed"] += bool(local)
            count["qualified"] += any(c["score"] is not None for c in local)
            count["selected"] += chosen["source"] == "local" and chosen["score"] is not None
            count["no_score"] += chosen["score"] is None
            for c in local:
                reasons.update(c.get("reasons", []))
                reasons[c["status"]] += 1
            actual = row.get("contacts")
            if actual is None:
                if not origin.startswith("F-"):
                    raise ValueError("本轮缺少实测接触记录")
                count["no_contacts_log"] += 1
            pairs = {
                p: set(contacts.local_pairs(actual[p])) if actual is not None else set()
                for p in contacts.PHASES
            }
            # 仅要求同一对手指在三个时点均显示同侧对夹，不据此声称全程无间断。
            held = row["first"] == "held"
            counts[row["first"]] += 1
            count["held"] += held
            count["local_close"] += bool(pairs["close"])
            count["local_lift"] += bool(pairs["close"] & pairs["lift"])
            persistent = set.intersection(*pairs.values())
            count["local_held"] += held and bool(persistent)
            att = row["attempts"][0]
            label = chosen["source"] + "_" + row["first"]
            if label not in examples:
                examples[label] = dict(
                    hand=att["plan"]["finger_set"],
                    loss=att["first_loss"],
                    lift_mm=round(att["lift_m"] * 1000, 2),
                    before_mm=round(att["approach_shift_mm"], 2),
                    close_mm=round(att["close_shift_mm"], 2),
                    pairs={p: sorted(v) for p, v in pairs.items()},
                    predicted=chosen.get("reasons"),
                    static_need=chosen.get("static_need"),
                    actual_contacts=actual,
                    chosen=chosen,
                    best_local=min(
                        local, key=lambda x: (x.get("rank", 99), len(x.get("reasons", []))), default=None
                    ),
                )
    if sum(counts.values()) != COUNT:
        raise ValueError("训练回合不全")
    return dict(count, counts=dict(counts), local_diagnostics=dict(reasons), examples=examples)


def summarize(folder, n):
    info = K.read(folder / "version.json")
    objects = {oid: summarize_object(folder, oid) for oid in IDS}
    totals = {
        k: sum(b[k] for b in objects.values()) for k in ("held", "local_held", "local_lift", "local_close")
    }
    return dict(
        **info,
        **totals,
        objects=objects,
        path=str(folder),
        round=n,
        note=(folder / "notes.txt").read_text().strip(),
    )


def finish(history):
    best = winner(history)
    src = Path(best["path"]) / "policy.py"
    if K.digest(src) != best["sha"]:
        raise ValueError("选定版本不符")
    shutil.copyfile(src, ROOT / "candidate.py")
    lines = [
        "# hundred-G · 两件物体联合开发局部夹取",
        "",
        f"选定第 {best['round']} 轮。首次拿稳 {best['held']}/{2*COUNT}，其中同侧对夹且拿稳 {best['local_held']} 次。",
        "每轮同一程序，每件 48 次。k=8，关闭判损，不重试。两件都用于训练，不代表留出成绩。",
        "局部候选由独立搜索给出。同侧对夹按实际受力触点诊断，合拢、提起、保持结束都需出现同一对内外侧触点。",
        "",
        "| 轮 | 物体 | 找到局部区域 | 提出局部抓姿 | 局部有分 | 选中局部 | 全无评分回退 | 合拢同侧 | 提起仍同侧 | 同侧且拿稳 | 总拿稳 | 复用 | 缺触点记录 |",
        "|---|---|" + "---:|" * 11,
    ]
    for r in history:
        for oid, m in r["objects"].items():
            keys = (
                "regions",
                "proposed",
                "qualified",
                "selected",
                "no_score",
                "local_close",
                "local_lift",
                "local_held",
                "held",
                "reused",
                "no_contacts_log",
            )
            lines.append(
                f"| {r['round']} | {A.NAMES[oid]} | " + " | ".join(str(m.get(k, 0)) for k in keys) + " |"
            )
    lines.extend(["", "## 选中版本的失败分类", ""])
    for oid, m in best["objects"].items():
        c = Counter(m["counts"])
        lines.append(
            f"- {A.NAMES[oid]}共 {COUNT} 次，拿稳 {m['held']}，提前触碰 {c['pre_touch']}，手指未触及 {c['never_touched']}，合拢失联 {c['lost_close']}，提起失联 {c['lost_lift']}，保持失联 {c['lost_hold']}，未抬高 {c['no_lift']}，碰桌 {c['table']}，不可达 {c['ik_unreachable']}。"
        )
        lines.append(f"  局部候选诊断（按候选计，可重叠） `{m['local_diagnostics']}`")
    lines += [
        "",
        "白瓷圆碗为独立补充资产，质量和摩擦为参考估算。旧缓存没有接触快照时只计入总拿稳。",
        f"仅保存训练候选 `{best['sha']}`，不替换正式策略。5090 目录 `{ROOT}`。",
    ]
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n")
    J.save(
        ROOT / "selected.json",
        dict(
            round=best["round"],
            sha=best["sha"],
            parent=PARENT_SHA,
            held=best["held"],
            local_held=best["local_held"],
            ids=IDS,
        ),
    )
    print(lines[2], flush=True)


def optimize(cpu, gpu):
    if (ROOT / "selected.json").exists():
        if K.read(ROOT / "selected.json")["sha"] != K.digest(ROOT / "candidate.py"):
            raise ValueError("已选版本已变动")
        print("G 已结束")
        return
    history = []
    for n in range(1, ROUNDS + 1):
        folder = ROOT / "rounds" / f"v{n}"
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / "version.json").exists():
            print("第", n, "轮编辑，日志在", folder / "agent.log", flush=True)
            if not edit(folder, history):
                break
        version = K.read(folder / "version.json")
        if version["sha"] != K.digest(folder / "policy.py") or version["parent"] != (
            winner(history)["sha"] if history else PARENT_SHA
        ):
            raise ValueError("版本与父程序不一致")
        if not (folder / "feedback.json").exists():
            G.evaluate(folder, cpu, gpu)
        result = summarize(folder, n)
        J.save(folder / "feedback.json", result)
        history.append(result)
        print(n, "拿稳", result["held"], "同侧且拿稳", result["local_held"], flush=True)
        if result["local_held"] == len(IDS) * COUNT or n - winner(history)["round"] >= 2:
            break
    finish(history)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", type=int, choices=range(1, 33), required=True)
    parser.add_argument("--gpu", type=int, choices=range(1, 5), required=True)
    args = parser.parse_args()
    print(F.D.P.require_5090(), "并行选姿", args.cpu, "仿真批次", args.gpu, flush=True)
    prepare()
    optimize(args.cpu, args.gpu)


if __name__ == "__main__":
    main()
