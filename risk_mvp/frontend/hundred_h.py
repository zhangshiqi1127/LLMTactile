"""从 G 第三轮单独改进局部夹持。两秒离台与原判据读同一回合，H 不改原策略。"""
import argparse
import ast
from collections import Counter
from pathlib import Path
import re
import shutil
import subprocess
from unittest.mock import patch

from risk_mvp.frontend import hundred_g as G, hundred_g_jobs as jobs, hundred_h_hold as hold
from risk_mvp.frontend.hundred_g_jobs import A, DEV, F, J, K, N, W, record_contacts

ROOT = Path("outputs/risk_mvp/hundred_H")
PARENT = G.ROOT / "rounds/v3"
OID = A.PLASTIC
LAUNCH = Path("risk_mvp/run_hundred_h.sh")
PROMPT = Path("risk_mvp/frontend/AGENT_hundred_h.md")
EDITOR = ROOT / "editor"
COUNT = len(DEV) * N

INITIAL = """def h_local(search, patches):
    yield from g_local(search, patches)


def h_cost(search, p, diagnostic):
    return g_cost(search, p, "local", diagnostic)
"""

# 保留原程序和常规分支；新函数只作用于有几何依据的局部候选。
BRIDGE = """
g_local = propose_local
g_cost = cost
"""
ADAPTER = """
def propose_local(search, patches):
    search._h_active = bool(patches)
    if search._h_active:
        return h_local(search, patches)
    return g_local(search, patches)


def cost(search, p, source, diagnostic):
    if source == 'local' and getattr(search, '_h_active', False):
        return h_cost(search, p, diagnostic)
    return g_cost(search, p, source, diagnostic)
"""


def parent():
    version = K.read(PARENT / "version.json")
    report = K.read(PARENT / "feedback.json")
    sha = K.digest(PARENT / "policy.py")
    if version["sha"] != sha or report["sha"] != sha or report["round"] != 3:
        raise ValueError("G 第三轮程序和反馈版本不符")
    obj = report["objects"][OID]
    if sum(obj["counts"].values()) != COUNT or obj["counts"].get("held", 0) != obj["held"]:
        raise ValueError("G 第三轮塑料碗记录不完整")
    return sha, obj


def differences():
    """按源码比较前两次迭代。只报告改动过的函数，不把相关性当成因果。"""

    def signatures(path):
        return {
            x.name: ast.dump(x)
            for x in ast.parse(path.read_text()).body
            if isinstance(x, (ast.FunctionDef, ast.ClassDef))
        }

    changed = []
    versions = PARENT.parent
    for i in (2, 3):
        current = versions / f"v{i}"
        prior = versions / f"v{i-1}"
        if not (prior / "policy.py").is_file() or not (current / "policy.py").is_file():
            continue
        a, b = signatures(prior / "policy.py"), signatures(current / "policy.py")
        names = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        changed.append(f"G 第 {i-1} → {i} 轮改动的函数或类 {'、'.join(names) or '无'}")
    return changed


def prepare():
    import genesis as gs

    G.F.E.X.verify()
    sha, baseline = parent()
    items, path = A.inputs(OID)
    old = K.read(G.ROOT / "protocol.json")
    item = items[OID]
    if (
        old["engine"] != str(gs.__version__)
        or old["objects"][OID] != dict(mesh=K.digest(path), mass_kg=item["mass_kg"], mu=item["mu"])
        or old["seeds"] != list(DEV)
        or old["per_seed"] != N
        or old["attempts"] != 1
        or old["damage"]
        or old["k"] != 8
    ):
        raise ValueError("G 的抓取条件发生变化")
    files = [
        __file__,
        hold.__file__,
        G.__file__,
        jobs.__file__,
        A.__file__,
        F.__file__,
        W.__file__,
        G.contacts.__file__,
        G.local_regions.__file__,
        G.local_search.__file__,
        G.F.surface_cloud.__file__,
        G.F.surface_check.__file__,
        LAUNCH,
        PROMPT,
        "risk_mvp/astra_model.py",
        "risk_mvp/codex_agent.sh",
    ]
    digests = {Path(p).name: K.digest(p) for p in files}
    for name, expected in old["files"].items():
        if name in digests and digests[name] != expected:
            raise ValueError(f"G 依赖变化 {name}")
    ROOT.mkdir(parents=True, exist_ok=True)
    K.freeze(
        ROOT / "protocol.json",
        dict(
            parent=sha,
            feedback=K.digest(PARENT / "feedback.json"),
            old=K.digest(G.ROOT / "protocol.json"),
            oid=OID,
            model=G.POSE_E_MODEL,
            effort=G.POSE_E_EFFORT,
            seeds=list(DEV),
            per_seed=N,
            hold_ticks=120,
            k=8,
            damage=False,
            attempts=1,
            files=digests,
        ),
    )
    print(f"起点 G v3 {sha}，塑料碗原判据 {baseline['held']}/{COUNT}", flush=True)
    for line in differences():
        print(line, flush=True)


def validate_patch(text):
    # 编辑器只交付局部分支的函数定义，不能重新定义原有函数或覆盖全局配置。
    tree = ast.parse(text)
    names = set()
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or not node.name.startswith("h_") or node.decorator_list:
            raise ValueError("只允许 h_ 开头的局部函数")
        if node.name in names:
            raise ValueError("局部函数名重复")
        names.add(node.name)
    if not {"h_local", "h_cost"} <= names:
        raise ValueError("缺少局部生成或评分函数")
    if any(isinstance(n, (ast.Global, ast.Nonlocal)) for n in ast.walk(tree)):
        raise ValueError("不能修改共享状态")
    if OID in text or any(x in text for x in A.NAMES.values()):
        raise ValueError("不允许指定物体")
    return ast.dump(tree)


def best(history):
    return max(
        history, key=lambda r: (r["local_held"], r["held"], r["local_lift"], r["local_close"]), default=None
    )


def edit(folder, history):
    selected = best(history)
    sha, previous = parent()
    current = (Path(selected["path"]) / "local.py").read_text() if selected else INITIAL
    EDITOR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PROMPT, EDITOR / "AGENTS.md")
    shutil.copyfile(PARENT / "policy.py", EDITOR / "original.py")
    (EDITOR / "local.py").write_text(current)
    (EDITOR / "adapter.txt").write_text(BRIDGE + ADAPTER)
    for name in [
        *G.F.INTERFACES,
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
            current=selected["round"] if selected else "G-v3",
            next_round=len(history) + 1,
            rounds=[
                {k: v[k] for k in ("round", "held", "local_held", "old_held", "note")} for v in history
            ],
        ),
    )
    J.save(EDITOR / "best.json", selected["details"] if selected else previous)
    if history:
        J.save(EDITOR / "last.json", history[-1]["details"])
        shutil.copyfile(Path(history[-1]["path"]) / "local.py", EDITOR / "last.py")
    for filename in ("notes.txt", "STOP"):
        (EDITOR / filename).unlink(missing_ok=True)
    log = folder / "agent.log"
    with log.open("w") as out:
        subprocess.run(["bash", str(LAUNCH), "edit"], stdout=out, stderr=subprocess.STDOUT, check=True)
    header = log.read_text(errors="replace").splitlines()[:20]
    if not any(f"model {G.POSE_E_MODEL}, reasoning effort {G.POSE_E_EFFORT}" in line for line in header):
        raise ValueError("模型版本错误")
    for line in header:
        m = re.match(r"^(model|reasoning effort):\s*(\S+)", line.strip(), re.I)
        if m and m[2] != (G.POSE_E_MODEL if m[1].lower() == "model" else G.POSE_E_EFFORT):
            raise ValueError("不允许模型降级")
    if len(history) >= 2 and (EDITOR / "STOP").is_file():
        return False
    delta = (EDITOR / "local.py").read_text()
    note = (EDITOR / "notes.txt").read_text().strip()
    if not note or validate_patch(delta) == validate_patch(current):
        raise ValueError("本轮没有有效的局部改动或说明")
    policy = folder / "policy.py"
    policy.write_text((PARENT / "policy.py").read_text() + "\n" + BRIDGE + "\n" + delta + "\n" + ADAPTER)
    G.F.E.check_edit(policy, history)
    (folder / "local.py").write_text(delta)
    (folder / "notes.txt").write_text(note)
    J.save(
        folder / "version.json",
        dict(
            parent=selected["sha"] if selected else sha,
            sha=K.digest(policy),
            local=K.digest(folder / "local.py"),
        ),
    )
    return True


def reuse(oid, seed, key):
    if oid != OID or seed not in DEV:
        raise ValueError("仅允许当前单碗训练")
    # G 和 F 缺少逐帧证据，不得拿旧标签冒充新判据。H 的完全相同批次可续用。
    return (ROOT / "cache" / oid / str(seed) / f"{key}.json").is_file()


def simulate(directory, oid, seed):
    if oid != OID or seed not in DEV:
        raise ValueError("禁止评测其它物体或种子")
    batch = jobs.batch_folder(directory, oid, seed)
    with patch.object(F, "ROOT", ROOT), record_contacts(), hold.record_hold(), A.scene_for(oid, batch):
        F.simulate_batch(directory, oid, [seed])


def evaluate(folder, cpu, gpu):
    with patch.multiple(jobs, ROOT=ROOT, IDS=(OID,), simulate=simulate, reuse=reuse):
        jobs.evaluate(folder, cpu, gpu)


def summarize(folder, n):
    version = K.read(folder / "version.json")
    counts = Counter()
    counts_old = Counter()
    examples = {}
    by_seed = {}
    refs = []
    for seed in DEV:
        plans = K.read(jobs.batch_folder(folder, OID, seed) / "plans.json")
        with patch.object(W, "ROOT", ROOT):
            rows, _, source = W.results(folder, OID, seed)
        if source != folder.name:
            counts["reused"] += N
        by_seed[str(seed)] = 0
        for row, audit in zip(rows, plans["audits"], strict=True):
            state = row["hold_check"]
            if state["frames"] != 120 or state["hz"] != 60 or len(state["trace"]) != 120:
                raise ValueError("缺少连续两秒的观测")
            old = row["first"] == "held"
            counts_old[row["first"]] += 1
            picked = audit["proposals"][audit["selected"]]
            touches = row["contacts"]
            pairs = {p: set(G.contacts.local_pairs(touches[p])) for p in G.contacts.PHASES}
            same = set.intersection(*pairs.values())
            good = state["held"]
            counts["old_held"] += old
            counts["held"] += good
            counts["local_held"] += good and bool(same)
            counts["local_close"] += bool(pairs["close"])
            counts["local_lift"] += bool(pairs["close"] & pairs["lift"])
            counts["no_lift_pass"] += good and row["first"] == "no_lift"
            counts["old_only"] += old and not good
            counts["not_clear"] += state["min_clearance_mm"] <= 0
            counts["support"] += bool(state["start"]["support"] or state["support_frames"])
            counts["lost_grip"] += not state["start"]["grip"] or state["grip_lost_frames"] > 0
            counts["local_selected"] += picked["source"] == "local" and picked["score"] is not None
            by_seed[str(seed)] += int(good)
            att = row["attempts"][0]
            brief = dict(
                old=row["first"],
                held=good,
                local_held=good and bool(same),
                source=picked["source"],
                hand=att["plan"]["finger_set"],
                first_loss=att["first_loss"],
                min_clearance_mm=round(state["min_clearance_mm"], 3),
                touching_support=bool(state["start"]["support"] or state["support_frames"]),
                lost_grip=not state["start"]["grip"] or state["grip_lost_frames"] > 0,
                wrist_lift_mm=round(state["wrist_lift_mm"], 2),
                center_lift_mm=round(state["center_lift_mm"], 2),
                tilt_deg=round(state["tilt_deg"], 2),
            )
            refs.append(brief)
            label = f"{picked['source']}_{row['first']}_{good}_{bool(same)}"
            if label not in examples:
                examples[label] = dict(brief, prediction=picked, actual=touches)
    if len(refs) != COUNT:
        raise ValueError("需完成两批全部 48 个摆放")
    details = dict(counts=dict(counts), old_counts=dict(counts_old), trials=refs, examples=examples)
    return dict(
        **version,
        path=str(folder),
        round=n,
        by_seed=by_seed,
        details=details,
        note=(folder / "notes.txt").read_text().strip(),
        **counts,
    )


def finish(history):
    selected = best(history)
    folder = Path(selected["path"])
    for src, dst, key in [("policy.py", "candidate.py", "sha"), ("local.py", "local.py", "local")]:
        if K.digest(folder / src) != selected[key]:
            raise ValueError("候选程序已改变")
        shutil.copyfile(folder / src, ROOT / dst)
    lines = [
        "# hundred-H · 塑料碗局部夹持",
        "",
        f"选定第 {selected['round']} 轮。完整离台且保持 {selected['held']}/{COUNT}，其中同侧对夹 {selected['local_held']}/{COUNT}。",
        "只在训练物体上优化。单次首抓，k=8，不判损，不重试。保持起点及随后 120 个控制步的网格最低点均须高于桌面，不能接触支撑面，且有手指持续承力。",
        "允许物体自然转动和换指。旧成绩沿用中心抬升超过 35 mm 等条件，两种统计来自同一回合。",
        "",
        "| 轮 | 完整离台拿稳 | 其中同侧 | 原判据拿稳 | 原未抬够中通过 | 原通过但未全程离台拿稳 | 最低点未离台 | 触碰支撑面 | 失去承力 | 复用 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in history:
        keys = (
            "held",
            "local_held",
            "old_held",
            "no_lift_pass",
            "old_only",
            "not_clear",
            "support",
            "lost_grip",
        )
        lines.append(
            f"| {r['round']} | " + " | ".join(str(r[k]) for k in keys) + f" | {r.get('reused',0)} |"
        )
    lines += [
        "",
        "每轮 48 次，失败原因可重叠。同侧对夹依据合拢、提起、保持结束时同一对手指的实际接触判断。",
        "",
        f"起点为 hundred-G 第 3 轮，旧判据塑料碗拿稳 {parent()[1]['held']}/48，旧记录不足以计算完整离台成绩。",
        *differences(),
        "",
        f"5090 目录 `{ROOT}`。候选 `{selected['sha']}`。未替换原程序，未验证其它物体。",
    ]
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n")
    J.save(
        ROOT / "selected.json",
        dict(
            round=selected["round"],
            sha=selected["sha"],
            parent=parent()[0],
            oid=OID,
            held=selected["held"],
            local_held=selected["local_held"],
            old_held=selected["old_held"],
        ),
    )
    print(lines[2], flush=True)


def optimize(cpu, gpu):
    if (ROOT / "selected.json").exists():
        if K.read(ROOT / "selected.json")["sha"] != K.digest(ROOT / "candidate.py"):
            raise ValueError("候选程序校验失败")
        print("H 已完成")
        return
    history = []
    for n in range(1, G.ROUNDS + 1):
        folder = ROOT / "rounds" / f"v{n}"
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / "version.json").exists():
            print("第", n, "轮编辑，日志见", folder / "agent.log", flush=True)
            if not edit(folder, history):
                break
        v = K.read(folder / "version.json")
        if (
            v["parent"] != (best(history)["sha"] if history else parent()[0])
            or v["sha"] != K.digest(folder / "policy.py")
            or v["local"] != K.digest(folder / "local.py")
        ):
            raise ValueError("父程序或局部改动不一致")
        if not (folder / "feedback.json").exists():
            evaluate(folder, cpu, gpu)
        r = summarize(folder, n)
        J.save(folder / "feedback.json", r)
        history.append(r)
        print(n, "离台拿稳", r["held"], "同侧且拿稳", r["local_held"], "旧判据", r["old_held"], flush=True)
        if r["local_held"] == COUNT or n - best(history)["round"] >= 2:
            break
    finish(history)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", type=int, choices=range(1, 33), required=True)
    parser.add_argument("--gpu", type=int, choices=(1, 2), required=True)
    args = parser.parse_args()
    print(jobs.D.P.require_5090(), "CPU并行", args.cpu, "仿真批次", args.gpu, flush=True)
    prepare()
    optimize(args.cpu, args.gpu)


if __name__ == "__main__":
    main()
