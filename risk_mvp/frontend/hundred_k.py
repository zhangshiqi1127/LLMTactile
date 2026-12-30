"""以 E v5 为起点，按 59 件训练物体的完整首抓记录优化 PoseCoder。"""
import argparse
import ast
from collections import Counter
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from risk_mvp.astra_model import POSE_E_MODEL, POSE_E_EFFORT
from risk_mvp.frontend import hundred_e as E, hundred_k_jobs as jobs, hundred_k_geometry as geometry
from risk_mvp.frontend.hundred_k_jobs import ROOT, TOTAL, W, D, H, J, K, DEV, N, archive, data, train

PROMPT = Path("risk_mvp/frontend/AGENT_hundred_k.md")
LAUNCH = Path("risk_mvp/run_hundred_k.sh")
EDITOR = ROOT / "editor"
SEED = ROOT / "seed.py"
INTERFACES = [*E.INTERFACES, "frontend/hundred_k_geometry.py", "frontend/surface_check.py"]


def object_feedback(batches):
    counts, hands = Counter(), Counter()
    by_seed, heights = {}, []
    invalid = 0
    for seed in DEV:
        rows, picks = batches[seed]
        if len(picks) != N:
            raise ValueError("候选记录不完整")
        labels = Counter(r["first"] for r in rows)
        counts.update(labels)
        by_seed[str(seed)] = labels["held"]
        invalid += sum(all(n is None for n in p["needs"]) for p in picks)
        for row in rows:
            plan = row["attempts"][0]["plan"]
            hands[plan["finger_set"]] += 1
            heights.append(plan["offset"][2] * 1000)
    return dict(
        held=counts["held"],
        counts=dict(counts),
        hands=dict(hands),
        by_seed=by_seed,
        no_finite_candidate=invalid,
        median_wrist_z_mm=round(float(np.median(heights)), 1),
    )


def reference():
    """只读 E 的训练反馈。居中改变的训练物体仅取 J 的原判据，不读取测试批次。"""
    old = K.read(archive.PARENT / "rounds/v5/feedback.json")
    if old["sha"] != archive.PARENT_SHA or old["round"] != 5:
        raise ValueError("需要 E v5 的训练反馈")
    objects = {}
    for oid in train():
        if oid in data.CENTERED:
            batches = {}
            for seed in DEV:
                plan, result = jobs.centered(oid, seed)
                batches[seed] = result["records"], plan["picks"]
            obj = object_feedback(batches)
        else:
            obj = old["objects"][oid]
        if sum(obj["counts"].values()) != len(DEV) * N:
            raise ValueError(f"{oid} 缺少起点数据")
        objects[oid] = dict(obj, delta=None)
    return objects


def prepare():
    import genesis as gs

    E.X.verify()
    source = archive.parent()
    parent = K.read(archive.PARENT / "protocol.json")
    if (
        parent["engine"] != str(gs.__version__)
        or parent["damage"]
        or parent["attempts"] != 1
        or parent["k"] != 8
        or parent["per_seed"] != N
        or parent["seeds"] != list(DEV)
        or parent["inputs"] != K.digest(J.ROOT / "protocol.json")
        or parent["meshes"] != K.digest(J.ROOT / "prepare.json")
        or parent["files"]["hundred_e_jobs.py"] != K.digest(W.__file__)
    ):
        raise ValueError("E 的执行环境或训练输入已改变")
    for oid in train():
        W.inputs(oid)
    ROOT.mkdir(parents=True, exist_ok=True)
    ref = reference()
    K.freeze(ROOT / "reference.json", ref)
    SEED.write_text(geometry.adapt(source.read_text()))
    files = [
        __file__,
        jobs.__file__,
        geometry.__file__,
        geometry.surface_check.__file__,
        E.__file__,
        W.__file__,
        data.__file__,
        data.SPLIT,
        PROMPT,
        LAUNCH,
        "risk_mvp/codex_agent.sh",
        "risk_mvp/astra_model.py",
        "risk_mvp/frontend/kin.py",
    ]
    K.freeze(
        ROOT / "protocol.json",
        dict(
            start=archive.PARENT_SHA,
            seed_sha=K.digest(SEED),
            reference=K.digest(ROOT / "reference.json"),
            parent=K.digest(archive.PARENT / "protocol.json"),
            model=POSE_E_MODEL,
            effort=POSE_E_EFFORT,
            train=train(),
            seeds=list(DEV),
            per_seed=N,
            k=8,
            damage=False,
            attempts=1,
            engine=str(gs.__version__),
            files={Path(p).name: K.digest(p) for p in files},
        ),
    )
    print("已核对 E v5 和 59 件训练网格，现有同摆放记录拿稳", sum(x["held"] for x in ref.values()), "/", TOTAL, flush=True)
    return ref


def snapshot(folder, history, ref):
    # 借用 E 的隔离编辑区、模型校验、查重和父版本校验，不修改 E 的任何文件。
    EDITOR.mkdir(parents=True, exist_ok=True)
    J.save(EDITOR / "reference.json", ref)
    if not history:
        J.save(EDITOR / "best.json", ref)

    def save(path, record):
        if path == EDITOR / "history.json" and not history:
            record["current"] = "hundred-E v5"
        J.save(path, record)

    with patch.multiple(
        E,
        J=SimpleNamespace(save=save),
        C_POLICY=SEED,
        start_hash=lambda: K.digest(SEED),
        EDITOR=EDITOR,
        LAUNCH=LAUNCH,
        PROMPT=PROMPT,
        INTERFACES=INTERFACES,
    ), patch.object(W, "train", train):
        return E.snapshot(folder, history)


def verify_edit(folder, history):
    version = K.read(folder / "version.json")
    src = folder / "policy.py"
    expected = E.winner(history)["sha"] if history else K.digest(SEED)
    if version["sha"] != K.digest(src) or version["parent"] != expected:
        raise ValueError("策略版本不匹配")
    tree = ast.parse(src.read_text())
    calls = {ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    if not {"hundred_k_geometry.Hull", "self.hull.check", "self.hull.env.vertical_gap"} <= calls:
        raise ValueError("策略未保留支座检查接口")
    if "kin.check" in calls or "kin.ObjectHull" in calls or E.code(src) == E.code(SEED):
        raise ValueError("不允许绕开支座几何或重复起点")
    return version


def summarize(folder, history, ref, version):
    objects, reused = {}, 0
    best = E.winner(history)
    previous = best["objects"] if best else ref
    with patch.object(W, "ROOT", ROOT):
        for oid in train():
            batches = {}
            for seed in DEV:
                rows, picks, origin = W.results(folder, oid, seed)
                batches[seed] = rows, picks
                if origin != folder.name:
                    reused += N
            item = object_feedback(batches)
            item["delta"] = item["held"] - previous[oid]["held"]
            objects[oid] = item
    if len(objects) != 59 or sum(sum(o["counts"].values()) for o in objects.values()) != TOTAL:
        raise ValueError("只允许整轮 59 件双种子反馈")
    return dict(
        **version,
        round=len(history) + 1,
        path=str(folder),
        objects=objects,
        held=sum(o["held"] for o in objects.values()),
        zero=sum(o["held"] == 0 for o in objects.values()),
        invalid=sum(o["no_finite_candidate"] for o in objects.values()),
        reused=reused,
        note=(folder / "notes.txt").read_text().strip(),
    )


def freeze(history, ref):
    best = E.winner(history)
    source = Path(best["path"]) / "policy.py"
    if len(history) < 2 or K.digest(source) != best["sha"] or set(best["objects"]) != set(train()):
        raise ValueError("缺少完整迭代或冻结文件不匹配")
    tmp = ROOT / "frozen.tmp"
    shutil.copyfile(source, tmp)
    tmp.replace(ROOT / "frozen.py")
    base = sum(o["held"] for o in ref.values())
    change = best["held"] - base
    lines = [
        "# hundred-K · 绿色方块碰撞几何与通用抓姿",
        "",
        "每轮 59 件各 48 次，E 原首抓判据，k=8，不重试、不判损。未评测测试集。",
        f"E v5 同摆放已有记录 {base}/{TOTAL}（{base/TOTAL:.2%}），居中物体沿用 J。",
        f"K 最佳为第 {best['round']} 轮，拿稳 {best['held']}/{TOTAL}（{best['held']/TOTAL:.2%}），变化 {change:+d} 次（{100*change/TOTAL:+.2f} 个百分点）。原 E 保留。",
        "",
        "| 轮次 | 拿稳 | 成功率 | 零成功物体 | 全候选不可行 | 复用 | 新仿真 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in history:
        lines.append(
            f"| {r['round']} | {r['held']} | {r['held']/TOTAL:.2%} | {r['zero']} | {r['invalid']} | {r['reused']} | {TOTAL-r['reused']} |"
        )
    lines += [
        "",
        "每件满分 48，仅列出有支座或成功次数变化的物体。",
        "",
        "| 物体 | E v5 | K 最佳 | 变化 | 最佳版失败分类 |",
        "|---|---:|---:|---:|---|",
    ]
    items = D.catalog()
    for oid in train():
        obj = best["objects"][oid]
        before = ref[oid]["held"]
        if oid not in data.SUPPORTS and oid not in D.phone15.SUPPORTS and obj["held"] == before:
            continue
        reasons = "、".join(f"{k} {v}" for k, v in obj["counts"].items() if k != "held")
        lines.append(
            f"| {items[oid]['name']} | {before} | {obj['held']} | {obj['held']-before:+d} | {reasons} |"
        )
    lines += ["", f"完整数据在 5090 的 `{ROOT}`。K 策略 `{best['sha']}`。"]
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n")
    J.save(
        ROOT / "pose.json",
        dict(
            sha256=best["sha"],
            md5=H.file_md5(source),
            round=best["round"],
            start=archive.PARENT_SHA,
            train=train(),
            model=POSE_E_MODEL,
            effort=POSE_E_EFFORT,
            protocol=K.digest(ROOT / "protocol.json"),
            delta=change,
            dev_held=[sum(o["by_seed"][str(s)] for o in best["objects"].values()) for s in DEV],
        ),
    )
    print(lines[4], flush=True)


def optimize(cpu, gpu, ref):
    if (ROOT / "pose.json").exists():
        pose = K.read(ROOT / "pose.json")
        if (
            K.digest(ROOT / "frozen.py") != pose["sha256"]
            or K.digest(ROOT / "protocol.json") != pose["protocol"]
        ):
            raise ValueError("冻结文件或协议改变")
        print("hundred-K 已完成")
        return
    history = []
    for n in range(1, E.ROUNDS + 1):
        folder = ROOT / "rounds" / f"v{n}"
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / "version.json").exists():
            print(f"第 {n} 轮编码，日志见 {folder}/agent.log", flush=True)
            if not snapshot(folder, history, ref):
                break
        version = verify_edit(folder, history)
        jobs.evaluate(folder, cpu, gpu)
        report = summarize(folder, history, ref, version)
        J.save(folder / "feedback.json", report)
        history.append(report)
        print(f"第 {n} 轮首次拿稳 {report['held']}/{TOTAL}，复用 {report['reused']} 次", flush=True)
        if n - E.winner(history)["round"] >= 2:
            break
    freeze(history, ref)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", type=int, choices=range(1, 33), required=True)
    parser.add_argument("--gpu", type=int, choices=range(1, 13), required=True)
    args = parser.parse_args()
    print(D.P.require_5090(), "CPU 选姿", args.cpu, "GPU 仿真", args.gpu, flush=True)
    optimize(args.cpu, args.gpu, prepare())


if __name__ == "__main__":
    main()
