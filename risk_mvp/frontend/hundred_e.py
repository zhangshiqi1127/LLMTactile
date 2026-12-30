"""hundred-E。只根据 60 件完整训练反馈，逐轮改进和冻结抓姿。"""
import argparse
import ast
from collections import Counter
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from risk_mvp.astra_model import POSE_E_MODEL, POSE_E_EFFORT
from risk_mvp.frontend import gentle99 as X, hundred_e_jobs as W
from risk_mvp.frontend.hundred_e_jobs import J, K, D, H, DEV, N, ROOT

C_POLICY = J.C.F.POLICY
ROUNDS = 5
EDITOR = ROOT / "editor"
PROMPT = Path("risk_mvp/frontend/AGENT_hundred_e.md")
LAUNCH = Path("risk_mvp/run_hundred_e.sh")
INTERFACES = ["frontend/api.py", "frontend/kin.py", "frontend/grasp_need.py", "grasp/library.py"]
TOTAL = 60 * len(DEV) * N


def start_hash():
    sha = K.digest(C_POLICY)
    if sha != K.read(J.C.SAVED / "protocol.json")["policy"]:
        raise ValueError("起点与 hundred-C 已用策略不同")
    return sha


def prepare():
    import genesis as gs

    X.verify()
    ids = W.train()
    ROOT.mkdir(parents=True, exist_ok=True)
    status = dict(
        start=start_hash(),
        model=POSE_E_MODEL,
        effort=POSE_E_EFFORT,
        train=ids,
        seeds=list(DEV),
        per_seed=N,
        k=8,
        damage=False,
        attempts=1,
        engine=str(gs.__version__),
        inputs=K.digest(J.ROOT / "protocol.json"),
        meshes=K.digest(J.ROOT / "prepare.json"),
        files={
            Path(f).name: K.digest(f)
            for f in [
                __file__,
                W.__file__,
                PROMPT,
                LAUNCH,
                "risk_mvp/codex_agent.sh",
                "risk_mvp/astra_model.py",
            ]
        },
    )
    K.freeze(ROOT / "protocol.json", status)
    ready = K.read(J.ROOT / "prepare.json")
    for o in ids:
        if K.digest(D.mesh_path(J.ROOT, o)) != ready[o]["mesh"]:
            raise ValueError(f"{o} 网格与准备记录不符")
    print("已核对 hundred-C 冻结版本和 60 件训练网格", flush=True)


def snapshot(directory, history):
    """本轮只读历史最优程序与训练反馈，编辑区看不到仿真工作目录。"""
    best = winner(history)
    source = Path(best["path"]) / "policy.py" if best else C_POLICY
    if K.digest(source) != (best["sha"] if best else start_hash()):
        raise ValueError("父版本校验失败")
    EDITOR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, EDITOR / "policy.py")
    shutil.copyfile(PROMPT, EDITOR / "AGENTS.md")
    for name in [*INTERFACES, "codex_agent.sh", "astra_model.py"]:
        p = Path("risk_mvp") / name
        (EDITOR / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, EDITOR / p)
    J.save(
        EDITOR / "history.json",
        dict(
            train=W.train(),
            current=best["round"] if best else "hundred-C",
            next_round=len(history) + 1,
            rounds=[{k: r[k] for k in ("round", "held", "zero", "invalid", "note")} for r in history],
        ),
    )
    for role, r in [("best", best), ("last", history[-1] if history else None)]:
        if r:
            J.save(EDITOR / f"{role}.json", r["objects"])
            if role == "last":
                shutil.copyfile(Path(r["path"]) / "policy.py", EDITOR / "last.py")
    for name in ("notes.txt", "STOP"):
        (EDITOR / name).unlink(missing_ok=True)
    log = directory / "agent.log"
    with log.open("w") as out:
        subprocess.run(["bash", str(LAUNCH), "edit"], stdout=out, stderr=subprocess.STDOUT, check=True)
    header = log.read_text(errors="replace").splitlines()[:20]
    if not header or not any(
        f"model {POSE_E_MODEL}, reasoning effort {POSE_E_EFFORT}" in line for line in header
    ):
        raise ValueError("编码模型配置不符")
    for line in header:
        field = re.match(r"^(model|reasoning effort):\s*(\S+)", line.strip(), re.I)
        if field and field[2] != (POSE_E_MODEL if field[1].lower() == "model" else POSE_E_EFFORT):
            raise ValueError(f"编码模型或推理强度不符 {line}")
    if (EDITOR / "STOP").exists() and len(history) >= 2:
        return False
    policy = EDITOR / "policy.py"
    note = (EDITOR / "notes.txt").read_text().strip()
    if not note:
        raise ValueError("缺少本轮变更说明")
    check_edit(policy, history)
    shutil.copyfile(policy, directory / "policy.py")
    (directory / "notes.txt").write_text(note)
    J.save(directory / "version.json", dict(sha=K.digest(policy), parent=K.digest(source)))
    return True


def code(path):
    # 只有注释或空格变化时不占用仿真时间。
    return ast.dump(ast.parse(path.read_text()))


def check_edit(policy, history):
    tree = ast.parse(policy.read_text())
    funcs = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    if not {"candidates", "plan"} <= funcs:
        raise ValueError("缺少候选或抓姿接口")
    content = policy.read_text()
    if any(oid in content for oid in D.catalog()):
        raise ValueError("抓姿程序不得按物体编号分支")
    if any(
        ast.dump(tree) == code(p) for p in [C_POLICY, *[Path(r["path"]) / "policy.py" for r in history]]
    ):
        raise ValueError("禁止单跑旧版或重复版本")


def summarize(directory, history):
    version = K.read(directory / "version.json")
    if version["sha"] != K.digest(directory / "policy.py"):
        raise ValueError("本轮策略已变化")
    objects = {}
    reused = 0
    totals = Counter()
    best = winner(history)
    for oid in W.train():
        labels = Counter()
        by_seed = {}
        hands = Counter()
        wrists = []
        invalid = 0
        for seed in DEV:
            rows, picks, origin = W.results(directory, oid, seed)
            if origin != directory.name:
                reused += N
            c = Counter(r["first"] for r in rows)
            labels.update(c)
            by_seed[str(seed)] = c["held"]
            invalid += sum(all(n is None for n in p["needs"]) for p in picks)
            for r in rows:
                att = r["attempts"][0]
                hands[att["plan"]["finger_set"]] += 1
                wrists.append(att["plan"]["offset"][2] * 1000)
        totals.update(labels)
        objects[oid] = dict(
            held=labels["held"],
            by_seed=by_seed,
            counts=dict(labels),
            no_finite_candidate=invalid,
            hands=dict(hands),
            median_wrist_z_mm=round(float(np.median(wrists)), 1),
            delta=labels["held"] - best["objects"][oid]["held"] if best else None,
        )
    if len(objects) != 60 or sum(totals.values()) != TOTAL:
        raise ValueError("每一版必须完成全部 60 件双种子训练")
    return dict(
        **version,
        path=str(directory),
        round=len(history) + 1,
        objects=objects,
        held=totals["held"],
        zero=sum(o["held"] == 0 for o in objects.values()),
        counts=dict(totals),
        invalid=sum(o["no_finite_candidate"] for o in objects.values()),
        reused=reused,
        note=(directory / "notes.txt").read_text().strip(),
    )


def winner(history):
    return max(history, key=lambda r: (r["held"], -r["zero"], -r["invalid"]), default=None)


def freeze(history):
    if len({r["sha"] for r in history}) < 2:
        raise ValueError("尚未依据首轮完整反馈进行迭代")
    best = winner(history)
    src = Path(best["path"]) / "policy.py"
    if K.digest(src) != best["sha"] or set(best["objects"]) != set(W.train()):
        raise ValueError("胜出版本或名单不完整")
    tmp = ROOT / "frozen.tmp"
    shutil.copyfile(src, tmp)
    tmp.replace(ROOT / "frozen.py")
    by_seed = [sum(item["by_seed"][str(seed)] for item in best["objects"].values()) for seed in DEV]
    pose = dict(
        md5=H.file_md5(src),
        sha256=best["sha"],
        dev_held=by_seed,
        round=best["round"],
        start=start_hash(),
        model=POSE_E_MODEL,
        effort=POSE_E_EFFORT,
        train=W.train(),
    )
    lines = [
        "# hundred-E · PoseCoder 训练结果",
        "",
        f"第 {best['round']} 轮拿稳 {best['held']}/{TOTAL}（{best['held']/TOTAL:.2%}），已冻结。",
        f"以 hundred-C 为起点。{POSE_E_MODEL} / {POSE_E_EFFORT}。60 件各 48 次，k=8，首抓，不判损，软体按刚体。",
        "39 件留出物体未参与本轮开发。其中 11 件参与过起点策略的历史训练。",
        "",
        "| 轮次 | 拿稳 | 拿稳率 | 提前碰物 | 手指未接触 | 全部候选无有限评分 | 零成功物体 | 复用回合 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in history:
        c = Counter(r["counts"])
        lines.append(
            f"| {r['round']} | {r['held']} | {r['held']/TOTAL:.2%} | {c['pre_touch']} | {c['never_touched']} | {r['invalid']} | {r['zero']} | {r['reused']} |"
        )
    lines.extend(
        [
            "",
            "每一列是一轮完整训练的首抓拿稳数，满分 48。",
            "",
            "| 训练物体 | " + " | ".join(f"第 {r['round']} 轮" for r in history) + " |",
            "|---|" + "---:|" * len(history),
        ]
    )
    items = D.catalog()
    for oid in W.train():
        lines.append(
            f"| {items[oid]['name']} | "
            + " | ".join(str(r["objects"][oid]["held"]) for r in history)
            + " |"
        )
    lines.extend(["", f"5090 本地目录 `{ROOT}`。冻结版本 `{best['sha']}`。"])
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n")
    J.save(ROOT / "pose.json", pose)
    print(lines[2], flush=True)


def optimize(cpu, gpu):
    if (ROOT / "pose.json").exists():
        if K.read(ROOT / "pose.json")["sha256"] != K.digest(ROOT / "frozen.py"):
            raise ValueError("已冻结策略校验失败")
        print("hundred-E 已经完成")
        return
    history = []
    for index in range(1, ROUNDS + 1):
        directory = ROOT / "rounds" / f"v{index}"
        directory.mkdir(parents=True, exist_ok=True)
        if not (directory / "version.json").exists():
            print(f"第 {index} 轮优化，日志见 {directory}/agent.log", flush=True)
            if not snapshot(directory, history):
                break
        version = K.read(directory / "version.json")
        if version["sha"] != K.digest(directory / "policy.py"):
            raise ValueError("本轮策略已变化，不能复用旧计划")
        if not (directory / "feedback.json").exists():
            W.evaluate(directory, cpu, gpu)
        report = summarize(directory, history)
        J.save(directory / "feedback.json", report)
        history.append(report)
        print(f"第 {index} 轮拿稳 {report['held']}/{TOTAL}，复用 {report['reused']} 次", flush=True)
        if index - winner(history)["round"] >= 2:
            break
    freeze(history)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", type=int, choices=range(1, 33), required=True)
    parser.add_argument("--gpu", type=int, choices=range(1, 13), required=True)
    args = parser.parse_args()
    print(D.P.require_5090(), "CPU 选姿进程", args.cpu, "GPU 仿真进程", args.gpu, flush=True)
    prepare()
    optimize(args.cpu, args.gpu)


if __name__ == "__main__":
    main()
