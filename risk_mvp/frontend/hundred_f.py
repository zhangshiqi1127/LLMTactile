"""hundred-F。沿用 E 的全量选版标准，只改训练观测、接触检查和抓姿。"""
import argparse
from collections import Counter
from pathlib import Path
import re
import shutil
import subprocess
from unittest.mock import patch

from risk_mvp.frontend import hundred_e as E, hundred_f_jobs as F
from risk_mvp.frontend.hundred_f_jobs import ROOT, W, H, D, J, DEV, N
from risk_mvp.frontend import censor_k as K, surface_cloud, surface_check
from risk_mvp.astra_model import POSE_E_MODEL, POSE_E_EFFORT

PARENT = Path("outputs/risk_mvp/hundred_E")
PARENT_SHA = "cac266ec9327ac27065fd3981440027bde02c204c80ee58dd1d9be960b3593d9"
LAUNCH = Path("risk_mvp/run_hundred_f.sh")
PROMPT = Path("risk_mvp/frontend/AGENT_hundred_f.md")
EDITOR = ROOT / "editor"
INTERFACES = [
    *E.INTERFACES,
    "frontend/surface_check.py",
    "frontend/surface_cloud.py",
    "codex_agent.sh",
    "astra_model.py",
]


def parent():
    pose = K.read(PARENT / "pose.json")
    path = PARENT / "frozen.py"
    if (
        pose["sha256"] != PARENT_SHA
        or K.digest(path) != PARENT_SHA
        or pose["train"] != W.train()
        or pose["round"] != 5
    ):
        raise ValueError("起点必须是 5090 上已冻结的 hundred-E 第 5 轮")
    return path


def prepare():
    import genesis as gs

    E.X.verify()
    parent()
    ids = W.train()
    ready = K.read(J.ROOT / "prepare.json")
    for oid in ids:
        if K.digest(D.mesh_path(J.ROOT, oid)) != ready[oid]["mesh"]:
            raise ValueError(f"{oid} 训练网格改变")
    files = [
        __file__,
        F.__file__,
        E.__file__,
        W.__file__,
        surface_cloud.__file__,
        surface_check.__file__,
        PROMPT,
        LAUNCH,
        "risk_mvp/codex_agent.sh",
        "risk_mvp/astra_model.py",
        "ur7e_xhand_sim/platform_asset.py",
    ]
    ROOT.mkdir(parents=True, exist_ok=True)
    K.freeze(
        ROOT / "protocol.json",
        dict(
            start=PARENT_SHA,
            model=POSE_E_MODEL,
            effort=POSE_E_EFFORT,
            train=ids,
            seeds=list(DEV),
            per_seed=N,
            k=8,
            damage=False,
            attempts=1,
            object_points=surface_cloud.OBJECT_POINTS,
            environment_points=surface_cloud.ENV_POINTS,
            engine=str(gs.__version__),
            inputs=K.digest(J.ROOT / "protocol.json"),
            meshes=K.digest(J.ROOT / "prepare.json"),
            files={Path(p).name: K.digest(p) for p in files},
        ),
    )
    print("已核对 E 第 5 轮和全部 60 件训练网格", flush=True)


def snapshot(directory, history):
    best = E.winner(history)
    source = Path(best["path"]) / "policy.py" if best else parent()
    if K.digest(source) != (best["sha"] if best else PARENT_SHA):
        raise ValueError("当前最佳策略已变动")
    EDITOR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, EDITOR / "policy.py")
    shutil.copyfile(PROMPT, EDITOR / "AGENTS.md")
    for name in INTERFACES:
        p = Path("risk_mvp") / name
        (EDITOR / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, EDITOR / p)
    J.save(
        EDITOR / "history.json",
        dict(
            train=W.train(),
            current=best["round"] if best else "hundred-E",
            next_round=len(history) + 1,
            rounds=[{k: r[k] for k in ("round", "held", "zero", "invalid", "note")} for r in history],
        ),
    )
    if history:
        J.save(EDITOR / "best.json", best["objects"])
        J.save(EDITOR / "last.json", history[-1]["objects"])
        shutil.copyfile(Path(history[-1]["path"]) / "policy.py", EDITOR / "last.py")
    else:
        # 仅使用上轮已有训练反馈。第一轮不另跑 E。
        previous = K.read(PARENT / "rounds/v5/feedback.json")
        if previous["sha"] != PARENT_SHA or set(previous["objects"]) != set(W.train()):
            raise ValueError("E 训练反馈与冻结版本不符")
        J.save(EDITOR / "best.json", previous["objects"])
    for name in ("notes.txt", "STOP"):
        (EDITOR / name).unlink(missing_ok=True)
    log = directory / "agent.log"
    with log.open("w") as out:
        subprocess.run(["bash", str(LAUNCH), "edit"], stdout=out, stderr=subprocess.STDOUT, check=True)
    header = log.read_text(errors="replace").splitlines()[:20]
    if not any(f"model {POSE_E_MODEL}, reasoning effort {POSE_E_EFFORT}" in line for line in header):
        raise ValueError("模型配置不符")
    for line in header:
        field = re.match(r"^(model|reasoning effort):\s*(\S+)", line.strip(), re.I)
        if field and field[2] != (POSE_E_MODEL if field[1].lower() == "model" else POSE_E_EFFORT):
            raise ValueError(f"禁止模型降级 {line}")
    if (EDITOR / "STOP").exists() and len(history) >= 2:
        return False
    policy = EDITOR / "policy.py"
    note = (EDITOR / "notes.txt").read_text().strip()
    if not note or E.code(policy) == E.code(PARENT / "frozen.py"):
        raise ValueError("必须从 E 继续改进并说明改动，不能原样复跑")
    E.check_edit(policy, history)
    shutil.copyfile(policy, directory / "policy.py")
    (directory / "notes.txt").write_text(note)
    J.save(directory / "version.json", dict(sha=K.digest(policy), parent=K.digest(source)))
    return True


def freeze(history):
    if len({r["sha"] for r in history}) < 2:
        raise ValueError("还没有完成一次全量反馈迭代")
    best = E.winner(history)
    ids = W.train()
    src = Path(best["path"]) / "policy.py"
    if K.digest(src) != best["sha"] or set(best["objects"]) != set(ids):
        raise ValueError("冻结版本或训练名单不符")
    tmp = ROOT / "frozen.tmp"
    shutil.copyfile(src, tmp)
    tmp.replace(ROOT / "frozen.py")
    lines = [
        "# hundred-F · PoseCoder 表面点云与环境点云",
        "",
        f"第 {best['round']} 轮首次拿稳 {best['held']}/{E.TOTAL}（{best['held']/E.TOTAL:.2%}），已冻结。",
        "继承 hundred-E。每轮 60 件各 48 次，k=8，不重试，不判损，软体按刚体。",
        "物体为 8192 个带噪表面点，环境为 32768 个桌面及支座点。39 件留出物体本轮未评测，其中 11 件曾参与早期训练。",
        "",
        "| 轮次 | 拿稳 | 拿稳率 | 提前碰物 | 未接触 | 碰桌或支座 | 候选均不可行 | 零成功物体 | 复用回合 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in history:
        c = Counter(r["counts"])
        lines.append(
            f"| {r['round']} | {r['held']} | {r['held']/E.TOTAL:.2%} | {c['pre_touch']} | {c['never_touched']} | {c['table']} | {r['invalid']} | {r['zero']} | {r['reused']} |"
        )
    lines.extend(
        [
            "",
            "各轮为拿稳数（满分 48），其余列为冻结版本的失效分类。",
            "",
            "| 训练物体 | "
            + " | ".join(f"第 {r['round']} 轮" for r in history)
            + " | 提前碰物 | 未接触 | 碰桌或支座 | 合拢失联 | 提起失联 | 保持失联 | 未抬高 | 不可达 | 候选均不可行 |",
            "|---|" + "---:|" * (len(history) + 9),
        ]
    )
    items = D.catalog()
    for oid in ids:
        result = best["objects"][oid]
        c = Counter(result["counts"])
        fields = [r["objects"][oid]["held"] for r in history]
        fields.extend(
            c[k]
            for k in (
                "pre_touch",
                "never_touched",
                "table",
                "lost_close",
                "lost_lift",
                "lost_hold",
                "no_lift",
                "ik_unreachable",
            )
        )
        fields.append(result["no_finite_candidate"])
        lines.append(f"| {items[oid]['name']} | " + " | ".join(map(str, fields)) + " |")
    lines += ["", "候选均不可行为选姿诊断，与失败分类可能重叠。", f"5090 本地目录 `{ROOT}`，版本 `{best['sha']}`。"]
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n")
    J.save(
        ROOT / "pose.json",
        dict(
            sha256=best["sha"],
            md5=H.file_md5(src),
            round=best["round"],
            start=PARENT_SHA,
            train=ids,
            model=POSE_E_MODEL,
            effort=POSE_E_EFFORT,
            protocol=K.digest(ROOT / "protocol.json"),
            dev_held=[sum(o["by_seed"][str(s)] for o in best["objects"].values()) for s in DEV],
        ),
    )
    print(lines[2], flush=True)


def optimize(cpu, gpu):
    if (ROOT / "pose.json").exists():
        pose = K.read(ROOT / "pose.json")
        if (
            K.digest(ROOT / "frozen.py") != pose["sha256"]
            or K.digest(ROOT / "protocol.json") != pose["protocol"]
        ):
            raise ValueError("冻结策略或协议发生改变")
        print("hundred-F 已完成")
        return
    history = []
    for n in range(1, E.ROUNDS + 1):
        directory = ROOT / "rounds" / f"v{n}"
        directory.mkdir(parents=True, exist_ok=True)
        if not (directory / "version.json").exists():
            print(f"开始第 {n} 轮，日志见 {directory}/agent.log", flush=True)
            if not snapshot(directory, history):
                break
        v = K.read(directory / "version.json")
        expected = E.winner(history)["sha"] if history else PARENT_SHA
        if v["sha"] != K.digest(directory / "policy.py") or v["parent"] != expected:
            raise ValueError("策略版本与父版本不匹配")
        if not (directory / "feedback.json").exists():
            F.evaluate(directory, cpu, gpu)
        with patch.object(W, "ROOT", ROOT):
            report = E.summarize(directory, history)
        J.save(directory / "feedback.json", report)
        history.append(report)
        print(f"第 {n} 轮首次拿稳 {report['held']}/{E.TOTAL}，复用 {report['reused']} 次", flush=True)
        if n - E.winner(history)["round"] >= 2:
            break
    freeze(history)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", type=int, choices=range(1, 33), required=True)
    parser.add_argument("--gpu", type=int, choices=range(1, 13), required=True)
    args = parser.parse_args()
    print(D.P.require_5090(), "CPU 选姿", args.cpu, "GPU 仿真", args.gpu, flush=True)
    prepare()
    optimize(args.cpu, args.gpu)


if __name__ == "__main__":
    main()
