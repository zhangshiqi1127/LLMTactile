"""顺序训练，验证集为 59 件训练物体未参与更新的固定摆放。"""

from contextlib import ExitStack
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from .env import batch, groups
from .policy import Learning, Policy
from .protocol import ROOT, L, verify_assets
from .rollout import rollout, statistics

BUDGET = {"teacher": 12500, "student": 5500}
VALIDATE = 250
DEV_SEED = 81407


def atomic(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def policy(path, student):
    model = Policy(student)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.cuda().eval()


def validate(envs, model):
    results = []
    # 验证按物体等权。支座组仅使用每件的前两个摆放。
    for env in envs:
        rows = rollout(env, model, DEV_SEED, evaluate=True)
        for i in range(len(env.ids)):
            results.extend(rows[i * env.count : i * env.count + 2])
    if len(results) != 118:
        raise ValueError("验证摆放不完整")
    return {key: sum(x[key] for x in results) for key in ("valid", "safe", "held", "damaged")}


def is_supported(step):
    # 把每 59 轮的 3 个支座批次均匀分布，每次更新约 110 条轨迹。
    return step * 3 // 59 != (step - 1) * 3 // 59


def run(method, stage):
    verify_assets()
    damage = method == "rdg_d"
    root = ROOT / method
    dest = root / stage
    dest.mkdir(parents=True, exist_ok=True)
    teacher_path = root / "teacher" / "best.pt"
    if stage == "student":
        lock = L.K.read(root / "teacher" / "frozen.json")
        if L.K.digest(teacher_path) != lock["sha"]:
            raise ValueError("教师检查点变更")
    config = dict(
        stage=stage,
        method=method,
        budget=BUDGET[stage],
        validation=VALIDATE,
        training=groups(),
        blocks=[2, 36],
        dev_seed=DEV_SEED,
        seed=42501,
        physics_hz=300,
        stage_seed=0 if stage == "teacher" else 100000,
        policy_hz=5,
        steps=70,
        penalty=5 if damage else 0,
        split=L.K.digest(L.data.SPLIT),
        assets=L.K.digest(L.ROOT / "prepare.json"),
        teacher=L.K.digest(teacher_path) if stage == "student" else None,
        code={
            p.name: L.K.digest(p)
            for p in Path(__file__).parent.glob("*.py")
            if p.stem in {"train", "env", "features", "protocol", "policy", "rollout"}
        },
    )
    L.K.freeze(dest / "config.json", config)
    if (dest / "frozen.json").exists():
        if L.K.read(dest / "frozen.json")["sha"] != L.K.digest(dest / "best.pt"):
            raise ValueError("冻结记录不一致")
        return
    torch.manual_seed(config["seed"])
    model = Learning(None if stage == "teacher" else policy(teacher_path, False))
    latest = dest / "latest.pt"
    state = dict(step=0, best=-1, best_step=0, elapsed=0.0, samples=0, episodes=0)
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        model.model.load_state_dict(state.pop("model"))
        model.optim.load_state_dict(state.pop("optimizer"))
        print("继续", state, flush=True)
    with ExitStack() as stack:
        envs = [stack.enter_context(batch(ids, count)) for ids, count in zip(groups(), config["blocks"])]
        print("已加载两个场景", method, stage, flush=True)
        for step in range(state["step"] + 1, BUDGET[stage] + 1):
            start = time.monotonic()
            seed = config["stage_seed"] + config["seed"] + step
            torch.manual_seed(seed)
            np.random.seed(seed)
            env = envs[int(is_supported(step))]
            samples, last = rollout(env, model.model, seed, damage=damage)
            torch.cuda.synchronize()
            update_start = time.monotonic()
            metrics = dict(**statistics(samples), **env.costs)
            metrics.update(model.update(samples, last, step - 1))
            metrics["update_s"] = time.monotonic() - update_start
            state["episodes"] += env.sc.E
            state["samples"] += metrics["valid_steps"]
            state["step"] = step
            if step % VALIDATE == 0:
                torch.manual_seed(DEV_SEED)
                np.random.seed(DEV_SEED)
                val = validate(envs, model.model)
                metrics["validation"] = val
                score = val["held"]
                if score >= state["best"]:
                    state.update(best=score, best_step=step)
                    atomic(dest / "best.pt", model.model.state_dict())
            metrics["seconds"] = time.monotonic() - start
            state["elapsed"] += metrics["seconds"]
            log = dict(**state, **metrics)
            line = json.dumps(log, allow_nan=False)
            if step <= 5 or step % 10 == 0:
                atomic(
                    latest,
                    dict(**state, model=model.model.state_dict(), optimizer=model.optim.state_dict()),
                )
            with (dest / "progress.jsonl").open("a") as f:
                f.write(line + "\n")
            print(line, flush=True)
    if state["best"] <= 0:
        raise RuntimeError("验证集始终没有成功抓取，暂停冻结和测试，需检查迁移质量")
    L.J.save(dest / "frozen.json", dict(**state, sha=L.K.digest(dest / "best.pt")))


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("method", choices=("rdg", "rdg_d"))
    args.add_argument("stage", choices=BUDGET)
    ns = args.parse_args()
    run(ns.method, ns.stage)
