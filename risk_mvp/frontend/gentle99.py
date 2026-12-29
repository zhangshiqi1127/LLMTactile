"""hundred-D：60 件从头开发，39 件留出。只运行 Full。"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
import json
import multiprocessing
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from risk_mvp.frontend import gentle99_jobs as J, hundred as A, hundred_b as B
from risk_mvp.frontend import dataset99 as G, dataset100 as D, censor_k as K
from risk_mvp.frontend.gentle99_jobs import ROOT, WORK, FROZEN, DEV, COLLECT, SEEDS, N

OLD = B.SOURCE
NEW = "h_sq_pomegranate"
INPUTS = ("attributes.json", "grades5.json")


def catalog():
    items = D.catalog()
    return {o: items[o] for ids in G.split().values() for o in ids}


def recipe():
    files = [
        __file__,
        J.__file__,
        A.__file__,
        D.__file__,
        G.__file__,
        A.C.__file__,
        A.P.__file__,
        A.S.__file__,
        A.O.__file__,
        A.P.CB.__file__,
        A.N.__file__,
        A.FB.__file__,
        A.R.__file__,
        A.PS.__file__,
        J.T.__file__,
        D.phone15.__file__,
        K.__file__,
        K.kin.__file__,
        "risk_mvp/frontend/grasp_need.py",
        "risk_mvp/scene.py",
        "risk_mvp/allocator.py",
        "risk_mvp/force_ctrl.py",
        "risk_mvp/damage.py",
        *J.H.LOCKED,
    ]
    return dict(
        split=K.digest(G.SPLIT),
        table=K.digest(D.TABLE),
        assets=K.digest(D.TABLE.parent / "manifest.json"),
        stand=K.digest(D.egg_stand.BASE),
        supports={**D.phone15.SUPPORTS, **G.SUPPORTS},
        hand_mu=D.HAND_MU,
        angular=False,
        force_levels=K.LEVELS,
        dev=list(DEV),
        collect=COLLECT,
        eval=SEEDS,
        layouts=N,
        source={
            f: K.digest(OLD / f) for f in (*INPUTS, "prepare.json", "features.json", "vlm_inputs.json")
        },
        files={str(Path(f).resolve().relative_to(J.H.ROOT)): K.digest(f) for f in files},
    )


def verify():
    if K.read(ROOT / "protocol.json") != recipe():
        raise ValueError("程序、输入或分组已变化，禁止混用")
    if K.read(WORK.parent / "train_ids.json") != G.split()["train"]:
        raise ValueError("开发名单改变")
    if K.read(ROOT / "meshes.json")["sha256"] != K.digest(ROOT / "prepare.json"):
        raise ValueError("网格清单已变化")


def prepare():
    items = catalog()
    ROOT.mkdir(parents=True, exist_ok=True)
    WORK.parent.mkdir(exist_ok=True)
    K.freeze(ROOT / "protocol.json", recipe())
    K.freeze(WORK.parent / "train_ids.json", G.split()["train"])
    original = K.read(OLD / "prepare.json")
    features = K.read(OLD / "features.json")
    ready = {}
    for o, e in items.items():
        if o == NEW:
            continue
        old = D.mesh_path(D.OUT, o)
        if K.digest(old) != original[o]["mesh"] or features[o]["mass_kg"] != e["mass_kg"]:
            raise ValueError(f"{o} 旧网格或标称质量不符")
        dest = D.mesh_path(ROOT, o)
        if dest != old and not dest.exists():
            # 复用已有资产，唯一新增的网格只写入独立目录。
            folder = ROOT / "assets" / o
            folder.parent.mkdir(exist_ok=True)
            folder.symlink_to((D.OUT / "assets" / o).resolve(), target_is_directory=True)
        if K.digest(dest) != original[o]["mesh"]:
            raise ValueError(o)
        ready[o] = dict(extent_m=original[o]["extent_m"], mesh=original[o]["mesh"], source="hundred-A")
    # 仅让准备器看到石榴，防止重写旧网格或重新检查全部物体的静置。
    stage = ROOT / "new_asset"
    if not (ROOT / "meshes.json").exists():
        manifest = K.read(D.TABLE.parent / "manifest.json")
        row = next(m for m in manifest["objects"] if m["id"] == items[NEW]["dataset_id"])
        if K.digest(items[NEW]["glb"]) != row["files"]["visual.glb"]:
            raise ValueError("石榴原始模型与清单不符")
        with patch.object(D, "catalog", return_value={NEW: items[NEW]}), patch.object(D, "SPLIT", G.SPLIT):
            D.prepare(stage)
        folder = ROOT / "assets" / NEW
        if not folder.exists():
            folder.symlink_to((stage / "assets" / NEW).resolve(), target_is_directory=True)
        ready[NEW] = K.read(stage / "prepare.json")[NEW]
        # 只核对上次未使用方块的两件训练物体。
        changed = ("ds_new_14", "ds_bread_sesame_ring")
        with G.scene_assets(ROOT, {o: items[o] for o in changed}):
            for o in changed:
                state = D.phone15.settle(o)
                state.pop("_R")
                print(o, state, flush=True)
                if not state["stable"]:
                    raise ValueError(f"{o} 支座静置不稳定")
                ready[o]["stand_check"] = state
        J.save(ROOT / "prepare.json", ready)
        K.freeze(ROOT / "meshes.json", dict(sha256=K.digest(ROOT / "prepare.json")))
    verify()
    if K.digest(D.mesh_path(ROOT, NEW)) != K.read(ROOT / "prepare.json")[NEW]["mesh"]:
        raise ValueError("石榴网格不匹配")
    print("99 件资产就绪，60 件开发名单", WORK.parent / "train_ids.json")


def vision():
    verify()
    items = catalog()
    old = K.read(OLD / "vlm_inputs.json")
    if old["prompts"] != [A.O.PROMPT, A.S.PROMPT] or (old["model"], old["effort"]) != (
        A.O.MODEL,
        A.O.EFFORT,
    ):
        raise ValueError("视觉输入版本不同")
    image = ROOT / "pomegranate.png"
    if not image.exists():
        import genesis as gs

        if not gs._initialized:
            gs.init(backend=gs.gpu, precision="32", logging_level="warning")
        sheet = A.O.render_one(gs, D.mesh_path(ROOT, NEW))
        A.O.check_views(NEW, sheet)
        sheet.save(image)
    A.O.check_views(NEW, A.O.Image.open(image))
    K.freeze(ROOT / "vision_input.json", dict(photo=K.digest(image), model=A.O.MODEL, effort=A.O.EFFORT))
    codex = shutil.which("codex") or "codex"

    def query(key):
        path = ROOT / key
        if path.exists():
            return
        cached = K.read(OLD / key)
        result = {o: cached[o] for o in items if o != NEW}
        prompt, schema = (A.O.PROMPT, A.O.SCHEMA) if key == "grades5.json" else (A.S.PROMPT, A.S.SCHEMA)
        raw = A.O.ask_json(
            codex,
            A.O.codex_flags(codex),
            image,
            prompt.format(name=items[NEW]["name"], grams=round(1000 * items[NEW]["mass_kg"], 4)),
            schema,
            A.O.MODEL,
            A.O.EFFORT,
            600,
            log=ROOT / f"{key}.log",
        )
        result[NEW] = (
            A.O.parse(raw)
            if key == "grades5.json"
            else A.S.validate(json.loads(raw[raw.find("{") : raw.rfind("}") + 1]))
        )
        J.save(path, result)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(query, INPUTS))
    for key in INPUTS:
        data = K.read(ROOT / key)
        if set(data) != set(items):
            raise ValueError(key)
        for answer in data.values():
            if key == "grades5.json":
                A.O.parse(json.dumps(answer))
            else:
                A.S.validate(answer)
    K.freeze(ROOT / "vision.json", {k: K.digest(ROOT / k) for k in INPUTS})


def dev(ids, jobs):
    if (ROOT / "pose.json").exists() or (FROZEN.exists() and K.digest(FROZEN) != K.digest(WORK)):
        raise ValueError("抓姿已冻结")
    train = G.split()["train"]
    if not ids or not set(ids) <= set(train) or len(set(ids)) != len(ids):
        raise ValueError("只能使用训练物体且不可重复")
    version = K.digest(WORK)
    folder = ROOT / "dev" / version
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = folder / "policy.py"
    if not snapshot.exists():
        shutil.copyfile(WORK, snapshot)
    if K.digest(snapshot) != version:
        raise ValueError("抓姿版本错误")
    J.parallel(J.pending("dev", ids, DEV, snapshot, 1), jobs)
    # 给编码 agent 的反馈不包含资产参数、仿真真值或评测数据。
    feedback = {}
    for o in train:
        paths = [J.folder("dev", snapshot, s, o) for s in DEV]
        if all((path / "results.json").exists() for path in paths):
            feedback[o] = {}
            for seed, path in zip(DEV, paths):
                rows = J.check_part(path, "dev", o, seed, snapshot)
                feedback[o][str(seed)] = dict(Counter(r["first"] for r in rows))
    if not set(ids) <= set(feedback):
        raise ValueError("抓姿反馈缺失")
    J.save(WORK.parent / f"{version}.json", feedback)
    print("训练反馈", version, "物体", len(feedback), flush=True)
    for seed in DEV:
        held = sum(feedback[o][str(seed)].get("held", 0) for o in ids)
        print(seed, held, "/", len(ids) * N, flush=True)


def freeze(jobs):
    if (ROOT / "pose.json").exists():
        verify_pose()
        return
    if FROZEN.exists() and K.digest(FROZEN) != K.digest(WORK):
        raise ValueError("不能覆盖已有抓姿")
    versions = {path.stem for path in WORK.parent.glob("*.json") if len(path.stem) == 64}
    if not versions - {K.digest(WORK)}:
        raise ValueError("缺少根据训练反馈改进前的开发记录")
    dev(G.split()["train"], jobs)
    feedback = K.read(WORK.parent / f"{K.digest(WORK)}.json")
    if set(feedback) != set(G.split()["train"]):
        raise ValueError("最终训练记录不全")
    tmp = FROZEN.with_suffix(".tmp")
    shutil.copyfile(WORK, tmp)
    tmp.replace(FROZEN)
    scores = [sum(r[str(seed)].get("held", 0) for r in feedback.values()) for seed in DEV]
    K.freeze(ROOT / "pose.json", dict(md5=J.H.file_md5(FROZEN), sha256=K.digest(FROZEN), dev_held=scores))
    print("已冻结，训练拿稳", scores)


def verify_pose():
    pose = K.read(ROOT / "pose.json")
    if pose["sha256"] != K.digest(FROZEN) or pose["md5"] != J.H.file_md5(FROZEN):
        raise ValueError("抓姿版本变化")


def merge(stage, split, ids, seed, level=None):
    dest = ROOT / "data" / level if level else ROOT / "eval" / f"full_{split}"
    rows = []
    props = {}
    for o in ids:
        folder = J.folder(stage, FROZEN, seed, o)
        rows.extend(J.check_part(folder / level if level else folder, stage, o, seed, FROZEN, level))
        if not level:
            props[o] = K.read(folder / "results.json")["astra"]
    J.save(
        dest / "results.json",
        dict(
            records=rows,
            seed=seed,
            damage=True,
            policy_md5=J.H.file_md5(FROZEN),
            split=split,
            objects=ids,
            layouts_per_object=N,
            hold="fixed" if level else "moduleB_fb_q",
            astra_props=None if level else props,
        ),
    )
    if level:
        J.save(dest / "level.json", dict(level=K.LEVELS[level]))
    return rows


def collect(jobs, pack):
    verify_pose()
    train = G.split()["train"]
    J.parallel(J.pending("data", train, [COLLECT], FROZEN, pack), jobs)
    ref = None
    for name in K.LEVELS:
        rows = merge("data", "train", train, COLLECT, name)
        if ref is not None:
            A.check_match(ref, rows)
        ref = rows
    print("采集完成", len(train) * N * len(K.LEVELS), flush=True)


def train_member(samples, prior, steps, seed, path):
    D.P.require_5090()
    torch.set_num_threads(1)
    net = A.P.CB.train_one(
        samples, prior, steps=steps, seed=seed, bootstrap=True, device="cuda:0", log=print
    )
    if not next(net.parameters()).is_cuda:
        raise ValueError("成员训练设备不符")
    tmp = path.with_suffix(".tmp")
    torch.save(net.state_dict(), tmp)
    tmp.replace(path)


def ensemble(samples, prior, *, members, steps, seed, device, log, jobs):
    if device != "cuda:0" or members != A.P.MEMBERS or seed != 0:
        raise ValueError("训练配置不符")
    paths = [ROOT / "members" / f"{i}.pt" for i in range(members)]
    missing = [(i, p) for i, p in enumerate(paths) if not p.exists()]
    if missing:
        with ProcessPoolExecutor(
            max_workers=min(jobs, len(missing)), mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futures = [pool.submit(train_member, samples, prior, steps, i, path) for i, path in missing]
            for f in futures:
                f.result()
    nets = []
    for path in paths:
        net = A.P.CB.PriorNet(A.P.CB.prior_cards(samples[0]).shape[1])
        net.load_state_dict(torch.load(path, weights_only=True, map_location=device))
        nets.append(net.to(device).eval())
    return A.P.CB.Ensemble(nets, samples, prior, device)


@contextmanager
def current():
    # 沿用已有的训练、冻结和 Full 检查，限定到本次目录、99 件清单和新种子。
    dataset = SimpleNamespace(
        split=G.split, catalog=catalog, prepared=lambda root: K.read(root / "prepare.json")
    )
    with patch.multiple(
        A, ROOT=ROOT, FROZEN=FROZEN, D=dataset, SEEDS=SEEDS, COLLECT=COLLECT, check_assets=verify
    ):
        yield


def fit(jobs):
    verify_pose()
    if K.read(ROOT / "vision.json") != {k: K.digest(ROOT / k) for k in INPUTS}:
        raise ValueError("视觉判断不一致")
    members = ROOT / "members"
    members.mkdir(exist_ok=True)
    K.freeze(
        members / "inputs.json",
        dict(
            pose=K.digest(FROZEN),
            vision=K.digest(ROOT / "vision.json"),
            data={k: K.digest(ROOT / "data" / k / "results.json") for k in K.LEVELS},
        ),
    )
    with current():
        if (ROOT / "force.json").exists():
            A.verify_force()
            return
        # 写权重中断时，已完成的独立成员可复用。
        if (ROOT / "translator.pt").exists():
            (ROOT / "translator.pt").replace(members / "interrupted.pt")
        from functools import partial

        with patch.object(A.P.CB, "train", partial(ensemble, jobs=jobs)):
            A.fit()


def evaluate(jobs):
    verify_pose()
    with current():
        A.verify_force()
    split = G.split()
    if K.read(ROOT / "training.json")["objects"] != split["train"]:
        raise ValueError("ForceBelief 拟合集不符")
    os.environ["FRONTEND_HOLDOUT"] = "1"
    train = J.pending("eval", split["train"], [SEEDS["train"]], FROZEN, 1)
    test = J.pending("eval", split["test"], [SEEDS["test"]], FROZEN, 1)
    # 两组交错调度，剩余工作由空闲进程自动接手。
    tasks = [t for pair in zip(test, train) for t in pair] + train[len(test) :] + test[len(train) :]
    J.parallel(tasks, jobs)
    report()


def report():
    split = G.split()
    items = catalog()
    rows = {}
    for key, ids in split.items():
        rows[key] = merge("eval", key, ids, SEEDS[key])
    with current():
        A.report("eval")
    rows["all"] = rows["train"] + rows["test"]
    k = K.read(ROOT / "need.json")["k"]
    for r in rows["all"]:
        item = items[r["object"]]
        att = r["attempts"][0]
        fm = att["force_module"]
        need = A.N.need_N(k[str(len(att["plan"]["press"]))], item["mass_kg"])
        if (
            r["mu"] != round(item["mu"], 3)
            or abs(fm["need_N"] - need) > 0.00051
            or abs(fm["q_lo_N"] - min(need, fm["q_hi_N"])) > 0.0011
        ):
            raise ValueError(f"{r['object']} 力控参数或物体摩擦异常")
    historical = set(K.read(G.SPLIT)["test_seen_in_hundred_a_train"])
    rows["old_train"] = [r for r in rows["test"] if r["object"] in historical]
    rows["other_test"] = [r for r in rows["test"] if r["object"] not in historical]
    labels = {
        "train": "训练物体新摆放",
        "test": "测试物体",
        "all": "合计",
        "old_train": "其中旧训练物体",
        "other_test": "其余测试物体",
    }
    lines = [
        "# GentleDexGrasp · hundred-D · 首次无损拿稳",
        "",
        "60 件重新开发抓姿与训练损伤预测，39 件留出。每件 24 次新摆放，不重试，软体按刚体仿真。",
        "测试组含 11 件早期训练物体。其余 28 件也参加过历史评测。本轮冻结后才评测测试组。",
        "手端 μ=1，抗扭、滚动与滑移收紧关闭。五件使用方块，鸡蛋用原托座。",
        "",
        "| 分组 | 回合 | 拿稳 | 压坏 | 掉落 | 未抓到 | 拿稳时每指平均力 (N) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    metrics = {}
    for key, group in rows.items():
        m = K.stats(group)
        if m["abort"] or m["n"] != len({(r["object"], r["layout"]) for r in group}):
            raise ValueError("存在中止或重复回合")
        forces = [r["mean_hold_N"] for r in group if r["first"] == "held"]
        m["mean_hold_N"] = round(float(np.mean(forces)), 3) if forces else None
        metrics[key] = m
        cells = " | ".join(f"{m[v]} ({m[v+'_pct']:.2f}%)" for v in ("held", "broke", "dropped", "missed"))
        lines.append(f"| {labels[key]} | {m['n']} | {cells} | {m['mean_hold_N'] or '—'} |")
    stats = K.read(ROOT / "training.json")
    lines.extend(
        [
            "",
            f"训练有效样本 {stats['samples']}，防滑 k 为 {K.read(ROOT/'need.json')['k']}。",
            "掉落含合拢失联、提起或保持失稳、未达到抬升高度。每指平均力按拿稳回合的保持阶段统计。",
            "",
            "| 物体 | 分组 | 拿稳/24 | 压坏 | 掉落 | 未抓到 | 提起失稳 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for key, ids in split.items():
        for o in ids:
            name = items[o]["name"] + ("（软体按刚体）" if items[o]["model"] == "fem" else "")
            m = K.stats([r for r in rows[key] if r["object"] == o])
            lines.append(
                f"| {name} | {labels[key]} | {m['held']} | {m['broke']} | {m['dropped']} | {m['missed']} | {m['lost_lift']} |"
            )
    lines += ["", f"完整记录和权重位于 5090 的 `{ROOT}`。策略版本 `{K.digest(FROZEN)}`。"]
    lines.insert(
        2,
        f"测试组首次无损拿稳 {metrics['test']['held']}/{metrics['test']['n']}（{metrics['test']['held_pct']:.2f}%）。",
    )
    J.save(ROOT / "eval" / "groups.json", metrics)
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["prepare", "vision", "dev", "freeze", "data", "fit", "eval", "full", "report"]
    )
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=int(os.getenv("GD_JOBS", "4")))
    parser.add_argument("--pack", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument("--objects", nargs="+")
    args = parser.parse_args()
    os.environ.pop("FRONTEND_HOLDOUT", None)
    os.environ.pop("FRONTEND_HOLD_K", None)
    print("设备", D.P.require_5090(), flush=True)
    torch.set_num_threads(1)
    if args.stage == "prepare":
        return prepare()
    verify()
    if args.stage == "vision":
        return vision()
    if args.stage == "dev":
        return dev(args.objects or G.split()["train"], args.jobs)
    if args.objects:
        parser.error("仅 dev 可选物体")
    if args.stage == "freeze":
        return freeze(args.jobs)
    if args.stage in ("data", "full"):
        collect(args.jobs, args.pack)
    if args.stage in ("fit", "full"):
        fit(args.jobs)
    if args.stage in ("eval", "full"):
        evaluate(args.jobs)
    if args.stage == "report":
        report()


if __name__ == "__main__":
    main()
