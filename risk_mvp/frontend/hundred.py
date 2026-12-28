"""百件首次抓取。运行前读 tasks_5090/TASK_grasp.md。"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import torch

from risk_mvp.frontend import (
    dataset100 as D,
    harness as H,
    censor_c as C,
    censor_k as K,
    censor_l as L,
    censor_o as O,
    censor_p as P,
    censor_r as R,
    censor_s as S,
    slip_reflex as FB,
    need_force as N,
    eval_stages,
    pose_select as PS,
)

ROOT = D.OUT
FROZEN = ROOT / "frozen.py"
WORK = ROOT / "policy.py"
POSE = ("first", "random", "best")
END = ("single_fb", "fixed2", "alloc_q10", "full")
KS = (8, 4, 2)
SEEDS = dict(train=7001, test=8001)
COLLECT = 102
DEV = (100, 101)
N_LAYOUTS = 24


def check_assets():
    D.split()
    D.prepared(ROOT)
    K.freeze(
        ROOT / "protocol.json",
        dict(
            table=K.digest(D.TABLE),
            split=K.digest(D.SPLIT),
            meshes=K.digest(ROOT / "prepare.json"),
            fixture=K.digest(D.egg_stand.BASE),
            seeds=SEEDS,
            collect=COLLECT,
            dev=DEV,
            layouts=N_LAYOUTS,
            friction="mu_used",
            files={
                str(Path(p).resolve().relative_to(H.ROOT)): K.digest(p)
                for p in [
                    *H.LOCKED,
                    __file__,
                    D.__file__,
                    S.__file__,
                    O.__file__,
                    P.CB.__file__,
                    R.__file__,
                    PS.__file__,
                    D.egg_stand.__file__,
                    C.__file__,
                    N.__file__,
                    FB.__file__,
                    K.agent_O02.__file__,
                ]
            },
        ),
    )


def render():
    P.require_5090()
    import genesis as gs

    check_assets()
    photos = ROOT / "photos"
    photos.mkdir(exist_ok=True)
    (ROOT / "render.json").unlink(missing_ok=True)
    if not gs._initialized:
        gs.init(backend=gs.gpu, precision="32", logging_level="warning")
    fresh = [o for o, e in D.catalog().items() if not e["previous"]]
    hashes = {}
    for i, o in enumerate(fresh):
        if i % 12 == 0:
            panel = O.Image.new("RGB", (1200, 6 * 226), "white")
        sheet = O.render_one(gs, D.mesh_path(ROOT, o))
        O.check_views(o, sheet)
        path = photos / f"{o}.png"
        sheet.save(path)
        hashes[o] = K.digest(path)
        x, y = i % 2 * 600, (i % 12) // 2 * 226
        O.ImageDraw.Draw(panel).text((x + 5, y + 4), o, fill="black")
        panel.paste(sheet.resize((588, 196)), (x + 5, y + 24))
        if i % 12 == 11:
            panel.save(ROOT / f"check_{i//12+1}.png")
        print(o, flush=True)
    K.save(ROOT / "render.json", hashes)


def ask():
    check_assets()
    items = D.catalog()
    new = {
        o: dict(name=e["name"], grams=round(e["mass_kg"] * 1000, 4))
        for o, e in items.items()
        if not e["previous"]
    }
    hashes = {o: K.digest(ROOT / "photos" / f"{o}.png") for o in new}
    if hashes != K.read(ROOT / "render.json"):
        raise ValueError("三视图与检查记录不一致")
    cache = ROOT / "answers"
    cache.mkdir(exist_ok=True)
    logs = ROOT.parent / "hundred_private"
    logs.mkdir(exist_ok=True)
    codex = shutil.which("codex") or "codex"
    flags = O.codex_flags(codex)
    O.preflight(codex, flags, O.MODEL, O.EFFORT, log=logs / "preflight.log")
    K.freeze(
        ROOT / "vlm_inputs.json",
        dict(objects=new, photos=hashes, model=O.MODEL, effort=O.EFFORT, prompts=[O.PROMPT, S.PROMPT]),
    )
    for key, source, prompt, schema in [
        ("grades5", P.GRADES, O.PROMPT, O.SCHEMA),
        ("attributes", Path("tmp-censor-S-results/censor_S/attributes.json"), S.PROMPT, S.SCHEMA),
    ]:
        values = K.read(source)
        if set(values) != set(items) - set(new):
            raise ValueError("旧判断不完整")
        for oid, item in new.items():
            dest = cache / f"{key}_{oid}.json"
            if not dest.exists():
                raw = O.ask_json(
                    codex,
                    flags,
                    ROOT / "photos" / f"{oid}.png",
                    prompt.format(**item),
                    schema,
                    O.MODEL,
                    O.EFFORT,
                    600,
                    log=logs / f"{key}_{oid}.log",
                )
                v = (
                    O.parse(raw)
                    if key == "grades5"
                    else S.validate(json.loads(raw[raw.find("{") : raw.rfind("}") + 1]))
                )
                K.save(dest, v)
            values[oid] = K.read(dest)
            print(oid, key, values[oid], flush=True)
        K.save(ROOT / f"{key}.json", values)


def run_path(group, method, split):
    return ROOT / group / f"{method}_{split}"


def read_run(out, ids, seed, damage, source, layouts=N_LAYOUTS):
    data = K.read(out / "results.json")
    if (data["seed"], data["damage"], data["policy_md5"]) != (seed, damage, H.file_md5(source)):
        raise ValueError(f"{out} 版本、种子或判损不符")
    rows = data["records"]
    if [(r["object"], r["layout"]) for r in rows] != [(o, i) for o in ids for i in range(layouts)]:
        raise ValueError(f"{out} 摆放缺失或重复")
    for r in rows:
        if (
            r["n_attempts"] != 1
            or len(r["attempts"]) != 1
            or r["first"] != r["final"]
            or r["first"] in ("policy_error", "invalid_plan")
        ):
            raise ValueError(f"{out} {r['object']} {r['layout']} 运行错误")
        if damage != ("threshold_N" in r["attempts"][0]):
            raise ValueError("判损设置错误")
    return rows


def pose_force(forces, finger_set, mass_kg, mu, k):
    targets = PS.tight_forces(forces, finger_set, mass_kg, mu, k)
    scale = min(1.0, FB.FMAX_N / max(targets.values()))
    return {f: v * scale for f, v in targets.items()}


def run_one(group, method, split, *, dev_seed=None, limit=None, count=N_LAYOUTS):
    P.require_5090()
    items = D.catalog()
    ids = D.split()[split]
    holdout = split == "test"
    if holdout and (group not in ("pose", "eval") or os.environ.get("FRONTEND_HOLDOUT") != "1"):
        raise ValueError("只有冻结后的正式评价可以读取测试摆放")
    seed = SEEDS[split]
    policy = FROZEN
    out = run_path(group, method, split)
    if group != "dev":
        verify_pose()
        if group == "eval":
            verify_force()
    if group == "dev":
        if dev_seed not in DEV or holdout or not 1 <= count <= N_LAYOUTS:
            raise ValueError("开发参数错误")
        if limit:
            if not set(limit) <= set(ids):
                raise ValueError("开发阶段仅限训练物体")
            ids = limit
        seed = dev_seed
        policy = WORK
        out = ROOT / "dev" / f"{H.file_md5(policy)}_{seed}_{method}_{count}"
    elif group == "data":
        seed = COLLECT
        out = ROOT / "data" / method
    if group != "dev" and (count != N_LAYOUTS or limit):
        raise ValueError("正式运行不能缩减")
    damage = group in ("data", "eval")
    args = [
        "run",
        "--policy",
        str(policy),
        "--split",
        split,
        "--seed",
        str(seed),
        "--layouts",
        str(count),
        "--out",
        str(out),
    ]
    pick = "best"
    with D.scene_assets(ROOT, items), patch.object(H, "MAX_ATTEMPTS", 1), patch.object(
        H, "layouts", D.layouts(H.layouts, items)
    ):
        H.SPLITS[split] = tuple(ids)
        if damage:
            args.append("--damage")
            C.install_sustained()
        if group in ("dev", "pose"):
            pick, level = method.split("_")
            if pick not in POSE or int(level) not in KS:
                raise ValueError(method)
            H.hold_forces = pose_force
            args.extend(["--hold-k", level])
        elif group == "data":
            C.install_fixed(K.LEVELS[method])
        elif method == "fixed2":
            C.install_fixed(2.0)
        elif group == "eval" and method in END:
            args.extend(["--hold", "moduleB_fb_q", "--astra", str(ROOT / "translator.json")])
            if method == "single_fb":
                pick = "first"
            if method != "alloc_q10":
                FB.FBLoop = N.need_loop(K.read(ROOT / "need.json"))
        else:
            raise ValueError(method)
        picker = PS.Picker(H.load_policy(policy), "0" if pick == "first" else pick)
        with (
            patch.object(H, "load_policy", return_value=picker),
            patch.object(sys, "argv", ["eval_stages.py", *args]),
            patch.object(FB, "belief_quantile", R.with_margin),
        ):
            eval_stages.main()
        rows = read_run(out, ids, seed, damage, policy, count)
        if len(rows) != len(picker.log):
            raise ValueError("选姿日志不全")
        K.save(out / "picks.json", picker.log)
        if group == "data":
            K.save(out / "level.json", dict(level=K.LEVELS[method]))
        return rows


def init_policy():
    check_assets()
    K.save(ROOT / "train_ids.json", D.split()["train"])
    if not WORK.exists():
        shutil.copyfile(K.agent_O02.__file__, WORK)
    print(WORK, H.file_md5(WORK))


def freeze():
    check_assets()
    if FROZEN.exists() and K.digest(FROZEN) != K.digest(WORK):
        raise ValueError("已经冻结，不能换策略")
    scores = {}
    for label, file in [("O02", K.agent_O02.__file__), ("candidate", WORK)]:
        scores[label] = []
        for seed in DEV:
            out = ROOT / "dev" / f"{H.file_md5(file)}_{seed}_best_8_{N_LAYOUTS}"
            rows = read_run(out, D.split()["train"], seed, False, file)
            picks = K.read(out / "picks.json")
            if len(picks) != len(rows) or any(not 4 <= len(p["needs"]) <= 8 for p in picks):
                raise ValueError("每次须提供 4 至 8 个候选")
            scores[label].append(sum(r["first"] == "held" for r in rows))
    if sum(scores["candidate"]) <= sum(scores["O02"]) and K.digest(WORK) != K.digest(K.agent_O02.__file__):
        raise ValueError("候选未超过 O02，请恢复 O02 后冻结")
    shutil.copyfile(WORK, FROZEN)
    K.freeze(ROOT / "pose.json", dict(md5=H.file_md5(FROZEN), dev_held=scores))
    print(scores)


def verify_pose():
    if H.file_md5(FROZEN) != K.read(ROOT / "pose.json")["md5"]:
        raise ValueError("抓姿程序有变动")


def check_match(ref, rows, *, plan=True, damage=True):
    for a, b in zip(ref, rows, strict=True):
        x, y = a["attempts"][0], b["attempts"][0]
        if (
            any(a[k] != b[k] for k in ("object", "layout", "mass_factor", "mu", "yaw_deg"))
            or (plan and x["plan"] != y["plan"])
            or (damage and x["threshold_N"] != y["threshold_N"])
        ):
            raise ValueError(f"{b['object']} / {b['layout']} 不能配对")


def series(group):
    check_assets()
    verify_pose()
    if group == "data":
        jobs = [(m, "train") for m in K.LEVELS]
    else:
        methods = [f"{m}_{k}" for k in KS for m in POSE] if group == "pose" else END
        jobs = [(m, s) for s in ("test", "train") for m in methods]
    if group == "eval":
        verify_force()
    failures = []
    for method, split in jobs:
        out = ROOT / "data" / method if group == "data" else run_path(group, method, split)
        out.mkdir(parents=True, exist_ok=True)
        if (out / "done.txt").exists() and (out / "results.json").exists():
            continue
        env = os.environ.copy()
        env.pop("FRONTEND_HOLDOUT", None)
        if split == "test":
            env["FRONTEND_HOLDOUT"] = "1"
        print("开始", out, flush=True)
        with (out / "run.log").open("a") as log:
            p = subprocess.run(
                [sys.executable, "-u", "-m", "risk_mvp.frontend.hundred", "worker", group, method, split],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if p.returncode:
            print("失败", out, flush=True)
            failures.append(str(out))
        else:
            (out / "done.txt").write_text("ok\n")
    if failures:
        raise SystemExit(f"未跑齐：{failures}")
    if group != "data":
        report(group)


def training_inputs():
    verify_pose()
    items = D.catalog()
    ready = D.prepared(ROOT)
    train = D.split()["train"]
    ref = None
    dirs = []
    for method, level in K.LEVELS.items():
        out = ROOT / "data" / method
        if K.read(out / "level.json")["level"] != level:
            raise ValueError(method)
        rows = read_run(out, train, COLLECT, True, FROZEN)
        if ref is not None:
            check_match(ref, rows)
        ref = rows
        dirs.append(out)
    if set(dirs) != {p.parent for p in (ROOT / "data").glob("*/results.json")}:
        raise ValueError("包含额外的数据文件")
    grades = K.read(ROOT / "grades5.json")
    attributes = K.read(ROOT / "attributes.json")
    if set(items) != set(grades) or set(items) != set(attributes):
        raise ValueError("100 件判断缺失")
    info = {o: dict(mass_kg=e["mass_kg"], extent_m=ready[o]["extent_m"]) for o, e in items.items()}
    semantics = S.encode(attributes, train=train)
    inst = C.load_data(sorted(dirs))
    if len(inst) != len(train) * N_LAYOUTS or {o for o, _ in inst} != set(train):
        raise ValueError("训练物体或摆放错误")
    return grades, info, semantics, inst


def verify_force():
    hashes = {
        f: K.digest(ROOT / f)
        for f in ("translator.json", "need.json", "pose.json", "attributes.json", "grades5.json")
    }
    if hashes != K.read(ROOT / "force.json"):
        raise ValueError("力控参数已变动")


def fit():
    P.require_5090()
    check_assets()
    if (ROOT / "translator.pt").exists():
        raise ValueError("已有模型，不能覆盖")
    grades, info, semantics, inst = training_inputs()
    train = D.split()["train"]
    torch.set_num_threads(1)
    with patch.object(C, "card", S.card_builder(semantics)), patch.object(C, "GRADES", P.LEVELS):
        samples = C.samples_from(inst, grades, info)
        used = {s["obj"]["oid"] for s in samples}
        if not used or not used <= set(train):
            raise ValueError("有效训练物体不符合划分")
        print("无有效接触的训练物体，仍计入正式评价", sorted(set(train) - used), flush=True)
        prior = C.group_prior(inst, "outcomes")
        print(len(samples), "有效记录", prior, flush=True)
        ens = P.CB.train(
            samples, prior, members=P.MEMBERS, steps=P.STEPS, seed=0, device="cuda:0", log=print
        )
        if not all(next(n.parameters()).is_cuda for n in ens.nets):
            raise ValueError("训练设备不符")
        ens.device = "cpu"
        ens.nets = [net.cpu() for net in ens.nets]
        predictions = C.belief(ens, grades, info)
    props = {
        o: dict(
            mass_kg=info[o]["mass_kg"],
            safe_force_N=[v["median_N"]] * 2,
            sigma_log=v["sigma_log"],
            source="translator",
            trust=v["trust"],
        )
        for o, v in predictions.items()
    }
    K.save(ROOT / "translator.json", props)
    K.save(ROOT / "belief.json", predictions)
    K.save(ROOT / "encoding.json", semantics)
    # 防滑系数只从训练物体拟合，上限与 T 相同。
    with patch.object(FB, "belief_quantile", R.with_margin):
        need = N.fit(N.load_levels(ROOT / "data"), {o: props[o] for o in train})
    if set(need["objects"]) != set(train):
        raise ValueError("防滑参数训练集不符")
    K.save(ROOT / "need.json", need)
    K.save(ROOT / "features.json", info)
    K.save(
        ROOT / "training.json",
        dict(
            objects=train,
            without_contact=sorted(set(train) - used),
            device=torch.cuda.get_device_name(0),
            members=P.MEMBERS,
            steps=P.STEPS,
            samples=len(samples),
            prior=prior,
        ),
    )
    torch.save(
        dict(
            ensemble=ens,
            group_prior=prior,
            objects=train,
            grades=grades,
            semantic_inputs=semantics,
            grade_order=P.LEVELS,
        ),
        ROOT / "translator.pt",
    )
    K.freeze(
        ROOT / "force.json",
        {
            f: K.digest(ROOT / f)
            for f in ("translator.json", "need.json", "pose.json", "attributes.json", "grades5.json")
        },
    )
    print("防滑系数", need["k"])


def report(group):
    data = {}
    splits = D.split()
    items = D.catalog()
    pose = group == "pose"
    methods = [f"{m}_{k}" for k in KS for m in POSE] if pose else END
    if not pose:
        verify_force()
    verify_pose()
    for method in methods:
        data[method] = []
        for split, ids in splits.items():
            out = run_path(group, method, split)
            rows = read_run(out, ids, SEEDS[split], not pose, FROZEN)
            if not pose and method != "fixed2":
                props = K.read(ROOT / "translator.json")
                if K.read(out / "results.json")["astra_props"] != {o: props[o] for o in ids}:
                    raise ValueError("预测不符")
                for r in rows:
                    fm = r["attempts"][0]["force_module"]
                    prop = props[r["object"]]
                    cap = min(FB.FMAX_N, R.with_margin(prop["safe_force_N"], prop["sigma_log"], FB.Q_CAP))
                    if (
                        ("need_N" in fm) != (method != "alloc_q10")
                        or fm["slip_tightens"]
                        or fm.get("mode", "moduleB_fb_q") != "moduleB_fb_q"
                        or abs(fm.get("q_hi_N", 0.0) - cap) > 0.00051
                    ):
                        raise ValueError("控制器或上限错误")
            data[method].extend(rows)
    for m in methods:
        ref = m.split("_")[0] + "_8" if pose else "full"
        check_match(data[ref], data[m], plan=pose or m != "single_fb", damage=not pose)
        if pose:
            check_match(data["best_8"], data[m], plan=False, damage=False)
    if not pose and (ROOT / "pose/summary.txt").exists():
        for m, ref in [("full", "best_8"), ("single_fb", "first_8")]:
            other = [
                r
                for s, ids in splits.items()
                for r in read_run(run_path("pose", ref, s), ids, SEEDS[s], False, FROZEN)
            ]
            check_match(other, data[m], damage=False)
    groups = {**splits, "all": list(items)}
    for s, ids in splits.items():
        for typ in ("rigid", "fem"):
            groups[s + "_" + typ] = [o for o in ids if items[o]["model"] == typ]
    groups.update({o: [o] for o in items})
    table = []
    lines = ["首次抓取，FEM 类按刚体仿真。" + ("不判损。" if pose else "开启持续力判损。"), "组 方法 拿住/总数 拿住率 压坏 掉落 没抓到 中止"]
    for label, ids in groups.items():
        idx = [i for i, r in enumerate(data[methods[0]]) if r["object"] in ids]
        for method, records in data.items():
            r = [records[i] for i in idx]
            a = K.stats(r)
            ref = "first_" + method.split("_")[-1] if pose else "full"
            dif = L.transitions([data[ref][i] for i in idx], r)
            table.append(
                dict(
                    group=label,
                    name=items.get(label, {}).get("name", ""),
                    method=method,
                    reference=ref,
                    **a,
                    **dif,
                )
            )
            if label not in items:
                lines.append(
                    f"{label} {method} {a['held']}/{a['n']} {a['held_pct']:.2f}% {a['broke']} {a['dropped']} {a['missed']} {a['abort']}"
                )
    dest = ROOT / group
    with (dest / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    if pose:
        for label in ("train", "test", "all"):
            for pick in POSE:
                runs = [x for x in table if x["group"] == label and x["method"].startswith(pick + "_")]
                lines.append(
                    f"{label} {pick} 三档平均 {sum(x['held'] for x in runs)/sum(x['n'] for x in runs):.2%}"
                )
    (dest / "summary.txt").write_text("\n".join(lines) + "\n")
    print(*lines, sep="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="stage", required=True)
    for name in ("prepare", "render", "ask", "init", "freeze", "pose", "data", "fit", "eval", "report"):
        cmds.add_parser(name)
    dev = cmds.add_parser("dev")
    dev.add_argument("--seed", type=int, choices=DEV, required=True)
    dev.add_argument("--k", type=int, choices=KS, default=8)
    dev.add_argument("--objects", nargs="+")
    dev.add_argument("--layouts", type=int, default=N_LAYOUTS)
    worker = cmds.add_parser("worker")
    worker.add_argument("group", choices=["pose", "data", "eval"])
    worker.add_argument("method")
    worker.add_argument("split", choices=["train", "test"])
    a = parser.parse_args()
    if a.stage == "report":
        report("pose")
        report("eval")
        return
    print("设备", P.require_5090(), flush=True)
    if a.stage == "dev":
        if (ROOT / "pose.json").exists():
            raise SystemExit("已冻结，不能再开发")
        run_one("dev", f"best_{a.k}", "train", dev_seed=a.seed, limit=a.objects, count=a.layouts)
    elif a.stage == "worker":
        run_one(a.group, a.method, a.split)
    elif a.stage == "prepare":
        if (ROOT / "protocol.json").exists():
            raise SystemExit("已有冻结资产，不覆盖")
        D.prepare(ROOT)
        check_assets()
    elif a.stage in ("data", "pose", "eval"):
        series(a.stage)
    else:
        {"render": render, "ask": ask, "init": init_policy, "freeze": freeze, "fit": fit}[a.stage]()


if __name__ == "__main__":
    main()
