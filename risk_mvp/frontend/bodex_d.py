"""bodex-D。复用 C 的九批候选和执行器，只给规划器补齐腕部安装件。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from risk_mvp.frontend import bodex_c as C, bodex_d_mount as M
from risk_mvp.frontend.bodex_c import A, K, OBJECTS, P, X

ROOT = Path("outputs/risk_mvp/bodex_D")
SOURCE = Path("tmp-latest/bodex-C-review")
PLANNER = Path(__file__).with_name("bodex_d_planner.py")
CACHES_SHA = "31708a1a90a7f8ecddead20dabf3e42b5defcf1dc603c0ac671eb2879c14c4d5"
PROTOCOL_SHA = "aa5e19b244d60b201363641356f23f1a7efa86a70948f5fb8a477ec05e2d8bda"


def batches():
    for oid in OBJECTS:
        for i in range(A.LAYOUTS):
            yield oid, str(i)


def copy_candidates():
    paths = [Path(o) / i / "candidates.npz" for o, i in batches()]
    if sha256(b"".join((SOURCE / p).read_bytes() for p in sorted(paths))).hexdigest() != CACHES_SHA:
        raise ValueError("需要 378e3c9f 提交中的九批原始候选，禁止补跑")
    cache = {o: {} for o in OBJECTS}
    for p in paths:
        oid, i, _ = p.parts
        with np.load(SOURCE / p, allow_pickle=False) as data:
            old = K.read(SOURCE / p.parent / "result.json")
            if (
                data["poses"].shape != (old["stats"]["valid"], 3, 19)
                or old["object"] != oid
                or old["layout"] != int(i)
            ):
                raise ValueError(f"{p} 对应摆放不符")
        dest = ROOT / p
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(SOURCE / p, dest)
        cache[oid][i] = K.digest(SOURCE / p)
    return cache


def setup():
    X.D.P.require_5090()
    if K.digest(SOURCE / "protocol.json") != PROTOCOL_SHA:
        raise ValueError("C 的执行协议不符")
    caches = copy_candidates()
    for name, expected in P.FILES.items():
        src = C.ROOT / "upstream" / name
        if src.is_file() and K.digest(src) == expected:
            (ROOT / "upstream").mkdir(exist_ok=True)
            shutil.copyfile(src, ROOT / "upstream" / name)
    # 由原入口核对设备、资产并生成相同的机械臂模型，所有新记录只写入 D。
    with patch.object(C, "ROOT", ROOT):
        C.setup()
    protocol = K.read(ROOT / "protocol.json")
    if protocol != K.read(SOURCE / "protocol.json"):
        raise ValueError("C 与 D 的公共模型或执行协议不符，不能混用")
    parts = M.assembly(C.ROBOT, protocol["base_to_wrist"])
    K.freeze(
        ROOT / "mount.json",
        dict(
            parts=parts,
            balls=M.inscribed(parts),
            height=protocol["height"],
            caches=caches,
            source=PROTOCOL_SHA,
            files={p.name: K.digest(p) for p in (PLANNER, Path(__file__), Path(M.__file__))},
        ),
    )
    print("已核对 C 的全部九个摆放与候选，D405 碰撞盒和三件法兰已接入", flush=True)


def launch(oid):
    folder = ROOT / oid
    if all((folder / str(i) / "result.json").is_file() for i in range(A.LAYOUTS)):
        return True
    with (folder / "run.log").open("a") as log:
        code = subprocess.call(
            [sys.executable, "-u", "-m", __spec__.name, "worker", oid], stdout=log, stderr=subprocess.STDOUT
        )
    print(oid, "完成" if not code else f"失败，见 {folder}/run.log", flush=True)
    return code == 0


def paired():
    with patch.object(C, "ROOT", ROOT):
        rows = C.results()
    mount = K.read(ROOT / "mount.json")
    for r in rows:
        o, i = r["object"], str(r["layout"])
        original = SOURCE / o / i
        current = ROOT / o / i
        old = K.read(original / "result.json")
        if (
            K.digest(current / "candidates.npz") != mount["caches"][o][i]
            or K.digest(original / "candidates.npz") != mount["caches"][o][i]
            or any(old[k] != r[k] for k in ("object", "layout", "yaw_deg", "shift_xy", "threshold_N"))
            or old["stats"]["valid"] != r["stats"]["valid"]
        ):
            raise ValueError(f"{o} 摆放或候选改变")
        selection = K.read(current / "selection.json")
        if selection["stats"] != r["stats"]:
            raise ValueError("执行和选姿记录不符")
        if selection["keys"] is not None:
            with np.load(current / "candidates.npz") as data:
                raw = data["poses"][r["stats"]["index"]]
                expected = P.keyframes(P.pregrasp(raw[None])[0])
                np.testing.assert_allclose(selection["keys"], expected, atol=1e-6, rtol=0)
        yield old, r


def wrist_error(row, selection, base_to_wrist):
    if "hold" not in row:
        return "—"
    target = P.matrix(selection["keys"][2]) @ base_to_wrist
    actual = row["hold"]["close"]["wrist_m"][2]
    return f"{(actual-target[2,3])*1000:+.2f}"


def report():
    pairs = list(paired())
    base_to_wrist = np.asarray(K.read(SOURCE / "protocol.json")["base_to_wrist"])
    items = X.D.catalog()
    lines = [
        "# bodex-D · D405 与法兰碰撞检查",
        "",
        "复用 C 的原九批候选和相同摆放，右手三指，每个摆放最多一次首抓。保留 150 mm 提起、持续判损与两秒保持。",
        "使用 Genesis 的相机盒及三个独立法兰凸件。cuRobo 以内部球体参与规划，并按实体几何检查安装件与桌面、物体的间隙。",
        "",
        "| 版本 | 抬高超过 100 mm | 无损拿稳 | 损伤 | 路径失败 | 无解 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, rows in zip(("C（已有）", "D"), zip(*pairs)):
        counts = [sum(r["lifted_10cm"] for r in rows)]
        counts.extend(sum(r["outcome"] == k for r in rows) for k in ("held", "broke", "motion", "no_plan"))
        lines.append(f"| {label} | " + " | ".join(f"{v}/9" for v in counts) + " |")
    lines.extend(
        [
            "",
            "候选编号从 0 开始。间隙为 D 选中抓取目标处安装件最低点相对桌面的计划高度。腕高偏差为收紧结束时实际手腕高度减去目标高度，正值表示手腕偏高。",
            "",
            "| 物体 | 摆放 | C → D 候选 | C 结果 | D 结果 | D 间隙 mm | C → D 腕高偏差 mm | 路径失败原因 |",
            "|---|---:|---|---|---|---:|---|---|",
        ]
    )
    for old, r in pairs:
        o, i = r["object"], r["layout"]
        sel = K.read(ROOT / o / str(i) / "selection.json")
        gap = "—" if sel["keys"] is None else f'{1000*min(sel["mount_gap_m"][1].values()):.2f}'
        before = wrist_error(old, K.read(SOURCE / o / str(i) / "selection.json"), base_to_wrist)
        after = wrist_error(r, sel, base_to_wrist)
        reason = C.STAGES[r["stage"]] + " " + r["reason"] if r.get("reason") else "—"
        lines.append(
            f"| {items[o]['name']} | {i+1} | {old['stats']['index']} → {r['stats'].get('index','—')} | {C.LABELS[old['outcome']]} | {C.LABELS[r['outcome']]} | {gap} | {before} → {after} | {reason} |"
        )
    lines += ["", f"仅验证平台适配。完整轨迹和力记录在 5090 的 `{ROOT}`。"]
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n")
    print(lines[8], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "worker", "report"])
    parser.add_argument("oid", nargs="?", choices=OBJECTS)
    parser.add_argument("--jobs", type=int, choices=range(1, 4), default=3)
    args = parser.parse_args()
    if args.action == "worker" and args.oid:
        with patch.multiple(C, ROOT=ROOT, PLANNER=PLANNER):
            return C.worker(args.oid)
    if args.oid or args.action == "worker":
        parser.error("仅按三件固定名单执行")
    if args.action == "run":
        setup()
        with ThreadPoolExecutor(args.jobs) as pool:
            done = list(pool.map(launch, OBJECTS))
        if not all(done):
            raise SystemExit("未完成全部三件，保留已有记录")
    report()


if __name__ == "__main__":
    main()
