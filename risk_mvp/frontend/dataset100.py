"""百件清单、独立网格缓存和固定蛋托。仅在 5090 调用仿真入口。"""
import csv
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from risk_mvp import egg_stand, objects
from risk_mvp.frontend import censor_k as K, censor_p as P, dataset52 as D, censor_n as N, phone15

TABLE = Path("dataset_release/100/simulation.csv")
OUT = Path("outputs/risk_mvp/hundred")
EGG = "h_egg"
# 方案 A。清单和布局保留物体原值，Genesis 接触对取两侧较大的系数。
HAND_MU = 1.0
# Genesis 的长度参数，作为指腹接触的初始近似，未用 XHand 实测标定。
TORSIONAL_M = 0.005
ROLLING_M = 0.0001


def catalog():
    old = {v["dataset_id"]: o for o, v in D.all_objects().items()}
    with TABLE.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    items = {}
    for r in rows:
        key = r["id"]
        oid = old.get(key, "h_" + key)
        if oid in items or (r["dataset"] == "52") != (key in old):
            raise ValueError(f"重复或来源不一致：{key}")
        lo, hi = float(r["damage_low_N"]), float(r["damage_high_N"])
        mass, mu = float(r["mass_g"]) / 1000, float(r["mu_used"])
        if not (0 < lo < hi and mass > 0 and mu > 0):
            raise ValueError(key)
        items[oid] = dict(
            dataset_id=key,
            name=r["name"],
            source=r["source"],
            previous=key in old,
            model=r["model"],
            mass_kg=mass,
            mu=mu,
            damage_N=[lo, hi],
            glb=r["asset"],
            bbox_mm=[float(r[k + "_mm"]) for k in "xyz"],
        )
    if len(items) != 100 or len(old) != 52 or not set(old.values()) <= items.keys():
        raise ValueError("百件清单与旧 52 件不匹配")
    return items


def mesh_path(root, oid):
    if oid.startswith("h_") or oid == K.BERRY:
        return objects.mesh_path(oid, root / "assets")
    return objects.mesh_path(oid)


def install(items):
    D.install()
    for oid, e in items.items():
        key = "hundred:" + oid
        objects.CATEGORIES[key] = tuple(e["damage_N"])
        record = dict(
            category=key,
            mass_kg=e["mass_kg"],
            cue="crease",
            group="all",
            conditions=("plain",),
            mass_mode="catalog",
        )
        if oid in phone15.SUPPORTS:
            h = phone15.SUPPORTS[oid]
            record["stand"] = dict(lift=h, posts=[(0.0, 0.0, h, h / 2)], box=True)
        objects.CATALOG[oid] = record


def egg_scene_class(base, gs):
    from risk_mvp.scene import OBJECT_XY, TABLE_TOP_Z

    class EggScene(base):
        def __init__(self, oid, *args, **kw):
            if oid != EGG:
                super().__init__(oid, *args, **kw)
                return
            origin = (*OBJECT_XY, TABLE_TOP_Z)
            pose, egg = egg_stand.poses(origin)
            add = gs.Scene.add_entity

            def insert(scene, morph, *args, **kwargs):
                # 在桌面与机械臂之间插入托座，将托座碰撞计入碰桌。
                if hasattr(self, "table") and not hasattr(self, "fixture"):
                    support = gs.morphs.Mesh(
                        file=str(egg_stand.BASE),
                        fixed=True,
                        convexify=False,
                        decimate=False,
                        watertighten=0,
                        file_meshes_are_zup=False,
                        **pose,
                    )
                    self.fixture = add(scene, support, material=gs.materials.Rigid())
                if hasattr(self, "robot") and isinstance(morph, gs.morphs.Mesh):
                    morph.pos = egg["pos"]
                    morph.decimate = False
                return add(scene, morph, *args, **kwargs)

            with patch.object(gs.Scene, "add_entity", insert):
                super().__init__(oid, *args, **kw)
            if self.table_links[1] != self.fixture.link_start:
                raise ValueError("托座未与桌面连续注册")
            self.table_links = (self.table_links[0], self.fixture.link_end)
            self.center0 = np.array(egg["pos"])

    return EggScene


def fingertip_scene_class(base, gs, items, *, angular=False, match_hand_to_object=False):
    """百件默认固定手部摩擦、关闭抗扭和滚动。contact-A 显式选择原配置。"""
    from ur7e_xhand_sim.build_assets import FINGERS

    class FingertipScene(base):
        def __init__(self, oid, *args, **kwargs):
            init = gs.Scene.__init__

            def configure(scene, *a, rigid_options, **kw):
                rigid_options.enable_torsional_friction = angular
                rigid_options.enable_rolling_friction = angular
                init(scene, *a, rigid_options=rigid_options, **kw)

            with patch.object(gs.Scene, "__init__", configure):
                super().__init__(oid, *args, **kwargs)

            # Genesis 对两个接触面的系数取最大值。清除非指尖几何体的默认阻力，
            # 否则桌面、物体和蛋托之间也会产生额外阻力。
            solver = self.scene.rigid_solver
            tips = np.zeros(solver.n_geoms, dtype=np.float32)
            for link_name in FINGERS.values():
                geoms = self.robot.get_link(link_name).geoms
                if not geoms:
                    raise ValueError(f"指尖缺少碰撞几何体 {link_name}")
                for geom in geoms:
                    tips[geom.idx] = 1
            for kind, length in (("torsional", TORSIONAL_M), ("rolling", ROLLING_M)):
                expected = tips * length if angular else np.zeros_like(tips)
                getattr(solver, f"set_geoms_friction_{kind}")(expected)
                actual = getattr(solver, f"get_geoms_friction_{kind}")().cpu().numpy()
                if not np.allclose(actual, expected, rtol=1e-5, atol=1e-9):
                    raise RuntimeError(f"指尖摩擦参数写入不一致 {kind}")
            if not match_hand_to_object:
                # UR7e 和 XHand 是同一实体。只更新手部，保留机械臂的材料。
                for link in self.robot.links:
                    if link.name.startswith("right_hand"):
                        link.set_friction(HAND_MU)
            self.set_friction(items[oid]["mu"])

        def set_friction(self, mu):
            # 同一批只含一件物体的多种摆放。直接写滑动系数，保持全局缩放为 1，
            # 避免 set_friction_ratio 同时改变抗扭与滚动阻力。
            values = np.broadcast_to(np.asarray(mu, float), (self.E,))
            if not np.all(values == values[0]):
                raise ValueError("百件场景同一物体的各摆放必须共用接触摩擦系数")
            self.obj.set_friction(float(values[0]))
            if match_hand_to_object:
                self.robot.set_friction(float(values[0]))

    return FingertipScene


@contextmanager
def scene_assets(root, items, *, angular=False, match_hand_to_object=False):
    P.require_5090()
    import genesis as gs
    from risk_mvp import scene

    install(items)
    paths = {o: mesh_path(root, o) for o in items}

    def require(ids):
        for o in ids:
            if not paths[o].is_file():
                raise FileNotFoundError(paths[o])

    with (
        patch.object(objects, "mesh_path", lambda oid, *a, **kw: paths[oid]),
        patch.object(objects, "download", require),
        patch.object(
            scene,
            "GraspScene",
            fingertip_scene_class(
                egg_scene_class(scene.GraspScene, gs),
                gs,
                items,
                angular=angular,
                match_hand_to_object=match_hand_to_object,
            ),
        ),
    ):
        yield


def convert(root, oid, e, rest=None):
    source = Path(e["glb"])
    # 统一按 glTF 的 Y 向上约定转换，包括长宽高接近的资产。
    if oid == EGG:
        rest = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    with patch.object(phone15, "choose_frame", lambda m, b, **kw: choose_frame(m, b, y_up=True)):
        return phone15.convert(oid, source, e["bbox_mm"], assets=root / "assets", rest_R=rest)


choose_frame = phone15.choose_frame


def prepare(root):
    P.require_5090()
    items = catalog()
    root.mkdir(exist_ok=True, parents=True)
    archive = K.read(N.BASE / "inputs.json")
    stamp = dict(
        table=K.digest(TABLE),
        split=K.digest(SPLIT),
        base=K.digest(egg_stand.BASE),
        script=K.digest(__file__),
    )
    lock = root / "assets_input.json"
    # 仅兼容上次草莓未通过静置的准备阶段。其余网格逐件检查哈希。
    old = dict(stamp, script="d157b0496e3a5ade70b6273de1403cfdebbd9593d697022342e8377c641bed35")
    if lock.exists() and K.read(lock) == old and not (root / "protocol.json").exists():
        K.freeze(root / "assets_input_before_berry.json", old)
        K.save(lock, stamp)
    K.freeze(lock, stamp)
    rows = K.read(root / "prepare.json") if (root / "prepare.json").exists() else {}
    with scene_assets(root, items):
        for oid, e in items.items():
            if (
                oid in rows
                and rows[oid]["stable"]
                and objects.mesh_path(oid).is_file()
                and K.digest(objects.mesh_path(oid)) == rows[oid]["mesh"]
            ):
                continue
            if e["previous"] and oid != K.BERRY:
                path = objects.mesh_path(oid)
                if K.digest(path) != archive[oid]:
                    raise ValueError(f"{oid} 网格与已验证版本不一致")
                r = dict(size_ok=True)
            else:
                r = convert(root, oid, e)
            if oid == K.BERRY and K.digest(objects.mesh_path(oid)) != archive[oid]:
                raise ValueError("草莓初始网格与 K 不符")
            if not r["size_ok"]:
                raise ValueError(f"{oid} 尺寸异常：{r}")
            rot = np.eye(3)
            for attempt in range(phone15.REST_ROUNDS + 1):
                state = phone15.settle(oid)
                step = state.pop("_R")
                if (
                    state["stable"]
                    or oid == EGG
                    or (e["previous"] and oid != K.BERRY)
                    or attempt == phone15.REST_ROUNDS
                ):
                    break
                rot = np.asarray(step) @ rot
                r = convert(root, oid, e, rot)
            if oid in phone15.CREST_UP:
                state["stable"] = state["drift_mm"] <= phone15.UNSTABLE_DRIFT_MM and state["dz_mm"] > -20
            if oid == EGG:
                state["stable"] = state["stable"] and abs(state["dz_mm"]) < 3
            rows[oid] = dict(
                **state,
                extent_m=objects.load(oid)["extent_m"],
                mesh=K.digest(objects.mesh_path(oid)),
                rest_rounds=attempt,
            )
            K.save(root / "prepare.json", rows)
            print(oid, e["name"], state, flush=True)
    bad = [o for o, r in rows.items() if not r["stable"]]
    if bad:
        raise ValueError(f"初始摆放不稳定：{bad}")


SPLIT = Path("docs/dataset_100_split.json")


def split():
    data = K.read(SPLIT)
    if data["source_sha256"] != K.digest(TABLE):
        raise ValueError("百件清单已变动，不能混用实验版本")
    tr, te = data["train"], data["test"]
    items = catalog()
    if (
        len(tr) != 70
        or len(te) != 30
        or set(tr + te) != set(items)
        or any(items[o]["previous"] for o in te)
    ):
        raise ValueError("必须是 70 件训练和 30 件新增留出物体")
    return dict(train=tr, test=te)


def layouts(original, items):
    def draw(oid, n, seed):
        rows = original(oid, n, seed)
        for r in rows:
            r["mu"] = items[oid]["mu"]
            if oid == EGG:
                # 固定托座上的蛋只绕竖轴旋转，不能独立横移 10 mm。
                x, y, _ = egg_stand.EGG_CENTER
                a = np.radians(r["yaw_deg"])
                r["shift_xy"] = np.array(
                    [x * np.cos(a) - y * np.sin(a) - x, x * np.sin(a) + y * np.cos(a) - y]
                )
        return rows

    return draw


def prepared(root):
    data = K.read(root / "prepare.json")
    if set(data) != set(catalog()) or not all(v["stable"] for v in data.values()):
        raise ValueError("资产缺失或摆放未通过")
    for o, v in data.items():
        if K.digest(mesh_path(root, o)) != v["mesh"]:
            raise ValueError(f"{o} 网格与准备结果不一致")
    return data
