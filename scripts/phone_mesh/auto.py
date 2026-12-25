"""从一个物体目录重建带纹理的封闭表面，导出离线预览和检查结果。"""

import argparse
import json
import math
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INBOX = ROOT / "phone_captures"
OUTPUTS = ROOT / "outputs/phone_mesh"
TEMPLATE = INBOX / "object.template.json"


def defaults(inputs):
    value = json.loads(TEMPLATE.read_text(encoding="utf-8-sig"))
    value["name"] = inputs.name or inputs.resolve().name
    return value


def metadata(inputs):
    path = inputs / "object.json"
    value = (
        json.loads(path.read_text(encoding="utf-8-sig"))
        if path.is_file()
        else defaults(inputs)
    )
    if not isinstance(value, dict):
        raise TypeError("object.json 顶层请填写一个 JSON 对象")
    for field in ("width_mm", "height_mm", "depth_mm", "mass_g"):
        n = value.get(field)
        if n is not None and (
            type(n) not in (float, int) or not math.isfinite(n) or n <= 0
        ):
            raise ValueError(f"object.json 内 {field} 应填写正数或 null")
    if not isinstance(value.get("name", ""), str):
        raise TypeError("name 应为字符串")
    json.dumps(value, allow_nan=False)
    return value


def initialize(inputs):
    inputs.mkdir(parents=True, exist_ok=True)
    path = inputs / "object.json"
    if not path.exists():
        with path.open("x", encoding="utf-8") as f:
            json.dump(defaults(inputs), f, ensure_ascii=False, indent=2)
            f.write("\n")
    print(path)
    print("在该目录放入照片和一个绕拍视频，按需填写 object.json。")


def reserve(name, out):
    if out:
        out.mkdir(parents=True, exist_ok=False)
        return out.resolve()
    for version in range(1, 10000):
        path = OUTPUTS / f"{name}_v{version}"
        try:
            path.mkdir(parents=True)
            return path
        except FileExistsError:
            continue
    raise FileExistsError("请选择新的 --out 目录")


def inventory(inputs):
    if not inputs.is_dir():
        raise ValueError(f"缺少 {inputs}。用 ./reconstruct --init 物体名 创建目录")
    files = sorted(
        p for p in inputs.iterdir() if p.is_file() and not p.name.startswith(".")
    )
    photos = [
        p
        for p in files
        if p.suffix.lower()
        in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
    ]
    videos = [
        p for p in files if p.suffix.lower() in {".mp4", ".mov", ".m4v", ".avi", ".mkv"}
    ]
    if len(videos) != 1 or not photos:
        raise ValueError(
            f"每个目录放一个视频和至少一张照片，当前有 {len(videos)} 个视频、{len(photos)} 张照片"
        )
    return videos[0], photos


def quality(root, cfg, results):
    from run import write

    info = json.loads((root / "asset/info.json").read_text())
    cal = json.loads((root / "work/calibration.json").read_text())
    surface = "appearance" in cfg or cfg.get("radial_fill", False)
    coverage = json.loads((root / "coverage.json").read_text())[
        "unobserved_body_uv_fraction" if surface else "nearest_filled_body_uv_fraction"
    ]["release"]
    warnings = []
    if "axis_sources" in cfg:
        warnings.append(
            "实拍比例与原宽高明显不符，定标时已对调宽高。原始测量文件未改动。"
        )
    if cfg["geometry"] == "guided":
        warnings.append(
            "辅助拟合。形状和视角有人工提示，三轴尺寸受输入约束，每组三帧共用粗标注。"
            + cfg["guide_notes"]
        )
    if cfg["geometry"] == "outline":
        warnings.append(
            "自动轮廓拟合。每组三帧从第一帧估计初始轮廓并分帧细化。"
            + cfg["guide_notes"]
        )
        if not cfg["measurements"].get("depth_mm"):
            warnings.append("深度根据外形估算，未实测。")
    if info["scale_from"] == "unscaled":
        warnings.append("未提供尺寸，按宽 100 mm 占位。")
    if cal["excluded_photos"]:
        warnings.append("未采用的照片为 " + "、".join(cal["excluded_photos"]))
    if cfg["selection"].get("fallback"):
        warnings.append(f"首选几何模式未通过，已使用 {cfg['geometry']}。")
    if cfg["geometry"] == "sweep" and cal.get("view_span", 1) < 0.38:
        warnings.append("侧面覆盖不足，截面厚度主要来自初始假设。")
    if cal.get("fallback_reason"):
        warnings.append("稀疏重建未通过，已退回光流估计。")
    if cal["alignment"] and cfg.get("camera_method") != "sfm":
        warnings.append("翻面角度由轮廓估计，两段交界处的纹理可能错位。")
    style = cfg.get("appearance", {})
    if "transparent_profile" in style:
        warnings.append(
            "透明壁和静态液面使用分层材质近似，不模拟折射、流动。贴图相关性不适用。"
        )
    elif "tint_rgb" in style:
        warnings.append(
            "使用指定纯色材质，避免烘焙背景。贴图相关性不反映透明材质的质量。"
        )
    elif coverage > 0.01:
        fill = "多尺度空间插值" if surface else "邻近颜色"
        if cfg.get("appearance", {}).get("faces"):
            fill = "三维邻域或面板照片"
        if cfg.get("mirror"):
            fill = "三维邻域或对称位置的颜色"
        warnings.append(f"约 {coverage:.1%} 的 UV 像素缺直接观测，已用{fill}填补。")
    if style.get("relief"):
        warnings.append("法线贴图由明暗和色差近似推算。微小起伏只在着色时显示。")
    if any(style.get(k) for k in ("swatches", "wrap", "patches", "layers")):
        warnings.append(
            "缺观测比例按原始多视角融合计算，未计入后续局部贴图或材质替换。"
        )
    if cfg.get("panel_frames"):
        warnings.append(
            "展开贴图额外读取了原分辨率训练帧 " + "、".join(cfg["panel_frames"]) + "。"
        )
    opt = results["optimized"]["mean"]
    if not {"tint_rgb", "transparent_profile"} & style.keys():
        if opt["texture_ncc"] is None:
            warnings.append("部分视角没有足够的纹理变化，无法计算平均纹理相关性。")
        elif opt["texture_ncc"] < 0.35:
            warnings.append("局部纹理相关性偏低，需检查反光、模糊和位置偏差。")
    if opt["iou"] < 0.85:
        warnings.append("留出轮廓与模型差异较大，请核对分割、相机与几何模式。")
    if opt["iou"] < results["direct"]["mean"]["iou"]:
        warnings.append("优化后留出轮廓分数下降，请对比初始模型。")
    for key, diff in info["measurement_deltas_mm"].items():
        if abs(diff) > cfg["measurements"][key + "_mm"] * 0.05:
            warnings.append(f"{key} 与填写值差 {diff:+.1f} mm，请检查定标。")
    write(
        root / "quality.json",
        {
            "geometry": cfg["geometry"],
            "selection": cfg["selection"],
            "triaxial": cfg.get("triaxial", False),
            "extra_tracks": cal.get("extra_tracks", []),
            "recovered_photos": [
                k
                for k, v in cal["photo_matches"].items()
                if isinstance(v, dict) and v.get("method") == "spot_consensus"
            ],
            "camera_method": cfg.get("camera_method", "flow"),
            "registered_photos": list(cal["photo_matches"]),
            "excluded_photos": cal["excluded_photos"],
            "training_views": len(cal["training_names"]),
            "held_out_frames": cfg["holdout"],
            "uv_unobserved" if surface else "uv_nearest_fill": coverage,
            "texture_method": "transparent_profile"
            if "transparent_profile" in style
            else "tint"
            if "tint_rgb" in cfg.get("appearance", {})
            else "layered"
            if set(cfg.get("appearance", {})) & {"sheet", "shell", "zones", "layers"}
            else "radial_fill"
            if cfg.get("radial_fill")
            else "surface"
            if surface
            else "classic",
            "check": "邻帧插值检查，不能验证绝对三维精度",
            "warnings": warnings,
        },
    )
    for warning in warnings:
        print(warning)


def package(root, name):
    archive = root / (name + ".zip")
    paths = [
        "asset",
        "viewer.html",
        "preview.jpg",
        "comparison.jpg",
        "v1_vs_v2.jpg",
        "photos.jpg",
        "object.json",
        "reconstruction.json",
        "quality.json",
        "coverage.json",
        "benchmark/metrics.json",
        "work/trace.json",
        "selection.json",
        "work/training_iou.json",
        "work/panel_alignment.json",
        "work/masks.jpg",
        "benchmark/photos.json",
    ]
    files = []
    for key in paths:
        path = root / key
        if path.is_dir():
            files.extend(sorted(path.iterdir()))
        elif path.is_file():
            files.append(path)
    with zipfile.ZipFile(
        archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=5
    ) as z:
        for path in files:
            z.write(path, path.relative_to(root))
    with zipfile.ZipFile(archive) as z:
        if z.testzip():
            raise OSError("压缩包校验失败")


def execute(inputs, args):
    obj = metadata(inputs)
    video, photos = inventory(inputs)
    import cv2
    from reconstruction import fit_orbit, prepare_orbit
    from report import report
    from run import benchmark, digest, write
    from verify import verify

    name = re.sub(r"[^\w.-]+", "_", inputs.name).strip("._") or "object"
    root = reserve(name, args.out)
    print("输出目录", root)
    work = root / "work"
    work.mkdir()
    cfg = {
        "asset_name": name,
        "measurements": obj,
        "method": "orbit",
        "poses": args.poses,
        "stem": False,
        "video": video.name,
        "photos": [p.name for p in photos],
        "single_pass": args.single_pass,
        "release_extra_photos": [],
        "texture_width": args.texture_width,
    }
    write(root / "object.json", obj)
    hashes = {p.name: digest(p) for p in [video, *photos]}
    print("[1/4] 分割、跟踪、匹配照片")
    from routing import identify
    from sweep import reconstruct_sweep

    guide_file = inputs / "reconstruction.json"
    guided = (
        guide_file.is_file()
        and args.geometry in ("guided", "auto")
        and args.poses == "auto"
    )
    if args.texture_mode == "surface" and not guided and args.geometry != "outline":
        raise ValueError("表面补色需要 guided 或显式指定 --geometry outline。")
    if guided:
        guide = json.loads(guide_file.read_text(encoding="utf-8-sig"))
        if not isinstance(guide, dict):
            raise ValueError("reconstruction.json 顶层需要 JSON 对象")
        if guide.get("media_sha256") and guide["media_sha256"] != list(hashes.values()):
            raise ValueError(
                "当前素材与视角标注不一致，请更新 reconstruction.json，或指定 --geometry radial / sweep / hull。"
            )
        if args.texture_mode != "auto":
            if guide.pop("appearance", None) is not None:
                guide["notes"] = "贴图对照实验，已关闭该物体的分区和材质提示。"
            if args.texture_mode == "surface":
                guide["appearance"] = {}
        write(root / "reconstruction.json", guide)
        selection = {"suggested": "guided", "source": "reconstruction.json"}
    elif args.geometry == "guided":
        raise ValueError("辅助拟合需要 reconstruction.json 及默认 --poses auto。")
    else:
        selection = identify(inputs, cfg["photos"])
    mode = args.geometry
    if mode == "auto":
        mode = selection["suggested"] if args.poses == "auto" else "radial"
    selection.update(requested=args.geometry)
    if guided:
        print("几何模式 guided，读取视角和截面提示。")
    else:
        print(
            f"几何模式 {mode}，照片轮廓跨度² / 面积中位数 {selection['median_span2_area']:.2f}，复杂轮廓 {selection['complex_views']}/{selection['sample_size']}"
        )
    modes = [mode]
    if mode not in ("hull", "guided") and args.geometry == args.poses == "auto":
        modes.append("hull")
    if (
        args.geometry == args.poses == "auto"
        and not guided
        and obj.get("width_mm")
        and obj.get("height_mm")
    ):
        modes.append("outline")
    base = cfg
    for mode in modes:
        cfg = dict(base, geometry=mode, selection=selection)
        if mode == "radial" and args.texture_mode == "auto":
            cfg["radial_fill"] = True
        write(work / "hashes.json", hashes)
        write(root / "selection.json", dict(selection, selected=mode))
        try:
            if mode in ("guided", "outline"):
                from guided import reconstruct_guided

                if mode == "outline":
                    from adaptive import propose

                    print("按独立轮廓搜索候选形状和相机方向")
                    guide = propose(inputs, cfg)
                    guide["media_sha256"] = list(hashes.values())
                    print(
                        "自动选择",
                        guide["template"],
                        "参与拟合的视角组数",
                        len(guide["views"]),
                    )
                    if args.texture_mode == "classic":
                        guide.pop("appearance", None)
                    if args.texture_mode == "surface":
                        guide["appearance"] = {}
                    selection.update(
                        family=guide["template"]["family"],
                        candidate_count=guide["candidate_count"],
                    )
                    write(root / "selection.json", dict(selection, selected=mode))
                    write(root / "reconstruction.json", guide)

                reconstruct_guided(inputs, work, cfg, guide)
            elif mode == "hull":
                from hull import reconstruct_hull

                reconstruct_hull(inputs, work, cfg)
            elif mode == "sweep":
                reconstruct_sweep(inputs, work, cfg)
            else:
                cams = prepare_orbit(inputs, work, cfg)
                print("[2/4] 迭代拟合曲面")
                fit_orbit(work, cfg, cams)
            break
        except ValueError as err:
            failures = selection.setdefault("failures", {})
            failures[mode] = str(err)
            write(root / "selection.json", dict(selection, selected=mode))
            if mode == modes[-1]:
                if len(failures) > 1:
                    raise ValueError(
                        "，".join(f"{m} 未通过（{v}）" for m, v in failures.items())
                    ) from err
                raise
            selection["fallback"] = str(err)
            work.rename(root / ("incomplete_" + mode))
            work.mkdir()
            print(f"{mode} 未通过，改用 {modes[modes.index(mode) + 1]}。原因为 {err}")
    write(root / "config.json", cfg)
    cv2.setNumThreads(3)
    print("[3/4] 烘焙贴图，按相同视角比较初始与优化结果")
    data, tex, results = benchmark(root, cfg, args.texture_width)
    quality(root, cfg, results)
    report(root, cfg, data, tex, results)
    print("[4/4] 从磁盘重读并验证模型")
    verify(root)
    package(root, name)
    print((root / "viewer.html").as_uri())
    print(root / (name + ".zip"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", help="phone_captures 下的物体名，或完整目录路径")
    parser.add_argument(
        "--init", action="store_true", help="创建目录和模板，保留已填内容"
    )
    parser.add_argument(
        "--single-pass",
        action="store_true",
        help="仅径向模式，未翻面时只使用最长连续片段",
    )
    parser.add_argument(
        "--texture-width", type=int, default=3072, help="贴图长边，快速预览可用 1024"
    )
    parser.add_argument(
        "--texture-mode",
        choices=["auto", "classic", "surface"],
        default="auto",
        help="按配置贴图、旧版融合、仅通用表面补色（guided 或 outline）",
    )
    parser.add_argument("--out", type=Path, help="另存到新的输出目录")
    parser.add_argument(
        "--poses",
        default="auto",
        choices=["auto", "flow", "sfm"],
        help="自动选择、只用光流或要求稀疏重建成功",
    )
    parser.add_argument(
        "--geometry",
        choices=["auto", "radial", "sweep", "hull", "guided", "outline"],
        default="auto",
        help="根据轮廓自动选择、径向曲面、沿中心线变化的截面、多视角轮廓交集、按 reconstruction.json 辅助拟合或独立轮廓匹配",
    )
    args = parser.parse_args()
    if args.geometry == "outline" and args.poses != "auto":
        parser.error("独立轮廓模式需要 --poses auto。")
    if args.geometry == "sweep" and args.poses != "auto":
        parser.error("sweep 使用轮廓配准，请去掉 --poses。")
    if args.geometry == "hull" and args.poses == "flow":
        parser.error("hull 需要稀疏重建，请去掉 --poses flow。")
    inputs = Path(args.folder).expanduser()
    if "/" not in args.folder and args.folder not in (".", ".."):
        inputs = INBOX / inputs
    if args.texture_width < 512 or args.texture_width % 2:
        parser.error("贴图长边需为不小于 512 的偶数")
    try:
        if args.init:
            initialize(inputs)
        else:
            execute(inputs, args)
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
