"""按全量清单补齐训练用文件。只写缺失项，不解压旧配置或更改训练划分。"""

import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE.parent / "51" / "dataset_51_assets_parameters_v1.zip"
BASE_URL = (
    "https://media.githubusercontent.com/media/zhangshiqi1127/LLMTactile/"
    "88cde4239966d7e03edbadba89c47b5534991bb9/dataset_release/51/" + BASE.name
)
# 旧包中本版实际使用的文件，按路径排序。即使训练机不保留压缩包也能离线核对。
LEGACY_DIGEST = "379a30c8e2e31517c1d9d962c2ffd98fad547849bb5e7b44ac22f473d918f23c"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def install(source, target):
    """同一文件系统内原子补入，已有文件（含本地修改）保持原样。"""
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "file"
        with stage.open("wb") as out:
            shutil.copyfileobj(source, out)
        target.hardlink_to(stage)


def legacy_files(rows):
    return sorted(
        {
            name
            for row in rows
            for name in row["assets"].values()
            if name.startswith("risk_mvp/assets/")
        }
    )


def restore_legacy(names):
    missing = [n for n in names if not (ROOT / n).is_file()]
    if not missing:
        return
    expected = BASE.with_suffix(".sha256").read_text().split()[0]
    with tempfile.TemporaryDirectory() as tmp:
        archive = BASE
        if not BASE.exists() or BASE.stat().st_size < 1024:
            # 未装 Git LFS 的克隆只含指针。取同一固定提交的原包，不替换指针。
            print("从 GitHub 下载 51 件历史底包，约 389 MiB", flush=True)
            archive = Path(tmp) / BASE.name
            with (
                urllib.request.urlopen(BASE_URL, timeout=120) as src,
                archive.open("wb") as out,
            ):
                shutil.copyfileobj(src, out)
        if digest(archive) != expected:
            raise ValueError("历史包 SHA-256 不符，请检查 Git LFS 文件")
        with zipfile.ZipFile(archive) as z:
            for name in missing:
                if ".." in Path(name).parts:
                    raise ValueError(name)
                with z.open(name) as src:
                    install(src, ROOT / name)
    print(f"历史底包补入 {len(missing)} 个文件", flush=True)


def restore_squash(rows):
    pending = [
        r
        for r in rows
        if r["dataset"] == "Squash"
        and any(
            not (HERE / "assets" / r["id"] / n).is_file()
            for n in [*r["files"], "summary.json"]
        )
    ]
    if not pending:
        return
    from build import build, prepare, save

    raw = HERE / "raw"
    prepare([r["id"] for r in pending], raw)
    for row in pending:
        key = row["id"]
        print(f"从原站文件重建 {key}", flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / key
            build(key, stage, raw)
            # 参数内容相同才使用发布版的键顺序和相对路径，避免 JSON 排序影响校验。
            cfg = json.loads((ROOT / row["settings"]).read_text())
            cfg["geometry"] = {
                k: Path(v).name if v else v for k, v in cfg["geometry"].items()
            }
            if cfg != json.loads((stage / "genesis.json").read_text()):
                raise ValueError(f"{key} 重建参数与发布版不一致")
            save(stage / "genesis.json", cfg)
            check_files(stage, row)
            summary = json.loads((stage / "summary.json").read_text())
            save(stage / "summary.json", {k: v for k, v in row.items() if k in summary})
            for name in [*row["files"], "summary.json"]:
                with (stage / name).open("rb") as src:
                    install(src, HERE / "assets" / key / name)


def check_files(folder, row):
    for name, sha in row["files"].items():
        if digest(folder / name) != sha:
            raise ValueError(
                f"{row['id']}/{name} 与发布版不同，请核对依赖版本和本地修改"
            )


def verify(rows):
    paths = {
        n
        for row in rows
        for n in [row["settings"], row["preview"], *row["assets"].values()]
    }
    missing = sorted(n for n in paths if not (ROOT / n).is_file())
    if missing:
        raise ValueError(f"缺少 {len(missing)} 个文件，如 {missing[0]}")
    h = hashlib.sha256()
    for n in legacy_files(rows):
        h.update(n.encode() + b"\0" + bytes.fromhex(digest(ROOT / n)))
    if h.hexdigest() != LEGACY_DIGEST:
        raise ValueError("旧包文件与发布版不同，请检查本地修改")
    for r in rows:
        if r.get("files"):
            check_files(HERE / "assets" / r["id"], r)
    print(f"已核对 {len(rows)} 件物体，{len(paths)} 个清单文件齐全。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="仅离线检查，不下载、不写入"
    )
    args = parser.parse_args()
    rows = json.loads((HERE / "manifest.json").read_text())["objects"]
    if len(rows) != 101 or len({r["id"] for r in rows}) != len(rows):
        parser.error("全量清单条数或编号有误")
    if not args.check:
        restore_legacy(legacy_files(rows))
        restore_squash(rows)
    verify(rows)


if __name__ == "__main__":
    main()
