"""按固定索引拉取所需成员。仅访问公开源，先校验再交给模型加载器。"""

import gzip
import hashlib
import io
import json
import tarfile
import tempfile
import zipfile
from pathlib import Path

import requests
from catalog import INDEX, SS, read


def check(folder, info):
    h = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        h.update(
            path.relative_to(folder).as_posix().encode()
            + b"\0"
            + hashlib.sha256(path.read_bytes()).digest()
        )
    if h.hexdigest() != info["source_files_sha256"]:
        raise ValueError(f"{folder} 原始文件不完整或版本有变化")


def get(url, byte_range=None):
    headers = {}
    if byte_range:
        a, b = byte_range
        headers["Range"] = f"bytes={a}-{b}"
        url += f"?candidate={a}"
    with requests.get(url, headers=headers, stream=True, timeout=(20, 100)) as r:
        r.raise_for_status()
        if byte_range and (
            r.status_code != 206
            or not r.headers.get("Content-Range", "").startswith(f"bytes {a}-{b}/")
            or len(r.content) != b + 1 - a
        ):
            raise ValueError("服务端没有返回指定字节段")
        return r.content


def prepare(keys, raw):
    src = read(INDEX)
    raw.mkdir(parents=True, exist_ok=True)
    missing = {
        src[k]["id"] for k in keys if k.startswith("ss_") and not (raw / k).exists()
    }
    placements = {}
    if missing:
        for line in gzip.GzipFile(
            fileobj=io.BytesIO(get(SS + "visuals/objaverse_art.jsonl.gz"))
        ):
            rec = json.loads(line)
            if rec["id"] in missing:
                placements[rec["id"]] = rec
    for k in keys:
        d = raw / k
        row = src[k]
        if d.exists():
            check(d, row)
            continue
        with tempfile.TemporaryDirectory(dir=raw) as tmp:
            stage = Path(tmp) / k
            stage.mkdir()
            if k.startswith("sq_"):
                from scripts.download_squash_sim_meshes_v1 import URL, RangeReader

                assert row["url"] == URL
                with zipfile.ZipFile(RangeReader()) as z:
                    for member in ["metadata.json", "sim/mesh.obj"]:
                        (stage / Path(member).name).write_bytes(
                            z.read(row["member"] + member)
                        )
                (stage / "preview.glb").write_bytes(get(row["visual_url"]))
            else:
                ss = k.startswith("ss_")
                span = (row["start"], row["start"] + row["length"] - 1) if ss else None
                blob = get(row["url"], span)
                with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as z:
                    for item in z:
                        if not item.isfile():
                            continue
                        f = (
                            Path(item.name).relative_to(row["id"])
                            if ss
                            else Path(item.name).name
                        )
                        if ss:
                            if ".." in f.parts:
                                raise ValueError("非法路径")
                            if str(f) not in (
                                "asset.json",
                                "grasps.json",
                                "interaction_profile.json",
                                "priors/object_prior.json",
                                "sim/fixed_main/model.xml",
                            ) and not f.match("sim/fixed_main/meshes/*.obj"):
                                continue
                        elif f not in (
                            "textured.obj",
                            "textured.mtl",
                            "texture_map.png",
                        ):
                            continue
                        (stage / f).parent.mkdir(parents=True, exist_ok=True)
                        (stage / f).write_bytes(z.extractfile(item).read())
                if ss:
                    (stage / "source.glb").write_bytes(get(row["visual_url"]))
                    (stage / "visual.json").write_text(
                        json.dumps(placements[row["id"]])
                    )
            check(stage, row)
            stage.rename(d)
        print("校验通过", k, flush=True)
