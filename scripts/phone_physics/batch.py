"""One versioned job per object, separate processes for native Genesis contexts."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .harness import fingerprints, reserve, run
from .records import RESULTS, ROOT, read, resolve, scan, write
from .replay import shared_model


def freeze(out, dirs):
    locks = [read(p / "freeze.json") for p in dirs]
    base = locks[0]
    if base["code"] != fingerprints() or any(
        x[k] != base[k] for x in locks for k in ("code", "prior_hashes", "method")
    ):
        raise ValueError("开发批次期间代码或先验发生变化，拒绝冻结")
    episodes = [sha for x in locks for sha in x["episodes"]]
    if len(episodes) != len(set(episodes)):
        raise ValueError("开发批次包含重复记录")
    write(
        out / "freeze.json",
        base
        | {
            "name": "batch",
            "shared_model": shared_model([read(d / "replay.json") for d in dirs]),
            "videos": [v for x in locks for v in x["videos"]],
            "names": [x["name"] for x in locks],
            "episodes": episodes,
        },
    )


def batch(jobs, native, validate):
    if not 1 <= jobs <= 8:
        raise ValueError("并行数应在 1 到 8 之间")
    labels, _ = scan()

    def names(split):
        return list(
            dict.fromkeys(
                resolve(e["name"])
                for entries in labels.values()
                for e in entries
                if e.get("name") and e["split"] == split
            )
        )

    train = names("fit")
    tests = names("validation") if validate else []
    if not train:
        raise ValueError("没有标注的开发记录")
    if set(train) & set(tests):
        raise ValueError("跨物体验证不能包含开发集物体")
    out = reserve("batch")
    print("批次", out, flush=True)

    def launch(name):
        print("开始", name, flush=True)
        log = out / (name + ".log")
        marker = out / (name + ".run.json")
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "scripts.phone_physics.batch",
            name,
            str(marker),
            str(out) if name in tests else "-",
            str(int(native)),
        ]
        with log.open("wb") as stream:
            proc = subprocess.run(
                cmd, check=False, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT
            )
        p = read(marker)["directory"] if marker.exists() else None
        print(
            name,
            "完成" if not proc.returncode else "失败，见 " + str(log),
            p,
            flush=True,
        )
        return {
            "name": name,
            "directory": p,
            "returncode": proc.returncode,
            "native": native,
        }

    rows = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows.extend(pool.map(launch, train))
        write(out / "runs.json", rows)
        if all(r["directory"] for r in rows):
            freeze(out, [RESULTS / r["directory"] for r in rows])
            if tests:
                print("已冻结开发批次，开始独立验证", flush=True)
                rows.extend(pool.map(launch, tests))
                write(out / "runs.json", rows)
    from .overview import build

    build(out)
    print((out / "index.html").as_uri(), flush=True)
    if any(r["returncode"] for r in rows):
        raise ValueError("有未完成的物体，请检查批次页与日志")


if __name__ == "__main__":
    name, marker, lock, native = sys.argv[1:]
    folder = run(name, validation=None if lock == "-" else lock, native=native == "1")
    write(Path(marker), {"directory": folder.name})
    if native == "1" and (folder / "genesis.json").is_file():
        from .native import smoke

        smoke(folder)
