"""friction-B 在 A 的输入上只增加接触表面粗糙度。"""
import csv
import json
import shutil
from pathlib import Path

from risk_mvp.frontend import friction_a as A, censor_s as S, censor_k as K, dataset100 as D

OUT = A.OUT.parent / "friction_B"
BASELINE = Path("tmp-friction-A-results/friction_A/predictions.csv")
PROMPT = """物体名称：{name}。重量：{grams} g。图片从左到右是正视图、侧视图和俯视图。
请判断机械手从侧面夹持这个物体时，指腹实际接触的主要外表面有多粗糙。有包装时只看包装外层。
1 非常光滑，几乎感觉不到纹理
2 较光滑，有细微纹理
3 中等，能感觉到均匀的细纹
4 较粗糙，有明显颗粒、纤维或凹凸
5 非常粗糙，有强烈的颗粒感或密集深纹
只判断局部表面纹理，忽略印刷图案、整体形状和模型网格伪影。不要将黏性、软硬或防滑性当成粗糙度。
只根据给出的三视图、名称、重量和常识选最可能的一档，不查文件或网络。仅返回 JSON，例如 {{"roughness":3}}。"""
SCHEMA = dict(
    type="object",
    properties={"roughness": dict(type="integer", enum=[1, 2, 3, 4, 5])},
    required=["roughness"],
    additionalProperties=False,
)


def grade(answer):
    if not isinstance(answer, dict) or set(answer) != {"roughness"}:
        raise ValueError("只接受粗糙度")
    n = answer["roughness"]
    if type(n) is not int or not 1 <= n <= 5:
        raise ValueError("粗糙度必须为 1 到 5 的整数")
    return n


def views(ids):
    old = K.read(S.VIEWS / "inputs.json")
    new = K.read(A.SOURCE / "vlm_inputs.json")
    objects, photos, paths = {}, {}, {}
    for oid in ids:
        root, manifest = (S.VIEWS, old) if oid in old["objects"] else (D.OUT, new)
        path = root / "photos" / f"{oid}.png"
        digest = manifest["photos"][oid]
        if K.digest(path) != digest:
            raise ValueError(f"{oid} 三视图与原判断不一致")
        item = manifest["objects"][oid]
        objects[oid] = dict(name=item["name"], grams=item["grams"])
        photos[oid] = digest
        paths[oid] = path
    return objects, photos, paths


def ask(ids, out):
    objects, photos, paths = views(ids)
    cache = out / "answers"
    cache.mkdir(parents=True, exist_ok=True)
    K.freeze(
        out / "inputs.json",
        dict(objects=objects, photos=photos, prompt=PROMPT, schema=SCHEMA, model=S.MODEL, effort=S.EFFORT),
    )
    logs = out.parent / "friction_B_private"
    logs.mkdir(exist_ok=True)
    flags = None
    answers = {}
    for oid, item in objects.items():
        dest = cache / f"{oid}.json"
        if not dest.exists():
            if flags is None:
                codex = shutil.which("codex") or "codex"
                flags = S.codex_flags(codex)
                S.preflight(codex, flags, S.MODEL, S.EFFORT, log=logs / "preflight.log")
            raw = S.ask_json(
                codex,
                flags,
                paths[oid],
                PROMPT.format(**item),
                SCHEMA,
                S.MODEL,
                S.EFFORT,
                600,
                log=logs / f"{oid}.log",
            )
            answer = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
            grade(answer)
            K.save(dest, answer)
        answers[oid] = grade(K.read(dest))
        print(len(answers), oid, answers[oid], flush=True)
    K.save(out / "roughness.json", answers)
    return answers


def baseline(rows):
    with BASELINE.open(encoding="utf-8-sig") as f:
        prev = {r["id"]: r for r in csv.DictReader(f)}
    if prev.keys() != rows.keys():
        raise ValueError("与 A 物体清单不一致")
    for oid, r in rows.items():
        a = prev[oid]
        if r["split"] != a["split"] or (float(a["measured"]) if a["measured"] else None) != r["measured"]:
            raise ValueError(f"{oid} 与 A 划分或实测值不一致")
    return {o: float(v["predicted"]) for o, v in prev.items()}


def main():
    A.P.require_5090()
    rows, x, groups = A.inputs()
    previous = baseline(rows)
    roughness = ask(rows, OUT)
    for oid in rows:
        x[oid].append(roughness[oid])
    train = {o: rows[o]["measured"] for o in groups["train"]}
    pred, ref, model = A.predict(x, train, columns=[*A.COLUMNS, "roughness"])
    for oid, r in rows.items():
        r.update(roughness=roughness[oid], friction_A=previous[oid])
    A.report(OUT, rows, groups, pred, ref, model, comparisons=("friction_A",))


if __name__ == "__main__":
    main()
