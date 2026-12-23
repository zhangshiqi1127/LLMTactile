"""All 52 objects of dataset_release/52 in the grasp evaluation: phone15.py's pipeline with its 15 objects, the 12
later phone reconstructions and the 25 simulation assets. No other file is edited: phone15.install (which phone15's
and censor_c's commands call) is replaced in this process.

Objects:
  phone  27, ids ph_<folder>, exactly as phone15.phone_objects(include_unsplit=True).
  sim    25, ids ds_<dataset id> (the older objects of the same name keep their models and ids). Mesh: the first of
         source_candidates whose extents match the manifest's bbox_mm, a textured one first; the tennis ball and the
         wood block (primitives in MuJoCo files) fall back to a sphere / box of the manifest's size. An untextured mesh
         gets one plain colour (marked in sources.json: a photo of it says little about the material).
         These are not reconstructions of real items.
  damage the manifest's current ranges for all 52 (not phone15's frozen ones). mass: the manifest's.
  soft   simulated rigid, as in phone15, and marked in the tables.
Physics uses the convex hull, as for every object of this line.

Split (docs/dataset_52_split.json, 33 train / 19 test): an object whose dataset id was a training object of phone15 or
of the 48-object split is a training object here (PoseCoder was developed on those); the others are test objects.
Phone15's split differs in one object: its test object orange was a training object of the 48. Splits 'd52_train' (seed 5000) and 'd52_test' (seed 6000, only with
FRONTEND_HOLDOUT=1).

  python risk_mvp/frontend/dataset52.py prepare --out $P/prepare          # the 37 new ones; --all: all 52
  python risk_mvp/frontend/dataset52.py eval -- run --policy $POL --split d52_train --hold sufficient ... --out ...
  python risk_mvp/frontend/dataset52.py astra -- render --objects ... --out $P/astra
  python risk_mvp/frontend/dataset52.py table --runs k8=$P/train k8=$P/test --out $P/table
  python risk_mvp/frontend/dataset52.py objects                         # the training objects, after prepare
  python risk_mvp/frontend/dataset52.py dev -- run --policy risk_mvp/frontend/policy.py --split train --out ...
  python risk_mvp/frontend/dataset52.py diag -- run --policy ... --seed 0 --out ...
  python risk_mvp/frontend/dataset52.py censor run --level 2 -- run --policy $POL --split d52_train --damage ...
dev, diag and objects are the coding agent's view: 'train' is the 33 training objects at seed 0 (or 1), and without
FRONTEND_HOLDOUT=1 every other split is removed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from risk_mvp.frontend import phone15 as P  # noqa: E402

SPLIT_FILE = ROOT/'docs/dataset_52_split.json'
SPLIT_SEEDS = dict(d52_train=5000, d52_test=6000)
SOURCES = ROOT/'outputs/risk_mvp/dataset52_sources'
PRIMITIVES = {'056_tennis_ball': ('sphere', (200, 215, 60)), 'new_19': ('box', (185, 145, 95))}
PLAIN_RGB = (200, 200, 200)
MESH_SUFFIXES = ('.glb', '.obj', '.usd')
PHONE_INSTALL, PHONE_OBJECTS = P.install, P.phone_objects


# ---------------------------------------------------------------- objects
def sim_objects(manifest: Path = P.MANIFEST) -> dict:
    """{ds_<dataset id>: entry} of the manifest's objects that are not phone reconstructions; entries as
    phone15.phone_objects, plus the manifest record. 'glb' is the mesh cmd_prepare wrote (see select_source)."""
    phones = {e['dataset_id'] for e in PHONE_OBJECTS(manifest, include_unsplit=True).values()}
    out = {}
    for o in json.loads(Path(manifest).read_text(encoding='utf-8'))['objects']:
        if o['id'] in phones:
            continue
        p, sid = o['parameters'], 'ds_'+o['id']
        out[sid] = dict(dataset_id=o['id'], name=o['name'], group=o['group'],
                        deformable=o['representation'] == 'deformable_candidate', glb=str(SOURCES/f'{sid}.glb'),
                        mass_g=float(p['mass_g']['value']), bbox_mm=[float(x) for x in p['bbox_mm']['value']],
                        damage_N=[float(x) for x in p['damage_force_N']['value']], record=o)
    return out


def all_objects(manifest: Path = P.MANIFEST, **_) -> dict:
    return {**PHONE_OBJECTS(manifest, include_unsplit=True, asset_damage=True), **sim_objects(manifest)}


def split() -> dict:
    """{'d52_train': ids, 'd52_test': ids}."""
    d = json.loads(SPLIT_FILE.read_text(encoding='utf-8'))
    return dict(d52_train=tuple(e['id'] for e in d['train']), d52_test=tuple(e['id'] for e in d['test']))


def install(manifest: Path = P.MANIFEST, **_) -> dict:
    """phone15.install for the 27 phone objects, then the 25 simulation assets and the 33 / 19 split (this process
    only). The damage ranges are always the manifest's current ones."""
    from risk_mvp import objects as O
    from risk_mvp.frontend import harness as H
    objs = dict(PHONE_INSTALL(manifest, include_unsplit=True, asset_damage=True))
    for sid, e in sim_objects(manifest).items():
        cat = f'phone:{sid}'                            # the prefix censor_c.phone15_ranges looks for
        O.CATEGORIES[cat] = tuple(sorted(e['damage_N']))
        O.CATALOG[sid] = dict(category=cat, mass_kg=e['mass_g']/1000., cue='crease', group=e['group'],
                              conditions=('plain',), mass_mode='catalog')
        objs[sid] = e
    sp = split()
    if sorted(sp['d52_train']+sp['d52_test']) != sorted(objs):
        raise SystemExit(f'{SPLIT_FILE} does not split the {len(objs)} objects')
    for name, ids in sp.items():
        H.SPLITS[name], H.SPLIT_SEED[name] = ids, SPLIT_SEEDS[name]
    H.SCORED_BY_TASK = tuple(dict.fromkeys((*H.SCORED_BY_TASK, 'd52_test')))
    return objs


def dev_view(manifest: Path = P.MANIFEST) -> dict:
    """phone15.dev_view for the 52: split 'train' = the training objects at seed 0; without FRONTEND_HOLDOUT=1 the
    other splits are dropped."""
    import os
    from risk_mvp.frontend import harness as H
    objs = install(manifest)
    H.SPLITS['train'], H.SPLIT_SEED['train'] = H.SPLITS['d52_train'], P.AGENT_SEEDS[0]
    if os.environ.get('FRONTEND_HOLDOUT') != '1':
        for k in [k for k in H.SPLITS if k != 'train']:
            del H.SPLITS[k]
    return objs


# ---------------------------------------------------------------- meshes of the simulation assets
def source_candidates(o: dict) -> list:
    """Existing mesh files of a manifest record, the preferred first."""
    from risk_mvp import objects as O
    from risk_mvp.frontend import x5
    a = o['asset_paths']
    rel = [a.get('visual_obj'), o.get('visual_preview_path'), a.get('path'), a.get('legacy_resized_visual_path'),
           x5.readiness().get(o['id'], {}).get('geometry_path'), O.mesh_path(o['id'])]
    files = [P.resolve(str(r)) for r in rel if r and Path(str(r)).suffix.lower() in MESH_SUFFIXES]
    return [f for f in dict.fromkeys(files) if f.is_file()]


def usd_visual(path: Path):
    """Read the release's rigid USD shells in world coordinates, as in mass_properties.usd_parts."""
    import trimesh
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(path.resolve()))
    if UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdGeom.GetStageUpAxis(stage) != 'Z':
        raise ValueError(f'Expected Z-up USD in metres: {path}')
    cache = UsdGeom.XformCache()
    parts = []
    for body in stage.GetDefaultPrim().GetChildren():
        mass = body.GetAttribute('physics:mass')
        if not mass or not mass.Get():
            continue
        for prim in Usd.PrimRange(body):
            if not prim.IsA(UsdGeom.Mesh) or '/Collisions/' in str(prim.GetPath()):
                continue
            mesh = UsdGeom.Mesh(prim)
            if np.any(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) != 3):
                raise ValueError(f'Expected triangles at {prim.GetPath()}')
            faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            part = trimesh.Trimesh(np.asarray(mesh.GetPointsAttr().Get()), faces, process=False)
            part.apply_transform(np.array(cache.GetLocalToWorldTransform(prim)).T)
            parts.append(part)
    if not parts:
        raise ValueError(f'No visual meshes in {path}')
    return trimesh.util.concatenate(parts)


def has_texture(m) -> bool:
    mat = getattr(m.visual, 'material', None)
    return any(getattr(mat, k, None) is not None for k in ('image', 'baseColorTexture'))


def plain(m, rgb):
    """The mesh in one colour, as an image texture (phone15.convert and the renderer expect one)."""
    import trimesh
    from PIL import Image
    m.visual = trimesh.visual.TextureVisuals(uv=np.zeros((len(m.vertices), 2)), image=Image.new('RGB', (8, 8), rgb))
    return m


def select_source(sid: str, e: dict, out: Path = None) -> dict:
    """Write <out>/<sid>.glb (out: SOURCES, where phone15.convert reads it) and return what was used."""
    import trimesh
    found, tried = [], []
    for f in source_candidates(e['record']):
        m = usd_visual(f) if f.suffix.lower() == '.usd' else trimesh.load(str(f), force='mesh')
        *_, err, ok = P.choose_frame(m, e['bbox_mm'])
        tried.append(dict(path=str(f), size_err_mm=round(float(err), 2), textured=has_texture(m)))
        if ok:
            found.append((m, str(f), has_texture(m)))
    found.sort(key=lambda c: not c[2])                  # stable: a textured one first, else the order above
    if found:
        m, path, tex = found[0]
    elif e['dataset_id'] in PRIMITIVES:
        kind, _ = PRIMITIVES[e['dataset_id']]
        size = np.asarray(e['bbox_mm'])/1000.
        m = (trimesh.creation.icosphere(subdivisions=4, radius=float(size.max()/2)) if kind == 'sphere'
             else trimesh.creation.box(extents=size))
        path, tex = f'{kind} of the manifest size', False
    else:
        return dict(error='no mesh file of the manifest size', tried=tried)
    if not tex:
        m = plain(m, PRIMITIVES.get(e['dataset_id'], (None, PLAIN_RGB))[1])
    dst = Path(out or SOURCES)/f'{sid}.glb'
    dst.parent.mkdir(parents=True, exist_ok=True)
    m.export(str(dst))
    return dict(source=path, textured=tex, tried=tried)


def cmd_prepare(argv):
    """Meshes of the simulation assets, then phone15's prepare (convert, size check, resting pose) on the 37 objects
    outside phone15, or on all 52 with --all."""
    everything = '--all' in argv
    argv = [x for x in argv if x != '--all']
    objs = install()
    if not everything:
        done = PHONE_OBJECTS()
        objs = {s: e for s, e in objs.items() if s not in done}
    src = {}
    for sid, e in objs.items():
        if not sid.startswith('ds_'):
            continue
        (SOURCES/f'{sid}.glb').unlink(missing_ok=True)  # never reuse the mesh of an earlier run
        src[sid] = select_source(sid, e)
        r = src[sid]
        print(f"{sid:28s} {r.get('error') or r['source']}" + ('' if r.get('textured') else '  (no texture)'), flush=True)
    with patch.object(P, 'install', lambda *a, **k: objs):
        P.main(['prepare', *argv])
    out = Path(argv[argv.index('--out')+1])
    (out/'sources.json').write_text(json.dumps(src, indent=1, ensure_ascii=False)+'\n', encoding='utf-8')


# ---------------------------------------------------------------- the other commands
def soft_ids(objs: dict = None) -> set:
    return {s for s, e in (objs or all_objects()).items() if e['deformable']}


def cmd_objects():
    """The training objects only: id, name, size as prepared (resting pose), mass."""
    from risk_mvp import objects as O
    objs = install()
    for sid in split()['d52_train']:
        e, ext = objs[sid], np.asarray(O.load(sid)['extent_m'])*1000
        print(f"{sid:28s} {e['name']}  {' x '.join(f'{x:.0f}' for x in ext)} mm  {e['mass_g']:.0f} g"
              + ('  deformable (simulated rigid)' if e['deformable'] else '')
              + ('  on a 5 cm cube' if sid in P.SUPPORTS else ''))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd, rest = (argv[0], argv[1:]) if argv else ('', [])
    if cmd == 'prepare':
        return cmd_prepare(rest)
    if cmd == 'objects':
        return cmd_objects()
    if cmd not in ('eval', 'astra', 'table', 'signals', 'censor', 'dev', 'diag'):
        sys.exit(__doc__)
    if cmd == 'table':                                  # only here: phone15.install reads phone_objects itself
        with patch.object(P, 'phone_objects', all_objects), patch.object(P, 'deformable_ids', soft_ids):
            return P.main(argv)
    with patch.object(P, 'install', install), patch.object(P, 'dev_view', dev_view):
        if cmd == 'censor':
            from risk_mvp.frontend import censor_c
            return censor_c.main(rest)
        return P.main(argv)


if __name__ == '__main__':
    main()
