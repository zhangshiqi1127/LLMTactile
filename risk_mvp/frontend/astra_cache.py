"""Reuse Astra labels only near previously observed contacts in a registered mesh frame."""
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from risk_mvp import astra_model

RADIUS_M = .012
MIN_COS = np.cos(np.deg2rad(45))


def has_force_prior(obj, *, handprior=False):
    """HandPrior can use a strength label when the force interval is unknown."""
    bounds = obj.get('safe_force_N')
    if bounds is None and handprior:
        from risk_mvp.prior import CLASS_MEDIAN_N
        return obj.get('strength') in CLASS_MEDIAN_N
    return (isinstance(bounds, (list, tuple)) and len(bounds) == 2
            and all(type(x) in (int, float) for x in bounds)
            and 0 < bounds[0] <= bounds[1] < np.inf
            and 'different apple' not in str(obj.get('force_prior_source', '')).lower())


class PatchCache:
    @classmethod
    def for_source(cls, source, points, normals):
        meta = source.parent/'localization.json'
        if source.name not in ('obs.npz', 'object_world.obj') or not meta.is_file():
            return None
        fit = json.loads(meta.read_text())
        if fit.get('method') != 'asset' or not fit.get('accepted'):
            return None
        asset = Path(fit['asset'])
        if not asset.is_file():
            return None
        return cls(asset, fit, points, normals)

    def __init__(self, asset, fit, points, normals):
        # mesh_registration writes world = scale * asset @ rotation.T + translation.
        rot = np.asarray(fit['rotation'])
        self.scale = float(fit['scale'])
        self.xyz = (points-np.asarray(fit['translation'])) @ rot / self.scale
        self.normals = normals @ rot / np.linalg.norm(normals, axis=1, keepdims=True)
        self.path = asset.with_name(asset.name+'.astra.json')
        self.key = dict(version=1, model=astra_model.MODEL, effort=astra_model.EFFORT,
                        sha256=hashlib.sha256(asset.read_bytes()).hexdigest())
        self.entries = []
        if self.path.exists():
            doc = json.loads(self.path.read_text())
            if doc.get('key') == self.key:
                self.entries = doc['entries']

    def object_prior(self):
        """Use only the cached object strength. Never transfer unrelated local labels."""
        from risk_mvp.prior import CLASS_MEDIAN_N
        for entry in reversed(self.entries):
            fields = entry['object_fields']
            obj = fields['object']
            if obj.get('strength') in CLASS_MEDIAN_N:
                return dict(fields, object=dict(obj, safe_force_N=None), regions=[]), entry['source']
        return None

    def lookup(self, *, handprior=False):
        entries = [e for e in self.entries if has_force_prior(e['object_fields']['object'], handprior=handprior)]
        if not entries:
            return None
        regions, matches = [], []
        for i, (xyz, normal) in enumerate(zip(self.xyz, self.normals)):
            best = None
            for entry in reversed(entries):
                for patch in entry['patches']:
                    if np.dot(patch['normal'], normal) < MIN_COS:
                        continue
                    dist = float(np.linalg.norm(xyz-patch['xyz'])*self.scale)
                    if dist <= RADIUS_M and (best is None or dist < best[0]):
                        best = dist, patch, entry
            if best is None:
                return None
            dist, patch, entry = best
            regions.append(dict(patch['region'], id=i))
            matches.append(dict(source=entry['source'], old_id=patch['region']['id'],
                                distance_mm=round(dist*1000, 2)))
        return dict(entries[-1]['object_fields'], regions=regions), matches

    def save(self, raw, source, refresh=False):
        by_id = {int(r['id']): r for r in raw['regions']}
        patches = [dict(xyz=xyz.tolist(), normal=n.tolist(), region=by_id[i])
                   for i, (xyz, n) in enumerate(zip(self.xyz, self.normals))]
        fields = {k: raw[k] for k in ('object', 'mass_g')}
        entry = dict(source=str(source), patches=patches, object_fields=fields)
        entries = ([] if refresh else self.entries)+[entry]
        content = json.dumps(dict(key=self.key, entries=entries), ensure_ascii=False,
                             indent=2, allow_nan=False)
        with NamedTemporaryFile('w', dir=self.path.parent, delete=False) as tmp:
            tmp.write(content+'\n')
        path = Path(tmp.name)
        try:
            path.chmod(0o644)
            path.replace(self.path)
        finally:
            path.unlink(missing_ok=True)
        self.entries = entries
