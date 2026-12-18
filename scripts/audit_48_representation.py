"""Read-only asset audit. Run after preflight_v1 and prepare_48_jelly_solid_candidate."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs'
BASE = ROOT / 'risk_mvp/assets/expansion_48/preflight_v1/meshes'


def section(mesh, height):
    z = mesh.bounds[0, 2] + height * mesh.extents[2]
    cut = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
    return [] if cut is None else cut.discrete


def main():
    rows = json.loads((OUT / 'dataset_48_nominal_parameter_review_v8.json').read_text())['objects']
    assert len({r['id'] for r in rows}) == len(rows) == 48
    data = {}
    for r in rows:
        oid = r['id']
        path, = (BASE / oid).glob('*.obj')
        m = trimesh.load(path, force='mesh')
        data[oid] = dict(name=r['name'], path=str(path.relative_to(ROOT)),
                         mass_g=r['mass_g']['value'], bbox_mm=(m.extents*1000).round(2).tolist(),
                         closed=bool(m.is_watertight), solid_orientation=bool(m.is_volume),
                         parts=int(m.body_count), euler=int(m.euler_number),
                         volume_cm3=round(float(m.volume)*1e6, 2) if m.is_volume else None)
        if path.name.startswith('fem'):
            data[oid]['loops_at_25_50_75pct'] = [len(section(m, h)) for h in (.25, .5, .75)]
    solid = ROOT / 'outputs/risk_mvp/dataset48_parameter_pilot_v1/jelly_solid_candidate/jelly_solid_candidate.obj'
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), constrained_layout=True)
    for row, path, label in zip(axes, (ROOT/data['new_30']['path'], solid), ('Preflight', 'Filled candidate')):
        m = trimesh.load(path, force='mesh')
        assert m.is_volume
        for ax, h in zip(row, (.25, .5, .75)):
            loops = section(m, h)
            for loop in loops:
                ax.plot(*(loop[:, :2]*1000).T, linewidth=2)
            ax.set(aspect='equal', xlim=(-46,46), ylim=(-46,46), xlabel='x (mm)',
                   title=f'{label} | z = {h:.0%} | {len(loops)} loops')
            if ax is row[0]:
                ax.set_ylabel(f'{m.volume*1e6:.1f} cm³   /   y (mm)')
    fig.savefig(OUT/'dataset_48_jelly_sections.png', dpi=135)
    (OUT/'dataset_48_representation.json').write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
