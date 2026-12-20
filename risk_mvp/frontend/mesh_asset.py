"""Resolve local object geometry before starting camera or robot operations."""
import json
from pathlib import Path

FORMATS = ('.obj', '.glb', '.stl', '.ply')


def resolve_asset(value):
    path = Path(value).expanduser().resolve()
    if path.is_dir():
        meshes = [p for p in path.iterdir() if p.is_file() and p.suffix.lower() in FORMATS]
        name = path.name.removeprefix('asset_').casefold()
        matching = [p for p in meshes if p.stem.casefold() == name]
        candidates = matching or [p for p in meshes if not p.stem.endswith('_surface')]
        if not candidates or len({p.stem for p in candidates}) != 1:
            raise ValueError(f'{path} 未找到唯一模型，请指定具体的网格文件')
        path = min(candidates, key=lambda p: FORMATS.index(p.suffix.lower()))
    if not path.is_file() or path.suffix.lower() not in FORMATS:
        raise ValueError(f'需要 OBJ、GLB、STL 或三角网格 PLY 文件: {path}')
    if not path.stat().st_size:
        raise ValueError(f'资产文件为空: {path}')
    return path


def metric_scale(path):
    """Metres per file unit. Without declared units let RGB-D determine scale."""
    info = path.parent/'info.json'
    unit = json.loads(info.read_text()).get('unit') if info.is_file() else None
    if unit is None:
        return 1. if path.suffix.lower() == '.glb' else None
    scales = {'m': 1., 'cm': .01, 'mm': .001}
    if unit not in scales:
        raise ValueError(f'{info} 不支持该单位 {unit!r}，请使用 m、cm 或 mm')
    return scales[unit]
