"""One self-contained result directory per grasp_ac invocation."""
from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from uuid import uuid4


def _sudo_owner():
    if os.geteuid() == 0 and os.environ.get('SUDO_UID') and os.environ.get('SUDO_GID'):
        return int(os.environ['SUDO_UID']), int(os.environ['SUDO_GID'])


def _return_outputs(out, owner):
    # Only traverse this run. Never follow links to assets or older results.
    for _, dirs, files, fd in os.fwalk(out, topdown=False):
        for name in dirs + files:
            if os.stat(name, dir_fd=fd, follow_symlinks=False).st_uid == 0:
                os.chown(name, *owner, dir_fd=fd, follow_symlinks=False)


def object_name(args):
    if args.source is None:
        return args.object
    source = args.source.resolve()
    for filename in ('result.json', 'localization.json'):
        path = source.parent/filename
        if path.is_file():
            info = json.loads(path.read_text())
            name = info.get('object_name') or info.get('label') or Path(info.get('asset') or '').stem
            if name:
                break
    else:
        name = source.stem.removesuffix('_world')
        if name in ('obs', 'object'):
            name = re.sub(r'_[0-9a-f]{12}$', '', source.parent.name)
    return re.sub(r'[^\w-]', '_', name) or 'unknown'


@contextmanager
def results(root, args):
    name = object_name(args)
    out = root/name/(datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid4().hex[:8])
    out.mkdir(parents=True)
    owner = _sudo_owner()
    if owner:
        for directory in (root, out.parent, out):
            if directory.lstat().st_uid == 0:
                os.chown(directory, *owner, follow_symlinks=False)
    print('本次结果目录', out, flush=True)
    info = dict(object_name=name, status='running', stage='prepare',
                mode='locate' if args.locate_only else 'risk' if args.risk else
                     'pose' if args.pose_only else 'scaled' if args.force_scale is not None else 'manual')
    if args.source is not None:
        info['source'] = str(args.source.resolve())
    path = out/'result.json'
    path.write_text(json.dumps(info, ensure_ascii=False, indent=2))
    try:
        yield out, info
    except BaseException as exc:
        info.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) or
                    isinstance(exc, SystemExit) and exc.code == 130 else 'failed',
                    error=str(exc) or type(exc).__name__)
        raise
    else:
        info['status'] = 'completed' if info['stage'] != 'cancelled' else 'cancelled'
    finally:
        try:
            path.write_text(json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False))
        finally:
            if owner:
                _return_outputs(out, owner)


@contextmanager
def scan_workspace(out, *, keep_mesh):
    """Discard only our temporary camera inputs after the planner has used them."""
    with TemporaryDirectory(dir=out, prefix='.scan-') as tmp:
        work = Path(tmp)
        try:
            yield work
        finally:
            patterns = ['localization.json', 'obs.npz', 'contact_views.npz', '*.png']
            if keep_mesh:
                patterns.append('*_world.obj')
            for pattern in patterns:
                for item in work.glob(pattern):
                    item.replace(out/item.name)
