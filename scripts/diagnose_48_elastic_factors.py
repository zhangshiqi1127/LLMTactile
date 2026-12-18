#!/usr/bin/env python3
"""Fixed-geometry, small-strain compression sensitivity, not calibration."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.verify_48_static_compression import run

out = ROOT / 'outputs/risk_mvp/dataset48_factor_isolation_v1/static_compression.json'
out.parent.mkdir(parents=True, exist_ok=True)
results = []
for oid, levels in [('new_27', [42.5, 85., 127.5]),
                    ('new_30', [17.5, 35., 52.5])]:
    try:
        item = run(oid, levels)
        item['status'] = 'pass'
    except Exception as exc:
        item = {'id': oid, 'status': 'fail', 'error': f'{type(exc).__name__}: {exc}'}
    results.append(item)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(item, ensure_ascii=False), flush=True)
if any(item['status'] != 'pass' for item in results):
    raise SystemExit(1)
