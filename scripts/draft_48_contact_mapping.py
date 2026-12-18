#!/usr/bin/env python3
"""Document simulator friction pairing without changing any runtime config."""
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/dataset_48_contact_friction_mapping_v1.md'
HAND=0.8  # numerical hypothesis; this is not a measured XHand coefficient


def main():
    obj=json.loads((ROOT/'docs/dataset_48_nominal_parameter_review_v8.json').read_text())['objects']
    rows=[]
    for x in obj:
        if x['softness'].get('young_modulus_role')!='FEM 候选':continue
        target=float(x['friction_mu']['value']);fem=target**2/HAND
        assert math.isclose(math.sqrt(fem*HAND),target,rel_tol=1e-12)
        rows.append(dict(id=x['id'],name=x['name'],effective_mu=target,hand_coupling_mu=HAND,
                         fem_friction_mu=fem))
    assert len(rows)==12
    dest=ROOT/'docs/dataset_48_contact_friction_mapping_v1.json'
    dest.write_text(json.dumps(dict(scope='purely a diagnostic mapping; no runtime configuration changed',
       hand_value_status='0.8 is a simulator assumption, not measured on the XHand',objects=rows),ensure_ascii=False,indent=2)+'\n')
    lines=['# XHand 接触摩擦：独立映射草案','',
      'v8 中的 μ 是希望用于手指—物体接触的**有效系数候选**，并非已实测的手指材料系数。本表只给出当前代码下的数值映射，不接入现有配置。', '',
      '## FEM 与刚性指尖', '',
      '当前 Genesis SAP 的 FEM—刚体接触组合为 `sqrt(FEM friction_mu × 刚体 coup_friction)`。若先假设手部 `coup_friction` 固定为 0.8，则可取 `FEM friction_mu = 目标接触 μ² / 0.8`。0.8 是仿真参考设定，不能称为 XHand 的实测材质系数。', '',
      '| 物体 | 目标接触 μ | 假设手部 coup_friction | 数值上对应的 FEM friction_mu |', '|---|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['name']} | {r['effective_mu']:.2f} | {HAND:.2f} | {r['fem_friction_mu']:.4f} |")
    lines += ['', '注意：FEM 的 friction_mu 也可能用于物体与地面的接触。两组不同的手 / 物体取值即使手指接触的乘积相同，也未必产生相同的落台、初始位置和抓取结果；本表没有验证这些额外接触。摩擦超过 1 在数学和当前非负参数约束中允许，不表示已实测。', '',
      '## 刚体与刚性指尖', '',
      '本项目当前刚体接触取两侧有效系数的较大值（下限 0.01）。如果手指固定为 0.8，目标接触 μ 小于 0.8 无法仅通过降低物体一侧达到；当前独立验证按场景设置手指和物体，并在重置后读回。局部设置三个末端指节能够避免改动其他机器人部位，但其他部位接触物体时会使用其各自的系数，仍需检测。', '',
      '下一步可在隔离环境中比较固定手部参数的 FEM 映射和当前两侧同值设置；若结果有差异，先检查地面和其他接触，不能把差异直接归因于手指—物体摩擦。']
    OUT.write_text('\n'.join(lines)+'\n');print('wrote',OUT,dest)


if __name__=='__main__':main()
