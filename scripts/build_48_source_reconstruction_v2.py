#!/usr/bin/env python3
"""Record source-backed simulation candidates; leave runtime configurations untouched."""
import copy
import hashlib
import json
from pathlib import Path

import mujoco
import yaml
from pxr import Usd, UsdGeom

ROOT=Path(__file__).resolve().parents[1]
DOCS=ROOT/'docs'
PRL=ROOT/'risk_mvp/assets/expansion_48/prl_assets_v1'
PROJECT=ROOT/'risk_mvp/assets/expansion_48/projectsim_reconstruction_v2'
NEDO=ROOT/'risk_mvp/assets/expansion_48/nedo_presets_v1'
BALL=ROOT/'risk_mvp/assets/expansion_48/dm_control_tennis_v1'
PRL_COMMIT='5838b06bcb287633d86326920bf3647e90ba4b38'

# Replacing paper box is provisional: the PRL box is full and rigid.
PRL_MAP={'005_tomato_soup_can':'tomato_soup_can','new_17':'tuna_fish_can',
         'new_18':'gelatin_box','new_23':'mug','061_foam_brick':'foam_brick',
         'new_09':'cracker_box'}
PROJECT_MAP={'new_21':'shampoo_bottle','teacup':'mug'}
SOFT_MAP={'new_25':'foam','new_32':'foam','new_30':'jelly'}

# Retain explanatory leads even where a complete, usable asset has not been verified.
UNRESOLVED={
 'paper_cup':'Genesis 官方抓取示例有纸杯、质量 50 g/刚体链接及统一摩擦 5.0；版权、异常高摩擦和可迁移性待核。',
 'glass_cup':'已有相近硅胶—玻璃实验，但未找到同一杯子的完整配套仿真参数。',
 'lightbulb':'缺少独立灯泡的质量、碰撞及摩擦完整来源；装在灯具内的零件不等于独立资产。',
 'goose_egg_lying':'ProjectSim 蛋盒有独立蛋壳部件与质量，但整盒摩擦标作纸板；单蛋接触参数未确认。',
 'new_10':'PokeFlex 有纸卷质量和压缩曲线，数据需申请，不能把刚度 N/m 直接当 E。',
 'new_11':'已下载 ProjectSim 异丙醇瓶；源模型不是可确认的空水瓶，且为刚体，作为备选。',
 'new_13':'PRL 的塑料饮水杯有质量和摩擦，但与原薄塑料杯尺寸、壁性不一致，资产来源许可待核。',
 'new_14':'未找到粗蛋卷独立可抓资产及匹配物性。',
 'new_15':'空脆筒已有外观候选，缺少对应摩擦和脆性结构参数。',
 'new_16':'GSO 有花盆外观，但质量和接触材料配套参数不可靠。',
 'new_19':'PRL 同款 YCB 木块有完整 MuJoCo 属性，但原始约 20.6 cm、729 g；尺寸重量待抓取适配。',
 'new_20':'当前机器人玩具的 GSO 质量异常，暂无同类带完整参数且适合的替代。',
 'new_24':'笔筒现有几何来自组合场景，质量与摩擦无匹配配套资产。',
 'new_26':'通用泡沫预设不等于天然沐浴海绵；缺少对应材料来源。',
 'new_28':'DeformableGym 枕头有 E、ν、质量和摩擦；原始约 33×36 cm，缩小后质量须重算且抓取未通过。',
 'new_29':'橡胶鸭为空心结构；NeDO 实心橡胶预设不能直接当作空心鸭的密度和整体响应。',
 'new_30':'已补充 NeDO 果冻仿真预设；旧候选存在空壳和载荷下近塌缩问题，须先修网格并测稳定性。',
 'new_31':'豆腐有同类样本 E≈26.53/27.08 kPa 及密度参考，但与当前几何、摩擦、ν 未成套验证。',
}
PRIORITY_REPLACE={'lightbulb','new_14','new_15','new_16',
                  'new_20','new_24','new_26','new_28','new_29'}

def ref(value,kind,source,note,**extras):
    return {'value':value,'kind':kind,'source':source,'note':note,**extras}

def load_prl(name):
    folder=PRL/name
    meta=yaml.safe_load((folder/'meta.yaml').read_text())
    model=mujoco.MjModel.from_xml_path(str(folder/f'{name}.xml'))
    total=float(sum(model.body_mass))
    geoms=[i for i in range(model.ngeom) if model.geom_contype[i] or model.geom_conaffinity[i]]
    fs={round(float(model.geom_friction[i,0]),8) for i in geoms}
    assert len(fs)==1 and abs(total-float(meta['mass']))<1e-6
    assert abs(next(iter(fs))-float(meta['mujoco']['friction'][0]))<1e-6
    return meta,total,next(iter(fs)),model.ngeom

def load_usd(name):
    path=PROJECT/name/'simready_usd'/f'{name}.usd'
    meta=json.loads(path.with_suffix('.json').read_text())['physics']
    stage=Usd.Stage.Open(str(path)); assert stage and stage.GetDefaultPrim()
    bbox=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.proxy],useExtentsHint=True).ComputeWorldBound(stage.GetDefaultPrim()).ComputeAlignedRange()
    return path,meta,[round(1000*float(x),3) for x in bbox.GetSize()]

def main():
    v1=json.loads((DOCS/'dataset_48_source_reconstruction_v1.json').read_text())
    out=copy.deepcopy(v1);out['version']='source_reconstruction_v2'
    out['baseline']='docs/dataset_48_source_reconstruction_v1.json'
    out['status']='来源候选；未接入运行时；参数类型不代表实测'
    orig=json.loads((DOCS/'dataset_48_representation.json').read_text())
    presets=json.loads((NEDO/'presets.json').read_text())
    for o in out['objects']:
        oid=o['id'];o['audit_decision']='保留（上一版）';o['audit_reason']='保留用户已接受的来源候选；非真机标定。'
        if oid in PRL_MAP:
            name=PRL_MAP[oid];meta,mass,mu,ngeom=load_prl(name)
            source=f'https://github.com/personalrobotics/prl_assets/tree/{PRL_COMMIT}/src/prl_assets/objects/ycbv/{name}'
            old_name=o['name'];o['geometry']={'path':str((PRL/name/f'{name}.xml').relative_to(ROOT)),
                'visual_obj':str((PRL/name/f'{name}_visual.obj').relative_to(ROOT)),
                'bbox_mm':[round(float(v)*1000,3) for v in meta['dimensions']],
                'format':'MuJoCo MJCF','status':'source_mujoco_compiled_genesis_unvalidated',
                'source':source,'ngeom':ngeom}
            o['mass_g']=ref(round(mass*1000,4),'source_mujoco_mass',source,
                 '原 MJCF 质量；YCB 新导入质量来自原表，历史模型可能使用源作者设定。')
            o['reference_contact_friction']=ref(mu,'source_mujoco_geom_parameter',source,
                'MuJoCo 碰撞几何的滑动摩擦配置；原仓库说明接触参数为估计，不是 XHand 接触实测。',
                full_mujoco_friction=meta['mujoco']['friction'])
            o['audit_decision']='补齐（仿真来源）';o['audit_reason']='已核查同名 YCB 仿真模型、质量、碰撞及摩擦。'
            if oid=='new_17':
                o['geometry']['status']='source_mujoco_compiled_and_genesis_cpu_built_dynamics_unvalidated'
                o['geometry']['genesis_build_notes']=['MJCF 扭转摩擦未启用',
                    '导入时求解器将源时间常数由 0.004 调为 0.02；须在实际仿真参数下复核。']
            if oid=='061_foam_brick':
                o['audit_reason']+=' 源模型是刚体泡沫块，不会发生软体形变；28 g 为此版本模型配置。'
            if oid=='new_09':
                o['name']='饼干食品纸盒（替代薄纸盒）';o['replaces_name']=old_name
                o['audit_decision']='替换候选（仿真来源）'
                o['audit_reason']='源饼干盒质量 400 g，约 21 cm；为含内容物的刚体食品盒，不可声称模拟空薄纸盒屈曲。'
                o['notes'].append('由空薄纸盒换为较大且含内容物的饼干盒；旧损伤区间仅占位，需按新物体复核。')
        elif oid=='056_tennis_ball':
            model=mujoco.MjModel.from_xml_path(str(BALL/'tennis_ball.xml'))
            source='https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/dog.xml'
            o['geometry']={'path':str((BALL/'tennis_ball.xml').relative_to(ROOT)),
                'bbox_mm':[60,60,60],'format':'MuJoCo MJCF','source':source,
                'status':'source_primitive_mujoco_compiled_genesis_unvalidated'}
            o['mass_g']=ref(round(float(sum(model.body_mass))*1000,4),'source_mujoco_mass',source,'dm_control 网球模型 56 g；替代原 YCB 58 g 实例。')
            o['reference_contact_friction']=ref(float(model.geom_friction[0,0]),'source_mujoco_geom_parameter',source,
                'MuJoCo 几何摩擦；非 XHand 接触实测。',full_mujoco_friction=model.geom_friction[0].tolist())
            o['audit_decision']='补齐（仿真来源）';o['audit_reason']='使用 dm_control 网球模型的外形、质量和摩擦；为刚体球。'
        elif oid in PROJECT_MAP:
            name=PROJECT_MAP[oid];path,meta,bbox=load_usd(name)
            source=f'https://huggingface.co/datasets/projectsim/simready-assets/tree/eb84f166d4946dd875f78736f56cffb7770138f1/{name}'
            old_name=o['name'];o['geometry']={'path':str(path.relative_to(ROOT)),'bbox_mm':bbox,'format':'USD',
                'source':source,'status':'source_usd_opened_genesis_dynamics_unvalidated'}
            links=meta.get('articulation',{}).get('links',{})
            o['mass_g']=ref(meta['mass_kg']*1000,'source_simulation_estimate',source,
                '源质量是材料密度计算或 VLM 分件估计；非实测。',
                mass_sources={k:v.get('mass_source') for k,v in links.items()})
            o['reference_contact_friction']=ref(meta['dynamic_friction'],'source_material_table_pair',source,
                '源材料表对干燥钢的摩擦，不是 XHand 物理测量。',
                static=meta['static_friction'],contact_surface=meta.get('friction_convention'))
            o['audit_decision']='补齐（仿真来源）';o['audit_reason']='使用源 USD 尺寸、质量、碰撞及材料表摩擦；Genesis 未验证。'
            if oid=='teacup':
                o['name']='陶瓷马克杯（替代陶瓷茶杯）';o['replaces_name']=old_name
                o['audit_decision']='替换候选（仿真来源）'
                o['audit_reason']='以 331 g 陶瓷马克杯替代茶杯；形状不同于茶杯但材质一致，与另一 YCB 杯形态相近。'
        elif oid in SOFT_MAP:
            preset=SOFT_MAP[oid];m=presets['presets'][preset];source=presets['source']
            shape=orig[oid];assert shape['closed'] and shape['solid_orientation']
            tets=ROOT/'risk_mvp/assets/expansion_48/preflight_v1/meshes'/oid/'fem_candidate_tets.npz'
            assert tets.exists()
            o['geometry']['tetrahedra_npz']=str(tets.relative_to(ROOT))
            o['geometry']['status']='existing_tet_static_checks_passed_dynamic_unvalidated'
            o['mass_g']=ref(round(shape['volume_cm3']*m['density']/1000,4),'derived_from_borrowed_preset',source,
                '既有闭合网格体积 × 通用模拟预设密度；预设非对应实物标定。',volume_cm3=shape['volume_cm3'])
            o['young_modulus_kPa']=ref(m['youngModulus']/1000,'generic_simulator_preset',source,'NeDO 通用材料预设，不是此实例实测。')
            o['poisson_ratio']=ref(m['poissonRatio'],'generic_simulator_preset',source,'NeDO 通用材料预设，不是此实例实测。')
            o['density_kg_m3']=ref(m['density'],'generic_simulator_preset',source,'NeDO 通用材料预设，不是此实例实测。')
            o['source_simulation_material_friction']=ref(m['friction'],'generic_simulator_preset',source,
                '源模拟器库伦摩擦设置；与 Genesis 接触组合语义未对齐。')
            o['source_simulation_damping_rate_s-1']=m['dampingRate']
            o['audit_decision']='补齐（仿真来源）'
            o['audit_reason']='对现有外形借用 NeDO 通用泡沫预设；不是同一实物的物性，密度 250 kg/m³ 的质量需确认。'
            if oid=='new_30':
                o['audit_decision']='补查';o['audit_reason']=UNRESOLVED[oid]
                o['notes'].append('66.17 cm³ 的旧封闭表面为壳状候选；不能代表完整实心果冻。')
        elif oid in UNRESOLVED:
            o['audit_decision']='优先寻找替换' if oid in PRIORITY_REPLACE else '补查'
            o['audit_reason']=UNRESOLVED[oid]
    out['rules'] += ['v2 新增的材料摩擦是源引擎设置，尚不是 Genesis 下经验证的有效手指接触摩擦。',
                     '保留旧损伤力作为场景候选，但替换外形/尺寸后应重新检查。']
    assert len(out['objects'])==48 and all(not x['enabled'] for x in out['objects'])
    target=DOCS/'dataset_48_source_reconstruction_v2.json'
    target.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    from collections import Counter
    print('wrote',target,dict(Counter(o['audit_decision'] for o in out['objects'])))

if __name__=='__main__':main()
