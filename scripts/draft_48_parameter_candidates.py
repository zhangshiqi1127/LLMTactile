"""Create a standalone, review-only parameter proposal for 48 assets.

No training/simulation loader imports this file or its output. Values tagged
heuristic are deliberately provisional and must not be called measurements.
"""
from __future__ import annotations
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

# id: mass grams, friction coefficient, force threshold N, compliance class,
# elastic modulus in kPa if a solid FEM candidate exists (otherwise None), brief assumption.
DATA={
 '012_strawberry':([12,35],[.45,1.0],[3,12],'软',[15,80],'较大成熟鲜草莓；压伤'),
 '015_peach':([80,180],[.4,1.0],[4,20],'中软',[40,300],'鲜桃；表面压伤'),
 '014_lemon':([60,130],[.4,.9],[10,40],'较硬',[150,1200],'完整带皮柠檬；明显压伤或破皮'),
 '018_plum':([40,85],[.3,.8],[4,20],'中软',[40,300],'鲜李子；明显压伤或破皮'),
 'paper_cup':([5,15],[.4,.9],[1,8],'薄壁',None,'空纸杯；明显不可恢复折痕'),
 'glass_cup':([90,220],[.25,.75],[8,40],'硬脆',None,'空薄玻璃杯；裂纹；玻璃和载荷差异大'),
 'teacup':([100,220],[.25,.75],[10,60],'硬脆',None,'空陶瓷茶杯；可见缺口或裂纹'),
 'lightbulb':([20,50],[.25,.75],[3,20],'硬脆',None,'普通薄玻璃灯泡；破裂'),
 '056_tennis_ball':([55,60],[.55,1.1],[30,100],'弹性',None,'标准充气网球；破裂或不可恢复损坏'),
 '061_foam_brick':([20,50],[.5,1.1],[20,80],'软',[20,100],'轻质泡沫块；撕裂或明显永久压痕'),
 '005_tomato_soup_can':([320,380],[.25,.75],[30,120],'坚固',None,'装满的番茄汤金属罐；可见凹陷'),
 'goose_egg_lying':([120,200],[.3,.8],[20,100],'硬脆',None,'完整带壳鹅蛋；壳裂；方向很重要'),
 'bread_cinnamon_roll':([20,35],[.5,1.0],[3,12],'软',[40,100],'小号肉桂卷；明显不可恢复压坏'),
 'bread_braid':([18,35],[.5,1.0],[3,14],'软',[50,120],'小号编织面包；明显不可恢复压坏'),
 'bread_kaiser':([25,45],[.5,1.0],[4,20],'软',[100,250],'小号凯撒面包；明显不可恢复压坏'),
 'bread_sesame_ring':([15,30],[.5,1.0],[3,16],'软',[70,170],'小号芝麻面包圈；明显不可恢复压坏'),
 'new_01':([100,180],[.35,.85],[5,25],'中软',[50,350],'单根带皮香蕉；明显压伤'),
 'new_02':([130,240],[.35,1.0],[12,55],'较硬',[150,1500],'完整带皮苹果；明显压伤或破皮'),
 'new_03':([100,210],[.4,1.0],[12,50],'较硬',[120,1000],'完整带皮橙子；明显不可恢复损伤'),
 'new_04':([70,115],[.35,.95],[5,25],'中软',[40,400],'单个带皮猕猴桃；明显压伤'),
 'new_05':([100,210],[.35,.95],[8,40],'中软',[80,700],'单个带皮梨；明显压伤'),
 'new_06':([100,210],[.3,.8],[5,25],'中软',[80,600],'直径约 8 cm 番茄；明显压烂或破皮'),
 'new_07':([150,380],[.3,.8],[8,40],'中软',[80,600],'约 21 cm 茄子；明显不可恢复压痕'),
 'new_08':([90,190],[.3,.85],[7,35],'薄壳',[80,400],'完整彩椒；裂开或不可恢复压瘪'),
 'new_09':([8,35],[.4,.9],[2,15],'薄壁',None,'空薄纸盒；明显不可恢复折痕'),
 'new_10':([8,30],[.4,.95],[3,20],'薄壁',None,'约 50 mm 纸筒；明显不可恢复屈曲'),
 'new_11':([10,35],[.3,.8],[2,12],'薄壁',None,'空塑料瓶并带盖；明显不可恢复压瘪'),
 'new_12':([15,45],[.3,.8],[3,18],'薄壁',None,'约 6 英寸空薄塑料餐盒；明显不可恢复折痕'),
 'new_13':([5,18],[.3,.8],[1,8],'薄壁',None,'空薄塑料杯；明显不可恢复折痕'),
 'new_14':([3,12],[.4,.9],[.5,5],'硬脆',None,'约直径 17 mm 的空心粗威化卷；断裂'),
 'new_15':([4,18],[.4,.95],[.5,6],'硬脆',None,'空脆筒；开裂'),
 'new_16':([20,80],[.35,.85],[4,25],'薄壁',None,'空薄塑料花盆；破裂或不可恢复屈曲'),
 'new_17':([140,210],[.25,.75],[30,120],'坚固',None,'密封带内容物金枪鱼罐头；可见凹陷'),
 'new_18':([60,130],[.4,.9],[10,45],'较硬',None,'含干食品小纸盒；显著压坏'),
 'new_19':([250,650],[.4,1.0],[30,120],'坚固',None,'73×73×145 mm 实心木块；可见压坏'),
 'new_20':([30,120],[.3,.9],[20,80],'坚固',None,'小塑料玩具；裂开或明显永久变形'),
 'new_21':([100,250],[.3,.85],[15,70],'较硬',None,'约 160 mm 小号洗护瓶，内含部分洗护液；明显压坏'),
 'new_22':([80,250],[.25,.8],[25,100],'坚固',None,'空薄金属文具盒；可见凹陷'),
 'new_23':([100,200],[.25,.8],[20,100],'坚固',None,'空金属马克杯，按 YCB 模型；明显变形'),
 'new_24':([50,180],[.3,.85],[15,70],'较硬',None,'空硬塑料笔筒；明显永久形变'),
 'new_25':([4,15],[.5,1.2],[10,45],'软',[15,80],'干燥小厨房海绵；撕裂或显著不可恢复压痕'),
 'new_26':([8,35],[.55,1.2],[8,40],'软',[10,80],'干燥天然海绵；撕裂或明显不可恢复损坏'),
 'new_27':([45,100],[.5,1.0],[2,12],'软',[15,70],'单个杯子蛋糕；明显压坏'),
 'new_28':([20,70],[.5,1.1],[15,60],'软',[10,100],'小毛绒兔；撕裂或明显永久变形'),
 'new_29':([25,65],[.45,1.1],[15,80],'空心弹性',[30,200],'中空橡胶鸭；结构近似未验证，数值是实体占位而非壳材料'),
 'new_30':([55,90],[.25,.85],[1,8],'很软',[3,40],'无容器大果冻；明显破碎；参考网格体积偏小'),
 'new_31':([180,270],[.3,.85],[.5,8],'很软',[10,60],'约 80×70×45 mm 嫩至中等豆腐；明显碎裂'),
 'new_32':([60,160],[.45,1.1],[15,70],'软',[15,120],'软解压球；破裂或明显永久变形，填充结构未知'),
}

SOURCES={
 'FDA水果': 'https://www.fda.gov/food/food-labeling-nutrition/raw-fruits-poster-text-version-accessible-version',
 'FDA蔬菜': 'https://www.fda.gov/food/food-labeling-nutrition/nutrition-information-raw-vegetables',
 'USDA重量': 'https://ers.usda.gov/sites/default/files/_laserfiche/publications/47570/8043_tb1927.pdf',
 'YCB实物表': 'https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/Archive/EECS-2016-142.pdf#page=82',
 '苹果接触对': 'https://www.tandfonline.com/doi/abs/10.1080/10942912.2022.2107006',
 '食品物性': 'https://www.mdpi.com/2304-8158/12/22/4062',
 '豆腐力学': 'https://www.nature.com/articles/s41538-024-00330-6',
 '海绵力学': 'https://www.mdpi.com/2079-4991/10/12/2365',
 '草莓压伤': 'https://www.jstage.jst.go.jp/article/ecb/60/2/60_137/_pdf',
 '番茄力学': 'https://www.mdpi.com/2077-0472/13/12/2201',
 'SoftVTBench': 'https://softvtbench.github.io/',
 'PokeFlex': 'https://pokeflex-dataset.github.io/',
 '不锈钢密度': 'https://ucpcdn.thyssenkrupp.com/_legacy/UCPthyssenkruppBAMXUK/assets.files/material-data-sheets/stainless-steel/stainless-steel-1.4301-304.pdf',
 '木材密度': 'https://research.fs.usda.gov/download/treesearch/5914.pdf',
 '塑料餐盒规格': 'https://www.innopak.com/wp-content/uploads/2020/09/Rigid_Microwavable_Carry_Out_Containers_4.1_IPSS.pdf',
 'DeliGrasp': 'https://deligrasp.github.io/assets/dg.pdf',
}

def sources_for(rid):
    if rid=='012_strawberry':return ['FDA水果','USDA重量','食品物性','草莓压伤']
    if rid in {'015_peach','014_lemon','018_plum','new_01','new_03','new_04','new_05'}:return ['FDA水果','USDA重量']
    if rid=='new_02':return ['FDA水果','苹果接触对']
    if rid=='new_06':return ['FDA蔬菜','食品物性','番茄力学']
    if rid=='new_08':return ['FDA蔬菜','食品物性']
    if rid=='new_07':return []
    if rid in {'new_17','new_18','new_23','005_tomato_soup_can','056_tennis_ball','061_foam_brick'}:return ['YCB实物表']
    if rid=='new_19':return ['YCB实物表','木材密度']
    if rid=='new_22':return ['不锈钢密度']
    if rid=='new_12':return ['塑料餐盒规格']
    if rid=='paper_cup':return ['DeliGrasp']
    if rid.startswith('bread_'):return ['SoftVTBench']
    if rid in {'new_25','new_26'}:return ['海绵力学','PokeFlex']
    if rid=='new_31':return ['豆腐力学']
    return []

def main():
    ready=json.loads((ROOT/'docs/dataset_48_readiness.json').read_text())['objects']
    legacy={x['id']:x for x in json.loads((ROOT/'docs/dataset_48_legacy_grasp_audit.json').read_text())['records']}
    assert len(DATA)==48 and set(DATA)=={r['id'] for r in ready}
    output=[]
    for r in ready:
        rid=r['id']; mass,mu,force,stiff,E,note=DATA[rid]
        soft=r['group']=='柔软可压缩'
        v=r['mesh_audit'].get('total_tet_volume_m3')
        rho=[round(x/1000/v,1) for x in mass] if soft and v else None
        nu = ([.40,.48] if rid in {'new_30','new_31'} else
              [.40,.48] if rid=='new_29' else [.25,.40]) if soft else None
        output.append(dict(id=rid,name=r['name'],group=r['group'],geometry_path=r['geometry_path'],
          size_xyz_mm=r['dimensions_mm'], size_status='current prepared mesh bbox; not independent real-world range',
          size_suggestion=dict(uniform_scale_range=[.9,1.1],
                               bbox_low_mm=[round(x*.9,2) for x in r['dimensions_mm']],
                               bbox_high_mm=[round(x*1.1,2) for x in r['dimensions_mm']],
                               status='illustrative uniform scale proposal only; not a measured or physically validated population range'),
          mass_g=dict(range=mass,status='proposed estimated range',scenario=note,source_keys=sources_for(rid)),
          friction_mu=dict(range=mu,status='unvalidated expert prior; effective hand-object pair hypothesis',
                           measured_for_xhand=False,reference_keys=sources_for(rid)),
          stiffness=dict(class_label=stiff,young_modulus_kPa_range=E,
                         usage=('FEM candidate prior' if soft else 'descriptive only; current rigid proxy does not use Young modulus'),
                         poisson_ratio_range=nu,
                         status='unvalidated expert prior; geometric and constitutive transfer not calibrated',reference_keys=sources_for(rid)),
          density_kg_m3_derived_from_candidate_volume=rho, candidate_fem_volume_m3=v if soft else None,
          damage_force_N=dict(range=force,status='synthetic scenario only; NOT measured damage threshold',
                    scope='sum of normal force on a single region; old bread implementation uses thumb only; adapters required',
                    criterion=note,reference_keys=sources_for(rid),distribution='undecided',ready_for_training=False),
          legacy_audit=legacy.get(rid),
          limitations=(['real rubber duck is likely hollow; solid FEM candidate not physically equivalent'] if rid=='new_29' else [])
                       +(['candidate volume about 66 cm3; assumed 55-90 g produces effective density; geometry needs review'] if rid=='new_30' else [])
                       +(['current rigid baseline cannot physically buckle/fracture; damage label is external'] if r['group']=='薄壁与脆弱结构' else []),
          needs_user_review=True,enabled=False))
    path=ROOT/'docs/dataset_48_parameter_candidates_v1.json'
    path.write_text(json.dumps(dict(version='draft-v1',purpose='proposal only; not integrated',units='SI except named suffix',
       provenance_warning='All proposed ranges are our estimates, NOT measured intervals; sources are anchors and context, not proof of each endpoint.',
       sources=SOURCES,objects=output),ensure_ascii=False,indent=2)+'\n')
    print('saved',path)

if __name__=='__main__':main()
