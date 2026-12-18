"""Write review-oriented Markdown and anchor figure for the independent draft."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
DOCS=ROOT/'docs'
F='/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc'

def interval(a):
    return f'{a[0]:g}–{a[1]:g}' if a else '—'

def main():
    data=json.loads((DOCS/'dataset_48_parameter_candidates_v1.json').read_text())
    records=data['objects'];old=json.loads((DOCS/'dataset_48_legacy_grasp_audit.json').read_text())['records']
    lines=['# 48 个物体：独立仿真参数候选 v1（待审阅）','',
    '2026-12-09。**独立草案；没有接入数据采集、旧模型或正在进行的测试。**本表是为了审阅和之后设计仿真，不是经过标定的新配置。每个摩擦、弹性和损伤区间及多数质量区间的端点，均为结合参考资料和物体假设作出的初步估计，不能称为实测范围；数值尚未经过新仿真验证。', '',
    '机器可读版本：[dataset_48_parameter_candidates_v1.json](dataset_48_parameter_candidates_v1.json)。旧记录统计：[dataset_48_legacy_grasp_audit.json](dataset_48_legacy_grasp_audit.json)。原有资产状态：[dataset_48_readiness.md](dataset_48_readiness.md)。候选范围是为用户审阅而列出的**提议**；最终取样分布、参数相关性、适配方式和验证标准均未确定。', '',
    '## 先看：旧 XHand 仿真结果能说明什么','',
    '旧日志是实际运行过的 Genesis/XHand **仿真**记录，不是已确认的真机摩擦测量。刚体样本的摩擦 μ 在 0.5–0.9 均匀采样，分配器使用 μ̂=0.5；同一个实例有 10 条不同策略／力设置的轨迹，不能当作 300 个独立物体。结果同时受质量、姿态、接触、策略和人为损伤阈值影响，不能单独由成败反推出真实摩擦系数。软体记录使用已有脚本默认摩擦设置，记录中的每条轨迹未单独记录 μ。', '',
    '质量列为实际运行记录的第 10/50/90 百分位，而非目录中的标称质量；这能揭示旧实验实际承担了什么负载。刚体 `dropped` 在同时判损坏时被代码屏蔽；软体掉落和损坏可以重叠，故不应相加当作互斥分类。成功和掉落也不只由摩擦决定。', '',
    '| 物体 | 轨迹数／实例数 | 质量 P10 / P50 / P90 (g) | 抓住且未损坏 | 掉落记录 | 损坏记录 |',
    '|---|---:|---|---:|---:|---:|']
    name={r['id']:r['name'] for r in records}
    for r in old:
        v=' / '.join(f'{x:g}' if x is not None else '—' for x in r['mass_g_p10_p50_p90'])
        lines.append(f"| {name[r['id']]} | {r['n_trajectories']} / {r['n_instances']} | {v} | {r['success_count']} | {r['dropped_count']} | {r['broke_count']} |")
    lines += ['',
      '关键例子：旧罐头 300 条中有 147 条掉落，鹅蛋有 157 条掉落；草莓没有“抓住且未被合成阈值判损坏”的样本。旧网球质量中位数约 330 g、泡沫块约 169 g，均远高于普通实物；它们使用的是质量采样策略，不能直接据此估计真实质量或 XHand 极限。草莓质量多接近 5 g 下限，同样不代表真实草莓。旧记录适合作为**仿真行为基线**，无法保证新参数下既有成功又有滑落；这些需后续另行评估，不能用结果倒推设置成论文有利的参数。', '',
      '例如旧罐头在 μ=0.5–0.6 的 40 条轨迹中掉落 21 条，在 μ=0.8–0.9 的 80 条中掉落 43 条；两组并不是仅改变 μ 的配对试验，而且分别只含 4 和 8 个实例。它们说明该采集设置下两段都可能掉落，**不说明提高摩擦没有作用，也不能由此估计新物体的掉落率**。完整分箱计数在旧记录 JSON。', '',
      '## 参考锚点：值与适用条件','',
      '下列数字是来源报告的具体样本或设置；草案的区间端点不等同这些来源的实测区间。', '',
      '| 量 | 参考锚点 | 边界 |', '|---|---|---|',
      '| 摩擦 | 苹果–TPU 静摩擦约 0.88±0.03；苹果–铝合金约 0.14±0.003。 | 同一水果不同材料相差很大，均非 XHand 手指实测。[原研究](https://www.tandfonline.com/doi/abs/10.1080/10942912.2022.2107006) |',
      '| 摩擦与弹性 | 草莓样本 μ=0.57–0.95、E=29.55 kPa；小番茄样本 μ=0.44–0.65、E=410.3 kPa。 | 论文用于参考的弹性每种只测一次，且样本尺寸、接触材料和 XHand 不同；不用于证明排序。[食品抓取研究](https://www.mdpi.com/2304-8158/12/22/4062) |',
      '| 弹性 | 研究报告两种豆腐 E 约 26.5–27.1 kPa，假设 ν=0.5；另一研究的指定 PU 海绵压缩刚度约 39 kPa。 | 是特定产品、模型和测试条件，不等于所有豆腐或海绵。[豆腐研究](https://www.nature.com/articles/s41538-024-00330-6)；[海绵研究](https://www.mdpi.com/2079-4991/10/12/2365) |',
      '| 损伤 | 某草莓研究使用直径 15 mm 探头、100 mm/min、7 N 造成内部组织压伤；某番茄实验的结果随成熟度与方向改变。 | 单次加载条件和损伤定义不同于 XHand；不可换成无条件的全类阈值。[草莓](https://www.jstage.jst.go.jp/article/ecb/60/2/60_137/_pdf)；[番茄](https://www.mdpi.com/2077-0472/13/12/2201) |',
      '| 质量 | YCB 汤罐 349 g、金枪鱼罐 171 g、果冻粉盒 97 g；FDA 给出水果、蔬菜的单份参考重量。 | YCB 水果是塑料；FDA 部分数字是可食部分而非带皮整果；新模型缩放或内容物变化后不自动沿用。[YCB](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/Archive/EECS-2016-142.pdf#page=82)；[FDA 水果](https://www.fda.gov/food/food-labeling-nutrition/raw-fruits-poster-text-version-accessible-version)；[蔬菜](https://www.fda.gov/food/food-labeling-nutrition/nutrition-information-raw-vegetables) |',
      '| 软体仿真 | 旧 4 个面包的名义 E 为 60、75、180、110 kPa，来自 SoftVTBench 糕点模拟配置的迁移。 | 是仿真材料设置，不是对应面包的实测值。[旧映射](../risk_mvp/soft_collect.py)；[SoftVTBench](https://softvtbench.github.io/) |', '',
      '可视化：[摩擦与软硬参考锚点](../docs_figs/dataset_48_parameter_anchors_v1.png)；[48 个物体的摩擦候选范围](../docs_figs/dataset_48_friction_candidates_v1.png)；[12 个软体的弹性候选范围](../docs_figs/dataset_48_softness_candidates_v1.png)。不同接触材料的摩擦值仅用于展示量级，不能混作同一把手的严格排序。', '',
      '## 48 个物体的候选范围','',
      '- 尺寸为现有模型包围盒；暂以统一缩放 0.9–1.1 倍作为尺寸变化的**探索性候选**，不是已测得的实物尺寸范围。三个方向按同一倍数变化，不是每轴独立采样；上下限见 JSON。蛋卷倾斜时横向包围盒不等于直径，其主轴直径约 17 mm。质量针对“参考对象及失效”栏的状态；各端点是草案。',
      '- μ 是**手指—物体接触对**的仿真有效摩擦候选，不是测得的 XHand 值。E 是拟议的材料或等效模量参考；刚体模式只记录软硬概念，E 不实际影响刚体变形。',
      '- F 是假定慢速下某个接触区域的总法向力阈值，单位 N；范围是未验证的合成情景，不代表实测损伤分布。现有面包实现按拇指力计算，不能与区域总力直接混用。坚固物体的范围尤其缺少资料，不应为制造损坏而取低。',
      '- 每行的资料标识仅指相关参考背景；并非资料逐项证明本行四个区间的端点。全部行均需审阅，不应自动纳入训练。', '',
      '| 编号／物体 | 模型尺寸 mm（候选整体×0.9–1.1） | 质量 g | μ | 软硬／E kPa | 损伤 F N | 参考对象及失效 | 资料线索 |',
      '|---|---|---|---|---|---|---|---|']
    for r in records:
        mm='×'.join(f'{n:g}' for n in r['size_xyz_mm'])
        E=r['stiffness']['young_modulus_kPa_range']
        st=r['stiffness']['class_label']+(f' / {interval(E)}' if E else '')
        refs='、'.join(f"[{key}]({data['sources'][key]})" for key in r['mass_g']['source_keys']) or '尚无对应来源'
        lines.append(f"| {r['id']} {r['name']} | {mm} | {interval(r['mass_g']['range'])} | {interval(r['friction_mu']['range'])} | {st} | {interval(r['damage_force_N']['range'])} | {r['damage_force_N']['criterion']} | {refs} |")
    lines += ['', '## 物理一致性与尚未确定的部分','',
      '- 柔软类别候选 JSON 同时记录 E、ν 和依当前四面体候选体积由质量推算的有效密度。采样时应先选质量，再以同一网格体积计算密度，避免独立采样造成质量不一致；变更网格或尺度需重算。同材质同形状整体缩放时体积随缩放倍数的三次方变化，尺寸与质量范围不是可随意独立组合的联合分布；不同材质、空腔或内容物要另论。对水果等当前刚体代理，E 仅是参考，当前求解不会表现果肉形变。',
      '- 橡胶鸭真实结构可能空心；现有实体 FEM 的 E 和密度均只是等效占位，不能视为壳体真实材料。果冻候选体积约 66 cm³，与外观及所设质量应共同复核。薄壁物体在当前刚体实现里不会真实折皱或破裂，标签只能是外部规则。',
      '- 泡沫块、毛绒兔、解压球可能可恢复压缩；当前 F 区间不是压缩到一定程度就算损坏的依据。应区分永久损伤、可恢复变形及任务容忍度；若无依据可以保留“无可用真实阈值”。',
      '- 力范围端点并非统一文献推导。外部材料强度不能不加判断地乘以手指面积：峰值／平均应力、位置、壳体屈曲、接触面积都会改变结果。当前日志能取到接触点和力，不能直接提供真实接触斑面积。',
      '- 旧面包阈值由人为公式与 E 相关。新草案没有指定这样的相关分布；要研究触觉对损伤的推断，应防止把人为植入的关系当作真实泛化。',
      '- 与旧管线兼容性：候选 μ 的部分下限低于 0.5，但旧采集脚本要求真实 μ 不低于分配器的 μ̂=0.5；直接接入会违反旧假设。将来须明确估计值、采样范围及 Genesis 刚体／FEM 接触对的组合方式，不能仅改一个物体材料系数就认定有效接触摩擦已经对齐。',
      '- 保持 μ 与大小、质量、材料状态的条件关系；水果成熟度、空／满、带盖等也可能相关。没有证据时不要将每项区间随机独立采样后称为真实联合分布。', '',
      '## 请优先审阅的相对判断','',
      '1. **摩擦**：表面干燥时，玻璃杯／金属罐、空塑料瓶、果皮、纸杯、干海绵之间有哪些你有把握的相对顺序？“不确定”也可保留重叠范围；不能把经验排序当实测。',
      '2. **软硬**：干海绵、面包、豆腐、果冻、橡胶鸭、解压球，用同一手指轻压时谁更容易压入？海绵、兔子、鸭子为多孔／中空／分层结构，其排序不能直接等同 E 排序。',
      '3. **损伤标准**：水果以明显压烂／破皮为主还是可见压痕也算？纸杯以明显不可恢复折痕为准是否合适？毛绒兔和海绵只将撕裂／永久压坏计为损坏是否合适？',
      '4. **实例状态**：洗护瓶按含部分液体、塑料瓶按空且带盖、食品盒／罐头按有内容物；如果希望换成其他状态，质量和损伤机制都应重新设定。', '',
      '下一步是在你审阅上述假设后，确定范围与取样规则，并单独规划新配置的仿真验证。原 16 个物体、旧数据和已训练模型不因这份草案发生变化。', '']
    (DOCS/'dataset_48_parameter_candidates_v1.md').write_text('\n'.join(lines))
    render()
    print('wrote report and anchor figure')

def render():
    im=Image.new('RGB',(2200,1050),'white');d=ImageDraw.Draw(im)
    title=ImageFont.truetype(F,40);sub=ImageFont.truetype(F,25);txt=ImageFont.truetype(F,23);small=ImageFont.truetype(F,19)
    d.text((45,25),'物理参数参考锚点｜数值与适用条件',font=title,fill='#1d3340')
    d.text((45,85),'不同测试对象、接触材料和模型仅供参考；不能直接作为 XHand 实测值',font=sub,fill='#516c7b')
    x0,x1=480,2110
    def coord(v,maxv=1.6):return x0+(x1-x0)*v/maxv
    d.text((45,148),'接触摩擦系数 μ',font=sub,fill='#154e5c')
    d.line((x0,235,x1,235),fill='#708995',width=3)
    for t in np.arange(0,1.61,.2):
        x=coord(t);d.line((x,228,x,242),fill='#708995',width=2);d.text((x-15,247),f'{t:.1f}',font=small,fill='#667d89')
    rows=[('苹果–铝合金 静摩擦',.14,.14,'#3679ae'),('苹果–TPU 静摩擦',.85,.91,'#3679ae'),
          ('草莓（论文测量接触对）',.57,.95,'#af7155'),('小番茄（论文测量接触对）',.44,.65,'#af7155'),
          ('旧刚体仿真采样 μ',.5,.9,'#5c9270')]
    for i,(label,lo,hi,color) in enumerate(rows):
        y=300+i*54;d.text((45,y-12),label,font=txt,fill='#263c49')
        d.line((coord(lo),y,coord(hi),y),fill=color,width=10);d.ellipse((coord(lo)-7,y-7,coord(lo)+7,y+7),fill=color);d.ellipse((coord(hi)-7,y-7,coord(hi)+7,y+7),fill=color)
        d.text((coord(hi)+12,y-13),f'{lo:g}–{hi:g}' if lo!=hi else f'{lo:g}',font=small,fill=color)
    d.text((45,585),'软材料弹性参考 E（kPa，对数尺度）',font=sub,fill='#154e5c')
    def logx(v):return x0+(x1-x0)*(np.log10(v)-np.log10(3))/(np.log10(1000)-np.log10(3))
    d.line((x0,665,x1,665),fill='#708995',width=3)
    for v in [3,10,30,100,300,1000]:
        x=logx(v);d.line((x,658,x,672),fill='#708995',width=2);d.text((x-12,677),str(v),font=small,fill='#667d89')
    rows2=[('豆腐样本，假设 ν=0.5',26.5,'#8064aa'),('草莓样本，单次估计',29.55,'#af7155'),
           ('PU 海绵，指定压缩条件',39,'#8064aa'),('小番茄样本，单次估计',410.3,'#af7155')]
    for i,(label,val,color) in enumerate(rows2):
        y=733+i*50;d.text((45,y-13),label,font=txt,fill='#263c49');x=logx(val)
        d.ellipse((x-8,y-8,x+8,y+8),fill=color);d.text((x+15,y-13),f'{val:g} kPa',font=small,fill=color)
    d.text((45,985),'μ 的测试接触对不同；E 受形状、含水量和模型影响。来源及适用条件见参数候选表。',font=small,fill='#596f79')
    out=ROOT/'docs_figs/dataset_48_parameter_anchors_v1.png';out.parent.mkdir(exist_ok=True);im.save(out)

if __name__=='__main__':main()
