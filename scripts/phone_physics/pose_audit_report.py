"""Synchronized old and alternative placement replay, with held-out frame overlays."""

import html
import sys
from pathlib import Path

import cv2
import numpy as np

from .assets import digest
from .behavior_data import ledger
from .behavior_media import encode, frames
from .behavior_model import command
from .contact_fit import segments
from .contact_pose import CAMS
from .contact_render import Renderer
from .hand_response import records
from .motion import decode, source
from .pose_audit import locate_mm
from .records import RESULTS, read, write


def screen(ref, rows):
    checks = []
    for r in rows:
        if r["skip"]:
            continue
        f = ref / "objects" / (r["name"] + ".json")
        if digest(f) != r["sha256"]:
            raise ValueError("原始回放变化")
        for c in read(f)["clips"]:
            pose = c["pose"]
            a = np.array(pose["xyz_m"]) * 1000
            views = pose["views"]
            z, err = locate_mm(
                {k: v["center_px"] for k, v in views.items()},
                {k: v["bias_px"] for k, v in views.items()},
                a,
            )
            checks.append(
                {
                    "name": r["name"],
                    "frame": c["start"],
                    "iou": [views[k]["registered"]["iou"] for k in CAMS],
                    "xy_mm": float(np.linalg.norm((a - z)[:2])),
                    "z_mm": float(z[2] - a[2]),
                    "residual_px": err,
                }
            )
    return sorted(checks, key=lambda x: -x["xy_mm"])


def report(out):
    protocol = read(out / "protocol.json")
    data = read(out / "summary.json")
    if data["protocol"] != digest(out / "protocol.json"):
        raise ValueError("协议变化")
    ref = RESULTS / protocol["source"]
    rows = read(ref / "summary.json")["objects"]
    name = protocol["name"]
    row = next(r for r in rows if r["name"] == name)
    folder = RESULTS / row["directory"]
    p = read(folder / "physics.json")
    model = read(ref / "calibration.json")
    source_file = ref / "objects" / (name + ".json")
    if (
        digest(source_file) != protocol["source_sha256"]
        or digest(folder / "physics.json") != row["source"]
    ):
        raise ValueError("回放记录有变")
    frozen = read(source_file)["clips"][protocol["clip"]]
    replay = read(folder / "replay.json")
    ledger(p, replay)
    rec, c = next(
        (s, c)
        for s in records(folder, p)
        for c in segments(s, replay, model, p["geometry"])
        if c.meta["start"] == protocol["start"] and c.meta["group"] == frozen["group"]
    )
    c.pose = frozen["pose"]
    command(c, dict(p["prior"], mass_kg=p["measured_mass_kg"]), model)
    renderer = Renderer()
    renderer.asset(p)
    bones = renderer.hand(c.angles["governed"])
    result = data["results"]
    first = []
    before = []
    start = protocol["start"]
    a = protocol["pre_frames"][0]
    for cam in CAMS:
        path = source(rec.ep, cam)
        if digest(path) != rec.summary["replay_video_sha256"][cam]:
            raise ValueError("录像变化")
        imgs = []
        for i, img in decode(path, start + len(c.time)):
            if i == a:
                before.append(
                    cv2.getRectSubPix(
                        img, (158, 120), tuple(c.pose["views"][cam]["center_px"])
                    )
                )
            if i >= start:
                imgs.append(img)
        if len(imgs) != len(c.time):
            raise ValueError("录像不完整")
        for alt in ["both", "approach"]:
            plot = {
                "pose": c.pose,
                "results": {"prior": result["original"], "robust": result[alt]},
            }
            render = frames(renderer, imgs, cam, plot, bones)
            head = next(render)
            if alt == "both":
                first.append(head)
            from itertools import chain

            encode(
                out / f"{cam}_{alt}.mp4", chain([head], render), rec.summary["rate_hz"]
            )
    cv2.imwrite(
        str(out / "initial.jpg"),
        np.vstack(first)[:, :, ::-1],
        [cv2.IMWRITE_JPEG_QUALITY, 96],
    )
    cv2.imwrite(str(out / "before.jpg"), np.hstack(before))
    checks = screen(ref, rows)
    write(out / "screen.json", checks)
    labels = {
        "original": "原摆放",
        "xy": "只移位置",
        "rotation": "只转朝向",
        "both": "移动并转正",
        "approach": "转正并提前回放",
    }
    table = ""
    for k, x in result.items():
        table += f"""<tr><th>{labels[k]}</th><td>{x['iou']['front']:.1%}</td><td>{x['iou']['left']:.1%}</td>
        <td>{x['peak_mm']:.1f}</td><td>{x['simulated_dual_contact_frames']} / {len(c.time)-1}</td><td>{'是' if x['lifted'] else '否'}</td></tr>"""
    others = "".join(
        f"""<tr><th>{html.escape(t['name'])} · {t['frame']}</th><td>{t['xy_mm']:.1f}</td>
        <td>{t['iou'][0]:.1%}</td><td>{t['iou'][1]:.1%}</td><td>{t['residual_px']:.1f}</td></tr>"""
        for t in checks
    )
    q = protocol["material"]
    m = result["both"]
    preflight = html.escape(name)
    (out / "index.html").write_text(
        f"""<!doctype html><html lang="zh">
    <meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>初始摆放核查 · {preflight}</title>
    <style>
    body{{max-width:1120px;margin:auto;padding:22px;background:#f4f7f8;color:#172d45;font:15px/1.6 system-ui;font-variant-numeric:tabular-nums}}
    section{{background:#fff;padding:16px 20px;border-radius:14px;margin:14px 0;border:1px solid #dce6eb}}
    h1,h2,p{{margin:4px 0 9px}}h1{{font-size:26px}}h2{{font-size:18px}}p{{color:#52667b}}b,a{{color:#007468}}
    img,video{{display:block;width:100%;border-radius:6px}}.row{{display:flex;align-items:center;gap:14px;flex-wrap:wrap}}.row img{{max-width:315px}}
    .row p{{flex:1;min-width:210px}}.key{{display:grid;grid-template-columns:repeat(3,1fr);text-align:center;font-weight:650;padding:7px 0}}
    table{{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px}}.scroll{{overflow:auto}}td,th{{padding:8px;text-align:right;border-bottom:1px solid #e6edf0}}th:first-child{{text-align:left}}
    thead{{background:#f3f7f9}}select,button{{font:inherit;border:1px solid #bdcbd8;border-radius:6px;padding:5px 10px;background:white;cursor:pointer}}
    .active{{color:#007468;background:#e4f5f2}}.note{{font-size:13px;margin-top:10px}}@media(max-width:680px){{body{{padding:6px;font-size:13px}}section{{padding:9px}}}}
    </style>
    <b>TACTILE GENESIS　/　初始条件核查</b><h1>{preflight} · 真机与仿真</h1>
    <p>以接触前 {len(protocol['pre_frames'])} 对低载荷画面估计桌面位置，水平移动 {protocol["xy_change_mm"]:.1f} mm。根据外观标志假设资产正立，绕竖轴的转角由轮廓估计。未重拟合材料。</p>
    <section><h2>第 {start} 帧 · 上排正面，下排左侧</h2>
    <div class="key"><span>真机</span><span>原摆放</span><b>移动并转正</b></div>
    <img src="initial.jpg" alt="同一相机下真机、原始、改位姿的正面和左视画面">
    <div class="row"><img src="before.jpg" alt="低载荷时的正面和左视画面"><p>左图为第 {a} 帧，分别来自正面和左侧相机。位置由这段较早的画面估计。第 {start} 帧用于检验轮廓，后续抬升结果不参与挑选位置。</p></div></section>
    <section><h2>同步回放</h2>
    <div class="row"><select id="cam" aria-label="相机"><option value="front">正面</option><option value="left">左侧</option></select>
    <select id="mode" aria-label="条件"><option value="both">移动并转正</option><option value="approach">转正并提前回放</option></select>
    <button id="reset">回到首帧</button></div>
    <div class="key"><span>真机</span><span>原摆放</span><b id="label">移动并转正</b></div>
    <video controls muted playsinline id="clip" src="front_both.mp4"></video>
    <p class="note">两列仿真固定质量 {protocol['mass_kg']*1000:.2f} g，μ 为 {q['mu']:.3f}，E 为 {q['E_Pa']/1000:g} kPa。提前回放组从第 {a} 帧开始，使用第 {start} 帧以前的实测手指运动和固定驱动力上限。视频统一从第 {start} 帧显示。</p>
    </section><section><h2>控制变量实验 · 真机峰值约 {np.nanmax(c.observed):.1f} mm</h2>
    <div class="scroll"><table><thead><tr><th>条件</th><th>正面 IoU</th><th>左侧 IoU</th><th>峰值 mm</th><th>双指同时接触</th><th>抬起</th></tr></thead>{table}</table></div>
    <p>移动并转正后，两指接触模型的初始有符号间隙为 {m['initial_gap_mm'][0]:.1f} 和 {m['initial_gap_mm'][1]:.1f} mm。负数表示指腹已进入接触包络。到下一采样时刻，物体水平移动了 {m['displacement_1frame_mm']:.1f} mm。</p>
    <p class="note">IoU 比较第 {start} 帧投影凸包与可见颜色轮廓，受手部遮挡影响。旋转时同步调整贴桌高度。以第 {start} 帧为高度零点，连续 4 帧超过 10 mm 计为抬起。双指同时接触统计其后两指法向力均至少 0.25 N 的采样帧，不能排除采样间的短暂接触。双指与椭球的接触近似无法直接测量材料形变。</p></section>
    <section><h2>原批次的全部留出片段</h2><p>对每段首帧，比较原位姿与双视角可见轮廓中心反推的位置。按水平差排序，用于筛查。遮挡、相机标定和物体不对称都可能影响估计，这个差值不等于真实三维定位误差。</p>
    <div class="scroll"><table><thead><tr><th>物体 · 起始帧</th><th>水平差 mm</th><th>正面 IoU</th><th>左侧 IoU</th><th>重投影残差 px</th></tr></thead>{others}</table></div>
    </section><a href="protocol.json">控制条件</a>　<a href="summary.json">回放轨迹</a>　<a href="screen.json">批次核查</a>
    <script>const el=k=>document.getElementById(k),v=el('clip');el('reset').onclick=()=>{{v.pause();v.currentTime=0}};
    el('cam').onchange=el('mode').onchange=()=>{{v.src=el('cam').value+'_'+el('mode').value+'.mp4';el('label').textContent=el('mode').selectedOptions[0].textContent}};</script></html>"""
    )


if __name__ == "__main__":
    report(Path(sys.argv[1]))
