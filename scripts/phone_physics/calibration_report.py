"""Offline evidence report, with per-trial measurements and held-out errors."""

import csv
from html import escape
from pathlib import Path
from urllib.parse import quote

from .records import read

STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f2f5f5;color:#142d37;font:15px/1.65 system-ui,sans-serif}
main{width:min(1100px,94%);margin:42px auto}header,section,details{background:white;border-radius:12px;
padding:20px 25px;margin:14px 0;border:1px solid #d8e2e1}header{border-top:5px solid #12695c}
h1,h2,p{margin:5px 0 10px}h1{font-size:26px}h2{font-size:19px}small,p{color:#50656d}
small{font-size:13px}a,b{color:#096757}a{text-underline-offset:3px}summary{cursor:pointer;font-weight:650}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{text-align:right;border-bottom:1px solid #e4eceb;padding:8px}td:first-child,th:first-child{text-align:left}
th{color:#526571;font-size:13px}div{overflow-x:auto}span{color:#975522;font-weight:600}
i{display:inline-block;background:#358678;height:8px;border-radius:2px;vertical-align:middle}
em{font-style:normal;color:#667f85}details p{margin-top:10px}h3{font-size:15px;margin:16px 0 3px}
"""
KEYS = ("visual_prior", "batch", "nominal", "robust")


def table(columns, lines):
    return (
        "<div><table><thead><tr>"
        + "".join(f"<th>{c}</th>" for c in columns)
        + (
            "</tr></thead><tbody>"
            + "".join(
                "<tr>" + "".join(f"<td>{v}</td>" for v in line) + "</tr>"
                for line in lines
            )
            + "</tbody></table></div>"
        )
    )


def num(x):
    return "—" if x is None else f"{x:.3g}"


def controlled(item):
    html = ""
    for s in item["sets"]:
        html += f'<h3>{escape(s["mode"])} · {escape(s["setup"])}</h3>'
        html += table(
            ["参数", "拟合 / 留出", "候选", "最大留出偏差", "复测结果"],
            [
                [
                    k,
                    f'{p["fit"]} / {p["check"]}',
                    num(p.get("candidate")),
                    num(p.get("max_check_abs_error")),
                    (
                        "<b>同条件可重复</b>"
                        if p["repeatable"]
                        else escape(" · ".join(p["reasons"]))
                    ),
                ]
                for k, p in s["params"].items()
            ],
        )
        for t in s["trials"]:
            if t["issues"]:
                html += f'<p>{escape(t["id"])} · {escape(" / ".join(t["issues"]))}</p>'
    return html


def render(out, rows):
    segments, scores, overview, details = [], [], [], []
    total = passing = stable = 0
    for r in rows:
        name = escape(r["name"])
        ident = f"item-{len(details)}"
        link = f'<a href="#{ident}">{name}</a>'
        detail = f'<section id="{ident}"><h2>{name} <small> · {escape(r["split"])}</small></h2>'
        if "axis_audit" in r:
            v = r["counts"]
            total += v["onset"]["windows"]
            passing += v["onset"]["accepted"]
            stable += v["onset"]["timing_stable"]
            a = r["axis_audit"]
            e = r.get("closure", {})
            strain = r["strain"]
            segments.extend(strain)
            m = max([x["ratio"] for x in strain], default=None)
            b = r.get("behavior", {})
            why = b.get("decision", {}).get("reasons", [])
            overview.append(
                [
                    link,
                    v["onset"]["timing_stable"],
                    v["slide"]["timing_stable"],
                    (
                        f'{e.get("fit_groups",0)} / {e.get("check_groups",0)}'
                        if e
                        else "—"
                    ),
                    (
                        "—"
                        if m is None
                        else f'<i style="width:{min(1,m)*90:.0f}px"></i> {m:.3f}'
                    ),
                    (
                        "检查起始姿态"
                        if any(("首帧" in x or "间隙" in x) for x in why)
                        else (
                            "未通过" if why else ("通过" if b.get("decision") else "—")
                        )
                    ),
                ]
            )
            if "check_mae_mm" in e:
                scores.append(
                    [
                        r["name"],
                        e["fit_groups"],
                        e["check_groups"],
                        *[e["check_mae_mm"][k] for k in KEYS],
                    ]
                )
            detail += f'<p>已交付 μ {num(r["base"].get("friction"))} · E / Pa {num(r["base"].get("E_Pa"))} · ν {num(r["base"].get("nu"))}</p>'
            if b:
                detail += (
                    "<p>历史抓取回放 · "
                    + escape(b.get("skip") or " / ".join(why) or "通过")
                    + "</p>"
                )
            detail += f'<p>临界滑移有 {v["onset"]["windows"]} 个候选窗口，其中 {v["onset"]["timing_stable"]} 个通过时序扰动。持续滑动有 {v["slide"]["windows"]} 个候选窗口，其中 {v["slide"]["timing_stable"]} 个通过时序扰动。</p>'
            if a:
                detail += "<details><summary>法向假设对力比的影响</summary>"
                detail += table(
                    [
                        "事件",
                        "阶段",
                        "±1 帧稳定",
                        "法向夹角 °",
                        "传感器轴力比",
                        "曲面法向力比",
                    ],
                    [
                        [
                            escape(x["id"]),
                            x["part"],
                            "是" if x["stable"] else "否",
                            num(x["angle_deg"]),
                            num(x["sdk_ratio"]),
                            num(x["projected_ratio"]),
                        ]
                        for x in a
                    ],
                )
                detail += "<small>曲面法向取指腹几何加权，投影法向力低于 0.5 N 时留空。两列都是诊断量。</small></details>"
            if strain:
                detail += table(
                    [
                        "夹压窗口",
                        "主轴预测跨度",
                        "备选轴跨度",
                        "视觉误差尺度",
                        "主轴比值",
                    ],
                    [
                        [
                            escape(x["id"]),
                            *[
                                f"{100*x[k]:.3f}%"
                                for k in ("swing", "other_axis_swing", "noise_proxy")
                            ],
                            num(x["ratio"]),
                        ]
                        for x in strain
                    ],
                )
            if e.get("E_Pa"):
                low, high = e["pad_axis_fit_range_Pa"]
                detail += f"<p>改变指腹柔度或加载轴后，各情景最优 E 跨度 {num(low/1000)} 至 {num(high/1000)} kPa。"
                detail += ("有情景触及网格边界。" if e["boundary"] else "") + "</p>"
            if r["base"]["model"] == "fem":
                detail += "<small>薄壁与复合结构优先测力和位移曲线。均匀软材料可用规则试样同步测力与双向标距。</small>"
        if "controlled" in r:
            if any(s["setup"] == "synthetic" for s in r["controlled"]["sets"]):
                detail += "<p><span>含合成自检数据，仅用于检查求解器和单位，不能推断实物精度。</span></p>"
            detail += controlled(r["controlled"])
        detail += f'<p><a href="objects/{quote(r["name"],safe="")}.json">查看该物体的计算记录</a></p></section>'
        details.append(detail)
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>材料辨识复核</title>
<style>{STYLE}</style><main><header><small>物理资产 / 标定 · {len(rows)} 件</small>
<h1>哪些参数有独立证据？</h1><p>原资产未改动。受控实验的复测只检查同条件下的重复性，跨动作使用还需独立验证。</p>
<a href="summary.json">数据</a>　<a href="protocol.json">协议</a>　<a href="source.zip">源码</a></header>"""
    if overview:
        html += f"<section><h2>遥操作数据能分辨什么</h2><p>临界滑移共 {total} 个候选窗口，{passing} 个通过联合筛选，<span>{stable} 个</span>在指腹轨迹偏移一帧后仍稳定。以下两列滑移计数为时序稳定窗口，可能重叠。</p>"
        slides = [
            x
            for r in rows
            for x in r.get("axis_audit", [])
            if x["kind"] == "slide" and x["stable"]
        ]
        if slides:
            weak = sum(x["projected_ratio"] is None for x in slides)
            html += f"<p>持续滑动有 {len(slides)} 个时序稳定窗口，其中 {weak} 个按指腹曲面法向投影后不足 0.5 N。建议先在已知法向、已知载荷的参考面上校准，再测起滑与持续滑动。</p>"
        if segments:
            html += f'<p>可见的 {len(segments)} 个夹压窗口中，{sum(x["ratio"]<1 for x in segments)} 个的 ν 响应跨度小于视觉误差尺度。比值越低越难分辨。该尺度来自特征点跨度与跟踪假设，未经独立标定。</p>'
        html += table(
            [
                "物体",
                "临界",
                "持续",
                "夹压组 拟合 / 留出",
                "最大 ν 响应跨度 / 误差尺度",
                "历史回放",
            ],
            overview,
        )
        html += "<p>— 表示无数据或不适用。点击物体名可检查事件、初始姿态问题和模型敏感性。</p></section>"
    if scores:
        cols = [
            "物体",
            "拟合组",
            "留出组",
            "视觉先验",
            "原资产",
            "标称条件拟合",
            "多情景拟合",
        ]
        html += "<section><h2>留出夹压的相对闭合量误差 · mm</h2><p>给定实测载荷，预测相对起点的双指闭合量。按接触组等权，越小越好。各方案统一用标称指腹和加载轴评分。仅比较静态响应。</p>"
        html += table(
            cols,
            [[escape(x[0]), x[1], x[2], *[f"{s:.3f}" for s in x[3:]]] for x in scores],
        )
        html += '<p><a href="closure.csv">导出误差表</a></p></section>'
        with (out / "closure.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name", "fit", "check", *KEYS])
            for name, *values in scores:
                w.writerow(
                    [
                        ("'" if name.startswith(("=", "+", "-", "@")) else "") + name,
                        *values,
                    ]
                )
    (out / "index.html").write_text(
        html + "".join(details) + "</main></html>", encoding="utf8"
    )


if __name__ == "__main__":
    import sys

    path = Path(sys.argv[1])
    render(path, read(path / "summary.json")["objects"])
