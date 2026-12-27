"""Build an offline HTML report from the JSONL trace."""
from html import escape
from pathlib import Path
import json
import sys

from travel import summarize

NAMES = {"A":"原始行程", "B":"同城最低价", "C":"约束检索", "D":"检索与返程"}
ISSUES = dict(minimum_nights="未达起住夜数", missing_or_wrong_city="同城库无精确匹配",
              room_type="房型不符", house_rule="入住规则冲突", capacity="容量不足")
STYLE = """
body{margin:0 auto;max-width:1080px;padding:4vw;color:#12334a;background:#f4f7f6;font:16px/1.65 system-ui}
small,b,a{color:#08776c}h1{font-size:clamp(24px,4vw,40px);margin:.3em 0}
section,article,details{background:white;border:1px solid #dde8e6;padding:16px;border-radius:12px;margin:10px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px}
summary{cursor:pointer;font-weight:bold}strong{font-size:30px;display:block}em{color:#b44021;font-style:normal}
p{margin:6px 0}article{overflow-wrap:anywhere}h3{margin:0}li{margin:.5em 0}
"""


def render(record):
    q = record["request"]
    names = dict(NAMES, B="全库反馈修复") if record["model"] else NAMES
    methods = record["methods"]
    n = record["id"]
    state = {True:"整单通过",False:"整单未通过",None:"未做整单评估"}[methods["D"]["final"]]
    out = [f'<details {"open" if n == 13 else ""}><summary>#{n:03}　{escape(q["org"])} → '
           f'{escape(q["dest"])}　·　{q["days"]} 天　·　D {state}</summary>',
           f'<p>{escape(q["query"])}</p>']
    if record.get("generation_error"):
        return out[0].replace(state, "生成失败") + "<em>" + escape(record["generation_error"]) + "</em></details>"
    for s in methods["A"]["stays"]:
        if s["issues"]:
            reasons = "、".join(ISSUES[i] for i in s["issues"])
            options = " / ".join(f'{escape(h["NAME"])} (${h["price"]:g})' for h in s["top"])
            out.append(f'<p><b>第 {s["start"]}–{s["end"]} 夜</b>　{reasons}。每晚候选价　{options or "无可用候选"}</p>')
    out.append('<div class="grid">')
    for m,x in methods.items():
        cost = x["checks"].get("cost")
        price = f'${cost[1]:g}' if cost else '未核算'
        out.append(f'<article><h3>{m} · {names[m]}</h3><small>费用 {price} / 预算 ${q["budget"]}</small>')
        for s in x["stays"]:
            out.append(f'<p>{s["start"]}–{s["end"]} 夜 · {escape(s["original"])}</p>')
        if x["plan"]:
            out.append('<p>末日交通 · '+escape(x["plan"][-1]["transportation"])+'</p>')
        for key,(passed,msg) in x["checks"].items():
            if passed is False:
                out.append('<p><em>× '+escape(str(msg or key))+'</em></p>')
        if x["final"]:
            out.append('<b>✓ 整单通过</b>')
        out.append('</article>')
    return ''.join(out)+'</div></details>'


def build(path):
    rows = list(map(json.loads, path.read_text(encoding="utf8").splitlines()))
    title = "离线规则回放" if not rows[0]["model"] else "在线模型实验"
    names = dict(NAMES, B="全库反馈修复") if rows[0]["model"] else NAMES
    if rows[0]["model"]:
        title += " · " + escape(rows[0]["model"]) + " · 生成失败 " + str(sum(bool(r.get("generation_error")) for r in rows))
    parts = ['<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
             '<title>旅行规划实验</title><style>'+STYLE+'</style><body>',
             f'<small>TRAVELPLANNER　/　{title}　·　{len(rows)} 条</small>',
             '<h1>换掉不合规的住宿，行程就能通过吗？</h1><div class="grid">']
    for m,t in summarize(rows).items():
        parts.append(f'<section>{m} · {names[m]}<strong>{t["lodging"]/t["n"]:.2%}</strong>'
                     f'住宿通过 {t["lodging"]} 条<br>整单通过 {t.get("final","未评估")}</section>')
    parts.append('</div><h2>逐条复核</h2><p>展开查看候选、住宿变化和未通过项。费用按美元计，未核算不代表免费。</p>')
    parts.extend(render(r) for r in sorted(rows,key=lambda r: (r["id"] not in (13,38,67),r["id"])))
    path.with_name("demo.html").write_text(''.join(parts)+'</body></html>',encoding="utf8")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
