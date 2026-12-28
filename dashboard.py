"""Build an offline HTML report from the JSONL trace."""
from html import escape
from pathlib import Path
import json
import sys

from travel import summarize

NAMES = {"A":"原始行程", "B":"同城最低价", "C":"约束检索", "D":"检索与返程", "E":"多城市路线搜索",
         "F":"Qwen 住宿排序"}
STATUS = dict(replanned="已重排", single_city="单城市，沿用 D", invalid_days="天数不符，沿用 D",
              already_passed="住宿已合规，沿用 D", no_lodging="无合规住宿组合，沿用 D",
              no_transport="未找到符合条件的往返交通，沿用 D", no_schedule="活动安排不完整，沿用 D",
              budget_or_cuisine="预算或菜系不符，沿用 D")
ISSUES = dict(minimum_nights="未达起住夜数", missing_or_wrong_city="同城库无精确匹配",
              room_type="房型不符", house_rule="入住规则冲突", capacity="容量不足")
STYLE = """
body{margin:0 auto;max-width:1080px;padding:4vw;color:#12334a;background:#f4f7f6;font:16px/1.65 system-ui}
small,b,a{color:#08776c}h1{font-size:clamp(24px,4vw,40px);margin:.3em 0}
section,article,details{background:white;border:1px solid #dde8e6;padding:16px;border-radius:12px;margin:10px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px}
summary{cursor:pointer;font-weight:bold}strong{font-size:30px;display:block}em{color:#b44021;font-style:normal}
p{margin:6px 0}article{overflow-wrap:anywhere}h3{margin:0}li{margin:.5em 0}
.routes{grid-template-columns:repeat(auto-fit,minmax(min(100%,172px),1fr))}
.route{border-left:5px solid #08776c;background:#eaf6f2;overflow-wrap:anywhere}
table{border-collapse:collapse;width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #dde8e6}
.scroll{overflow:auto}button{cursor:pointer;border-radius:8px;padding:8px 12px;color:inherit;background:white;border:1px solid #b6cace}
button[aria-pressed=true]{background:#08776c;color:white}small{overflow-wrap:anywhere}
"""


def route_detail(record):
    search = record["route_search"]
    if search["status"] != "replanned":
        return f'<p>{STATUS[search["status"]]}。</p>'
    plan = record["methods"]["E"]["plan"]
    before = record["methods"]["D"]["stays"]
    cost = search["estimate"]
    previous = " → ".join(escape(s["city"]) for s in before)
    route = " → ".join(map(escape, search["route"]))
    out = [f'<section class="route"><small>D 组入住城市　{previous}</small><h3>{route}</h3>',
           f'<p>参考库估价 ${cost["total"]:g} / 预算 ${record["request"]["budget"]}　'
           f'交通 ${cost["transport"]:g} · 住宿 ${cost["lodging"]:g} · 餐饮 ${cost["meals"]:g}</p><ol>']
    for d in plan:
        out.append('<li><b>'+escape(d["current_city"])+'</b>')
        for field, name in (("transportation","交通"),("attraction","景点"),("accommodation","住宿")):
            if d[field] != "-":
                out.append(f'<br>{name}　{escape(d[field].rstrip(";"))}')
        meals = [name+" "+escape(d[k]) for k,name in (("breakfast","早"),("lunch","午"),("dinner","晚"))
                 if d[k] != "-"]
        if meals:
            out.append('<br>'+'　·　'.join(meals))
        out.append('</li>')
    return ''.join(out)+'</ol></section>'


def render(record):
    q = record["request"]
    names = dict(NAMES, B="全库反馈修复") if record["model"] else NAMES
    methods = record["methods"]
    n = record["id"]
    last = "E" if "E" in methods else ("F" if "F" in methods else "D")
    state = {True:"整单通过",False:"整单未通过",None:"未做整单评估"}[methods[last]["final"]]
    reason = record.get("route_search", {}).get("status","")
    badge = STATUS[reason]+" · " if reason else ""
    out = [f'<details data-status="{escape(reason)}" {"open" if n == (21 if reason else 13) else ""}><summary>#{n:03}　{escape(q["org"])} → '
           f'{escape(q["dest"])}　·　{q["days"]} 天　·　{last} {badge}{state}</summary>',
           f'<p>{escape(q["query"])}</p>']
    if reason:
        out.append(route_detail(record))
    if record.get("generation_error"):
        return out[0].replace(state, "生成失败") + "<em>" + escape(record["generation_error"]) + "</em></details>"
    for s in methods["A"]["stays"]:
        if s["issues"]:
            reasons = "、".join(ISSUES[i] for i in s["issues"])
            options = " / ".join(f'{escape(h["NAME"])} (${h["price"]:g})' for h in s["top"])
            out.append(f'<p><b>第 {s["start"]}–{s["end"]} 夜</b>　{reasons}。每晚候选价　{options or "无可用候选"}</p>')
    out.append('<div class="grid routes">' if reason else '<div class="grid">')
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
    stats = summarize(rows)
    heading = "多城市路线搜索能改善住宿合规率吗？" if "E" in stats else "换掉不合规的住宿，行程就能通过吗？"
    grid = "grid routes" if "E" in stats else "grid"
    parts = ['<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
             '<title>旅行规划实验</title><style>'+STYLE+'</style><body>',
             f'<small>TRAVELPLANNER　/　{title}　·　{len(rows)} 条</small>',
             f'<h1>{heading}</h1><div class="{grid}">']
    for m,t in stats.items():
        parts.append(f'<section>{m} · {names[m]}<strong>{t["lodging"]/t["n"]:.2%}</strong>'
                     f'住宿通过 {t["lodging"]} 条<br>整单通过 {t.get("final","未评估")}</section>')
    parts.append('</div>')
    if "F" in stats:
        checkpoint = escape(rows[0].get("memory", ""))
        parts.append(f'<section>F 组使用 {checkpoint} 对 A 组违规区间的同城全量房源排序。'
                     '下方合规候选价仅供对照，F 组未使用候选过滤或返程、路线重排。</section>')
    if "E" in stats:
        e = stats["E"]
        parts.append(f'<section><h3>按行程天数比较住宿通过数</h3><div class="scroll"><table><tr><th>天数</th><th>D 组</th><th>E 组</th><th>新增通过</th></tr>')
        for d in sorted({r["request"]["days"] for r in rows}):
            n, a, b = (e[f"{k}_{d}d"] for k in ("n","lodging_D","lodging_E"))
            parts.append(f'<tr><td>{d} 天</td><td>{a}/{n}</td><td>{b}/{n}</td><th>+{b-a}</th></tr>')
        parts.append('</table></div><p>仅重排天数正确且住宿不通过的多城市行程。估价只计入已安排的交通、住宿和餐食。住宿通过不代表整单通过。</p></section>')
        for k,v in [("", "全部")]+list(STATUS.items()):
            count = e.get(k,0) if k else len(rows)
            if count:
                parts.append(f'<button data-filter="{k}" aria-pressed="{str(not k).lower()}">{v} · {count}</button> ')
        parts.append("""<script>document.addEventListener('click',({target:t})=>{
          if(!t.matches('button[data-filter]'))return;
          document.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b===t));
          document.querySelectorAll('details').forEach(d=>d.hidden=!!t.dataset.filter&&d.dataset.status!==t.dataset.filter);
        })</script>""")
    parts.append('<h2>逐条复核</h2><p>展开查看候选、住宿变化和未通过项。费用按美元计，未核算不代表免费。</p>')
    featured = (21,161,22) if "E" in stats else (13,38,67)
    parts.extend(render(r) for r in sorted(rows,key=lambda r: (r["id"] not in featured,r["id"])))
    path.with_name("demo.html").write_text(''.join(parts)+'</body></html>',encoding="utf8")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
