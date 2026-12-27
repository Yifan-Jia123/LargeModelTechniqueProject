"""Paired TravelPlanner lodging repairs. Standard library unless --full is used."""
import argparse
import json
import os
import re
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIELDS = "current_city transportation breakfast attraction lunch dinner accommodation".split()


def violations(q, hotel, nights):
    if not hotel:
        return ["missing_or_wrong_city"]
    issues = []
    prefs = q["local_constraint"]
    room = prefs["room type"]
    actual = hotel["room type"].lower()
    if hotel["maximum occupancy"] < q["people_number"]:
        issues.append("capacity")
    if hotel["minimum nights"] > nights:
        issues.append("minimum_nights")
    if room == "not shared room":
        if actual == "shared room":
            issues.append("room_type")
    elif room and actual != {"entire room": "entire home/apt"}.get(room, room):
        issues.append("room_type")
    rule = prefs["house rule"]
    if rule and "no " + rule in str(hotel["house_rules"]).lower():
        issues.append("house_rule")
    return issues


def label(h):
    return h["NAME"].strip() + ", " + h["city"]


def inspect_plan(q, plan, refs):
    stays = []
    if len(plan) != q["days"]:
        return []
    for i, day in enumerate(plan[:-1]):
        city = re.split(r" to ", day["current_city"])[-1].split(" (")[0].strip()
        name = day["accommodation"]
        if stays and (city, name) == (stays[-1]["city"], stays[-1]["original"]):
            stays[-1]["end"] += 1
        else:
            stays.append(dict(start=i+1, end=i+1, city=city, original=name))
    for s in stays:
        nights = s["end"] - s["start"] + 1
        pool = sorted((h for h in refs.get("Accommodations in " + s["city"], [])
                       if h["city"] == s["city"]), key=lambda h: (h["price"], label(h)))
        old = next((h for h in pool if label(h) == s["original"]), None)
        s["issues"] = violations(q, old, nights)
        s["pool"] = pool
        s["top"] = [h for h in pool if not violations(q, h, nights)][:3]
    return stays


def choose(model, q, plan, tasks):
    return chat(model, "Repair only lodging. For each stay pick the cheapest option meeting "
                "the request, capacity and minimum nights. Return only a JSON array of "
                "zero-based option indices in stay order. Use -1 if none.",
                dict(request=q, itinerary=plan, stays=tasks))


def open_deepseek(req, timeout=90):
    if os.getenv("TRAVELPLANNER_DIRECT") == "1":
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def chat(model, instruction, data):
    payload = dict(model=model, temperature=0, messages=[
        dict(role="system", content=instruction),
        dict(role="user", content=json.dumps(data))])
    req = urllib.request.Request("https://api.deepseek.com/chat/completions",
        json.dumps(payload).encode(), {"Authorization": "Bearer " + os.environ["DEEPSEEK_API_KEY"],
                                      "Content-Type": "application/json"})
    with open_deepseek(req) as response:
        result = json.load(response)["choices"][0]["message"]["content"]
    return json.loads(result)


def generate(row, model):
    i, q, _, refs = row
    prompt = ("Plan a round trip using only the supplied references. Return a JSON array "
              "with one object per day. Each value must be a string. Use '-' for unused fields, "
              "'from X to Y' for travel days, 'Name, City' for venues, semicolons between "
              "attractions, 'Flight Number: F123, from X to Y, Departure Time: HH:MM, "
              "Arrival Time: HH:MM' for flights. Required keys: " + ", ".join(FIELDS))
    plan = chat(model, prompt, dict(request=q, references=refs))
    if not isinstance(plan, list) or not all(isinstance(d, dict) and
            all(isinstance(d.get(k), str) for k in FIELDS) for d in plan):
        raise ValueError("invalid itinerary")
    return i, q, plan, refs


def repair(q, plan, stays, method, model=None):
    revised = [d.copy() for d in plan]
    tasks = []
    for s in stays:
        if s["issues"] and method != "A":
            options = s["top" if method == "C" else "pool"]
            if options:
                tasks.append(dict(start=s["start"], end=s["end"], issues=s["issues"], options=options))
    if not tasks:
        return revised, 0, None
    try:
        picks = choose(model, q, plan, tasks) if model else [0] * len(tasks)
        if not isinstance(picks, list) or len(picks) != len(tasks):
            raise ValueError("wrong number of choices")
        for t, idx in zip(tasks, picks):
            if type(idx) is not int or not -1 <= idx < len(t["options"]):
                raise ValueError("invalid option")
            if idx >= 0:
                for d in revised[t["start"]-1:t["end"]]:
                    d["accommodation"] = label(t["options"][idx])
        return revised, int(bool(model)), None
    except Exception as exc:
        return plan, int(bool(model)), type(exc).__name__


def add_return(q, plan, refs):
    revised = [d.copy() for d in plan]
    if len(plan) != q["days"] or q["local_constraint"]["transportation"] == "no flight":
        return revised
    if any("self-driving" in d["transportation"].lower() for d in plan):
        return revised
    last = revised[-1]
    city, home, date = last["current_city"], q["org"], q["date"][-1]
    route = f"from {city} to {home}"
    if city == home or last["transportation"] != "-":
        return revised
    flights = refs.get(f"Flight {route} on {date}", [])
    if not isinstance(flights, list):
        return revised
    valid = [f for f in flights if f["DepTime"] >= "18:00" and f["ArrTime"] > f["DepTime"]
             and (f["OriginCityName"], f["DestCityName"], f["FlightDate"]) == (city, home, date)]
    if valid:
        f = min(valid, key=lambda x: (x["Price"], x["Flight Number"]))
        last["current_city"] = route
        last["transportation"] = (f"Flight Number: {f['Flight Number']}, {route}, "
                                  f"Departure Time: {f['DepTime']}, Arrival Time: {f['ArrTime']}")
    return revised


def evaluator(rows):
    # Legacy modules change cwd on import. Limit flight lookups to immutable input IDs.
    cwd = os.getcwd()
    try:
        from evaluation import commonsense_constraint as common
        ids = {d["transportation"].split("Flight Number: ")[-1].split(",")[0]
               for _, q, plan, refs in rows for d in plan + add_return(q, plan, refs)}
        db = common.flight.data
        common.flight.data = db[db["Flight Number"].isin(ids)].copy()
        del db
        from evaluation import hard_constraint as hard
        hard.flight = common.flight
    finally:
        os.chdir(cwd)

    def check(q, plan):
        checks = {}
        try:
            checks.update(common.evaluation(q, plan))
            if all(checks[k][0] for k in ("is_not_absent", "is_valid_information_in_sandbox")):
                checks.update(hard.evaluation(q, plan))
                checks["cost"] = [True, float(hard.get_total_cost(q, plan))]
            else:
                checks["hard_skipped"] = [False, "missing or unverified entities"]
        except Exception as exc:
            checks["evaluation_error"] = [False, str(exc)]
        return {k: [None if v is None else bool(v), msg] for k, (v, msg) in checks.items()}
    return check


def samples(number):
    paths = ["validation_tasks.jsonl", "postprocess/example_evaluation.jsonl",
             "database/validation_ref_info.jsonl"]
    lines = [(ROOT / p).read_text(encoding="utf8").splitlines() for p in paths]
    if any(len(x) != 180 for x in lines):
        raise ValueError("Expected 180 aligned rows")
    for i, triple in enumerate(zip(*lines), 1):
        if number and i != number:
            continue
        q, item, refs = map(json.loads, triple)
        if item["idx"] != i:
            raise ValueError(i)
        plan = [{k: re.sub(r";\s*Cost:.*", "", str(d.get(k) or "-")).strip()
                 for k in FIELDS} for d in item["plan"] or []]
        yield i, q, plan, refs


def experiment(row, check=None, model=None, previous=None):
    i, q, plan, refs = row
    stays = inspect_plan(q, plan, refs)
    record = dict(id=i, request=q, model=model, methods={})
    for method in "ABCD":
        if method in ("B","C") and previous and not previous[method]["checks"]["lodging"][1]:
            revised, calls, error = previous[method]["plan"], previous[method]["calls"], None
        elif method == "D":
            revised = add_return(q, revised, refs)  # reuse C, including its model decision
        else:
            revised, calls, error = repair(q, plan, stays, method, model)
        status = inspect_plan(q, revised, refs)
        ok = bool(status) and not any(s["issues"] for s in status) and not error
        checks = check(q, revised) if check and status else {}
        checks["days"] = [bool(status), len(plan)]
        checks["lodging"] = [ok, error]
        passed = all(v[0] is not False for v in checks.values()) if check else None
        record["methods"][method] = dict(plan=revised, calls=calls, checks=checks,
            final=passed, stays=[{k:v for k,v in s.items() if k != "pool" and
                                  (k != "top" or s["issues"])} for s in status])
    return record


def summarize(records):
    totals = {}
    for m in "ABCD":
        counts = Counter()
        for r in records:
            a, x = r["methods"]["A"], r["methods"][m]
            counts["n"] += 1
            counts["lodging"] += x["checks"]["lodging"][0]
            if x["final"] is not None:
                counts["final"] += x["final"]
            counts["calls"] += x["calls"]
            counts["errors"] += int(bool(x["checks"]["lodging"][1]))
            counts["regressions"] += sum(v[0] is True and x["checks"].get(k,[None])[0] is False
                                         for k,v in a["checks"].items())
            for s in a["stays"]:
                if s["issues"] and s["top"]:
                    counts["repairable"] += 1
                    counts["fixed"] += int(not x["checks"]["lodging"][1] and not any(
                        t["issues"] and t["start"] <= s["end"] and t["end"] >= s["start"]
                        for t in x["stays"]))
        totals[m] = dict(counts)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", type=int, choices=range(1,181), metavar="1..180")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--model", help="DeepSeek model ID for online repair")
    parser.add_argument("--generate", action="store_true", help="Generate a new initial plan for one ID")
    parser.add_argument("--out", type=Path, default=Path("out"))
    args = parser.parse_args()
    if args.model and not os.getenv("DEEPSEEK_API_KEY"):
        parser.error("Set DEEPSEEK_API_KEY first")
    rows = list(samples(args.id))
    generation_error = None
    if args.generate:
        if not args.id or not args.model:
            parser.error("--generate requires --id and --model")
        try:
            rows = [generate(rows[0], args.model)]
        except Exception as exc:
            generation_error = type(exc).__name__
            i, q, _, refs = rows[0]
            rows = [(i, q, [], refs)]
    check = evaluator(rows) if args.full else None
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    with (args.out / "trace.jsonl").open("w", encoding="utf8") as f:
        for row in rows:
            r = experiment(row, check, args.model)
            r.update(generation_calls=int(args.generate), generation_error=generation_error)
            records.append(r)
            print(json.dumps(r, ensure_ascii=False), file=f, flush=True)
            if args.id:
                print(json.dumps(r, indent=2))
    summary = json.dumps(summarize(records), indent=2)
    (args.out / "summary.json").write_text(summary, encoding="utf8")
    print(summary)


if __name__ == "__main__":
    main()

