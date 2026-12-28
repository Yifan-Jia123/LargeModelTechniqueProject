"""Project the original TravelPlanner dialogues and verified fixes onto lodging choices."""
import ast
import json
import re

from lodging import inspect_plan, label, violations
from travel import ROOT


def training_rows():
    paths = ("finetuning_data/std_travelplanner.jsonl", "finetuning_data/train_tasks.jsonl",
             "database/train_ref_info.jsonl")
    files = [(ROOT / path).read_text(encoding="utf8").splitlines() for path in paths]
    if any(len(lines) != 45 for lines in files):
        raise ValueError("Expected 45 aligned training rows")
    for i, triple in enumerate(zip(*files), 1):
        dialogue, q, refs = map(json.loads, triple)
        _, user, answer = dialogue["messages"]
        if user["content"].split("Query:")[-1].strip() != q["query"].strip():
            raise ValueError(f"Training query mismatch at {i}")
        plan = []
        for day in ast.literal_eval(answer["content"]):
            if not day:  # padding up to seven days
                continue
            # The annotations append (State) to city names, the reference keys do not.
            city, hotel = (re.sub(r" ?\([^()]+\)$", "", day[k]).strip()
                           for k in ("current_city", "accommodation"))
            if ", " in hotel:
                name, town = hotel.rsplit(", ", 1)
                hotel = name.strip() + ", " + town
            plan.append(dict(current_city=city, accommodation=hotel))
        if len(plan) != q["days"]:
            raise ValueError(f"Training plan length mismatch at {i}")
        yield i, q, plan, refs


def prompt(q, nights, h):
    """No feedback, hotel identity, validity flags or filtered candidate lists."""
    prefs = q["local_constraint"]
    room = prefs["room type"]
    room = "entire home/apt" if room == "entire room" else room
    spare = h["maximum occupancy"] - q["people_number"]
    extra = nights - h["minimum nights"]
    return (f"Choose affordable lodging. Price: ${h['price']:g}/night. "
            f"Room wanted: {room or 'any'}, offered: {h['room type'].lower()}. "
            f"Must allow: {prefs['house rule'] or 'unspecified'}. Rules: {h['house_rules']}. "
            f"Beds minus guests: {spare:+g}. Stay minus minimum nights: {extra:+g}. "
            "Book? Yes or No:")


def candidates(q, stay):
    nights = stay["end"] - stay["start"] + 1
    return [prompt(q, nights, h) for h in stay["pool"]]


def training_examples():
    """Replay both annotated choices and the unfiltered cheapest policy on train only."""
    original, memory = [], []
    for i, q, plan, refs in training_rows():
        for s in inspect_plan(q, plan, refs):
            pool = s["pool"]
            names = [label(h) for h in pool]
            target = names.index(s["original"])
            row = dict(train_id=i, start=s["start"], end=s["end"], city=s["city"],
                       options=names, prompts=candidates(q, s))
            original.append(dict(row, source="original", target=target, issues=s["issues"]))
            if not s["top"]:
                continue
            nights = s["end"] - s["start"] + 1
            best = names.index(label(s["top"][0]))
            if violations(q, pool[best], nights):
                raise ValueError("Ambiguous or invalid correction")
            # Keep one correction per stay even if both proposals were rejected.
            rejected = []
            for idx in sorted({target, 0}):
                issues = violations(q, pool[idx], nights)
                if issues:
                    rejected.append(dict(index=idx, issues=issues))
            if rejected:
                memory.append(dict(row, source="correction", target=best, rejected=rejected))
    return original, memory
