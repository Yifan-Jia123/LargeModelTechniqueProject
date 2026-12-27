"""Shared lodging rules for plan inspection and route search."""
import re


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
