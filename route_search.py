"""Offline multi-city replanning using only the current request's references."""
from collections import Counter
from itertools import combinations, permutations
from math import ceil
import re
from typing import NamedTuple

from lodging import inspect_plan, label, violations


class Leg(NamedTuple):
    cost: int
    text: str
    # Local times in minutes. Leave time for airport transfers or road breaks.
    leave: int
    ready: int


def minutes(clock):
    h, m = map(int, clock.split(":"))
    return 60 * h + m


def connections(q, refs, origin, dest, date, driving):
    route = f"from {origin} to {dest}"
    people = q["people_number"]
    restriction = q["local_constraint"]["transportation"]
    if driving and restriction == "no self-driving":
        return
    mode = "self-driving" if driving else "taxi"
    road = refs.get(f"{mode.capitalize()} {route}", "")
    match = re.fullmatch(r"duration: (?:(\d+) hours? ?)?(?:(\d+) mins?)?, distance: [\d,]+ km, cost: (\d+)",
                         road[len(f"{mode}, {route}, "):])
    if match and road.startswith(f"{mode}, {route}, "):
        hours, mins, price = map(int, match.groups("0"))
        duration = hours * 60 + mins
        if 0 < duration <= 600:
            vehicles = ceil(people / (5 if driving else 4))
            yield Leg(price * vehicles, road, 420, 420 + duration + 15 * (duration // 120))
    flights = refs.get(f"Flight {route} on {date}")
    if driving or restriction == "no flight" or not isinstance(flights, list):
        return
    for f in flights:
        if (f["OriginCityName"], f["DestCityName"], f["FlightDate"]) != (origin, dest, date):
            continue
        dep, arr = f["DepTime"], f["ArrTime"]
        if 0 <= minutes(dep) < minutes(arr) < 1440:
            text = (f"Flight Number: {f['Flight Number']}, {route}, "
                    f"Departure Time: {dep}, Arrival Time: {arr}")
            yield Leg(f["Price"] * people, text, minutes(dep) - 120, minutes(arr) + 60)


def schedule(q, refs, cities, stops, hotels, legs):
    """Fill local time windows with distinct venues. Omit meals spent in transit."""
    meals = 0
    remaining = set(q["local_constraint"]["cuisine"] or [])
    visited = set()
    used = set()
    plan = []
    restaurants = {}
    for city in cities:
        # A plan stores only the venue name and city. Exclude ambiguous branches.
        rows = [r for r in refs.get("Restaurants in " + city, []) if r["City"] == city]
        names = Counter(r["Name"] for r in rows)
        restaurants[city] = [r for r in rows if names[r["Name"]] == 1]

    def meal_rank(r):
        matches = remaining.intersection(r["Cuisines"].split(", "))
        return -len(matches), r["Average Cost"], r["Name"]

    tour = (q["org"],) + cities + (q["org"],)
    for i in range(q["days"]):
        index = sum(day <= i for day in stops)
        dest = tour[index]
        origin = tour[index - 1]
        leg = legs[index - 1] if i in stops else None
        day = dict(current_city=f"from {origin} to {dest}" if leg else dest,
                   transportation=leg.text if leg else "-", attraction="-",
                   accommodation=label(hotels[index - 1]) if index <= len(hotels) else "-")

        def location(hour, duration=1):
            if not leg or hour * 60 >= leg.ready:
                return dest
            if (hour + duration) * 60 <= leg.leave:
                return origin
            return None

        for field, hour in (("breakfast", 8), ("lunch", 13), ("dinner", 19)):
            day[field] = "-"
            city = location(hour)
            if not city or city == q["org"]:
                continue
            options = [r for r in restaurants[city] if (city, r["Name"]) not in used]
            if not options:
                return None
            restaurant = min(options, key=meal_rank)
            remaining.difference_update(restaurant["Cuisines"].split(", "))
            meals += restaurant["Average Cost"] * q["people_number"]
            used.add((city, restaurant["Name"]))
            day[field] = restaurant["Name"] + ", " + city
        for hour in (10, 15):
            city = location(hour, 2)
            if not city or city == q["org"]:
                continue
            place = next((a["Name"] for a in refs.get("Attractions in " + city, [])
                          if a["City"] == city and (city, a["Name"]) not in used), None)
            if place:
                used.add((city, place))
                visited.add(city)
                day["attraction"] = place + ", " + city + ";"
                break
        if not leg and day["attraction"] == "-":
            return None
        plan.append(day)
    if visited == set(cities):
        return plan, meals, sorted(remaining)


def replan(q, refs, baseline):
    """Keep D unless a complete alternative can be built for a failed multi-city stay."""
    original = baseline["plan"]
    count = q["visiting_city_number"]
    if len(original) != q["days"]:
        return original, dict(status="invalid_days")
    if count < 2:
        return original, dict(status="single_city")
    if baseline["checks"]["lodging"][0]:
        return original, dict(status="already_passed")

    prefix = "Accommodations in "
    cities = sorted(k[len(prefix):] for k in refs if k.startswith(prefix) and k != prefix + q["org"])
    stats = Counter()
    best = None
    # Each cut is a transfer day. One or more consecutive nights per destination.
    last = q["days"] - 1
    for order in permutations(cities, count):
        tour = (q["org"],) + order + (q["org"],)
        for cuts in combinations(range(1, last), count - 1):
            stops = (0,) + cuts + (last,)
            nights = [b - a for a, b in zip(stops, stops[1:])]
            stats["allocations"] += 1
            hotels = []
            for city, length in zip(order, nights):
                viable = (h for h in refs[prefix + city]
                          if h["city"] == city and not violations(q, h, length))
                hotel = min(viable, key=lambda h: (h["price"], label(h)), default=None)
                if hotel is None:
                    break
                hotels.append(hotel)
            if len(hotels) != count:
                continue
            stats["lodging"] += 1
            rent = sum(n * h["price"] for n, h in zip(nights, hotels))
            # Driving must cover the entire loop. Otherwise flights and taxis may mix.
            for driving in (True, False):
                legs = []
                for a, b, day in zip(tour, tour[1:], stops):
                    options = connections(q, refs, a, b, q["date"][day], driving)
                    leg = min(options, default=None)
                    if leg is None:
                        break
                    legs.append(leg)
                if len(legs) != count + 1:
                    continue
                stats["connected"] += 1
                result = schedule(q, refs, order, stops, hotels, legs)
                if not result:
                    continue
                plan, meals, missing = result
                if any(s["issues"] for s in inspect_plan(q, plan, refs)):
                    continue
                stats["scheduled"] += 1
                transport = sum(leg.cost for leg in legs)
                total = transport + rent + meals
                if total > q["budget"] or missing:
                    continue
                stats["accepted"] += 1
                rank = (max(nights) - min(nights), total)
                if best is None or rank < best[0]:
                    info = dict(status="replanned", route=list(tour), nights=nights,
                                estimate=dict(transport=transport, lodging=rent, meals=meals, total=total))
                    best = rank, plan, info
    if best:
        return best[1], dict(best[2], search=dict(stats))
    reason = ("no_lodging" if not stats["lodging"] else
              "no_transport" if not stats["connected"] else
              "no_schedule" if not stats["scheduled"] else "budget_or_cuisine")
    return original, dict(status=reason, search=dict(stats))
