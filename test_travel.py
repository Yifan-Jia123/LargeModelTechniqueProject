import json
import math
import unittest
from unittest.mock import patch
import travel
from route_search import connections, replan


class TravelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(travel.samples(None))

    def test_alignment(self):
        self.assertEqual(len(self.rows), 180)
        self.assertEqual(sum(not p for _, _, p, _ in self.rows), 19)

    def test_constraints(self):
        q = dict(people_number=4, local_constraint={"room type":"entire room", "house rule":"pets"})
        h = {"room type":"Shared room", "house_rules":"No pets", "minimum nights":3, "maximum occupancy":2}
        self.assertEqual(travel.violations(q,h,2), ["capacity","minimum_nights","room_type","house_rule"])
        h.update({"room type":"Entire home/apt","maximum occupancy":4,"house_rules":"No smoking"})
        self.assertEqual(travel.violations(q,h,3), [])

    def test_stays_and_return(self):
        row = self.rows[12]
        methods = travel.experiment(row)["methods"]
        self.assertEqual(methods["A"]["plan"], row[2])
        self.assertFalse(methods["B"]["checks"]["lodging"][0])
        self.assertTrue(methods["C"]["checks"]["lodging"][0])
        self.assertIn("F3994096", methods["D"]["plan"][-1]["transportation"])
        self.assertEqual(methods["C"]["plan"][-1]["transportation"], "-")
        self.assertEqual(len(methods["C"]["stays"]), 1)

    def test_no_options(self):
        i,q,p,_ = self.rows[0]
        x = travel.experiment((i,q,p,{}), model="mock")["methods"]["C"]
        self.assertFalse(x["checks"]["lodging"][0])
        self.assertEqual(x["calls"], 0)
        self.assertEqual(x["plan"], p)

    @patch("travel.urllib.request.urlopen")
    @patch.dict("os.environ", {"DEEPSEEK_API_KEY":"mock"})
    def test_api_contract(self, urlopen):
        row = self.rows[12]
        def response():
            for content in (row[2], [9999], [0]):
                yield json.dumps({"choices":[{"message":{"content":json.dumps(content)}}]}).encode()
        urlopen.return_value.__enter__.return_value.read.side_effect = response()
        new = travel.generate(row,"mock")
        m = travel.experiment(new, model="mock")["methods"]
        self.assertEqual(urlopen.call_count, 3)
        self.assertEqual(m["B"]["checks"]["lodging"][1], "ValueError")
        self.assertTrue(m["C"]["checks"]["lodging"][0])

    def test_offline_regression(self):
        result = travel.summarize([travel.experiment(row) for row in self.rows])
        self.assertEqual([result[m]["lodging"] for m in "ABC"], [14,24,56])
        self.assertEqual(result["C"]["fixed"], 100)
        self.assertNotIn("final",result["C"])


class RouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(travel.samples(None))
        cls.records = [travel.experiment(row, routes=True) for row in cls.rows]

    def test_route_regression(self):
        stats = travel.summarize(self.records)
        self.assertEqual([stats[k]["lodging"] for k in "ABCDE"], [14, 24, 56, 56, 87])
        e = stats["E"]
        self.assertEqual([e[f"lodging_E_{n}d"] for n in (3, 5, 7)], [50, 21, 16])
        self.assertEqual((e["replanned"], e["no_transport"], e["no_lodging"]), (31, 43, 23))
        self.assertNotIn("final", e)
        self.assertNotIn("fixed", e)
        for row, rec in zip(self.rows, self.records):
            methods = rec["methods"]
            original = travel.experiment(row)["methods"]
            self.assertEqual({k: methods[k] for k in "ABCD"}, original)
            if rec["route_search"]["status"] != "replanned":
                self.assertEqual(methods["E"], methods["D"])
            else:
                self.assertFalse(methods["D"]["checks"]["lodging"][0])
                self.assertTrue(methods["E"]["checks"]["lodging"][0])
                self.assertIsNone(methods["E"]["final"])

    def test_published_full_routes(self):
        folder = travel.ROOT / "results" / "routes"
        full = list(map(json.loads, (folder / "trace.jsonl").read_text(encoding="utf8").splitlines()))
        baseline = json.loads((travel.ROOT / "results" / "summary.json").read_text(encoding="utf8"))
        summary = travel.summarize(full)
        self.assertEqual({m: summary[m] for m in "ABCD"}, baseline)
        self.assertEqual([r["id"] for r in full], list(range(1, 181)))
        for offline, record in zip(self.records, full):
            for m in "ABCDE":
                result = record["methods"][m]
                self.assertEqual(result["plan"], offline["methods"][m]["plan"])
                self.assertNotIn("evaluation_error", result["checks"])
                self.assertEqual(result["final"], all(v[0] is not False for v in result["checks"].values()))
            d, e = (record["methods"][m] for m in "DE")
            self.assertEqual(e["final"], d["final"] or record["route_search"]["status"] == "replanned")
        self.assertEqual(summary["E"]["final"], 33)

    def test_replanned_routes_against_source(self):
        for (_, q, _, refs), rec in zip(self.rows, self.records):
            info = rec["route_search"]
            if info["status"] != "replanned":
                continue
            with self.subTest(sample=rec["id"]):
                plan = rec["methods"]["E"]["plan"]
                self.assertEqual(len(plan), q["days"])
                route = [q["org"]]
                people = q["people_number"]
                fares = meals = rent = 0
                cuisines, venues, visited, modes = set(), set(), set(), set()
                for j, day in enumerate(plan):
                    a = route[-1]
                    value = day["transportation"]
                    if value == "-":
                        self.assertEqual(day["current_city"], a)
                    else:
                        b = day["current_city"].split(" to ")[-1]
                        self.assertEqual(day["current_city"], f"from {a} to {b}")
                        route.append(b)
                        if value.startswith("Flight Number: "):
                            modes.add("flight")
                            date = q["date"][j]
                            options = refs[f"Flight from {a} to {b} on {date}"]
                            number = value.split(",")[0].split(": ")[1]
                            f = next(f for f in options if f["Flight Number"] == number)
                            self.assertEqual((f["OriginCityName"], f["DestCityName"], f["FlightDate"]), (a,b,date))
                            self.assertLess(f["DepTime"], f["ArrTime"])
                            fares += people * f["Price"]
                        else:
                            mode = value.split(",")[0]
                            modes.add(mode)
                            self.assertEqual(value, refs[f"{mode.capitalize()} from {a} to {b}"])
                            fares += int(value.split("cost: ")[1]) * math.ceil(people / (5 if mode=="self-driving" else 4))
                    if j == len(plan) - 1:
                        self.assertEqual(day["accommodation"], "-")
                    else:
                        hotels = refs["Accommodations in " + route[-1]]
                        rent += next(h["price"] for h in hotels if travel.label(h) == day["accommodation"])
                    for field in ("breakfast", "lunch", "dinner", "attraction"):
                        if day[field] == "-":
                            self.assertNotEqual(value, "-")
                            continue
                        self.assertNotIn(day[field], venues)
                        venues.add(day[field])
                        name, city = day[field].rstrip(";").rsplit(", ", 1)
                        self.assertIn(city, (a, route[-1]))
                        kind = "Attractions" if field == "attraction" else "Restaurants"
                        matches = [v for v in refs[kind+" in "+city] if (v["Name"], v["City"]) == (name, city)]
                        if kind == "Restaurants":
                            self.assertEqual(len(matches), 1)
                            meals += people * matches[0]["Average Cost"]
                            cuisines.update(matches[0]["Cuisines"].split(", "))
                        else:
                            self.assertTrue(matches)
                            visited.add(city)
                self.assertEqual(route, info["route"])
                self.assertEqual(route[-1], q["org"])
                self.assertEqual(len(route), q["visiting_city_number"]+2)
                self.assertEqual(len(visited), q["visiting_city_number"])
                self.assertEqual(visited, set(route[1:-1]))
                self.assertTrue(set(q["local_constraint"]["cuisine"] or []) <= cuisines)
                self.assertNotIn(q["local_constraint"]["transportation"], {"no "+m for m in modes})
                if "self-driving" in modes:
                    self.assertEqual(len(modes), 1)
                total = fares + meals + rent
                self.assertLessEqual(total, q["budget"])
                self.assertEqual(info["estimate"], dict(transport=fares, meals=meals, lodging=rent, total=total))

    def test_search_examples_and_fallback(self):
        self.assertEqual(self.records[20]["route_search"]["route"],
                         ["St. Louis", "Orlando", "Fort Myers", "St. Louis"])
        self.assertEqual(self.records[160]["route_search"]["nights"], [1, 1, 4])
        _, q, _, refs = self.rows[20]
        baseline = self.records[20]["methods"]["D"]
        for query, data, reason in (
            (q, {}, "no_lodging"),
            (q, dict(refs, **{"Restaurants in Orlando":[]}), "no_schedule"),
            (dict(q, budget=1), refs, "budget_or_cuisine"),
            (dict(q, local_constraint=dict(q["local_constraint"], cuisine=["missing"])), refs, "budget_or_cuisine"),
            (q, {k:v for k,v in refs.items() if " to St. Louis" not in k}, "no_transport"),
        ):
            plan, info = replan(query, data, baseline)
            self.assertEqual(info["status"], reason)
            self.assertEqual(plan, baseline["plan"])

    def test_transport_boundaries(self):
        q = dict(people_number=6, local_constraint={"transportation":None})
        refs = {"Self-driving from A to B":"self-driving, from A to B, duration: 10 hours, distance: 700 km, cost: 35",
                "Taxi from A to B":"taxi, from A to B, duration: 10 hours 1 min, distance: 700 km, cost: 700"}
        def legs(driving):
            return list(connections(q, refs, "A", "B", "2022-03-12", driving))
        self.assertEqual(legs(True)[0].cost,70)
        self.assertEqual(legs(False),[])
        q["local_constraint"]["transportation"] = "no self-driving"
        self.assertEqual(legs(True),[])
        f = {"Flight Number":"F1","OriginCityName":"A","DestCityName":"B","FlightDate":"2022-03-12",
             "DepTime":"11:00","ArrTime":"14:30","Price":50}
        refs["Flight from A to B on 2022-03-12"] = [f,dict(f, FlightDate="2022-03-13"),
            dict(f, DestCityName="C"), dict(f, ArrTime="00:10"), dict(f, ArrTime="24:00")]
        self.assertEqual([l.cost for l in legs(False)], [300])
        q["local_constraint"]["transportation"] = "no flight"
        self.assertEqual(legs(False),[])

    def test_full_check_uses_new_plan(self):
        def check(q, plan):
            return {"sample_check": ["Fort Myers" in plan[-1]["current_city"], None]}
        methods = travel.experiment(self.rows[20], check, routes=True)["methods"]
        self.assertFalse(methods["D"]["final"])
        self.assertTrue(methods["E"]["final"])


class StudyTests(unittest.TestCase):
    def test_resume_only_failed_calls(self):
        import live_study
        import tempfile
        from pathlib import Path
        from contextlib import redirect_stdout
        from io import StringIO
        source = travel.ROOT / "results/live/trace.jsonl"
        rows = live_study.select_rows(True)
        def generate(row, model):
            return row[0],row[1],[],row[3]
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()), \
                patch("travel.evaluator",return_value=None), \
                patch("travel.generate",side_effect=generate) as gen, \
                patch("travel.choose",return_value=[0]) as choose:
            for _ in range(2):
                live_study.run(rows,"deepseek-v4-pro",Path(tmp),source)
            self.assertEqual(gen.call_count,22)
            self.assertEqual(choose.call_count,4)
            self.assertEqual(len((Path(tmp)/"trace.jsonl").read_text(encoding="utf8").splitlines()),27)

    def test_published_experiments(self):
        for name in ("live","pilot","paired","routes"):
            folder = travel.ROOT/"results"/name
            rows = list(map(json.loads,(folder/"trace.jsonl").read_text(encoding="utf8").splitlines()))
            summary = json.loads((folder/"summary.json").read_text(encoding="utf8"))
            self.assertEqual(travel.summarize(rows),summary.get("methods",summary))
            if name=="live":
                self.assertEqual(sum(bool(r["generation_error"]) for r in rows),22)
                self.assertEqual(sum(r["methods"][m]["calls"] for r in rows for m in "BC"),4)
