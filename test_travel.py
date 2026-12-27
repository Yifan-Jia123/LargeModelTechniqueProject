import json
import unittest
from unittest.mock import patch
import travel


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
        for name in ("live","pilot","paired"):
            folder = travel.ROOT/"results"/name
            rows = list(map(json.loads,(folder/"trace.jsonl").read_text(encoding="utf8").splitlines()))
            summary = json.loads((folder/"summary.json").read_text(encoding="utf8"))
            self.assertEqual(travel.summarize(rows),summary.get("methods",summary))
            if name=="live":
                self.assertEqual(sum(bool(r["generation_error"]) for r in rows),22)
                self.assertEqual(sum(r["methods"][m]["calls"] for r in rows for m in "BC"),4)
