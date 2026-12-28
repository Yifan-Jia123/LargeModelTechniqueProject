"""The data and published results can be verified without downloading Qwen."""
import importlib.util
import json
from statistics import mean
import unittest
from unittest.mock import Mock

import dashboard
from lodging import inspect_plan, label, violations
from memory_data import candidates, training_examples, training_rows
from travel import ROOT, experiment, samples, summarize


RESULTS = ROOT / "results/memory"


def read_lines(filename):
    return list(map(json.loads, (RESULTS / filename).read_text(encoding="utf8").splitlines()))


class MemoryTests(unittest.TestCase):
    def test_unseen_inputs(self):
        training, _ = training_examples()
        seen_prompts = {t for row in training for t in row["prompts"]}
        seen_cities = {row["city"] for row in training}
        new_inputs, new_cities = [], []
        for (_, q, plan, refs), record in zip(samples(None), read_lines("comparison.jsonl")):
            stays = {s["start"]: s for s in inspect_plan(q, plan, refs)}
            for repair in record["repairs"]:
                stay = stays[repair["start"]]
                if seen_prompts.isdisjoint(candidates(q, stay)):
                    new_inputs.append(repair)
                if stay["city"] not in seen_cities:
                    new_cities.append(repair)
        for rows, expected in [(new_inputs, (90, 70, 75, 78)), (new_cities, (51, 41, 44, 46))]:
            counts = [sum(not r["choices"][k]["issues"] for r in rows)
                      for k in ("original", "merged", "weighted")]
            self.assertEqual((len(rows), *counts), expected)

    def test_training_and_corrections(self):
        original, corrections = training_examples()
        self.assertEqual((len(original), len(corrections)), (91, 62))
        self.assertEqual(original + corrections, read_lines("merged.jsonl"))
        self.assertEqual(len({(r["train_id"], r["start"]) for r in corrections}), len(corrections))
        self.assertTrue({q["query"] for _, q, _, _ in training_rows()}.isdisjoint(
            q["query"] for _, q, _, _ in samples(None)))
        stays = {(i, s["start"]): (q, s) for i, q, p, refs in training_rows()
                 for s in inspect_plan(q, p, refs)}
        for r in original + corrections:
            q, s = stays[r["train_id"], r["start"]]
            self.assertEqual(len(r["prompts"]), len(s["pool"]))
            self.assertEqual(r["options"], list(map(label, s["pool"])))
            if r["source"] == "original":
                self.assertEqual(r["options"][r["target"]], s["original"])
                continue
            nights = r["end"] - r["start"] + 1
            self.assertEqual(r["options"][r["target"]], label(s["top"][0]))
            self.assertFalse(violations(q, s["pool"][r["target"]], nights))
            self.assertTrue(r["rejected"])
            for rejected in r["rejected"]:
                self.assertTrue(rejected["issues"])
                self.assertEqual(rejected["issues"], violations(q, s["pool"][rejected["index"]], nights))

    def test_learned_method_sees_unfiltered_pool(self):
        row = next(samples(13))
        picker = Mock(return_value=[0])
        rec = experiment(row, routes=True, ranker=picker)
        methods = rec["methods"]
        self.assertEqual({k: methods[k] for k in "ABCDE"}, experiment(row, routes=True)["methods"])
        self.assertEqual(methods["F"], methods["B"])
        self.assertNotEqual(methods["F"]["plan"], methods["C"]["plan"])
        _, q, plan, refs = row
        self.assertEqual(picker.call_args.args[1][0]["options"], inspect_plan(q, plan, refs)[0]["pool"])
        self.assertIn("Qwen", dashboard.render(rec))
        self.assertIsNone(methods["F"]["final"])
        picker.reset_mock()
        self.assertEqual(experiment((13, q, plan, {}), ranker=picker)["methods"]["F"]["plan"], plan)
        picker.assert_not_called()
        with self.assertRaises(ValueError):
            experiment(row, ranker=lambda *args: [999])

    def test_published_metrics(self):
        report = json.loads((RESULTS / "summary.json").read_text(encoding="utf8"))
        records = read_lines("comparison.jsonl")
        self.assertEqual([r["id"] for r in records], list(range(1, 181)))
        repairs = [s for r in records for s in r["repairs"]]
        self.assertEqual(len(repairs), 100)
        for name, totals in report["validation"].items():
            self.assertEqual(totals["lodging"], sum(r["lodging"][name] for r in records))
            if "compliant_top1" in totals:
                choices = [s["choices"][name] for s in repairs]
                self.assertEqual(totals["compliant_top1"], sum(not h["issues"] for h in choices))
                self.assertEqual(totals["cheapest_compliant"], sum(
                    not h["issues"] and h["price"] == s["choices"]["C"]["price"]
                    for h, s in zip(choices, repairs)))
        repeat = report["across_seeds"]
        for name, metrics in repeat["results"].items():
            for metric, result in metrics.items():
                values = [report["validation"][name if seed == 42 else f"{name}_{seed}"][metric]
                          for seed in repeat["seeds"]]
                self.assertEqual(result["values"], values)
                self.assertEqual(result["mean"], mean(values))

    @unittest.skipUnless(importlib.util.find_spec("mlx_lm") and (ROOT / "out/qwen/model.safetensors").exists(),
                         "Needs optional MLX and local Qwen")
    def test_checkpoint_replay(self):
        from memory_lora import Ranker
        ranker = Ranker(ROOT / "out/qwen")
        picker = ranker.chooser(RESULTS / "weighted.safetensors")
        records = []
        for row, saved in zip(samples(None), read_lines("comparison.jsonl")):
            rec = experiment(row, ranker=picker)
            records.append(rec)
            f = rec["methods"]["F"]
            self.assertEqual(f["checks"]["lodging"][0], saved["lodging"]["weighted"], row[0])
            for s in saved["repairs"]:
                self.assertEqual(f["plan"][s["start"] - 1]["accommodation"],
                                 s["choices"]["weighted"]["hotel"], row[0])
        stats = summarize(records)["F"]
        self.assertEqual((stats["fixed"], stats["lodging"]), (88, 51))

        # A fresh adapter on a tiny training subset must move
        # away from the initial zero update and reduce the supervised loss.
        original, corrections = training_examples()
        weights, history = ranker.fit(original[:5] + corrections[:5], steps=10)
        self.assertLess(history[-1], history[0])
        self.assertGreater(abs(weights["a"] @ weights["b"]).max().item(), 0)
