"""Train a local Qwen lodging adapter from original dialogues and verified corrections."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, stdev

import mlx.core as mx

from lodging import inspect_plan, label, violations
from memory_data import candidates, training_examples, training_rows
from memory_lora import LR, RANK, SCALE, SEED, STEPS, Ranker
from travel import experiment, samples, summarize

OTHER_SEEDS = (7, 13, 21, 2026)
MAIN_VARIANTS = ("original", "merged", "weighted")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)


def variants(original, memory):
    clean = [x for x in original if not x["issues"]]
    return dict(original=original, merged=original + memory, clean=clean,
                clean_merged=clean + memory, weighted=original + memory * 3,
                clean_weighted=clean + memory * 3)


def cross_validate(ranker, original, datasets):
    """Split at the request level, including all its stays and corrections."""
    valid = {}
    for i, q, plan, refs in training_rows():
        for s in inspect_plan(q, plan, refs):
            if s["top"]:
                nights = s["end"] - s["start"] + 1
                valid[i, s["start"]] = [j for j, h in enumerate(s["pool"]) if not violations(q, h, nights)]
    results = {}
    for name, dataset in datasets.items():
        results[name] = {}
        for steps in (100, 200):
            ok = cheapest = 0
            for fold in range(5):
                train = [x for x in dataset if x["train_id"] % 5 != fold]
                weights, _ = ranker.fit(train, steps)
                scores = ranker.scores(weights).tolist()
                for row in original:
                    key = row["train_id"], row["start"]
                    if key[0] % 5 != fold or key not in valid:
                        continue
                    values = [scores[ranker.offsets[t]] for t in row["prompts"]]
                    idx = values.index(max(values))
                    ok += idx in valid[key]
                    cheapest += idx == valid[key][0]
            results[name][steps] = dict(available=len(valid), compliant=ok, cheapest=cheapest)
    return results


def train(ranker, out, cv, repeat):
    original, memory = training_examples()
    write_jsonl(out / "corrections.jsonl", memory)
    write_jsonl(out / "merged.jsonl", original + memory)
    datasets = variants(original, memory)
    ranker.prepare(text for row in original for text in row["prompts"])
    stats = dict(train_requests=len({r["train_id"] for r in original}), original=len(original),
                 conflicts=sum(bool(x["issues"]) for x in original), corrections=len(memory),
                 rejected=sum(len(x["rejected"]) for x in memory), seed=SEED,
                 steps=STEPS, learning_rate=LR, rank=RANK, scale=SCALE, loss_every_10_steps={})
    if cv:
        stats["cv"] = cross_validate(ranker, original, datasets)
    for name, data in datasets.items():
        weights, history = ranker.fit(data)
        mx.save_safetensors(str(out / (name + ".safetensors")), weights)
        stats["loss_every_10_steps"][name] = history
    if repeat:
        for seed in OTHER_SEEDS:
            for name in MAIN_VARIANTS:
                weights, _ = ranker.fit(datasets[name], seed=seed)
                mx.save_safetensors(str(out / f"{name}_{seed}.safetensors"), weights)
    return stats


def evaluate(ranker, out, names, repeat, rows=None, checkpoints=None):
    rows = list(samples(None)) if rows is None else rows
    checkpoints = checkpoints or out
    ranker.prepare(t for _, q, plan, refs in rows for s in inspect_plan(q, plan, refs)
                   if s["issues"] for t in candidates(q, s))
    pickers = {"base": ranker.chooser()}
    for name in names:
        pickers[name] = ranker.chooser(checkpoints / f"{name}.safetensors")
    if repeat:
        for seed in OTHER_SEEDS:
            for name in MAIN_VARIANTS:
                pickers[f"{name}_{seed}"] = ranker.chooser(checkpoints / f"{name}_{seed}.safetensors")
    records, trace = [], []
    outcomes = {name: Counter() for name in ["B", "C"] + list(pickers)}
    for row in rows:
        i, q, plan, refs = row
        record = experiment(row)
        methods = record["methods"]
        for name, picker in pickers.items():
            methods[name] = experiment(row, ranker=picker)["methods"]["F"]
        records.append(record)
        detail = dict(id=i, lodging={k: v["checks"]["lodging"][0] for k, v in methods.items()},
                      repairs=[])
        for s in inspect_plan(q, plan, refs):
            if not s["issues"] or not s["top"]:
                continue
            info = dict(city=s["city"], start=s["start"], end=s["end"], before=s["original"],
                        issues=s["issues"], choices={})
            for name, counts in outcomes.items():
                choice = methods[name]["plan"][s["start"] - 1]["accommodation"]
                hotel = next(h for h in s["pool"] if label(h) == choice)
                issues = violations(q, hotel, s["end"] - s["start"] + 1)
                counts["compliant_top1"] += not issues
                counts["cheapest_compliant"] += not issues and hotel["price"] == s["top"][0]["price"]
                info["choices"][name] = dict(hotel=choice, price=hotel["price"], issues=issues)
            detail["repairs"].append(info)
        trace.append(detail)
    write_jsonl(out / "comparison.jsonl", trace)
    summary = summarize(records)
    for name, counts in outcomes.items():
        summary[name].update(counts)
    for name in names:
        for result, before, after in (("gained", False, True), ("lost", True, False)):
            summary[name][result] = [row["id"] for row in trace
                                     if row["lodging"]["original"] == before and row["lodging"][name] == after]
    return summary


def seed_summary(summary):
    results = {}
    for name in MAIN_VARIANTS:
        runs = [summary[name]] + [summary[f"{name}_{seed}"] for seed in OTHER_SEEDS]
        results[name] = {}
        for metric in ("compliant_top1", "cheapest_compliant", "lodging"):
            values = [run[metric] for run in runs]
            results[name][metric] = dict(mean=mean(values), sample_sd=stdev(values), values=values)
    return dict(seeds=[SEED, *OTHER_SEEDS], results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, default=Path("out/qwen"))
    parser.add_argument("--out", type=Path, default=Path("out/memory"))
    parser.add_argument("--cv", action="store_true", help="Also reproduce training-set five-fold comparison")
    parser.add_argument("--repeat", action="store_true", help="Repeat core comparisons at four other seeds")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    training = train(Ranker(args.base_model), args.out, args.cv, args.repeat)
    # Evaluation only uses the checkpoint, base model and new requests.
    summary = evaluate(Ranker(args.base_model), args.out, training["loss_every_10_steps"], args.repeat)
    report = dict(training=training, validation=summary)
    if args.repeat:
        report["across_seeds"] = seed_summary(summary)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report.get("across_seeds", summary), indent=2))


if __name__ == "__main__":
    main()
