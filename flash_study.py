"""Generate each validation plan once, then compare local lodging models offline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

import travel
from live_study import save

MODEL = "deepseek-v4-flash"


def load_key():
    if not os.getenv("DEEPSEEK_API_KEY"):
        path = travel.ROOT / ".env"
        if path.exists():
            for line in path.read_text(encoding="utf8").splitlines():
                name, _, value = line.partition("=")
                if name.strip() == "DEEPSEEK_API_KEY":
                    os.environ[name.strip()] = value.strip().strip("'\"")
    if not os.getenv("DEEPSEEK_API_KEY"):
        raise SystemExit("Set DEEPSEEK_API_KEY in .env or environment")


def generate_all(rows, folder):
    import fcntl
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".generation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _generate_locked(rows, folder)


def _generate_locked(rows, folder):
    def generate(row):
        i, q, _, _ = row
        file = folder / f"initial-{i}.json"
        if file.exists():
            item = json.loads(file.read_text(encoding="utf8"))
            if (item["model"], item["id"], item["request"]) != (MODEL, i, q):
                raise ValueError("Cache mismatch")
            return item
        item = dict(model=MODEL, id=i, request=q, plan=[], error=None)
        try:
            plan = travel.generate(row, MODEL)[2]
            if len(plan) != q["days"]:
                raise ValueError("Wrong duration")
            item["plan"] = plan
        except Exception as exc:
            item["error"] = type(exc).__name__ + str(getattr(exc, "code", ""))
        save(file, item)
        print(i, item["error"] or "OK", flush=True)
        return item

    if any(not (folder / f"initial-{r[0]}.json").exists() for r in rows):
        load_key()
    results = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for start in range(0, len(rows), 4):
            batch = list(executor.map(generate, rows[start:start + 4]))
            results.extend(batch)
            if all(r["error"] for r in batch) or any(
                    (r["error"] or "").startswith("HTTPError") for r in batch):
                raise SystemExit("Batch failed. Inspect cached error types before continuing.")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("out/flash180"))
    parser.add_argument("--limit", type=int, choices=range(1, 181), default=180, metavar="1..180")
    parser.add_argument("--direct", action="store_true", help="Bypass system proxies for DeepSeek")
    parser.add_argument("--replay", type=Path, help="Use saved JSONL plans without API calls")
    args = parser.parse_args()
    if args.direct:
        os.environ["TRAVELPLANNER_DIRECT"] = "1"
    from memory_lora import Ranker
    from memory_study import evaluate, MAIN_VARIANTS
    rows = list(travel.samples(None))[:args.limit]
    if args.replay:
        items = [json.loads(line) for line in args.replay.read_text(encoding="utf8").splitlines()][:args.limit]
        if len(items) != len(rows) or any((item["model"], item["id"], item["request"]) != (MODEL, i, q)
                                          for item, (i, q, _, _) in zip(items, rows)):
            parser.error("Replay model or requests differ")
        args.out.mkdir(parents=True, exist_ok=True)
    else:
        items = generate_all(rows, args.out)
        (args.out / "plans.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items),
                                               encoding="utf8")
    generated = [(i, q, item["plan"], refs) for (i, q, _, refs), item in zip(rows, items)]
    stats = evaluate(Ranker(travel.ROOT / "out/qwen"), args.out, MAIN_VARIANTS, False,
                     generated, travel.ROOT / "results/memory")
    report = dict(model=MODEL, n=len(rows), failed=[r["id"] for r in items if r["error"]],
                  methods=stats)
    save(args.out / "summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
