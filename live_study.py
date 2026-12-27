"""Run a single pilot or a balanced 27-request online study."""
import argparse
import getpass
import json
import os
from urllib.error import HTTPError
from collections import defaultdict
from pathlib import Path

import dashboard
import travel


def select_rows(batch):
    if not batch:
        return list(travel.samples(13))
    groups = defaultdict(list)
    for row in travel.samples(None):
        i, q, _, _ = row
        group = groups[q["days"], q["level"]]
        if i != 13 and len(group) < 3:
            group.append(row)
    return [row for group in groups.values() for row in group]


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(path)


def run(rows, model, folder, resume=None):
    folder.mkdir(parents=True, exist_ok=True)
    manifest = dict(model=model, ids=[r[0] for r in rows])
    config = folder / "manifest.json"
    if config.exists() and json.loads(config.read_text(encoding="utf8")) != manifest:
        raise SystemExit("Different model or IDs. Choose a new --out directory.")
    prior = {}
    if resume:
        if resume.parent.resolve() == folder.resolve():
            raise SystemExit("Use a separate output directory to preserve original records.")
        prior = {r["id"]:r for r in map(json.loads,resume.read_text(encoding="utf8").splitlines())}
        if list(prior) != manifest["ids"] or any(r["model"] != model for r in prior.values()):
            raise SystemExit("Source model or sample IDs differ.")
    save(config, manifest)
    generated = []
    errors = {}
    for row in rows:
        i, q, _, refs = row
        path = folder / f"initial-{i}.json"
        if i in prior and not prior[i]["generation_error"] and not path.exists():
            save(path, dict(plan=prior[i]["methods"]["A"]["plan"], error=None))
        if not path.exists():
            print(f"Generating #{i}", flush=True)
            try:
                plan = travel.generate(row, model)[2]
                if len(plan) != q["days"]:
                    raise ValueError("wrong days")
                save(path, dict(plan=plan, error=None))
            except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
                error = type(exc).__name__ + str(getattr(exc, "code", ""))
                if not generated or isinstance(exc, OSError):
                    raise SystemExit(f"Stopped at #{i}: {error}. Check connection, quota and model response. {str(exc)[:180]}")
                save(path, dict(plan=[], error=error))
        cached = json.loads(path.read_text(encoding="utf8"))
        generated.append((i, q, cached["plan"], refs))
        errors[i] = cached["error"]
    check = travel.evaluator(generated)
    records = []
    for row in generated:
        i = row[0]
        path = folder / f"result-{i}.json"
        pending = folder / f"pending-{i}.json"
        if not path.exists():
            print(f"Evaluating #{i}", flush=True)
            prev = prior.get(i, {})
            if pending.exists():
                prev = json.loads(pending.read_text(encoding="utf8"))
            old = prev.get("methods") if not prev.get("generation_error") else None
            if old and old["A"]["plan"] != row[2]:
                raise SystemExit("Cached plan differs from source. Use a fresh output directory.")
            record = travel.experiment(row, check, model, previous=old)
            record.update(generation_calls=1, generation_error=errors[i])
            if any(record["methods"][m]["checks"]["lodging"][1] in
                   ("SSLError","URLError","TimeoutError","HTTPError") for m in "BC"):
                save(pending, record)
                raise SystemExit(f"Repair connection failed on #{i}. Rerun to resume.")
            save(path, record)
        records.append(json.loads(path.read_text(encoding="utf8")))
    trace = folder / "trace.jsonl"
    trace.write_text("".join(json.dumps(r)+"\n" for r in records), encoding="utf8")
    stats = travel.summarize(records)
    summary = dict(methods=stats, generation_errors=sum(bool(e) for e in errors.values()),
                   recorded_calls=len(rows)+stats["B"]["calls"]+stats["C"]["calls"])
    save(folder / "summary.json", summary)
    dashboard.build(trace)
    print(json.dumps(summary, indent=2))
    print(folder.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", action="store_true")
    parser.add_argument("--direct", action="store_true", help="Connect to DeepSeek without the system proxy")
    parser.add_argument("--check-network", action="store_true", help="Test HTTPS without a key or inference")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--resume-from", type=Path, help="Original trace.jsonl to reuse successful requests")
    args = parser.parse_args()
    if args.direct:
        os.environ["TRAVELPLANNER_DIRECT"] = "1"
    if args.check_network:
        try:
            with travel.open_deepseek("https://api.deepseek.com/models", timeout=12) as response:
                print("HTTPS OK", response.status)
        except HTTPError as exc:
            if exc.code != 401:
                raise SystemExit(str(exc))
            print("HTTPS OK (401 expected without a key)")
        except OSError as exc:
            raise SystemExit(f"HTTPS failed: {exc}")
        raise SystemExit(0)
    if not (travel.ROOT / "database/flights/clean_Flights_2022.csv").is_file():
        parser.error("Install the full database first")
    import pandas, tqdm, requests
    model = args.model or input("DeepSeek model ID: ").strip()
    if not model:
        parser.error("Model required")
    if not os.getenv("DEEPSEEK_API_KEY"):
        os.environ["DEEPSEEK_API_KEY"] = getpass.getpass("DeepSeek API key (hidden): ").strip()
    if not os.environ["DEEPSEEK_API_KEY"]:
        parser.error("Key required")
    dest = args.out or Path("out/live27" if args.batch else "out/pilot")
    run(select_rows(args.batch), model, dest, args.resume_from)
