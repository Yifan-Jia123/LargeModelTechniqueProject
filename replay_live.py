"""Re-evaluate rule-based repairs on the exact initial plans from a live run."""
import json
from pathlib import Path
import sys
import travel
import dashboard


def replay(source, dest):
    rows = list(map(json.loads, source.read_text(encoding="utf8").splitlines()))
    initial = {r["id"]: r for r in rows if not r["generation_error"]}
    selected = [(i,q,initial[i]["methods"]["A"]["plan"],refs)
                for i,q,_,refs in travel.samples(None) if i in initial]
    if not selected:
        raise ValueError("No successful generations")
    check = travel.evaluator(selected)
    records = []
    for row in selected:
        record = travel.experiment(row, check)
        assert record["methods"]["A"] == initial[row[0]]["methods"]["A"]
        records.append(record)
    dest.mkdir(parents=True,exist_ok=True)
    trace = dest / "trace.jsonl"
    trace.write_text("".join(json.dumps(r)+"\n" for r in records),encoding="utf8")
    (dest/"summary.json").write_text(json.dumps(travel.summarize(records),indent=2),encoding="utf8")
    dashboard.build(trace)


if __name__ == "__main__":
    replay(Path(sys.argv[1]), Path(sys.argv[2]))
