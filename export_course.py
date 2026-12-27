"""Copy only the files needed for the public course repository."""
from pathlib import Path
from shutil import copy2

root = Path(__file__).resolve().parent
files = """
README.md LICENSE .gitignore travel.py lodging.py route_search.py dashboard.py test_travel.py live_study.py replay_live.py validation_tasks.jsonl
database/validation_ref_info.jsonl postprocess/example_evaluation.jsonl
evaluation/commonsense_constraint.py evaluation/hard_constraint.py
utils/func.py tools/__init__.py tools/accommodations/apis.py tools/attractions/apis.py
tools/flights/apis.py tools/googleDistanceMatrix/apis.py tools/restaurants/apis.py
results/demo.html results/examples.jsonl results/summary.json
""".split()

files.append("results/comparison.svg")
for study in ("live", "pilot", "paired", "routes"):
    for artifact in ("demo.html", "trace.jsonl", "summary.json", "manifest.json"):
        name = f"results/{study}/{artifact}"
        if (root / name).exists():
            files.append(name)

if __name__ == "__main__":
    target = root / "out" / "TravelPlanner-Course"
    for name in files:
        dest = target / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        copy2(root / name, dest)
    print(target)


