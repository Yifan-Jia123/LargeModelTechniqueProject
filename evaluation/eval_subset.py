import argparse
import json
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "..")))
from utils.runtime_patch import patch_windows_ssl_store
patch_windows_ssl_store()

from datasets import load_dataset
from tqdm import tqdm

from commonsense_constraint import evaluation as commonsense_eval
from hard_constraint import evaluation as hard_eval


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f.read().strip().splitlines() if line.strip()]


def passed_all(result):
    if result is None:
        return False
    for value, _ in result.values():
        if value is False:
            return False
    return True


def update_micro(record, result):
    if result is None:
        return
    for value, _ in result.values():
        if value is None:
            continue
        record["total"] += 1
        if value is True:
            record["pass"] += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set_type", type=str, default="validation")
    parser.add_argument("--evaluation_file_path", type=str, required=True)
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    dataset = load_dataset("osunlp/TravelPlanner", args.set_type)[args.set_type]
    plans = load_jsonl(args.evaluation_file_path)
    n = min(len(plans), len(dataset))
    if args.max_samples is not None:
        n = min(n, args.max_samples)

    delivery = 0
    commonsense_macro = 0
    hard_macro = 0
    final_pass = 0
    commonsense_micro = {"pass": 0, "total": 0}
    hard_micro = {"pass": 0, "total": 0}

    for idx in tqdm(range(n)):
        query_data = dict(dataset[idx])
        if isinstance(query_data.get("local_constraint"), str):
            query_data["local_constraint"] = eval(query_data["local_constraint"])
        plan = plans[idx]["plan"]

        if plan:
            delivery += 1
            commonsense = commonsense_eval(query_data, plan)
        else:
            commonsense = None

        update_micro(commonsense_micro, commonsense)
        commonsense_ok = passed_all(commonsense)
        if commonsense_ok:
            commonsense_macro += 1

        if commonsense and commonsense["is_not_absent"][0] and commonsense["is_valid_information_in_sandbox"][0]:
            hard = hard_eval(query_data, plan)
        else:
            hard = None

        update_micro(hard_micro, hard)
        hard_ok = passed_all(hard)
        if hard_ok:
            hard_macro += 1

        if commonsense_ok and hard_ok:
            final_pass += 1

    def rate(count, total):
        return 0.0 if total == 0 else count / total * 100

    print(f"Samples: {n}")
    print(f"Delivery Rate: {rate(delivery, n):.2f}%")
    print(f"Commonsense Constraint Micro Pass Rate: {rate(commonsense_micro['pass'], commonsense_micro['total']):.2f}%")
    print(f"Commonsense Constraint Macro Pass Rate: {rate(commonsense_macro, n):.2f}%")
    print(f"Hard Constraint Micro Pass Rate: {rate(hard_micro['pass'], hard_micro['total']):.2f}%")
    print(f"Hard Constraint Macro Pass Rate: {rate(hard_macro, n):.2f}%")
    print(f"Final Pass Rate: {rate(final_pass, n):.2f}%")


if __name__ == "__main__":
    main()
