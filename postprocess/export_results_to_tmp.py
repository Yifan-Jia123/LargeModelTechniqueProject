import argparse
import json
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "..")))
from utils.runtime_patch import patch_windows_ssl_store

patch_windows_ssl_store()

from datasets import load_dataset


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set_type", type=str, default="validation")
    parser.add_argument("--model_name", type=str, default="deepseek-v4-flash")
    parser.add_argument("--mode", type=str, default="sole-planning")
    parser.add_argument("--strategy", type=str, default="self-repair")
    parser.add_argument("--output_dir", type=str, default="./")
    parser.add_argument("--tmp_dir", type=str, default="./")
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    if args.mode == "two-stage":
        suffix = ""
    elif args.mode == "sole-planning":
        suffix = f"_{args.strategy}"
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")

    if args.set_type == "train":
        query_data_list = load_dataset("osunlp/TravelPlanner", "train")["train"]
    elif args.set_type == "validation":
        query_data_list = load_dataset("osunlp/TravelPlanner", "validation")["validation"]
    elif args.set_type == "test":
        query_data_list = load_dataset("osunlp/TravelPlanner", "test")["test"]
    else:
        raise ValueError(f"Unsupported set_type: {args.set_type}")

    idx_number_list = list(range(1, len(query_data_list) + 1))
    if args.max_samples is not None:
        idx_number_list = idx_number_list[:args.max_samples]

    output_file = os.path.join(args.tmp_dir, f"{args.set_type}_{args.model_name}{suffix}_{args.mode}.txt")
    os.makedirs(args.tmp_dir, exist_ok=True)

    result_key = f"{args.model_name}_{args.strategy}_sole-planning_results"

    with open(output_file, "w", encoding="utf-8") as w:
        for idx in idx_number_list:
            plan_path = os.path.join(args.output_dir, args.set_type, f"generated_plan_{idx}.json")
            generated_plan = load_json(plan_path)
            text = generated_plan[-1].get(result_key, "")
            line = str(idx)
            if text:
                line += "\t" + "\t".join(str(text).split("\n"))
            w.write(line + "\n")


if __name__ == "__main__":
    main()
