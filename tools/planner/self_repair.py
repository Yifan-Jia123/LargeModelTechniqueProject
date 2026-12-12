import argparse
import json
import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(REPO_ROOT)
from utils.runtime_patch import patch_windows_ssl_store
patch_windows_ssl_store()

from dotenv import load_dotenv
from datasets import load_dataset
import openai
from tqdm import tqdm

sys.path.append(os.path.join(REPO_ROOT, "evaluation"))
import commonsense_constraint
import hard_constraint


load_dotenv(os.path.join(REPO_ROOT, ".env"))


REPAIR_SYSTEM_PROMPT = """You are a precise travel planning repair assistant.
You revise invalid TravelPlanner itineraries while preserving the required output format."""


def normalize_query_data(query_data):
    if isinstance(query_data, str):
        query_data = eval(query_data)
    if isinstance(query_data.get("local_constraint"), str):
        query_data["local_constraint"] = eval(query_data["local_constraint"])
    return query_data


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def collect_feedback(query_data, plan):
    if not plan:
        return ["The plan is empty or could not be parsed."]

    feedback = []
    commonsense = commonsense_constraint.evaluation(query_data, plan)
    for key, result in commonsense.items():
        passed, message = result
        if passed is False:
            feedback.append(f"Commonsense/{key}: {message or 'failed'}")

    hard = None
    if commonsense["is_not_absent"][0] and commonsense["is_valid_information_in_sandbox"][0]:
        hard = hard_constraint.evaluation(query_data, plan)
        for key, result in hard.items():
            passed, message = result
            if passed is False:
                if key == "valid_cost":
                    cost = hard_constraint.get_total_cost(query_data, plan)
                    message = f"The total cost {cost} exceeds the budget {query_data['budget']}."
                feedback.append(f"Hard/{key}: {message or 'failed'}")
    else:
        feedback.append("Hard constraints were not evaluated because commonsense checks failed.")

    return feedback


def build_repair_prompt(query_data, reference_information, original_plan, parsed_plan, feedback):
    feedback_text = "\n".join(f"- {item}" for item in feedback)
    parsed_plan_text = json.dumps(parsed_plan, ensure_ascii=False, indent=2)
    return f"""Repair the following TravelPlanner itinerary.

Requirements:
- Use only entities and transportation options from the given reference information.
- Fix the listed constraint violations with minimal edits.
- Keep the same required format exactly:
Day 1:
Current City: ...
Transportation: ...
Breakfast: ...
Attraction: ...
Lunch: ...
Dinner: ...
Accommodation: ...
- Use '-' only when the field is not needed.
- Do not add explanations, markdown headings, or JSON.
- Return only the final repaired travel plan.

Query:
{query_data['query']}

Reference information:
{reference_information}

Original natural-language plan:
{original_plan}

Parsed plan:
{parsed_plan_text}

Constraint feedback:
{feedback_text}

Repaired Travel Plan:
"""


def call_deepseek(model_name, prompt, temperature=0):
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY is required. Please set it in .env or the environment.")

    openai.api_key = api_key
    openai.api_base = os.environ.get("DEEPSEEK_API_BASE", "https://api.deepseek.com")

    for attempt in range(3):
        try:
            response = openai.ChatCompletion.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": REPAIR_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=4096,
                thinking={"type": "disabled"},
            )
            content = response["choices"][0]["message"].get("content", "")
            if content:
                return content.strip()
        except Exception as exc:
            if attempt == 2:
                raise exc
            time.sleep(5)
    return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set_type", type=str, default="validation")
    parser.add_argument("--model_name", type=str, default="deepseek-v4-flash")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()
    if not os.path.isabs(args.output_dir):
        args.output_dir = os.path.join(REPO_ROOT, args.output_dir)

    if args.set_type == "train":
        query_data_list = load_dataset("osunlp/TravelPlanner", "train")["train"]
    elif args.set_type == "validation":
        query_data_list = load_dataset("osunlp/TravelPlanner", "validation")["validation"]
    elif args.set_type == "test":
        query_data_list = load_dataset("osunlp/TravelPlanner", "test")["test"]
    else:
        raise ValueError(f"Unsupported set_type: {args.set_type}")

    numbers = list(range(1, len(query_data_list) + 1))
    if args.max_samples is not None:
        numbers = numbers[:args.max_samples]

    direct_key = f"{args.model_name}_direct_sole-planning_results"
    parsed_key = f"{args.model_name}_direct_sole-planning_parsed_results"
    repair_key = f"{args.model_name}_self-repair_sole-planning_results"
    feedback_key = f"{args.model_name}_self-repair_feedback"

    for number in tqdm(numbers):
        query_data = normalize_query_data(dict(query_data_list[number - 1]))
        plan_path = os.path.join(args.output_dir, args.set_type, f"generated_plan_{number}.json")
        generated_plan = load_json(plan_path)
        record = generated_plan[-1]

        original_plan = record.get(direct_key, "")
        parsed_plan = record.get(parsed_key)
        if parsed_plan is None:
            raise ValueError(f"Missing parsed Direct result for sample {number}. Run postprocess/element_extraction.py first.")

        feedback = collect_feedback(query_data, parsed_plan)
        record[feedback_key] = feedback

        if feedback:
            prompt = build_repair_prompt(
                query_data=query_data,
                reference_information=query_data["reference_information"],
                original_plan=original_plan,
                parsed_plan=parsed_plan,
                feedback=feedback,
            )
            record[repair_key] = call_deepseek(args.model_name, prompt)
        else:
            record[repair_key] = original_plan

        save_json(generated_plan, plan_path)


if __name__ == "__main__":
    main()
