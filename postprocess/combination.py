from tqdm import tqdm
import json
import argparse
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "..")))
from utils.runtime_patch import patch_windows_ssl_store
patch_windows_ssl_store()
from datasets import load_dataset


if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--set_type", type=str, default="validation")
    parser.add_argument("--model_name", type=str, default="gpt-3.5-turbo-1106")
    parser.add_argument("--mode", type=str, default="two-stage")
    parser.add_argument("--strategy", type=str, default="direct")
    parser.add_argument("--output_dir", type=str, default="./")
    parser.add_argument("--submission_file_dir", type=str, default="./")
    parser.add_argument("--max_samples", type=int, default=None)

    args = parser.parse_args()

    if args.mode == 'two-stage':
        suffix = ''
    elif args.mode == 'sole-planning':
        suffix = f'_{args.strategy}'

    if args.set_type == 'train':
        query_data_list  = load_dataset('osunlp/TravelPlanner','train')['train']
    elif args.set_type == 'validation':
        query_data_list  = load_dataset('osunlp/TravelPlanner','validation')['validation']
    elif args.set_type == 'test':
        query_data_list  = load_dataset('osunlp/TravelPlanner','test')['test']

    idx_number_list = [i for i in range(1,len(query_data_list)+1)]
    if args.max_samples is not None:
        idx_number_list = idx_number_list[:args.max_samples]

    submission_list = []

    for idx in tqdm(idx_number_list):
        generated_plan = json.load(open(f'{args.output_dir}/{args.set_type}/generated_plan_{idx}.json', encoding='utf-8'))
        plan = generated_plan[-1][f'{args.model_name}{suffix}_{args.mode}_parsed_results']
        submission_list.append({"idx":idx,"query":query_data_list[idx-1]['query'],"plan":plan})
    
    with open(f'{args.submission_file_dir}/{args.set_type}_{args.model_name}{suffix}_{args.mode}_submission.jsonl','w',encoding='utf-8') as w:
        for unit in submission_list:
            output = json.dumps(unit)
            w.write(output + "\n")
        w.close()
