import argparse
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "..")))
from utils.runtime_patch import patch_windows_ssl_store
patch_windows_ssl_store()
from datasets import load_dataset
from tqdm import tqdm
import json


def parse_plan_json(text):
    payload = text.split('\t', 1)[1] if '\t' in text else text
    if '```json' in payload:
        payload = payload.split('```json', 1)[1].split('```', 1)[0]
    elif '```' in payload:
        payload = payload.split('```', 1)[1].split('```', 1)[0]
    else:
        start = payload.find('[')
        end = payload.rfind(']')
        if start != -1 and end != -1 and end > start:
            payload = payload[start:end + 1]

    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return eval(payload)


if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--set_type", type=str, default="validation")
    parser.add_argument("--model_name", type=str, default="gpt-3.5-turbo-1106")
    parser.add_argument("--mode", type=str, default="two-stage")
    parser.add_argument("--strategy", type=str, default="direct")
    parser.add_argument("--output_dir", type=str, default="./")
    parser.add_argument("--tmp_dir", type=str, default="./")
    parser.add_argument("--max_samples", type=int, default=None)

    args = parser.parse_args()

    if args.mode == 'two-stage':
        suffix = ''
    elif args.mode == 'sole-planning':
        suffix = f'_{args.strategy}'


    results = open(
        f'{args.tmp_dir}/{args.set_type}_{args.model_name}{suffix}_{args.mode}.txt',
        'r',
        encoding='utf-8',
    ).read().strip().split('\n')
    
    if args.set_type == 'train':
        query_data_list  = load_dataset('osunlp/TravelPlanner','train')['train']
    elif args.set_type == 'validation':
        query_data_list  = load_dataset('osunlp/TravelPlanner','validation')['validation']
    elif args.set_type == 'test':
        query_data_list  = load_dataset('osunlp/TravelPlanner','test')['test']

    idx_number_list = [i for i in range(1,len(query_data_list)+1)]
    if args.max_samples is not None:
        idx_number_list = idx_number_list[:args.max_samples]
    for idx in tqdm(idx_number_list[:]):
        generated_plan = json.load(open(f'{args.output_dir}/{args.set_type}/generated_plan_{idx}.json', encoding='utf-8'))
        if generated_plan[-1][f'{args.model_name}{suffix}_{args.mode}_results'] not in ["","Max Token Length Exceeded."] :
            try:
                if args.mode == 'two-stage':
                    generated_plan[-1][f'{args.model_name}{suffix}_{args.mode}_parsed_results'] = parse_plan_json(results[idx-1])
                else:
                    generated_plan[-1][f'{args.model_name}{suffix}_{args.mode}_parsed_results'] = parse_plan_json(results[idx-1])
            except:
                print(f"{idx}:\n{results[idx-1]}\n This is an illegal json format. Please modify it manualy when this occurs.")
                break
        else:
            if args.mode == 'two-stage':
                generated_plan[-1][f'{args.model_name}{suffix}_{args.mode}_parsed_results'] = None
            else:
                generated_plan[-1][f'{args.model_name}{suffix}_{args.mode}_parsed_results'] = None
  
        with open(f'{args.output_dir}/{args.set_type}/generated_plan_{idx}.json','w',encoding='utf-8') as f:
            json.dump(generated_plan, f, ensure_ascii=False)
