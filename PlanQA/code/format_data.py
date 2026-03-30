import json
import argparse
from collections import Counter


parser = argparse.ArgumentParser()

parser.add_argument("--FLT_idx", type=int, default=0, help="Index of FLT")
parser.add_argument("--start_idx", type=int, default=0, help="Start Index")
parser.add_argument("--end_idx", type=int, default=-1, help="End Index")



args = parser.parse_args()

args.add_kgc_data = False
args.dataset_name = None
args.ILT_idx = args.FLT_idx


def read_jsonl(filename):
    with open(filename, encoding='utf-8') as f:
        all_lines = f.readlines()
        all_data = [json.loads(line) for line in all_lines]
        return all_data



logs_file = f'results/success_log_{args.ILT_idx}_{args.start_idx}_{args.end_idx}.jsonl'


logs = read_jsonl(logs_file)


plan_train_data = []    
exec_train_data = []    
for log in logs:
    for qa_pair in log["Log"]: # qa_pair stands for a single question (prompt) and answer (response) pair
        formatted_pair = qa_pair
        if qa_pair['type'] == 'plan':
            plan_train_data.append(formatted_pair)
        elif qa_pair['chosen_rel'] != '':
            exec_train_data.append(formatted_pair)


plan_types = ['one-hop', 'multi-hop', 'multi-topic entity']









plan_train_data_file = f'results/plan_train_{args.ILT_idx}_{args.start_idx}_{args.end_idx}.json'
with open(plan_train_data_file, 'w', encoding='utf-8') as f:
    json.dump(plan_train_data, f, indent=4)


exec_train_data_file = f'results/exec_train_{args.ILT_idx}_{args.start_idx}_{args.end_idx}.json'
with open(exec_train_data_file, 'w', encoding='utf-8') as f:
    json.dump(exec_train_data, f, indent=4)