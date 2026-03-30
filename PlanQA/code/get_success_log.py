import json
import argparse
from utils import *


parser = argparse.ArgumentParser()

parser.add_argument("--FLT_idx", type=int, default=0, help="Index of FLT")
parser.add_argument("--start_idx", type=int, default=0, help="Start Index")
parser.add_argument("--end_idx", type=int, default=-1, help="End Index")
parser.add_argument("--dataset_path", type=str, default='', help="Path of dataset file")
parser.add_argument("--filename_prefix", type=str, default='infer_', help="Prefix of execution log file") # '' or 'infer_'
parser.add_argument("--add_former_success_log", type=bool, default=False, help="Whether to add former success log") 

args = parser.parse_args()


args.ILT_idx = args.FLT_idx


def read_jsonl(filename):
    with open(filename, encoding='utf-8') as f:
        all_lines = f.readlines()
        all_data = [json.loads(line) for line in all_lines]
        return all_data


exec_log_path = f'results/{args.filename_prefix}exec_log_{args.ILT_idx}_{args.start_idx}_{args.end_idx}.jsonl'
exec_logs = read_jsonl(exec_log_path)

print(len(exec_logs))


new_success_logs = []
for question_logs in exec_logs:
    for attempt_log in question_logs['Logs']:
        if attempt_log['Success']:
            success_log = {'Question': question_logs['Question'], 'Log': attempt_log['Log'], 'Pred Answers': attempt_log['Pred Answers'], 'Success': attempt_log['Success']}
            new_success_logs.append(success_log)
            break

print(len(new_success_logs))


success_logs = new_success_logs

print(len(success_logs))


success_log_path = f'results/success_log_{args.ILT_idx}_{args.start_idx}_{args.end_idx}.jsonl'
with open(success_log_path, 'w', encoding='utf-8') as f:
    for log in success_logs:
        json_str = json.dumps(log)
        f.write(json_str + "\n")