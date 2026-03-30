import json
import statistics
import argparse
from utils import *


def compute_f1(A, B):

    A = set(A)
    B = set(B)
    

    intersection = A & B  # Elements present in both A and B
    

    precision = len(intersection) / len(A) if len(A) > 0 else 0
    recall = len(intersection) / len(B) if len(B) > 0 else 0


    if precision + recall == 0:
        return 0.0
    f1_score = 2 * (precision * recall) / (precision + recall)
    
    return f1_score



def compute_f1_EH(A, B): # EH means Exception Handling
    try:
        return compute_f1(A, B)
    except Exception as e:
        return 0.0    


def exact_match(response, answers):
    clean_result = response.strip().replace(" ","").lower()
    for answer in answers:
        clean_answer = answer.strip().replace(" ","").lower()
        if clean_result == clean_answer or clean_result in clean_answer or clean_answer in clean_result:
            return True
    return False


parser = argparse.ArgumentParser()
parser.add_argument("--reason_log_path", type=str, default='', help="Path of reasoning log file")
parser.add_argument("--dataset_path", type=str, default='', help="Path of dataset file")
parser.add_argument("--alias_path", type=str, default=None, help="Path of alias files") # 'None' means we will not use aliases
parser.add_argument("--single_parse_f1", type=bool, default=False, help="Whether to use only one parse when calculating F1-score for WebQSP")

args = parser.parse_args()


args.test_path = args.dataset_path


with open(args.reason_log_path, encoding='utf-8') as f:
    reason_logs = json.load(f)

all_data = load_and_format(args.test_path, args.alias_path)

print('\n\n\nStarting Evaluation!\n\n\n')

q_type_to_scores = {}
all_scores = []
for q_id, reason_log in enumerate(reason_logs):
    q_data = [q_data for q_data in all_data if q_data['Question'] == reason_log['Question']][0]

    true_answers = set(q_data['EvalAnswers'])
    top_1_entity = reason_log['preds']['top_1_entity']
    pred_names = reason_log['preds']['pred_answers']
    pruned_pred_names = reason_log['preds']['pruned_pred_answers']

    scores = {}

    if ('AllParseAnswers' in q_data) and (not args.single_parse_f1):
        scores['original_f1_score'] = max([compute_f1_EH(pred_names, set(answers)) for answers in q_data['AllParseAnswers']])
        scores['pruned_f1_score'] = max([compute_f1_EH(pruned_pred_names, set(answers)) for answers in q_data['AllParseAnswers']])
    else:
        scores['original_f1_score'] = compute_f1_EH(pred_names, set(q_data['Answers']))
        scores['pruned_f1_score'] = compute_f1_EH(pruned_pred_names, set(q_data['Answers']))

    try:
        if top_1_entity == '':
            scores['hit1_score'] = 0
        else:
            scores['hit1_score'] = int(exact_match(top_1_entity, true_answers)) # PoG-style Exact Match
    except Exception as e:
        scores['hit1_score'] = 0

    print(f"Data ID: {q_id}, Original F1 Score: {scores['original_f1_score']}, Pruned F1 Score: {scores['pruned_f1_score']}, Hit1 Score: {scores['hit1_score']}")
    if 'q_type' in q_data:
        q_type = q_data['q_type']
        print(f"Q Type: {q_type}")

        if q_type not in q_type_to_scores:
            q_type_to_scores[q_type] = []

        q_type_to_scores[q_type].append(scores)

    all_scores.append(scores)


print('\n\n\nMain Results\n')
metrics = ['original_f1_score', 'pruned_f1_score', 'hit1_score']
for metric in metrics:
    metric_scores = [scores[metric] for scores in all_scores]
    metric_mean = statistics.mean(metric_scores)
    print(f'Mean {metric}: {metric_mean}')


for q_type, q_type_all_scores in q_type_to_scores.items():
    print(f'\n\n\n"{q_type}" Category Results\n')
    print(f'Number of questions: {len(q_type_all_scores)}')
    for metric in metrics:
        metric_scores = [scores[metric] for scores in q_type_all_scores]
        metric_mean = statistics.mean(metric_scores)
        print(f'Mean {metric}: {metric_mean}')