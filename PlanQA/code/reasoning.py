from openai import OpenAI
import openai 
import json
import traceback
import argparse
import os
from collections import Counter
from setproctitle import setproctitle
import time
import statistics
from functools import reduce

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, PeftModel
import ast

from execute import run_llm
from execute_sparql import id_to_name
from utils import *


comparison_types = ['Less Than', 'Less Than Or Equal', 'Greater Than', 'Greater Than Or Equal', 'Equal To']
min_max_types = ['Minimum Subset', 'Maximum Subset']
min_max_comp_types = min_max_types + comparison_types


def exact_match(response, answers):
    clean_result = response.strip().replace(" ","").lower()
    for answer in answers:
        clean_answer = answer.strip().replace(" ","").lower()
        if clean_result == clean_answer or clean_result in clean_answer or clean_answer in clean_result:
            return True
    return False


def read_jsonl(filename):
    with open(filename, encoding='utf-8') as f:
        all_lines = f.readlines()
        all_data = [json.loads(line) for line in all_lines]
        return all_data


def id_to_name_with_cache(id, cache):
    if id not in cache:
        cache[id] = id_to_name(id)
    return cache[id]


def verbalize_fact(fact):
    if fact['type'] == 'triple':
        verbalized_fact = f"({', '.join([fact['head']] + fact['rel_path'] + [fact['output']])})"
    elif fact['type'] == 'intersection':
        verbalized_fact = f"Intersection of set {fact['input_sets'][0]} and set {fact['input_sets'][1]} is {fact['output']}."
    elif fact['type'] == 'set-count':

        verbalized_fact = f"The number of elements of {fact['input_set']} is {fact['output']}"
    
    elif fact['type'] in comparison_types:
        comparison_exp = fact['type'].lower()


        comp_value = fact['comp_value'].split()[0]
        verbalized_fact = f"The set of elements of {fact['head']} whose {fact['rel_path']} value is {comparison_exp} {comp_value} is {fact['output']}."

    elif fact['type'] in min_max_types:
        min_max_exp = fact['type'].split()[0].lower()
        verbalized_fact = f"The set of elements of {fact['head']} with the {min_max_exp} {fact['rel_path']} value is {fact['output']}."

    return verbalized_fact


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





set_select_no_none_answer = True
if set_select_no_none_answer:
    few_shot_prompt_path = '../../PlanQA/prompts/reasoning/reasoning_no_none_answer.txt'
else:
    few_shot_prompt_path = '../../PlanQA/prompts/reasoning/reasoning.txt'

zero_shot_prompt_path = '../../PlanQA/prompts/reasoning/reasoning_zero-shot.txt'
with open(few_shot_prompt_path, encoding='utf-8') as f:
    few_shot_prompt_template = f.read()
with open(zero_shot_prompt_path, encoding='utf-8') as f:
    zero_shot_prompt_template = f.read()


def write_reasoning_prompt(test_data, all_sets_dict, all_facts, id_to_name_cache, args): # write few shot prompt
    candidates = list(all_sets_dict.keys())
    
    if args.few_shot:
        prompt = few_shot_prompt_template
    else:
        prompt = zero_shot_prompt_template
    prompt += f"Given Question: {test_data['Question']}\n\nRetrieved Facts:\n\n"
    prompt += '\n'.join([f'F{fact_idx}: {verbalize_fact(fact)}' for fact_idx, fact in enumerate(all_facts)]) + '\n\n'
    prompt += f"Candidate Set Names: {', '.join(candidates)}\n\n"

    show_set_contents = True
    max_elem_num = 5
    if show_set_contents:
        for cand in candidates:

            cand_names = {id_to_name_with_cache(ent, id_to_name_cache) for ent in list(all_sets_dict[cand])[:max_elem_num]}
            cand_names = {name for name in cand_names if name is not None}
            cand_names = set(list(cand_names)[:max_elem_num]) # limit the number of elements in the set to avoid very long prompts

            if len(cand_names) == 1 and list(cand_names)[0].isdigit(): # special handling for set-count
                cand_names = list(cand_names)[0]

            prompt += f'{cand}: {cand_names}\n'

    prompt += '\nResponse:\n'
    return prompt, candidates + ['None']


def main(args):
    pid = os.getpid()
    print(f"The process ID is: {pid}")
    setproctitle('JongwonPark_PlanQA')
        

    args.mutation_num = args.alter_num
    args.ILT_idx = args.FLT_idx
    args.test_path = args.dataset_path

    
    # new LLM setup code
    print(f'Using LLM: {args.llm_type}')
    if args.llm_type == 'llama':
        model_path = 'meta-llama/Meta-Llama-3-8B-Instruct'
        tokenizer = AutoTokenizer.from_pretrained(model_path)

        if args.quant:
            bnb_config = BitsAndBytesConfig(load_in_8bit=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                quantization_config=bnb_config,
                device_map="auto"
            ).eval()
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype="auto",
                device_map="auto"
            ).eval()

        if args.adapter_path is not None:
            checkpoint_folder = [f for f in os.listdir(args.adapter_path) if os.path.isdir(os.path.join(args.adapter_path, f))][0]
            adapter_path = os.path.join(args.adapter_path, checkpoint_folder)

            model = PeftModel.from_pretrained(model, adapter_path)
            print(f'Loaded adapter from {adapter_path}')

        llm_object = {'llm_type': 'llama', 'model': model, 'tokenizer': tokenizer}


    elif args.llm_type == 'mistral':
        model_name = "mistralai/Mistral-7B-Instruct-v0.2"

        # always use quantization
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )

        tokenizer = AutoTokenizer.from_pretrained(model_name)

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto"
        )

        model.eval()

        llm_object = {'llm_type': 'mistral', 'model': model, 'tokenizer': tokenizer}



    elif 'gpt' in args.llm_type: # use gpt as llm
        client = OpenAI(api_key = args.api_key)
        llm_object = {'llm_type': args.llm_type, 'client': client}

    elif args.llm_type == 'manual': # manually respond to prompts
        llm_object = {'llm_type': 'manual'}


    use_same_llm = True # whether to use same LLM for llm_object and ent_llm_object

    if use_same_llm:
        ent_llm_object = llm_object



    if 'None' not in args.s_llm_type:
        print('S-LLM-A')
        client = OpenAI(api_key = args.api_key)
        s_llm_object = {'llm_type': args.s_llm_type, 'client': client}
    else:        
        print('S-LLM-B')        
        s_llm_object = llm_object

    all_data = load_and_format(args.test_path)
    
    start_index = args.start_idx
    end_index = len(all_data) if (args.end_idx == -1) else args.end_idx 
    print(f'Start Index: {start_index}')
    print(f'End Index: {end_index}')
    all_data = all_data[start_index: end_index]


    print(f'Size of dataset: {len(all_data)}')

    exec_log_path = f'results/infer_exec_log_{args.ILT_idx}_{start_index}_{end_index}.jsonl'
    exec_logs = read_jsonl(exec_log_path)

    id_to_name_cache_path = 'results/id_to_name_cache.json'
    try:
        with open(id_to_name_cache_path, encoding='utf-8') as f:
            id_to_name_cache = json.load(f)
    except Exception as e:
        id_to_name_cache = dict()

    reason_train_data = []

    all_cat_info = []
    all_scores = []
    all_results = []


    log_path = f'results/r_log_{args.ILT_idx}_{start_index}_{end_index}.jsonl'
    with open(log_path, 'w', encoding='utf-8') as log_file:
        for q_id, test_data in enumerate(all_data):

            print(f'Data ID: {q_id}\n\n')

            question_logs_list = [question_log for question_log in exec_logs if question_log['Question'] == test_data['Question']]
            if len(question_logs_list) == 0:
                print('No Matching Log\n\n')
                continue

            question_logs = question_logs_list[0]['Logs']



            print(f'Before: {len(question_logs)}')
            question_logs = [log for log in question_logs if (log['mutation_info'] is None or log['mutation_info']['mutation_idx'] < args.mutation_num)] 
            print(f'After: {len(question_logs)}')



            cat_info = {} # stores category info
            scores = {}



            pred_answers_list = [set(log['Pred Answers']) for log in question_logs]
            true_answers = set(test_data['Answers'])

            rel_matching_types = ['Set-Entity Relation', 'Entity-Set', 'Set-Set Relation', 'Set-Set']
            if args.use_ids:
                true_answer_ids = set(test_data['AnswerIDs'])
            else:
                true_answer_ids = None
            cot_fact_idxs = None # indices of facts that lead to the final answer (used for CoT)


            # new organize retrieved subgraph info code
            all_sets_dict = {} # dictionary mapping set names to the set
            all_facts = []
            try:
                for log_idx, log in enumerate(question_logs):
                    plan = log['Log'][0]['parsed_response']
                    fact_idxs = [] # list of indices of facts found in each step execution
                    for step_idx, step in enumerate(plan):
                        if step['output'] in log['Set Dict']:
                            output_set = set(log['Set Dict'][step['output']])
                        else: 
                            continue
                        if output_set == set():
                            continue  

                        step_type = step['type']
                        if step_type in (rel_matching_types + min_max_comp_types):
                            substeps = [substep for substep in log['Log'][1:] if (substep['step_idx'] == step_idx)] # substeps of the current step
                            rels = [substep['chosen_rel'] for substep in substeps]

                            head = step['input'][0]
                            if (step_type != 'Entity-Set'):
                                input_set = set(log['Set Dict'][head])
                                if input_set == set():
                                    continue
                                head = [k for k, v in all_sets_dict.items() if input_set == v][0]

                            if output_set not in all_sets_dict.values():
                                set_name = f'S{len(all_sets_dict)}'
                                all_sets_dict[set_name] = output_set

                            if step_type in min_max_types:
                                same_facts = [(fact_idx, fact) for fact_idx, fact in enumerate(all_facts) if (fact['type'] == step_type and fact['head'] == head and fact['rel_path'] == rels)]
                            elif step_type in comparison_types:
                                same_facts = [(fact_idx, fact) for fact_idx, fact in enumerate(all_facts) if (fact['type'] == step_type and fact['head'] == head and fact['rel_path'] == rels and fact['comp_value'] == step['comp_value'])]
                            else:
                                same_facts = [(fact_idx, fact) for fact_idx, fact in enumerate(all_facts) if (fact['type'] == 'triple' and fact['head'] == head and fact['rel_path'] == rels)] # facts are the same if their head and rel paths are the same
                            if len(same_facts) == 0:
                                output = [k for k, v in all_sets_dict.items() if output_set == v][0]
                                if step_type in min_max_types:
                                    fact = {'type': step_type, 'head': head, 'rel_path': rels, 'output': output}
                                elif step_type in comparison_types:
                                    fact = {'type': step_type, 'head': head, 'rel_path': rels, 'comp_value': step['comp_value'], 'output': output}
                                else:
                                    fact = {'type': 'triple', 'head': head, 'rel_path': rels, 'output': output}
                                all_facts.append(fact)
                                fact_idx = len(all_facts) - 1
                            else:
                                fact_idx = same_facts[0][0]

                        elif step_type == 'Intersection':
                            skip_step = False
                            input_set_names = []
                            for input_set_idx in range(2):
                                input_set = step['input'][input_set_idx]
                                input_set = set(log['Set Dict'][input_set])
                                if input_set == set():
                                    skip_step = True
                                    break

                                input_set_name = [k for k, v in all_sets_dict.items() if input_set == v][0]
                                input_set_names.append(input_set_name)

                            if skip_step:
                                continue                                

                            if output_set not in all_sets_dict.values():
                                set_name = f'S{len(all_sets_dict)}'
                                all_sets_dict[set_name] = output_set

                            same_facts = [(fact_idx, fact) for fact_idx, fact in enumerate(all_facts) if (fact['type'] == 'intersection' and fact['input_sets'] == input_set_names)] # facts are the same if their input sets are the same
                            if len(same_facts) == 0:
                                output = [k for k, v in all_sets_dict.items() if output_set == v][0]
                                fact = {'type': 'intersection', 'input_sets': input_set_names, 'output': output}
                                all_facts.append(fact)
                                fact_idx = len(all_facts) - 1
                            else:
                                fact_idx = same_facts[0][0]

                        elif step_type == 'Set-Count':
                            input_set = step['input'][0]
                            input_set = set(log['Set Dict'][input_set])
                            if input_set == set():
                                continue
                            input_set_name = [k for k, v in all_sets_dict.items() if input_set == v][0]

                            if output_set not in all_sets_dict.values():
                                set_name = f'S{len(all_sets_dict)}'
                                all_sets_dict[set_name] = output_set

                            same_facts = [(fact_idx, fact) for fact_idx, fact in enumerate(all_facts) if (fact['type'] == 'set-count' and fact['input_set'] == input_set_name)]
                            if len(same_facts) == 0:
                                output = [k for k, v in all_sets_dict.items() if output_set == v][0]
                                fact = {'type': 'set-count', 'input_set': input_set_name, 'output': output}
                                all_facts.append(fact)                            
                                fact_idx = len(all_facts) - 1
                            else:
                                fact_idx = same_facts[0][0]

                        fact_idxs.append(fact_idx)
                        if args.use_ids:
                            if output_set == true_answer_ids and cot_fact_idxs is None:
                                cot_fact_idxs = fact_idxs[:]
                        else:
                            if {id_to_name_with_cache(ent, id_to_name_cache) for ent in output_set} == true_answers and cot_fact_idxs is None:
                                cot_fact_idxs = fact_idxs[:]                            



            except Exception as e:
                print(f'Failed to organize subgraph info at Data ID {q_id}\n\n')
                tb = traceback.format_exc()
                print('Exception!')
                print(e)
                print(tb)


            print(f'CoT Fact Indices: {cot_fact_idxs}')
            print(len(all_facts))

            detailed_mode = True # whether to log more detailed info as well
            if detailed_mode: 
                
                if args.use_ids:
                    cat_info['answer_set_covered'] = any((ent_set == true_answer_ids) for ent_set in all_sets_dict.values())
                    cat_info['answer_ent_covered'] = any(len(ent_set & true_answer_ids) > 0 for ent_set in all_sets_dict.values()) # whether there is at least one answer entity in the subgraph
                else:
                    cat_info['answer_set_covered'] = any(({id_to_name_with_cache(ent, id_to_name_cache) for ent in ent_set} == true_answers) for ent_set in all_sets_dict.values())
                    cat_info['answer_ent_covered'] = any(len({id_to_name_with_cache(ent, id_to_name_cache) for ent in ent_set} & true_answers) > 0 for ent_set in all_sets_dict.values()) # whether there is at least one answer entity in the subgraph

            filtered_answers_list = [answers for answers in pred_answers_list if (answers is not None and answers != set())]
            cat_info['only_empty_sets'] = (len(filtered_answers_list) == 0)

            if len(filtered_answers_list) == 0: # if all pred answers are empty sets
                majority_answers = set()
                majority_success = False

            else:
                # Count the occurrences of each set in the list
                set_counter = Counter(map(frozenset, filtered_answers_list))

                # Find the set with the highest count
                most_common_set, set_count = set_counter.most_common(1)[0]

                # Convert frozenset back to a regular set for output
                majority_answers = set(most_common_set)
                majority_success = (true_answers == majority_answers)

            majority_top_1_entity = list(majority_answers)[0] if (len(majority_answers) > 0) else ''

            prompt, candidates = write_reasoning_prompt(test_data, all_sets_dict, all_facts, id_to_name_cache, args)

            

            if args.use_llm and not args.labeling_mode: # perform reasoning with llm
                try:
                    if True:
                        prompt, candidates = write_reasoning_prompt(test_data, all_sets_dict, all_facts, id_to_name_cache, args)

                        original_responses = []
                        facts_lines = []
                        parsed_responses = []
                        for i in range(args.draft_num):
                            response = run_llm(prompt, log_file, llm_object, print_chat=True, temperature=args.temperature)
                            response_lines = [line for line in response.split('\n') if (not line.isspace())] 
                            facts_line = response_lines[-2] # line containing reasoning facts
                            answer_line = response_lines[-1] # line containing answer
                            parsed_response = [cand for cand in candidates if cand in answer_line]
                            if len(parsed_response) > 0:
                                original_responses.append(response)
                                facts_lines.append(facts_line)
                                parsed_responses.append(parsed_response[-1]) # If response is 'B_12', then both 'B_1' and 'B_12' are in the response. However, only 'B_12' is the correct parse. Therefore, we use -1 as the index.

                        if len(parsed_responses) == 0: 
                            print('No valid response!\nUsing random selection\n')
                            parsed_responses = [list(candidates)[0]]

                        counter = Counter(parsed_responses)
                        majority_response = counter.most_common(1)[0][0]
                        pred_ids = all_sets_dict[majority_response]
                        pred_names = {id_to_name_with_cache(ent, id_to_name_cache) for ent in pred_ids}

                        # identify the facts in the reasoning process that led to the majority answer
                        facts_line = [line for idx, line in enumerate(facts_lines) if parsed_responses[idx] == majority_response][0]
                        reasoning_facts = [part.strip(',') for part in facts_line.split() if part.startswith('F')]
                        reasoning_fact_idxs = [int(fact.strip('F').strip('.')) for fact in reasoning_facts]


                        set_select_responses = parsed_responses


                except Exception as e:
                    tb = traceback.format_exc()
                    print('Exception!')
                    print(e)
                    print(tb)
                    pred_names = majority_answers

                try: # predict top-1 entity for hits@1
                    use_IK = True # whether to use inherent knowledge of LLM
                    if len(pred_names) == 0 and not use_IK:
                        top_1_entity = ''
                    elif len(pred_names) == 1 and not use_IK:
                        top_1_entity = list(pred_names)[0]
                    elif len(pred_names) == 1 and list(pred_names)[0].isdigit(): # special handling for set-count
                        top_1_entity = list(pred_names)[0]
                        pruned_pred_names = pred_names

                    else:
                        pred_names_list = list(pred_names)
                        cand_lines = '' # lines that list the candidiates
                        for cand_idx, cand in enumerate(pred_names_list):
                            cand_lines += f'{cand_idx}: {cand}\n'

                        use_index_prompt = False
                        if not use_index_prompt:
                            if len(all_facts) > 0:
                                top_1_prompt = 'You will be given a question and facts that have been retrieved from a knowledge graph.'
                                top_1_prompt += '\nAnswer the question based on the retrieved facts and your knowledge.'
                                top_1_prompt += '\n\nFirst write the reasoning process for the answer, and then write the answer.' 
                                top_1_prompt += '\nThe last line in your response should be "Answer: {answer}".'
                                top_1_prompt += '\nFor example, if the answer is "USA", the last line should be "Answer: USA".'
                                top_1_prompt += '\nAlso, if the given question is a time-sensitive question, answer the question assuming the present time is August, 2015.'
                                top_1_prompt += '\nFor example, if the question is "Who is the president of the USA?", the answer should be "Barack Obama".'

                                limit_answer = True
                                if limit_answer:
                                    top_1_prompt += '\nTry to select from the elements of the given sets when writing the answer if possible.'
                                    top_1_prompt += '\nIf none of the given sets contains the answer, answer the question based on your knowledge.'


                                set_prune_prompt = 'You will be given a question, facts that have been retrieved from a knowledge graph, and a key set.'
                                set_prune_prompt += '\nAnswer the question based on the retrieved facts and your knowledge.'
                                set_prune_prompt += '\nThe answer should be a subset of the given key set.'
                                set_prune_prompt += '\n\nFirst write the reasoning process for the answer, and then write the answer set.' 
                                set_prune_prompt += '\nThe last line in your response should be "Answer: {answer_set}".'
                                set_prune_prompt += """\nFor example, if the key set is {'USA', 'China', 'Canada', 'Russia'}, and the answer is {'USA', 'Canada'}, the last line should be "Answer: {'USA', 'Canada'}"."""
                                set_prune_prompt += '\nMake sure that the answer set is in the python set format.'
                                set_prune_prompt += '\nAlso, if the given question is a time-sensitive question, answer the question assuming the present time is August, 2015.'
                                set_prune_prompt += """\nFor example, if the question is "Who is the president of the USA?", the answer should be {'Barack Obama'}."""


                                no_none_answer_prompt_part = "\n\nMake sure to always respond with a proper answer." # part of prompt that prevents the model from predicting 'None' answers
                                
                                no_none_answer_prompt_part += "\nNever give answers such as 'None', 'Cannot be known with the given information', or 'There is no answer to the question'."
                                no_none_answer_prompt_part += "\nEven if you are not sure what the answer is, respond with an answer based on your best guess."
                                no_none_answer_prompt_part += "\nIf there is no answer that is strictly correct, respond with an answer that is roughly correct."
                                # no_none_answer_prompt_part += "\nEven if there is no answer that is strictly correct, respond with an answer that is at least roughly correct."

                                no_none_answer = True
                                if no_none_answer:
                                    top_1_prompt += no_none_answer_prompt_part
                                    set_prune_prompt += no_none_answer_prompt_part


                                given_info = f"\n\n\nGiven Question: {test_data['Question']}\n\nRetrieved Facts:\n\n"
                                given_info += '\n'.join([f'F{fact_idx}: {verbalize_fact(all_facts[fact_idx])}' for fact_idx in reasoning_fact_idxs]) + '\n\n'

                                output_sets = [all_facts[fact_idx]['output'] for fact_idx in reasoning_fact_idxs]
                                output_sets = sorted(list(set(output_sets)))

                                for output_set in output_sets:
                                    set_names = {id_to_name_with_cache(ent, id_to_name_cache) for ent in list(all_sets_dict[output_set])}
                                    set_names = {name for name in set_names if name is not None}

                                    if len(set_names) == 1 and list(set_names)[0].isdigit(): # special handling for set-count
                                        set_names = list(set_names)[0]

                                    given_info += f'{output_set}: {set_names}\n'



                                top_1_prompt += given_info
                                set_prune_prompt += given_info

                                set_prune_prompt += f'\nKey Set: {majority_response}'

                                prompts = [top_1_prompt, set_prune_prompt]
                            else:
                                top_1_prompt = 'You will be given a question.'
                                top_1_prompt += '\nAnswer the question based on your knowledge.'
                                top_1_prompt += '\n\nFirst write the reasoning process for the answer, and then write the answer.' 
                                top_1_prompt += '\nThe last line in your response should be "Answer: {answer}".'
                                top_1_prompt += '\nFor example, if the answer is "USA", the last line should be "Answer: USA".'
                                top_1_prompt += '\nAlso, if the given question is a time-sensitive question, answer the question assuming the present time is August, 2015.'
                                top_1_prompt += '\nFor example, if the question is "Who is the president of the USA?", the answer should be "Barack Obama".'

                                top_1_prompt += f"\n\n\nGiven Question: {test_data['Question']}"
                                
                                prompts = [top_1_prompt]

                            for prompt_idx, prompt in enumerate(prompts):
                                parsed_responses = []
                                for i in range(args.draft_num):
                                    try:
                                        response = run_llm(prompt, log_file, ent_llm_object, print_chat=True, temperature=args.temperature)
                                    except openai.BadRequestError as e:
                                        tb = traceback.format_exc()
                                        print('Exception!')
                                        print(e)
                                        print(tb)

                                        print('\n\nTrying again with secondary LLM\n\n')
                                        response = run_llm(prompt, log_file, s_llm_object, print_chat=True, temperature=args.temperature)

                                    parsed_response = response.split('\n')[-1]
                                    if parsed_response.startswith('Answer:'):
                                        parsed_response = parsed_response[len('Answer:'):]
                                    parsed_response = parsed_response.strip()

                                    if parsed_response.lower() == 'none' and len(pred_names) > 0: # special handling of the 'none' case
                                        parsed_response = list(pred_names)[0]

                                    if prompt_idx == 1: # if we are set pruning 
                                        try:
                                            parsed_response = ast.literal_eval(parsed_response)
                                            if isinstance(parsed_response, set):
                                                if Ellipsis in parsed_response:
                                                    print('Ellipsis Found\n\n')
                                                    parsed_response = {x for x in parsed_response if isinstance(x, str)}
                                        except Exception as e:
                                            tb = traceback.format_exc()
                                            print('Exception!')
                                            print(e)
                                            print(tb)
                                            continue # do not append to parsed_responses since parsed_response is invalid


                                    parsed_responses.append(parsed_response)

                                if len(parsed_responses) == 0: 
                                    if prompt_idx == 0:
                                        print('No valid response!\nUsing random selection\n')
                                        parsed_responses = [list(pred_names)[0]] 
                                    else:
                                        print('No valid response!\nUsing original predicted set\n')
                                        parsed_responses = [pred_names] 

                                if prompt_idx == 0: # if we are selecting top 1 entity
                                    counter = Counter(parsed_responses)
                                    top_1_entity = counter.most_common(1)[0][0]

                                    ent_select_responses = parsed_responses
                                else: # if we are set pruning 
                                    # Count the occurrences of each set in the list
                                    set_counter = Counter(map(frozenset, parsed_responses))

                                    # Find the set with the highest count
                                    most_common_set, set_count = set_counter.most_common(1)[0]

                                    # Convert frozenset back to a regular set for output
                                    pruned_pred_names = set(most_common_set)      

                                    set_prune_responses = parsed_responses

                            if len(all_facts) == 0:
                                pruned_pred_names = {top_1_entity}                      




                except Exception as e:
                    tb = traceback.format_exc()
                    print('Exception!')
                    print(e)
                    print(tb)
                    top_1_entity = list(pred_names)[0] if (len(pred_names) > 0) else ''

            else:
                # prediction is majority answers, and top 1 entity is a randomly selected entity
                pred_names = majority_answers
                pruned_pred_names = pred_names
                top_1_entity = majority_top_1_entity

            try:
                print(f'Set Select Responses: {set_select_responses}')
                print(f'Entity Select Responses: {ent_select_responses}')
                print(f'Set Prune Responses: {set_prune_responses}')
                print('\n\n\n')
            except Exception as e:
                pass

            if args.print_details:
                print(f'Pred Answers: {pred_names}')
                print(f'Pruned Pred Answers: {pruned_pred_names}')
                print(f'Top-1 Entity: {top_1_entity}')
                print(f'True Answers: {true_answers}')


            preds = {}
            preds['pred_answers'] = list(pred_names)
            preds['pruned_pred_answers'] = list(pruned_pred_names)
            preds['top_1_entity'] = top_1_entity
            preds['majority_answers'] = list(majority_answers)
            preds['majority_top_1_entity'] = majority_top_1_entity       

            cat_info['pred_success'] = (pred_names == true_answers)
            cat_info['pred_covered'] = (len(pred_names & true_answers) > 0)
            cat_info['majority_success'] = majority_success
            if args.print_details:
                print(cat_info)

            scores['f1_score'] = compute_f1(pred_names, true_answers)
            scores['pruned_f1_score'] = compute_f1(pruned_pred_names, true_answers)
            scores['hit_score'] = int(top_1_entity in true_answers)
            try:
                if top_1_entity == '':
                    scores['EM_score'] = 0
                else:
                    scores['EM_score'] = int(exact_match(top_1_entity, true_answers)) # ToG-style Exact Match
            except Exception as e:
                scores['EM_score'] = 0
            scores['majority_f1_score'] = compute_f1(majority_answers, true_answers)
            scores['majority_hit_score'] = int(majority_top_1_entity in true_answers)

            results = {} # dict for recording reasoning result info
            results['Question'] = test_data['Question']
            results['preds'] = preds
            results['cat_info'] = cat_info    
            results['scores'] = scores

            all_cat_info.append(cat_info)
            all_scores.append(scores)
            all_results.append(results)

            if args.print_details:
                print(f"Hit Score: {scores['hit_score']}")
                print(f"EM Score: {scores['EM_score']}")
                print(f"F1 Score: {scores['f1_score']}")
                print(f"Pruned F1 Score: {scores['pruned_f1_score']}")
                print('*' * 30 + '\n\n')



    if args.print_details:
        print(f'\n\n{len(all_scores)}\n\n')
    metrics = ['f1_score', 'pruned_f1_score', 'hit_score', 'EM_score', 'majority_f1_score', 'majority_hit_score']
    for metric in metrics:
        metric_scores = [scores[metric] for scores in all_scores]
        metric_mean = statistics.mean(metric_scores)
        if args.print_details:
            print(f'Mean {metric}: {metric_mean}')

    all_cat_info = [str(cat_info) for cat_info in all_cat_info]
    all_cats = sorted(list(set(all_cat_info)))




    with open(id_to_name_cache_path, 'w', encoding='utf-8') as f:
        json.dump(id_to_name_cache, f, indent=4)
      

    if args.save_result:
        result_log_path = f'results/reason_log_{args.ILT_idx}_{start_index}_{end_index}.json'
        with open(result_log_path, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=4)    


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--FLT_idx", type=int, default=0, help="Index of FLT")
    parser.add_argument("--start_idx", type=int, default=0, help="Start Index")
    parser.add_argument("--end_idx", type=int, default=-1, help="End Index")
    parser.add_argument("--llm_type", type=str, default='llama', help="Type of LLM to use")
    parser.add_argument("--s_llm_type", type=str, default='gpt-4-turbo', help="Type of Secondary LLM to use") # Secondary LLM is used for handling maximum context length errors
    parser.add_argument("--api_key", type=str, default='', help="OpenAI API key")
    parser.add_argument("--adapter_path", type=str, default=None, help="Path to load adapter from") # 'None' means we will not load adapter
    parser.add_argument("--quant", type=bool, default=False, help="Whether to use quantization") 
    parser.add_argument("--dataset_path", type=str, default='', help="Path of dataset file")
    parser.add_argument("--draft_num", type=int, default=3, help="Number of reasoning drafts for each question")
    parser.add_argument("--alter_num", type=int, default=2, help="Number of alterations per substep in the seed execution") # set this to zero if we don't want alterations
    parser.add_argument("--temperature", type=float, default=0.1, help="Temperature of LLM generation")  
    parser.add_argument("--use_llm", type=bool, default=False, help="Whether to use LLM for reasoning (instead of majority voting)")  
    parser.add_argument("--save_result", type=bool, default=False, help="Whether to save reasoning result")  
    parser.add_argument("--labeling_mode", type=bool, default=False, help="Whether to run model in labeling mode (Will run model in inference mode if value is False)")
    parser.add_argument("--few_shot", type=bool, default=False, help="Whether to use few-shot prompt")  
    parser.add_argument("--use_ids", type=bool, default=False, help="Whether to use ids")
    parser.add_argument("--print_details", type=bool, default=False, help="Whether to print detailed info")
    
    args = parser.parse_args()

    main(args)

            
