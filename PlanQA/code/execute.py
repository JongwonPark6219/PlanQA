import json
from openai import OpenAI
from execute_sparql import *
import sys
import traceback

# import typing 
# import llama 

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import random
import time
import ast


comparison_types = ['Less Than', 'Less Than Or Equal', 'Greater Than', 'Greater Than Or Equal', 'Equal To']
min_max_types = ['Minimum Subset', 'Maximum Subset']
numerical_types = min_max_types + comparison_types
CHUNK_SIZE = 25

    
def write_log(log, log_file, print_log = False, flush = False):
    log_file.write(log)
    if flush:
        log_file.flush()
    if print_log:
        print(log, end='')


def run_llm(prompt, log_file, llm_object, print_chat=False, temperature=0):
    start_time = time.time()
    write_log(f'Prompt: {prompt}\n\n', log_file, print_log=print_chat) # log prompt

    if llm_object['llm_type'] == 'llama':
        # change the seed before every inference request, so that the responses are mutually independent
        # seed = random.randint(0, 2**32 - 1)
        # torch.manual_seed(seed)

        formatted_prompt = f'<|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'
        model = llm_object['model']
        tokenizer = llm_object['tokenizer']

        inputs = tokenizer(formatted_prompt, return_tensors="pt")
        input_ids = inputs['input_ids']
        attention_mask = inputs['attention_mask']

        random_seed = random.randint(0, 2**32 - 1)
        torch.manual_seed(random_seed)
        output_ids = model.generate(input_ids.to('cuda'), attention_mask=attention_mask.to('cuda'), temperature=temperature)
        response = tokenizer.decode(output_ids[0][input_ids.shape[1]:], skip_special_tokens=True)


    elif llm_object['llm_type'] == 'mistral':
        formatted_prompt = f'<s>[INST] {prompt} [/INST]'
        model = llm_object['model']
        tokenizer = llm_object['tokenizer']

        inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)

        input_length = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=10000,
                temperature=temperature,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )

        generated_tokens = outputs[0][input_length:]

        response = tokenizer.decode(generated_tokens, skip_special_tokens=True)



    # elif llm_object['llm_type'] == 'gpt': # use gpt as llm
    elif 'gpt' in llm_object['llm_type']: # use gpt as llm
        client = llm_object['client']

        response = client.chat.completions.create(
        # model="gpt-3.5-turbo",
        model=llm_object['llm_type'],
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature = temperature
        )
        response = response.choices[0].message.content    
    elif llm_object['llm_type'] == 'manual': # manually respond to prompts
        # print(f'Prompt: {prompt}\n\n')
        # response = input('Manual Response: ')
        
        print(f'Prompt: {prompt}\n\nManual Response: ', end='')
        response = sys.stdin.read() # press Ctrl+D then Enter to finish
        print('\n\n')

    write_log(f'Response: {response}\n\n', log_file, print_log=print_chat) # log response

    time_taken = time.time() - start_time
    print(f'LLM generation time: {time_taken}\n\n')

    return response




def chat_with_gpt(prompt, log_file, print_chat=False):
    write_log(f'Prompt: {prompt}\n\n', log_file, print_log=print_chat)

    try:
        res = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "user", "content": prompt}
        ]
        )
        res = res.choices[0].message.content
        write_log(f'Response: {res}\n\n', log_file, print_log=print_chat)

        return res
    except Exception as e:
        write_log(f'{e}\n\n', log_file, print_log=print_chat)
        return str(e)


def get_target(step): # get the target from a step
    action = step['action']
    if step['type'] in (min_max_types + comparison_types):
        opening_brace_idx = action.index('{')
        closing_brace_idx = action.index('}')
        target = action[opening_brace_idx + 1: closing_brace_idx]
        # if step['type'] in min_max_types:
        target += f' of elements of {step["input"][0]}'
        # else:
        #     target = f'entities whose {target} is V'
    else:
        of_idx = action.index('of') # raises a ValueError if there is no 'of'
        final_answer_idx = action.find('The final answer') # returns -1 if there is no 'The final answer'
        target = action[of_idx + 2: final_answer_idx]
        target = target.strip().strip('.')
    return target


def find_one_hop_ents(step_idx, plan_data, step, set_dict, log_file, log_list, llm_object, sparql_cache, args, mutation_info):
    """find the (relation-wise) one hop entities"""
    set_entity = (step['type'] == 'Set-Entity Relation' or step['type'] == 'Entity-Set')
    numerical = step['type'] in numerical_types
    data_type = 'entity' # type of data (grailqa literal handling) 
    if set_entity:
        # get id of topic entity
        topic_entity_names = plan_data['TopicEntityNames']
        topic_entity_ids = plan_data['TopicEntityIDs']
        topic_entity_name = step['input'][0]
        idx = topic_entity_names.index(topic_entity_name)
        input_set = {topic_entity_ids[idx]}

        # grailqa literal handling
        # when handling literals, we match relations in the opposite direction (we select from the INCOMING relations of the literal)
        # also, we assume there are no cvt relation paths
        handle_literals = True # set this to False if we do not wish to handle literals
        if handle_literals:
            data_types = ['float', 'int', 'year', 'date']
            tpe_id = topic_entity_ids[idx] 
            if not tpe_id.startswith('m.') and not tpe_id.startswith('g.'):
                data_type = [data_type for data_type in data_types if data_type in tpe_id.lower()][0]
                # get data_exp, which is the representation of the literal to be used in the SPARQL query
                # For example: 
                # "136.8"^^<http://www.w3.org/2001/XMLSchema#float>
                # "4"^^<http://www.w3.org/2001/XMLSchema#integer>
                # "2004-10-08:00"^^<http://www.w3.org/2001/XMLSchema#gYearMonth>
                id_parts = tpe_id.split("^")
                if data_type == 'float' or data_type == 'int':
                    data_exp = f'"{id_parts[0]}"^^<{id_parts[-1]}>'
                elif data_type == 'year' or data_type == 'date': 
                    data_exp = f'"{id_parts[0]}-08:00"^^<{id_parts[-1]}>'

                input_set = {data_exp}


        no_literals = ((not numerical) and (args.dataset_name != 'webqsp'))
        all_rels, one_hop_facts = get_one_hop_facts(input_set, ents_to_exclude=input_set.union(plan_data['TopicEntityIDs']), data_type=data_type, no_literals=no_literals, sparql_cache=sparql_cache, log_file=log_file)

        if (mutation_info is not None) and (mutation_info['mutation_hop_idx'] == 0):
            rels = all_rels - mutation_info['former_rels'] # exclude former_rels to ensure that the chosen relation will be different from relations chosen before
        else:
            rels = all_rels

        cur_ent_name = topic_entity_name # current entity name

        prompt_template = "The one-hop relations of the entity {topic_entity_name} are: \n{rel_lines}\nWhat is the index of the relation from {head} to {tail}? Just write the index of the relation, nothing else."
        prompt_template += " Make sure that the answer is an index from 0 to {last_idx}."
        # if step['type'] in comparison_types:
        #     rel_match_info = {'topic_entity_name':  topic_entity_name, 'head': 'a value V', 'tail': get_target(step)}
        # else:
        rel_match_info = {'topic_entity_name':  topic_entity_name, 'head': topic_entity_name, 'tail': get_target(step)}

    else:
        input_set_name = step['input'][0]
        input_set = set_dict[input_set_name]
        no_literals = ((not numerical) and (args.dataset_name != 'webqsp'))
        all_rels, one_hop_facts = get_one_hop_facts(input_set, ents_to_exclude=input_set.union(plan_data['TopicEntityIDs']), no_literals=no_literals, sparql_cache=sparql_cache, log_file=log_file)
        
        if (mutation_info is not None) and (mutation_info['mutation_hop_idx'] == 0):
            rels = all_rels - mutation_info['former_rels'] # exclude former_rels to ensure that the chosen relation will be different from relations chosen before
        else:
            rels = all_rels        
        
        cur_ent_name = input_set_name # current entity name

        prompt_template = "The one-hop relations of the elements of {input_set_name} are: \n{rel_lines}\nWhat is the index of the relation from elements of {head} to {tail}? Just write the index of the relation, nothing else."
        prompt_template += " Make sure that the answer is an index from 0 to {last_idx}."

        rel_match_info = {'input_set_name':  input_set_name, 'head': input_set_name, 'tail': get_target(step)}

    if (mutation_info is not None) and (mutation_info['mutation_hop_idx'] == 1): # copy the results from the seed execution
        idx = mutation_info['substep_idx'] - 1
        chosen_rel = mutation_info['seed_log_list'][idx]['chosen_rel']
    else:

        rel_list = list(rels)
        chosen_rel = tournament_selection(prompt_template, rel_match_info, rel_list, log_file, llm_object, args)

    one_hop_ents = one_hop_facts[chosen_rel]

    all_rel_list = list(all_rels)
    # all_rels_prompt = write_prompt(prompt_template, rel_match_info, all_rel_list)
    # chosen_idx = all_rel_list.index(chosen_rel)

    short_rel_list = all_rel_list[:CHUNK_SIZE]
    if chosen_rel not in short_rel_list:
        short_rel_list = short_rel_list[:-1] + [chosen_rel]
    random.shuffle(short_rel_list)
    
    short_prompt = write_prompt(prompt_template, rel_match_info, short_rel_list)
    chosen_idx = short_rel_list.index(chosen_rel)

    log_list.append({'type': 'relation matching', 'prompt': short_prompt, 'response': str(chosen_idx), 'chosen_rel': chosen_rel, 'step_idx': step_idx, 'hop_idx': 0})
    return input_set, cur_ent_name, chosen_rel, one_hop_ents  


def find_two_hop_ents(step_idx, plan_data, step, set_dict, input_set, cur_ent_name, chosen_rel, cvt_nodes, non_cvt_nodes, log_file, log_list, llm_object, sparql_cache, args, mutation_info):
    """find the (relation-wise) two hop CVT entities"""
    numerical = step['type'] in numerical_types
    no_literals = ((not numerical) and (args.dataset_name != 'webqsp'))
    all_rels, two_hop_facts = get_one_hop_facts(cvt_nodes, ents_to_exclude=input_set.union(plan_data['TopicEntityIDs']), no_literals=no_literals, sparql_cache=sparql_cache, log_file=log_file)

    if len(non_cvt_nodes) > 0:
        all_rels.add('') # '' means that we do not move on to the second hop

    if (mutation_info is not None) and (mutation_info['mutation_hop_idx'] == 1):
        rels = all_rels - mutation_info['former_rels'] # exclude former_rels to ensure that the chosen relation will be different from relations chosen before
    else:
        rels = all_rels

    prompt_template = "The fact ({cur_ent_name}, {chosen_rel}, CVT_node) has been found.\nThe one-hop relations of CVT_node are: \n{rel_lines}\nWhat is the index of the relation from CVT_node to {tail}? Just write the index of the relation, nothing else."
    prompt_template += " Make sure that the answer is an index from 0 to {last_idx}."

    rel_match_info = {'cur_ent_name':  cur_ent_name, 'chosen_rel': chosen_rel, 'tail': get_target(step)}

    if '' in rels: # choose to not move on to the second hop, if that is possible
        chosen_rel = ''
        two_hop_ents = non_cvt_nodes
    else:
        rel_list = list(rels)
        chosen_rel = tournament_selection(prompt_template, rel_match_info, rel_list, log_file, llm_object, args)
        two_hop_ents = two_hop_facts[chosen_rel]

    all_rel_list = list(all_rels)
    # all_rels_prompt = write_prompt(prompt_template, rel_match_info, all_rel_list)
    # chosen_idx = all_rel_list.index(chosen_rel)

    short_rel_list = all_rel_list[:CHUNK_SIZE]
    if chosen_rel not in short_rel_list:
        short_rel_list = short_rel_list[:-1] + [chosen_rel]
    random.shuffle(short_rel_list)
    
    short_prompt = write_prompt(prompt_template, rel_match_info, short_rel_list)
    chosen_idx = short_rel_list.index(chosen_rel)

    # should not include in execution training data if chosen_rel is ''.
    log_list.append({'type': 'relation matching', 'prompt': short_prompt, 'response': str(chosen_idx), 'chosen_rel': chosen_rel, 'step_idx': step_idx, 'hop_idx': 1, 'cvt_nodes': list(cvt_nodes), 'non_cvt_nodes': list(non_cvt_nodes)})
    return chosen_rel, two_hop_ents


def write_prompt(prompt_template, rel_match_info, rel_list):
    rel_lines = '' # lines that list the candidiate relations
    for rel_idx, rel in enumerate(rel_list):
        rel_lines += f'{rel_idx}: {rel}\n'

    rel_match_info['rel_lines'] = rel_lines
    rel_match_info['last_idx'] = len(rel_list) - 1
    prompt = prompt_template.format(**rel_match_info)
    return prompt


def match_relation(prompt_template, rel_match_info, rel_list, log_file, llm_object, args):
    prompt = write_prompt(prompt_template, rel_match_info, rel_list)
    res = run_llm(prompt, log_file, llm_object, temperature=args.temperature)

    chosen_idxs = [idx for idx in range(len(rel_list)) if str(idx) in res]
    if len(chosen_idxs) > 0:
        chosen_idx = chosen_idxs[-1] # Use -1 as index because the last index should be chosen. For instance, if the response is '13', then 1, 3, and 13 is all in the response, but only 13 is the correct parse.
        chosen_rel = rel_list[chosen_idx]
    else: # handle the case where the response isn't an index
        chosen_rels = [rel for rel in rel_list if rel in res]
        if len(chosen_rels) > 0:
            chosen_rel = chosen_rels[0]
        else: # if model did not output a proper response
            # chosen_rel = rel_list[0] # use random selection
            chosen_rel = None # the chosen rel becomes 'None'

    return chosen_rel


def tournament_selection(prompt_template, rel_match_info, rel_list, log_file, llm_object, args, chunk_size=-1):
    if chunk_size == -1: # -1 means we use the default chunk size
        chunk_size = CHUNK_SIZE

    # Repeat the tournament selection until only one item remains
    while len(rel_list) > 1:
        next_round_rel_list = []
        # Process each chunk of items
        for i in range(0, len(rel_list), chunk_size):
            # Get a chunk of up to 'chunk_size' items
            chunk = rel_list[i:i + chunk_size]
            # Use the select function to pick one item from this chunk
            winner = match_relation(prompt_template, rel_match_info, chunk, log_file, llm_object, args)
            if winner is not None:
                next_round_rel_list.append(winner)
        
        # Set up the winners for the next round
        rel_list = next_round_rel_list

    # The final remaining item is the tournament winner
    return rel_list[0]


def invert_rel(rel):
    if rel.startswith('Inverse_Of'):
        return rel[rel.index('(') + 1: rel.index(')')]
    else:
        return f'Inverse_Of({rel})'



def execute_step(step_idx, plan_data, step, set_dict, log_file, log_list, llm_object, sparql_cache, args, mutation_info=None):
    filter_ents = True
    rel_matching_types = ['Set-Entity Relation', 'Entity-Set', 'Set-Set Relation', 'Set-Set', 'Minimum Subset', 'Maximum Subset'] + comparison_types
    if step['type'] in rel_matching_types:
    # if step['type'] == 'Set-Entity Relation' or step['type'] == 'Entity-Set' or step['type'] == 'Set-Set Relation' or step['type'] == 'Set-Set' or step['type'] == 'Minimum Subset' or step['type'] == 'Maximum Subset':
        input_set, cur_ent_name, one_hop_rel, one_hop_ents = find_one_hop_ents(step_idx, plan_data, step, set_dict, log_file, log_list, llm_object, sparql_cache, args, mutation_info)

        # handle CVT nodes
        one_hop_id_name_dict = query_with_cache(ids_to_names, log_file, sparql_cache, one_hop_ents, args.fast)
        cvt_nodes = {ent for ent in one_hop_ents if one_hop_id_name_dict[ent] is None}
        non_cvt_nodes = set(one_hop_ents) - cvt_nodes

        if len(cvt_nodes) > 0:
            write_log('CVT node!!!\n\n', log_file)

            if len(cvt_nodes) != len(one_hop_ents):
                write_log('There are both types of nodes\n\n', log_file, print_log=True)

            two_hop_rel, two_hop_ents = find_two_hop_ents(step_idx, plan_data, step, set_dict, input_set, cur_ent_name, one_hop_rel, cvt_nodes, non_cvt_nodes, log_file, log_list, llm_object, sparql_cache, args, mutation_info)
            
            if step['type'] == 'Minimum Subset':
                return query_with_cache(get_min_max_subset, log_file, sparql_cache, set_dict[step['input'][0]], [one_hop_rel, two_hop_rel], get_max=False)
            elif step['type'] == 'Maximum Subset':
                return query_with_cache(get_min_max_subset, log_file, sparql_cache, set_dict[step['input'][0]], [one_hop_rel, two_hop_rel], get_max=True)
            elif step['type'] in comparison_types:
                return query_with_cache(get_comparison_set_new, log_file, sparql_cache, step, input_set, [one_hop_rel, two_hop_rel])
            else:
                if filter_ents:
                    two_hop_ents = two_hop_ents - input_set
                    two_hop_ents = two_hop_ents - set(plan_data['TopicEntityIDs'])
                    if args.dataset_name != 'webqsp':
                        two_hop_ents = {ent for ent in two_hop_ents if (ent.startswith('m.') or ent.startswith('g.'))}
                return two_hop_ents
        else:
            if step['type'] == 'Minimum Subset':
                return query_with_cache(get_min_max_subset, log_file, sparql_cache, set_dict[step['input'][0]], [one_hop_rel], get_max=False)
            elif step['type'] == 'Maximum Subset':
                return query_with_cache(get_min_max_subset, log_file, sparql_cache, set_dict[step['input'][0]], [one_hop_rel], get_max=True)
            elif step['type'] in comparison_types:
                return query_with_cache(get_comparison_set_new, log_file, sparql_cache, step, input_set, [one_hop_rel])
            else:
                if filter_ents:
                    one_hop_ents = one_hop_ents - input_set
                    one_hop_ents = one_hop_ents - set(plan_data['TopicEntityIDs'])
                    if args.dataset_name != 'webqsp':
                        one_hop_ents = {ent for ent in one_hop_ents if (ent.startswith('m.') or ent.startswith('g.'))}
                return one_hop_ents

    
    if step['type'] == 'Intersection':
        return set_dict[step['input'][0]] & set_dict[step['input'][1]]
    
    if step['type'] == 'Set-Count':
        return {str(len(set_dict[step['input'][0]]))}
    
    return set()


def execute_plan(q_data, plan, log_file, llm_object, sparql_cache, args, mutation_info=None):
    log_list = []
    try:
        log = f"Question: {q_data['Question']}\n\n\n"
        write_log(log, log_file, print_log=True)

        step_num = len(plan)
        set_dict = {} # dictionary of sets. New sets will be added as we execute each step.
        log_set_dict = {} # dictionary for logging set info
        for step_idx in range(step_num):
            step = plan[step_idx]
            write_log(f'Step {step_idx + 1}:\n{step}\n\n\n', log_file)

            if (mutation_info is not None) and (step_idx < mutation_info['mutation_step_idx']): # copy the results from the seed execution, instead of executing the steps again
                res = mutation_info['seed_set_dict'][step['output']]
                log_list.extend([seed_substep_log for seed_substep_log in mutation_info['seed_log_list'] if (seed_substep_log['step_idx'] == step_idx)])
            else:
                try:
                    if (mutation_info is not None) and (step_idx == mutation_info['mutation_step_idx']):
                        res = execute_step(step_idx, q_data, step, set_dict, log_file, log_list, llm_object, sparql_cache, args, mutation_info) # obtain a new set from the step
                    else:  
                        res = execute_step(step_idx, q_data, step, set_dict, log_file, log_list, llm_object, sparql_cache, args) # obtain a new set from the step
                except Exception as e:
                    tb = traceback.format_exc()
                    write_log(f"\n\nWhile executing step, encountered exception!\n{type(e)}\n{e}\n{tb}\n\n", log_file, print_log=True)     
                    write_log(f"\n\nLog List: \n{log_list}\n\n", log_file, print_log=True)  
                    res = set()               

            set_dict[step['output']] = res # add the new step to the dict
            sorted_res = sorted(list(res))

            sorted_res_id_name_dict = query_with_cache(ids_to_names, log_file, sparql_cache, sorted_res, args.fast)
            log_set_dict[step['output']] = (sorted_res, [sorted_res_id_name_dict[ent] for ent in sorted_res])

            for k in sorted(log_set_dict.keys()):
                ids = log_set_dict[k][0]
                names = log_set_dict[k][1]
                write_log(f'{k}\n{ids}\n{names}\n\n', log_file)

            write_log('\n\n', log_file, flush=True) 

            if res == set():
                write_log(f"Stopping step executions, since we got an empty set!", log_file, print_log=True)  
                break

        final_step = plan[-1]
        if final_step['output'] in set_dict:
            final_answer = set_dict[final_step['output']]
        else:
            final_answer = set()

        return final_answer, log_list, set_dict

    except Exception as e:
        tb = traceback.format_exc()
        write_log(f"\n\nException!\n{type(e)}\n{e}\n{tb}\n\n", log_file, print_log=True)
        return set(), log_list, set_dict