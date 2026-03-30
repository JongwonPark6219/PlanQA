import json
import os


def read_jsonl(filename):
    with open(filename, encoding='utf-8') as f:
        all_lines = f.readlines()
        all_data = [json.loads(line) for line in all_lines]
        return all_data


def load_and_format(test_path, alias_path=None):
    # new data loading and preprocessing code
    if test_path.endswith('jsonl'):
        loaded_data = read_jsonl(test_path)
    elif test_path.endswith('json'):
        with open(test_path, encoding='utf-8') as f:
            loaded_data = json.load(f)

    
    # preprocess data differently depending on the dataset
    dataset_names = ['webqsp', 'cwq', 'grailqa', 'graphqa']
    dataset_name = [name for name in dataset_names if (name in test_path.lower())][0]

    aname_dict = {}
    alias_dict = {}
    add_ans_alias_dict = {}

    if dataset_name == 'webqsp':
        if alias_path is not None:
            with open(os.path.join(alias_path, 'WQSP_aliase_data.json'), encoding='utf-8') as f:
                alias_dict = json.load(f)

        all_data = []
        for q_data in loaded_data['Questions']:
            parse = q_data['Parses'][0]
            formatted_data = {}
            formatted_data['Question'] = q_data['RawQuestion']
            formatted_data['TopicEntityIDs'] = [parse['TopicEntityMid']]
            formatted_data['TopicEntityNames'] = [parse['TopicEntityName']]
            formatted_data['Answers'] = [(answer['AnswerArgument'] if (answer['EntityName'] is None) else answer['EntityName']) for answer in parse['Answers']]
            formatted_data['AnswerIDs'] = [answer['AnswerArgument'] for answer in parse['Answers']]

            for const in parse['Constraints']:
                if const['ArgumentType'] == 'Entity':
                    formatted_data['TopicEntityIDs'].append(const['Argument'])
                    formatted_data['TopicEntityNames'].append(const['EntityName'])


            eval_answers = [] # Answers for eval
            parses = q_data["Parses"]
            for parse in parses:
                for answer in parse['Answers']:
                    if answer['EntityName'] == None:
                        eval_answers.append(answer['AnswerArgument'])
                    else:
                        eval_answers.append(answer['EntityName'])

            alias_list = []
            for x in eval_answers:
                if x in alias_dict.keys():
                    alias_list += alias_dict[x]
            
            formatted_data['EvalAnswers'] = list(set(eval_answers)|set(alias_list))


            all_parse_answers = []
            all_parse_answer_ids = []
            for parse in parses:
                parse_answers = [(answer['AnswerArgument'] if (answer['EntityName'] is None) else answer['EntityName']) for answer in parse['Answers']]
                parse_answer_ids = [answer['AnswerArgument'] for answer in parse['Answers']]
                all_parse_answers.append(parse_answers)
                all_parse_answer_ids.append(parse_answer_ids)

            formatted_data['AllParseAnswers'] = all_parse_answers
            formatted_data['AllParseAnswerIDs'] = all_parse_answer_ids


            all_data.append(formatted_data)

    elif dataset_name == 'cwq':
        q_type_dict = {}

        if alias_path is not None:
            with open(os.path.join(alias_path, 'cwq_aname_dict.json'), encoding='utf-8') as f:
                aname_dict = json.load(f)
            with open(os.path.join(alias_path, 'CWQ_aliase_data31158.json'), encoding='utf-8') as f:
                alias_dict = json.load(f)
            with open(os.path.join(alias_path, 'ComplexWebQuestions_test_wans.json'), encoding='utf-8') as f:
                q_all_list = json.load(f)
                for q_item in q_all_list:
                    ans_list = []
                    for ans_item in q_item['answers']:
                        if ans_item['answer']:
                            ans_list.append(ans_item['answer'])
                        else:
                            ans_list.append(ans_item['answer_id'])
                        if 'aliases' in ans_item.keys():
                            ans_list += ans_item['aliases']
                    
                    add_ans_alias_dict[q_item['question']] = ans_list
                    q_type_dict[q_item['question']] = q_item["compositionality_type"]


        all_data = []
        for q_data in loaded_data:
            formatted_data = q_data

            if q_data['Question'] in aname_dict:
                add_data = aname_dict[q_data['Question']]
            else:
                add_data = []
            if q_data['Question'] in add_ans_alias_dict:
                add_ans_alias_data = add_ans_alias_dict[q_data['Question']]
            else:
                add_ans_alias_data = []
            add_data += add_ans_alias_data

            answers = q_data["Answers"]
            for answer in answers:
                if answer not in add_data:
                    add_data.append(answer)
            
            answer_list = add_data
            alias_list = []
            for x in answer_list:
                if x in alias_dict.keys():
                    alias_list += alias_dict[x]
            
            formatted_data['EvalAnswers'] = list(set(answer_list)|set(alias_list))

            if q_data['Question'] in q_type_dict:
                formatted_data['q_type'] = q_type_dict[q_data['Question']]

            all_data.append(formatted_data)

    elif dataset_name == 'grailqa' or dataset_name == 'graphqa':

        
        all_data = []
        for q_data in loaded_data:
            # try:
            formatted_data = {}
            formatted_data['Question'] = q_data['question']

            filter_tpe_ids=True
            tpe_ids = list(q_data['topic_entity'].keys())
            if filter_tpe_ids:
                formatted_data['TopicEntityIDs'] = [tpe_id for tpe_id in tpe_ids if (tpe_id.startswith('m.') or tpe_id.startswith('g.'))]
            else:
                formatted_data['TopicEntityIDs'] = tpe_ids
            
            formatted_data['TopicEntityNames'] = [q_data['topic_entity'][id] for id in formatted_data['TopicEntityIDs']]
            formatted_data['Answers'] = [(answer['entity_name'] if ('entity_name' in answer) else answer['answer_argument']) for answer in q_data['answer']]
            formatted_data['AnswerIDs'] = [answer['answer_argument'] for answer in q_data['answer']]
            formatted_data['EvalAnswers'] = formatted_data['Answers']

            if 'level' in q_data:
                formatted_data['q_type'] = q_data['level']

            all_data.append(formatted_data)   


    return all_data


    

