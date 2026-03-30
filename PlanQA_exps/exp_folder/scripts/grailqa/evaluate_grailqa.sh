#!/bin/bash


planqa_path="../../PlanQA"
api_key=$1

FLT_idx="1"
start_idx=$2
end_idx=$3
dataset_path="grailqa_test_ToG.json"

llm_type="gpt-3.5-turbo"
s_llm_type="gpt-3.5-turbo"
draft_num="3"
alter_num="2"

bash ${planqa_path}/scripts/evaluate.sh $api_key $FLT_idx $start_idx $end_idx $dataset_path $llm_type $s_llm_type $draft_num $alter_num

