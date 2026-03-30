#!/bin/bash


planqa_path="../../PlanQA"
api_key=$1

FLT_idx="1"
start_idx=$2
end_idx=$3
dataset_path="grailqa_test_ToG.json"
prompt_path="grailqa_inf-short"
cache_path="Cache_None"

plan_llm_type="llama"
exec_llm_type="llama"


bash ${planqa_path}/scripts/retrieve.sh $api_key $FLT_idx $start_idx $end_idx $dataset_path $prompt_path $cache_path $plan_llm_type $exec_llm_type

