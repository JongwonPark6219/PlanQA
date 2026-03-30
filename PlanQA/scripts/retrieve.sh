#!/bin/bash


export TOKENIZERS_PARALLELISM=false

START=$(date +%s)


# parameters: $api_key $FLT_idx $start_idx $end_idx $dataset_path $prompt_path $cache_path $plan_llm_type $exec_llm_type

planqa_path="../../PlanQA"
api_key=$1

FLT_idx=$2
start_idx=$3
end_idx=$4
code_path="${planqa_path}/code"
dataset_path="${planqa_path}/data/$5"
prompt_path=$6
cache_path="${planqa_path}/caches/$7.yaml"
plan_llm_type=$8
exec_llm_type=$9

python -u ${code_path}/planqa.py --FLT_idx $FLT_idx --start_idx $start_idx --end_idx $end_idx --llm_type $plan_llm_type --api_key $api_key --adapter_path train/plan1 --quant True --subtask plan --dataset_path $dataset_path --draft_num 1 --prompt_path $prompt_path --temperature 0.1 --cache_path $cache_path
python -u ${code_path}/planqa.py --FLT_idx $FLT_idx --start_idx $start_idx --end_idx $end_idx --llm_type $exec_llm_type --api_key $api_key --adapter_path train/exec1 --quant True --subtask exec --dataset_path $dataset_path --draft_num 1 --prompt_path $prompt_path --temperature 0.1 --cache_path $cache_path


END=$(date +%s)
DIFF=$(( END - START ))
echo "Time taken: $DIFF seconds"
