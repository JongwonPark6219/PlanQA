#!/bin/bash


export TOKENIZERS_PARALLELISM=false

START=$(date +%s)


# parameters: $api_key $FLT_idx $start_idx $end_idx $dataset_path $llm_type $s_llm_type $draft_num $alter_num

planqa_path="../../PlanQA"
api_key=$1

FLT_idx=$2
start_idx=$3
end_idx=$4
code_path="${planqa_path}/code"
dataset_path="${planqa_path}/data/$5"
llm_type=$6
s_llm_type=$7
draft_num=$8
alter_num=$9



python -u ${code_path}/reasoning.py --FLT_idx $FLT_idx --start_idx $start_idx --end_idx $end_idx --llm_type $llm_type --s_llm_type $s_llm_type --api_key $api_key --quant True --dataset_path $dataset_path --draft_num $draft_num --alter_num $alter_num --use_llm True --save_result True --few_shot True




END=$(date +%s)
DIFF=$(( END - START ))
echo "Time taken: $DIFF seconds"
