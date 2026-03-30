#!/bin/bash


planqa_path="../../PlanQA"
api_key=$1

start_idx=$2
end_idx=$3
dataset_path="graphqa_train.json"
prompt_path="graphqa_FLT"
cache_path="Cache_None"

plan_epochs="3"
exec_epochs="3"


bash ${planqa_path}/scripts/train.sh $planqa_path $api_key $start_idx $end_idx $dataset_path $prompt_path $cache_path $plan_epochs $exec_epochs

