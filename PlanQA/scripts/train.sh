#!/bin/bash


export TOKENIZERS_PARALLELISM=false

START=$(date +%s)


# parameters: $planqa_path $api_key $start_idx $end_idx $dataset_path $prompt_path $cache_path $plan_epochs $exec_epochs

planqa_path=$1
api_key=$2

start_idx=$3
end_idx=$4
code_path="${planqa_path}/code"
dataset_path="${planqa_path}/data/$5"
prompt_path=$6
cache_path="${planqa_path}/caches/$7.yaml"

plan_epochs=$8
exec_epochs=$9


python -u ${code_path}/planqa.py --FLT_idx 0 --start_idx $start_idx --end_idx $end_idx --llm_type gpt-3.5-turbo --api_key $api_key --subtask plan --dataset_path $dataset_path --draft_num 1 --alter_num 2 --prompt_path $prompt_path --cache_path $cache_path
python -u ${code_path}/planqa.py --FLT_idx 0 --start_idx $start_idx --end_idx $end_idx --llm_type gpt-3.5-turbo --api_key $api_key --subtask exec --dataset_path $dataset_path --draft_num 1 --alter_num 2 --prompt_path $prompt_path --cache_path $cache_path

python -u ${code_path}/get_success_log.py --FLT_idx 0 --start_idx $start_idx --end_idx $end_idx --dataset_path ${dataset_path}
python -u ${code_path}/format_data.py --FLT_idx 0 --start_idx $start_idx --end_idx $end_idx

python -u ${code_path}/train_model.py --max_length 512 --num_epochs $plan_epochs --quant True --dataset_path results/plan_train_0_${start_idx}_${end_idx}.json --output_path train/plan1
python -u ${code_path}/train_model.py --max_length 512 --num_epochs $exec_epochs --quant True --dataset_path results/exec_train_0_${start_idx}_${end_idx}.json --output_path train/exec1





END=$(date +%s)
DIFF=$(( END - START ))
echo "Time taken: $DIFF seconds"
