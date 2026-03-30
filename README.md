# PlanQA

Welcome to the official Github repository of PlanQA, a model for Knowledge Graph Question Answering!


## Setup

Install the required libraries in `requirements.txt`. Then, run this command: `bash setup.sh`

PlanQA also requires setting up a Freebase server. Follow the instructions in this link: https://github.com/dki-lab/Freebase-Setup


## Execution

Experiments should be run in an experiment folder under `PlanQA_exps`. We provide an experiment folder under `PlanQA_exps`, `PlanQA_exps/exp_folder`. You can copy `PlanQA_exps/exp_folder` under `PlanQA_exps` to create multiple experiment folders.

The execution process consists of 4 stages: training, retrieval, reasoning, and evaluation.


First, start your Freebase server. 
Then, run the `train`, `retrieve`, `reason`, and `evaluate` script of the dataset that you wish to use. Make sure to run the scripts in this order. For reasoning, run the `reason_chatgpt`, `reason_gpt-4`, `reason_mistral`, or `reason_llama` script depending on the LLM to use (ChatGPT, GPT-4, Mistral 7B, or Llama 3).

For all scripts, the arguments are your OpenAI API key, the start index, and the end index.

For example, assume we wish to run an experiment on the CWQ dataset, where our OpenAI API key is `sk-abc`.
For training, we will use part of the training dataset, starting at index 500 and ending at index 1500. 
For inference, we will use part of the test dataset, starting at index 0 and ending at index 300. (That is, we will use 1,000 questions for training and 300 questions for inference.) 
We will use ChatGPT as the LLM for reasoning. Then, we can run our experiment using the commands below.

```
cd PlanQA_exps/exp_folder  # experiments should be run in an experiment folder under 'PlanQA_exps'

bash scripts/cwq/train_cwq.sh sk-abc 500 1500 > train.txt 2>&1

bash scripts/cwq/retrieve_cwq.sh sk-abc 0 300 > retrieve.txt 2>&1
bash scripts/cwq/reason_chatgpt_cwq.sh sk-abc 0 300 > reason.txt 2>&1
bash scripts/cwq/evaluate_cwq.sh sk-abc 0 300 > evaluate.txt 2>&1
```

We found that for all datasets, 1,000 training samples are enough for training effective models. Thus, we recommend that you use only 1,000 training samples for all datasets, as in the above example.

Each experiment folder is for running only a single experiment (a single training->retrieval->reasoning->evaluation process). 
Running multiple experiments (for example, running an experiment on the CWQ dataset and an experiment on the GrailQA dataset) using the same experiment folder can cause errors.
If you wish to run multiple experiments, copy `PlanQA_exps/exp_folder` to create multiple experiment folders under `PlanQA_exps`, and run each experiment in each experiment folder.
For instance, you could create two experiment folders `PlanQA_exps/exp_folder1` and `PlanQA_exps/exp_folder2`, and then run an experiment on the CWQ dataset in `PlanQA_exps/exp_folder1` and an experiment on the GrailQA dataset in `PlanQA_exps/exp_folder2`.
