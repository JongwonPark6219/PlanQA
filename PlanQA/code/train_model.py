import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, BitsAndBytesConfig

from peft import LoraConfig, get_peft_model, PeftModel
from datasets import load_dataset, Dataset
import json
import argparse
import os
from setproctitle import setproctitle


parser = argparse.ArgumentParser()

parser.add_argument("--max_length", type=int, default=512, help="Max Length") 
parser.add_argument("--num_epochs", type=int, default=3, help="Number of Training Epochs") 
parser.add_argument("--adapter_path", type=str, default=None, help="Path to load adapter from") # 'None' means we will not load adapter
parser.add_argument("--quant", type=bool, default=False, help="Whether to use quantization")
parser.add_argument("--dataset_path", type=str, default=None, help="Path to load dataset from") # 'None' means we will not load dataset from file
parser.add_argument("--output_path", type=str, help="Path to save model checkpoints")


args = parser.parse_args()

args.batch_size = 1
args.num_train_data = None
args.log_path = 'train/log'

setproctitle('JongwonPark_PlanQA')
model_path = 'meta-llama/Meta-Llama-3-8B-Instruct'
tokenizer = AutoTokenizer.from_pretrained(model_path)

if args.quant:
    bnb_config = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map="auto"
    )
else:
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map="auto"
    )

if args.adapter_path is not None:
    checkpoint_folder = [f for f in os.listdir(args.adapter_path) if os.path.isdir(os.path.join(args.adapter_path, f))][0]
    adapter_path = os.path.join(args.adapter_path, checkpoint_folder)

    model = PeftModel.from_pretrained(model, adapter_path)
    print(f'Loaded adapter from {adapter_path}')

    for name, param in model.named_parameters():
        if 'lora' in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

else:

    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.1,
        bias="none"
    )


    model = get_peft_model(model, peft_config)

trainables = [name for name, param in model.named_parameters() if param.requires_grad]
print(f'\n\nNumber of trainable named parameters: {len(trainables)}')


if args.dataset_path is not None:

    print("Loading dataset from file")
    with open(args.dataset_path, 'r') as f:
        data = json.load(f)

    if args.num_train_data is not None: # 'None' means we will use the whole dataset 
        data = data[:args.num_train_data]

else:
    print("Using ('aaa', 'AAA') dataset")
    data = [{'prompt': 'aaa', 'response': 'AAA'} for i in range(args.num_train_data)]

print(f'Size of Dataset: {len(data)}')

num_val_data = 5
train_dataset = Dataset.from_list(data[:len(data)])
val_dataset = Dataset.from_list(data[len(data) - num_val_data:]) # temp use this as val data
tokenizer.pad_token = tokenizer.eos_token 


def preprocess(example):
    prompt = example['prompt']
    response = example['response']
    # Concatenate prompt and response for the input/output sequence
    formatted_prompt = f'<|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'
    formatted_response = f'{response}<|eot_id|>'
    text = formatted_prompt + formatted_response

    input_ids = tokenizer(text, return_tensors="pt", padding="max_length", truncation=True, max_length=args.max_length).input_ids[0]
    
    prompt_length = len(tokenizer(formatted_prompt).input_ids)
    text_length = len(tokenizer(text).input_ids)
    if text_length > args.max_length:
        print(f'Truncated text of length {text_length}')
    labels = input_ids.clone()  # Start by copying input_ids into labels

    # Set prompt and pad tokens to -100 so they are ignored in loss calculation
    labels[:prompt_length] = -100
    labels[text_length:] = -100

    return {'input_ids': input_ids, 'labels': labels}


train_dataset = train_dataset.map(preprocess)
train_dataset.set_format(type='torch', columns=['input_ids', 'labels'])
val_dataset = val_dataset.map(preprocess)
val_dataset.set_format(type='torch', columns=['input_ids', 'labels'])




training_args = TrainingArguments(
    output_dir=args.output_path,
    overwrite_output_dir=True,
    eval_strategy="steps",
    eval_steps=50,
    save_steps=100,
    per_device_train_batch_size=args.batch_size,
    per_device_eval_batch_size=args.batch_size,
    gradient_accumulation_steps=8,
    learning_rate=5e-5,
    num_train_epochs=args.num_epochs,
    warmup_steps=100,
    logging_dir=args.log_path,
    logging_steps=10,
    report_to="none",
    fp16=True,
    save_total_limit=1,
    dataloader_num_workers=4
)

# Define the trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
)

# # Start training
trainer.train()
