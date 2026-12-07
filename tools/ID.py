import os
# import torch
# import torch.nn.functional as F
# from transformers import AutoTokenizer, AutoModelForCausalLM
# import numpy as np
# import pickle
# import datetime
# from tqdm import tqdm
# import random
# import os
# import copy

# model_path = '${CHAINV_DATA_ROOT}/MiMo-VL-7B-RL' # 28 layers，28 heads
# model_name = model_path.split('/')[-1]

# tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
# tokenizer.padding_side = "left"
# pad_token_id = tokenizer.pad_token_id
# # think_end_string = "</think>"
# # think_end_token_ids = tokenizer.encode(think_end_string, add_special_tokens=False) # [522, 26865, <29>]
# # print(think_end_token_ids)
# # think_begin_string = "<think>"
# # think_begin_token_ids = tokenizer.encode(think_begin_string, add_special_tokens=False) # [13708, 766, <29>]
# # print(think_begin_token_ids)

# # wait_id = tokenizer.encode("Hold on", add_special_tokens=False)
# wait_id = tokenizer.encode("Abstract", add_special_tokens=False)
# # wait_id = tokenizer.encode("V-Anchor", add_special_tokens=False)
# print(wait_id)


import json
from transformers import AutoTokenizer
from statistics import mean

# -----------------------
# Config
# -----------------------
jsonl_path = os.environ.get("CHAINV_DATA_ROOT", "./data") + '/lmms-eval/eval_results/MiMo-VL-7B-RL/20251013_204920_samples_olympiadbench_all_boxed.jsonl'
# jsonl_path = '${CHAINV_DATA_ROOT}/lmms-eval/eval_results/saved/20251102_183854_samples_mathvista_testmini_boxed.jsonl'
# jsonl_path = "${CHAINV_DATA_ROOT}/lmms-eval/eval_results/saved/20251102_192641_samples_mathvista_testmini_boxed.jsonl"   # TODO: 修改成你的 JSONL 路径
max_samples = 100000

model_path = os.environ.get("CHAINV_DATA_ROOT", "./data") + '/MiMo-VL-7B-RL'
tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
tokenizer.padding_side = "left"
pad_token_id = tokenizer.pad_token_id

# -----------------------
# Processing
# -----------------------

token_counts = []
wait_token_counts = []
count = 0

with open(jsonl_path, "r", encoding="utf-8") as f:
    for line in f:
        if count >= max_samples:
            break
        item = json.loads(line)

        model_output = item['resps']

        tokens = tokenizer.encode(model_output[0][0], add_special_tokens=False)
        token_counts.append(len(tokens))
        print(len(tokens))
        wait_tokens = model_output[0][0].lower().count("wait")
        wait_token_counts.append(wait_tokens)
        # print(tokens)

        count += 1

# -----------------------
# Result
# -----------------------
if token_counts:
    print(f"Processed {len(token_counts)} samples")
    print(f"Average token count: {mean(token_counts):.2f}, Average wait token count: {mean(wait_token_counts):.2f}")
else:
    print("No valid samples found!")

# 921, 11.2; baseline
# 940, 9.5; chainv
# 869, 11.0; alphone + ocr