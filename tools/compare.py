import os
import json

# -----------------------
# Config
# -----------------------
jsonl_path_1 = os.environ.get("CHAINV_DATA_ROOT", "./data") + '/lmms-eval/eval_results/saved/20251102_183854_samples_mathvista_testmini_boxed.jsonl'
jsonl_path_2 = os.environ.get("CHAINV_DATA_ROOT", "./data") + '/lmms-eval/eval_results/saved/20251102_192641_samples_mathvista_testmini_boxed.jsonl'
max_samples = 100000

# -----------------------
# Processing
# -----------------------
def load_jsonl(path, max_samples):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_samples:
                break
            data.append(json.loads(line))
    return data

data1 = load_jsonl(jsonl_path_1, max_samples)
data2 = load_jsonl(jsonl_path_2, max_samples)

assert len(data1) == len(data2)

print(data1[0]['resps'][0][0], data1[0]['gpt_eval_score']['query'], data1[0]['gpt_eval_score']['true_false'])

wrong1_right2_texts = []
both_wrong_texts = []

for i in range(len(data1)):
    c1 = data1[i]['gpt_eval_score']['true_false']  # True/False
    c2 = data2[i]['gpt_eval_score']['true_false']  # True/False
    print(c1, c2)

    if c1 == False and c2 == True:
        wrong1_right2_texts.append((data1[i]['resps'][0][0], data1[i]['gpt_eval_score']['query'], data2[i]['resps'][0][0]))
    elif c1 == False and c2 == False:
        both_wrong_texts.append((data1[i]['resps'][0][0], data1[i]['gpt_eval_score']['query'], data2[i]['resps'][0][0]))

print("path_1 错误但 path_2 正确：", len(wrong1_right2_texts))
print("path_1 和 path_2 同时错误：", len(both_wrong_texts))


with open("wrong1_right2.json", "w", encoding="utf-8") as f:
    json.dump(wrong1_right2_texts, f, ensure_ascii=False, indent=2)

with open("both_wrong.json", "w", encoding="utf-8") as f:
    json.dump(both_wrong_texts, f, ensure_ascii=False, indent=2)