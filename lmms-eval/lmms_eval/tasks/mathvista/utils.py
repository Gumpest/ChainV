import json
import os
from pathlib import Path

import pandas as pd
import yaml
from loguru import logger as eval_logger

from lmms_eval.tasks._task_utils.file_utils import generate_submission_file
from lmms_eval.tasks.mathvista.mathvista_evals import MathVistaEvaluator
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageFilter
import numpy as np

with open(Path(__file__).parent / "mathvista.yaml", "r") as f:
    raw_data = f.readlines()
    safe_data = []
    for i, line in enumerate(raw_data):
        # remove function definition since yaml load cannot handle it
        if "!function" not in line:
            safe_data.append(line)

    config = yaml.safe_load("".join(safe_data))


API_TYPE = os.getenv("API_TYPE", None)
MODEL_VERSION = os.getenv("MODEL_VERSION", None)
if API_TYPE == "openai":
    API_URL = os.getenv("OPENAI_API_URL", "YOUR_API_URL")
    API_KEY = os.getenv("OPENAI_API_KEY", "YOUR_API_KEY")
else:
    raise ValueError(f"Invalid API type: {API_TYPE}")

mathvista_evaluator = MathVistaEvaluator(api_type=API_TYPE, api_url=API_URL, api_key=API_KEY, gpt_model=MODEL_VERSION)


# original
# def mathvista_doc_to_visual(doc):
#     return [doc["decoded_image"].convert("RGB")]


def mathvista_doc_to_visual(doc):
    pid = doc["pid"]
    image_path = os.environ.get("CHAINV_DATA_ROOT", "./data") + f"/images_ocr/mathvista/{pid}_red_rec.jpg"
    visual_highlight = Image.open(image_path)
    return [doc["decoded_image"].convert("RGB"), visual_highlight]


# def add_think_text(original_image, prompt):
#     original_width, original_height = original_image.size
#     header_height = original_height // 6
#     new_height = original_height + header_height
    
#     # 创建新画布
#     new_image = Image.new('RGB', (original_width, new_height), 'white')
#     new_image.paste(original_image, (0, header_height))
    
#     # 添加文字
#     draw = ImageDraw.Draw(new_image)
#     # text = "The image below requires \n step-by-step reasoning."
#     text = prompt
    
#     # 动态计算字体大小
#     base_font_size = max(5, int(original_width / 20))
    
#     try:
#         font = ImageFont.load_default(size=base_font_size)
#     except:
#         font = ImageFont.load_default()
    
#     try:
#         bbox = draw.textbbox((0, 0), text, font=font)
#         text_width, text_height = bbox[2]-bbox[0], bbox[3]-bbox[1]
#     except:
#         text_width, text_height = draw.textsize(text, font=font)
    
#     text_x = (original_width - text_width) // 2
#     text_y = (header_height - text_height) // 2
    
#     draw.text((text_x, text_y), text, fill='black', font=font)
    
#     return new_image


# def mathvista_doc_to_visual(doc):
#     def sketch_image(img: Image.Image) -> Image.Image:
#         # 转为灰度
#         gray = img.convert("L")
#         # 反转图像
#         inverted = ImageOps.invert(gray)
#         # 高斯模糊
#         blurred = inverted.filter(ImageFilter.GaussianBlur(radius=10))
#         # Dodge blend 实现素描效果
#         gray_array = np.array(gray).astype("float")
#         blurred_array = np.array(blurred).astype("float")
#         result_array = gray_array * 255 / (255 - blurred_array + 1e-6)
#         result_array = np.clip(result_array, 0, 255).astype("uint8")
#         # 转为图像（并转回 RGB）
#         return Image.fromarray(result_array).convert("RGB")

#     # 提取图像并处理
#     original = doc["decoded_image"].convert("RGB")
#     sketch = sketch_image(original)
    
#     return [original, sketch]


# def mathvista_doc_to_visual(doc):
#     original = doc["decoded_image"].convert("RGB")
#     width, height = original.size
    
#     # 将图像均分为4份
#     part1 = original.crop((0, 0, width//2, height//2))
#     part2 = original.crop((width//2, 0, width, height//2))
#     part3 = original.crop((0, height//2, width//2, height))
#     part4 = original.crop((width//2, height//2, width, height))
    
#     # 插值到原始分辨率
#     part1_resized = part1.resize((width, height), Image.LANCZOS)
#     part2_resized = part2.resize((width, height), Image.LANCZOS)
#     part3_resized = part3.resize((width, height), Image.LANCZOS)
#     part4_resized = part4.resize((width, height), Image.LANCZOS)
    
#     return [original, part1_resized, part2_resized, part3_resized, part4_resized]


def mathvista_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    problem = {
        "question_type": doc["question_type"],
        "answer_type": doc["answer_type"],
        "question": doc["question"],
        "unit": doc["unit"] if "unit" in doc else "",
        "caption": doc["caption"] if "caption" in doc else "",
        "ocr": doc["ocr"] if "ocr" in doc else "",
        "choices": doc["choices"],
        "answer": doc["answer"] if "answer" in doc else None,
        "precision": doc["precision"] if "precision" in doc else 0,
        "metadata": doc["metadata"],
        "pid": doc["pid"],
    }
    # print(doc["question_type"], "||", doc["question"])
    query_prompt = mathvista_evaluator.create_one_query(
        problem,
        shot_num=lmms_eval_specific_kwargs["shot"],
        shot_type=lmms_eval_specific_kwargs["shot_type"],
        use_caption=lmms_eval_specific_kwargs["use_caption"],
        use_ocr=lmms_eval_specific_kwargs["use_ocr"],
    )
    # print("query_prompt:", query_prompt)
    return query_prompt


def mathvista_process_results(doc, results):
    prediction = results[0].strip()
    problem = {
        "question_type": doc["question_type"],
        "answer_type": doc["answer_type"],
        "query": doc["query"],
        "choices": doc["choices"],
        "answer": doc["answer"] if "answer" in doc else None,
        "precision": doc["precision"] if "precision" in doc else 0,
        "metadata": doc["metadata"],
    }
    extraction = mathvista_evaluator.extract_answer(prediction, problem, config["metadata"]["quick_extract"])

    prediction = mathvista_evaluator.normalize_extracted_answer(extraction, problem["choices"], problem["question_type"], problem["answer_type"], problem["precision"])
    # set test set answer to None
    true_false = mathvista_evaluator.safe_equal(prediction, problem["answer"]) if problem["answer"] is not None else False

    result = {
        "question_id": doc["pid"],
        "query": doc["query"],
        "choices": doc["choices"],
        "answer": doc["answer"] if "answer" in doc else None,
        "extraction": extraction,
        "prediction": prediction,
        "true_false": true_false,
        "question_type": doc["question_type"],
        "answer_type": doc["answer_type"],
        "precision": doc["precision"] if "precision" in doc else 0,
        "metadata": doc["metadata"],
    }

    return {
        "gpt_eval_score": result,
        "submission": result,
    }


def mathvista_aggregate_results(results, args, *, calculate_gain=False, random_scores=None):
    split_flag = results[0]["metadata"]["split"]
    full_pids = [result["question_id"] for result in results]
    total = len(results)
    correct = sum(1 for idx, pid in enumerate(full_pids) if results[idx]["true_false"])
    accuracy = round(correct / total * 100, 2)
    scores = {"average": {"accuracy": accuracy, "correct": correct, "total": total}}

    for result in results:
        result.update(result.pop("metadata"))

    results_dict = {result["question_id"]: result for result in results}
    df = pd.DataFrame(results_dict).T
    target_keys = ["question_type", "answer_type", "language", "source", "category", "task", "context", "grade", "skills"]

    for key in target_keys:
        values = df[key].explode().unique() if key == "skills" else df[key].unique()
        scores[key] = {}
        for value in values:
            correct, total, acc = mathvista_evaluator.get_acc_with_contion(df, key, value)
            if total > 0:
                scores[key][value] = {"accuracy": acc, "correct": correct, "total": total}
        scores[key] = dict(sorted(scores[key].items(), key=lambda item: float(item[1]["accuracy"]), reverse=True))

    if calculate_gain:
        for key in scores:
            if key == "average":
                gain = round(float(scores[key]["accuracy"]) - float(random_scores[key]["accuracy"]), 2)
                scores[key]["acc_gain"] = gain
            else:
                for sub_key in scores[key]:
                    gain = round(float(scores[key][sub_key]["accuracy"]) - float(random_scores[key][sub_key]["accuracy"]), 2)
                    scores[key][sub_key]["acc_gain"] = gain

    path = generate_submission_file(f"mathvista_{split_flag}_scores.json", args)
    with open(path, "w") as f:
        json.dump(results_dict, f, indent=4)
    eval_logger.info(f"Saved results to {path}")
    if scores["average"]["accuracy"] == 0:
        return None
    return scores["average"]["accuracy"]
