# Iconda activate paddle
from paddleocr import PaddleOCR

ocr = PaddleOCR(
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    lang="en")

import json
import os
from PIL import Image, ImageDraw

# folder_path = "${CHAINV_DATA_ROOT}/mathvista/images"
# folder_path = "${CHAINV_DATA_ROOT}/We-Math/images"
folder_path = os.environ.get("CHAINV_DATA_ROOT", "./data") + '/MMMU_Pro/images'
save_dir = os.environ.get("CHAINV_DATA_ROOT", "./data") + '/images_ocr/mmmupro'

filtered_images = [os.path.join(folder_path, img) for img in os.listdir(folder_path)]
print(filtered_images)

for img_path in filtered_images:
    img_name = os.path.basename(img_path).split(".")[0]
    json_path = os.path.join(save_dir, img_name + "_res.json")

    # ---------- 自动跳过已处理文件 ----------
    if os.path.exists(json_path):
        print(f"Skip {img_name}: JSON already exists.")
        continue
    # Run OCR inference on a sample image
    result = ocr.predict(
        input=img_path)

    # Visualize the results and save the JSON results
    for res in result:
        res.print()
        # res.save_to_img("${CHAINV_DATA_ROOT}/images_ocr/wemath")
        res.save_to_json(save_dir) # generate res.json

# rec_pos for red_rec
for img_path in filtered_images:
    img_name = os.path.basename(img_path).split(".")[0] # e.g., 1
    json_path = os.path.join(save_dir, img_name + "_res.json")
    with open(json_path, "r") as f:
        data = json.load(f)
        dt_polys = data["dt_polys"]

        with Image.open(img_path) as img:
            # 如果不是 RGB 模式，则自动转换
            if img.mode != "RGB":
                img = img.convert("RGB")

            draw = ImageDraw.Draw(img)
            for poly in dt_polys:
                points = [(p[0], p[1]) for p in poly]
                if len(points) < 2:
                    continue
                min_x = min(p[0] for p in points)
                min_y = min(p[1] for p in points)
                max_x = max(p[0] for p in points)
                max_y = max(p[1] for p in points)
                draw.rectangle([(min_x, min_y), (max_x, max_y)], outline="red", width=2)

            img.save(os.path.join(save_dir, img_name + "_red_rec.png"))
