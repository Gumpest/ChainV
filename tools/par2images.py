import os, shutil
import pandas as pd
from PIL import Image
import io

# 读取 parquet
path = os.environ.get("CHAINV_DATA_ROOT", "./data") + '/MMMU_Pro/vision/test-00003-of-00004.parquet'
df = pd.read_parquet(path)

# 输出目录
save_dir = os.environ.get("CHAINV_DATA_ROOT", "./data") + '/MMMU_Pro/images'
os.makedirs(save_dir, exist_ok=True)

for idx, row in df.iterrows():
    img = row["image"]

    # 拼出完整保存路径
    save_path = os.path.join(save_dir, row["id"] + ".png")

    # 从字节流读取图片
    img = Image.open(io.BytesIO(img['bytes']))

    # 保存图片
    img.save(save_path)

    print(f"已保存: {save_path}")

# import pandas as pd

# path = "${CHAINV_DATA_ROOT}/MMMU_Pro/vision/test-00000-of-00004.parquet"
# df = pd.read_parquet(path)

# print(df.columns)
# print(df.dtypes)
# print(df.head(1))
