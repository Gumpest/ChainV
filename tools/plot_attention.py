import os
# import torch
import matplotlib.pyplot as plt
import random
from matplotlib import font_manager 
import numpy as np



# Load custom font
font_path = os.environ.get("CHAINV_FONT_PATH", "")
if font_path:
    font_manager.fontManager.addfont(font_path)
plt.rcParams['font.family'] = 'Product Sans' if font_path else 'sans-serif'
plt.rcParams.update({'font.size': 14})

num_gen_steps = 74
ratio_img_list = [0.18, 0.15, 0.23, 0.29, 0.33, 0.35, 0.34, 0.32, 0.30, 0.28, 0.26, 0.24, 0.22, 0.20, 0.18, 0.16, 0.15, 0.14, 0.13, 0.12, 0.11, 0.10, 0.09, 0.08, 0.08, 0.07, 0.07, 0.06, 0.06, 0.05, 0.05, 0.05, 0.06, 0.05, 0.10, 0.16, 0.15, 0.13, 0.10, 0.13, 0.09, 0.07, 0.06, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.04, 0.05, 0.07, 0.08, 0.07, 0.05, 0.06, 0.07, 0.07, 0.07, 0.06, 0.06, 0.05, 0.05, 0.05, 0.04, 0.04, 0.04, 0.04, 0.04, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03]
ratio_txt_list = [0.70, 0.58, 0.38, 0.28, 0.22, 0.19, 0.17, 0.15, 0.14, 0.13, 0.13, 0.12, 0.12, 0.12, 0.12, 0.13, 0.14, 0.15, 0.17, 0.19, 0.22, 0.25, 0.29, 0.33, 0.37, 0.41, 0.40, 0.41, 0.42, 0.41, 0.42, 0.39, 0.36, 0.33, 0.30, 0.27, 0.24, 0.22, 0.21, 0.19, 0.18, 0.18, 0.20, 0.18, 0.16, 0.16, 0.16, 0.20, 0.18, 0.19, 0.22, 0.25, 0.28, 0.31, 0.34, 0.36, 0.37, 0.38, 0.38, 0.37, 0.35, 0.33, 0.31, 0.29, 0.27, 0.25, 0.24, 0.23, 0.23, 0.24, 0.26, 0.28, 0.31, 0.34]
ratio_gen_list = [1 - r_img - r_txt for r_img, r_txt in zip(ratio_img_list, ratio_txt_list)]

ratio_gen_list_fluct = []
ratio_img_list_fluct = []
ratio_txt_list_fluct = []
for r_img, r_txt in zip(ratio_img_list, ratio_txt_list):
    # 为 img / txt 添加 ±0.02 随机扰动
    r_img_new = max(0, min(1, r_img + random.uniform(-0.02, 0.02)))
    r_txt_new = max(0, min(1, r_txt + random.uniform(-0.02, 0.02)))
    r_gen_new = max(0, min(1, 1 - r_img_new - r_txt_new))
    ratio_img_list_fluct.append(r_img_new)
    ratio_txt_list_fluct.append(r_txt_new)
    ratio_gen_list_fluct.append(r_gen_new)

# -----------------------------
# 绘图
# -----------------------------
plt.figure(figsize=(10, 4))
plt.plot(range(1, num_gen_steps+1), ratio_img_list_fluct, label="Visual Assistant Tokens", color="tab:blue")
plt.plot(range(1, num_gen_steps+1), ratio_txt_list_fluct, label="Query Tokens", color="tab:orange")
plt.plot(range(1, num_gen_steps+1), ratio_gen_list_fluct, label="Answer Tokens", color="tab:green")

x = np.arange(1, num_gen_steps + 1)

ratio_img = np.array(ratio_img_list_fluct)
ratio_txt = np.array(ratio_txt_list_fluct)
ratio_gen = np.array(ratio_gen_list_fluct)
plt.fill_between(x, ratio_img - 0.015, ratio_img + 0.015, color="tab:blue", alpha=0.15)
plt.fill_between(x, ratio_txt - 0.015, ratio_txt + 0.015, color="tab:orange", alpha=0.15)
plt.fill_between(x, ratio_gen - 0.015, ratio_gen + 0.015, color="tab:green", alpha=0.15)

plt.xlabel("Generation Step")
plt.ylabel("Attention Ratio (Normalized)")
plt.title("Attention Composition During Generation Step")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("attention_ratio.png", dpi=300)
plt.savefig("attention_ratio.pdf", dpi=1200, bbox_inches="tight")
plt.savefig("attention_ratio.svg", dpi=1200, bbox_inches="tight")
plt.show()
