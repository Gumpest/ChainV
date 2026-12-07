# 代码导览

## 调用流程

```mermaid
flowchart TD
    A["mimovl_docs/*.sh"] --> B["accelerate launch -m lmms_eval"]
    B --> C["__main__.py + evaluator.py"]
    C --> D["任务 YAML：doc_to_text / doc_to_visual"]
    D --> E["Instance + MiVLLMDataset"]
    E --> F["MiVLLM.generate_until"]
    F --> G["vLLM LLM.generate"]
    G --> H["过滤、评分、聚合与保存"]
```

框架入口为 [__main__.py](../lmms-eval/lmms_eval/__main__.py) 和 [evaluator.py](../lmms-eval/lmms_eval/evaluator.py)。模型映射位于 [models/__init__.py](../lmms-eval/lmms_eval/models/__init__.py)，任务与请求接口位于 [api/task.py](../lmms-eval/lmms_eval/api/task.py)。

## 核心模型

| 文件或类 | 职责 |
| --- | --- |
| [mivllm.py](../lmms-eval/lmms_eval/models/mivllm.py) | 当前 `--model mivllm` 入口，包含 ChainV 和视觉区域续写分支 |
| `ChainV` | logits processor，在部分段落边界随机选择 `Hold on` 或思考结束标记的首 token |
| `MiVLLMDataset` | 组织消息、应用 chat template、处理图像与视频 |
| `get_patch_bbox/line/triangle` | 将视觉 patch 索引转换为区域坐标 |
| `compute_region_attention_from_1d` | 比较不同形状区域的平均 embedding 相似度强度 |
| `compute_region_query_consistency` | 计算区域内不同生成 token 的 Pearson 一致性 |
| `MiVLLM.generate_until` | 首轮生成、可选视觉位置提示和续写，按请求索引恢复输出顺序 |
| [mivllm_alpha.py](../lmms-eval/lmms_eval/models/mivllm_alpha.py) | AlphaOne 实验副本，定义段落边界的 `Wait` 注入 |
| [mivllm_qwen.py](../lmms-eval/lmms_eval/models/mivllm_qwen.py) | Qwen3-VL 实验副本，通过 `CHECKPOINT_PATH` 读取模型 |
| [vision_process.py](../lmms-eval/lmms_eval/models/model_utils/qwen/vision_process.py) | 本地图像缩放与视频处理工具 |

主文件当前设置 `slim_scale=5`、`slim_unit=2000`，生成上限为 10000 token，`insert_vb=False`。视觉分支开启后会计算生成 token embedding 与图像 embedding 的点积，选取 box、triangle 或 line 区域，加入位置提示并续写；该点积不是直接读取模型内部的 attention 权重。

## 任务适配

主要数学与逻辑任务在 [tasks/](../lmms-eval/lmms_eval/tasks/) 下：MathVista、We-Math、MathVision、LogicVista、DynaMath、MMMU-Pro 和 OlympiadBench。副本也保留了 ChartQA、ConBench、InfoVQA、MathVerse、ScreenSpot 和 SeedBench 的相关适配。

MathVista、We-Math、MathVision、LogicVista、DynaMath 的当前取图函数会返回原图与 OCR 红框图。MMMU-Pro vision 当前返回原图，OCR 图片分支被注释。

`olympiadbench_all_boxed` 使用 [olympiadbench_official/olympiadbench_all_boxed.yaml](../lmms-eval/lmms_eval/tasks/olympiadbench_official/olympiadbench_all_boxed.yaml)，与另一套 `tasks/olympiadbench/` 配置分别存在。

[gpt_eval_utils.py](../lmms-eval/lmms_eval/tasks/_task_utils/gpt_eval_utils.py) 提供通用评分客户端。各任务分别使用最终答案抽取、数学验证、任务规则或模型评分。

## 启动脚本

| 脚本 | 当前用途 |
| --- | --- |
| `eval_mimo_vl.sh` | MathVista，依次设置 seed 2000、3000、4000、5000 |
| `eval_mimo_vl_chainv.sh` | 六个数学与逻辑 benchmark |
| `eval_mimo_vl_alpha.sh` | MMMU-Pro vision，结果放入 alpha 目录 |
| `eval_mimo_vl_cod.sh` | MathVista、MMMU-Pro vision、LogicVista |
| `eval_qwen.sh`、`eval_qwen8b.sh` | Qwen 命名的历史实验配置，需先明确模型实现映射 |
| `batch.sh`、`batch2.sh` | 设置已有 Excel 预测结果的 `EX_PATH` |
| `general.sh`、`general2.sh` | SeedBench、ScreenSpot 和 ChartQA |

这些脚本都调用 `--model mivllm`，见 [mimovl_docs/](../lmms-eval/mimovl_docs/)。算法是否启用应结合主文件和 [已知状态](KNOWN_ISSUES.md) 判断。

## 辅助工具

| 工具 | 功能 |
| --- | --- |
| [par2images.py](../tools/par2images.py) | 从单个 parquet 分片导出图片 |
| [OCR.py](../tools/OCR.py) | 输出 PaddleOCR JSON 与红框 PNG |
| [ID.py](../tools/ID.py) | 统计输出 token 长度与 `wait` 子串出现次数 |
| [compare.py](../tools/compare.py) | 比较两份 MathVista 结果中的错误样本 |
| [plot_attention.py](../tools/plot_attention.py) | 根据预设比例数组及随机扰动绘图 |

建议先阅读主文件的 `generate_until` 与模型映射，再阅读 `ChainV`、数据构造和 MathVista 的 YAML/取图函数，最后阅读实验副本与几何工具。
