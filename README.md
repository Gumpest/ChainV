# ChainV

ChainV 的主要推理与评测代码副本，基于 Xiaomi MiMo-VL 的 `lmms-eval` 分支整理。包含 ChainV 生成干预、视觉区域续写、OCR 标注图输入、相关评测任务和实验脚本。

这份仓库保留本地实验代码的算法状态，同时把机器路径和评分服务配置改为环境变量。当前主实现的视觉续写分支关闭，其他实验版本仍需明确接入；详见 [已知状态](docs/KNOWN_ISSUES.md)。

## 文件布局

```text
ChainV/
├── lmms-eval/
│   ├── lmms_eval/
│   │   ├── models/          # MiVLLM、AlphaOne、Qwen 实验实现
│   │   ├── tasks/           # 数学、逻辑、图表及 GUI 评测任务
│   │   ├── api/             # 模型、任务、请求与指标接口
│   │   ├── filters/         # 答案过滤
│   │   └── loggers/         # 结果保存
│   ├── mimovl_docs/         # 历史实验脚本
│   ├── pyproject.toml
│   └── requirements.txt    # 原实验依赖记录
├── tools/                  # 图片导出、OCR、输出统计与绘图
├── docs/                   # 代码导览、已知状态和来源清单
├── .env.example
├── requirements-chainv.txt
└── LICENSE
```

主要入口是 [mivllm.py](lmms-eval/lmms_eval/models/mivllm.py) 的 `MiVLLM.generate_until`。完整模块说明见 [代码导览](docs/CODE_MAP.md)。

## 环境与数据配置

首先准备兼容原实验接口的 vLLM 环境。MiMo 代码要求 `LLM.generate` 返回 `(request_outputs, image_embeds)`，视觉续写分支还访问旧版 engine 内部对象。这份副本不包含定制 vLLM engine；原依赖文件记录的 `vllm==0.7.3` 是历史信息，标准安装不能保证提供所需接口。

在已准备好的推理环境中安装评测包及补充依赖：

```bash
pip install -e './lmms-eval[qwen,metrics]'
pip install -r requirements-chainv.txt
# 使用 OCR 工具时，安装适合当前硬件的 PaddlePaddle 和 PaddleOCR。
```

配置环境变量：

```bash
cp .env.example .env
# 编辑 .env，填入数据根目录和评分服务配置。
set -a
. ./.env
set +a
```

`CHAINV_DATA_ROOT` 指向原 SlimChain 风格的数据工作区，模型目录、OCR 图片和已有结果均从该目录读取：

```text
<CHAINV_DATA_ROOT>/
├── MiMo-VL-7B-RL/
├── Qwen3-VL-2B-Thinking/
├── Qwen3-VL-8B-Thinking/
├── images_ocr/
│   ├── mathvista/           # {pid}_red_rec.jpg
│   ├── wemath/             # *_red_rec.png
│   ├── mathvision/
│   ├── logicvista/
│   ├── dynmath/
│   └── mmmupro/
└── lmms-eval/eval_results/  # 统计和比较工具使用的历史结果
```

各任务 YAML 保留 Hugging Face 数据源定义。本地工作区主要提供权重、OCR 标注图片和辅助工具的输入；本地数据副本的存在不会自动替换 YAML 中的数据源。

部分任务使用 `OpenAIClient`，另一些使用保留原名称的 `ByteDanceClient`。后者当前调用 Azure OpenAI，需要配置 `AZURE_OPENAI_ENDPOINT`、`AZURE_OPENAI_API_KEY`、`AZURE_OPENAI_API_VERSION` 和 `AZURE_OPENAI_DEPLOYMENT`。

## 实验入口

```bash
cd lmms-eval
bash mimovl_docs/eval_mimo_vl_chainv.sh
```

该历史脚本配置 8 个 Accelerate 进程、每进程 batch size 8，依次评测 MathVista、MathVision、We-Math、MMMU-Pro vision、LogicVista 和 OlympiadBench。运行前应按硬件调整脚本，并检查 [已知状态](docs/KNOWN_ISSUES.md) 中的算法开关和接口要求。

`--model mivllm` 当前加载主文件。`mivllm_alpha.py` 和 `mivllm_qwen.py` 是并存的实验实现，脚本名称不会自动切换模型实现。仓库只复制相关模型和任务；其他上游模型映射未包含对应实现。

## 验证与来源

本次整理执行 Python 语法检查、shell 语法检查、任务配置引用检查、内部模块依赖检查和公开配置检查。没有运行 GPU 推理或重新测量 benchmark 指标。

本仓库包含主要源码、配置、脚本和说明。权重、数据集、OCR 产物、逐样本结果、历史图像及本机代理配置由运行环境另行提供。

上游来源与导出文件哈希见 [来源说明](docs/PROVENANCE.md) 和 [文件清单](docs/source_manifest.json)。原有版权和许可声明保留在源码及 [LICENSE](LICENSE) 中。
