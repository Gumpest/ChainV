# 代码来源与导出范围

主要框架来源为 [XiaomiMiMo/lmms-eval](https://github.com/XiaomiMiMo/lmms-eval)，本地基础提交为 `5b968022d041c0f88b2de96c42056952f0e505d2`。导出内容同时包含本地尚未提交的 ChainV、任务适配及实验脚本修改。

导出选择了评测入口、API、缓存、答案过滤、结果记录、三个 MiVLLM 实验实现、本地 Qwen 视觉处理工具、相关任务定义与辅助工具。保留原项目许可、文件内版权和来源声明。

公开副本中的配置调整包括：

- 数据、权重、OCR 与已有结果路径由 `CHAINV_DATA_ROOT` 指定。
- 评分服务地址和密钥使用环境变量；Azure endpoint、版本、部署名也通过环境配置。
- 历史 shell 脚本允许覆盖 `MODEL_PATH`、`CHECKPOINT_PATH` 和 OpenAI 配置。
- 绘图工具允许指定 `CHAINV_FONT_PATH`，未指定时使用默认字体。
- `Analysis/test.py` 在副本中命名为 `tools/plot_attention.py`。

这些修改用于移除本机配置和提供可配置的公开副本。算法开关及实验实现的已知状态见 [KNOWN_ISSUES.md](KNOWN_ISSUES.md)。

模型权重、数据集、OCR JSON/图像、实验结果、历史可视化、本机代理脚本和重复的 `mivllm copy.py` 未纳入导出。

[source_manifest.json](source_manifest.json) 记录导出文件的相对路径、SHA256 和是否调整公开配置。哈希对应仓库中的公开副本；仓库说明、补充依赖和环境示例另行编写。
