# 当前实验状态

本文件记录导出时的源码状态。整理副本没有启用或重新测量这些实验分支。

1. **定制 vLLM 接口尚需提供。** MiMo 主实现和 alpha 副本按 `(response, image_embeds)` 解包 `LLM.generate`，视觉分支访问旧版 engine 内部对象。仓库没有定制 engine 源码，标准 vLLM 返回接口与之不同。
2. **视觉续写当前关闭。** [mivllm.py](../lmms-eval/lmms_eval/models/mivllm.py) 中 `insert_vb=False`；`visualize=False`、`qualitize=False` 也关闭对应功能。
3. **实验副本未单独映射。** 主文件、alpha 和 Qwen 副本都声明 `mivllm`，但模型加载映射只指向主文件。历史脚本名称不会切换实现。
4. **AlphaOne 参数未传入生成调用。** [mivllm_alpha.py](../lmms-eval/lmms_eval/models/mivllm_alpha.py) 构造 `sc_sampling_params`，实际生成使用 `sampling_params`。
5. **生成预算硬编码。** 主文件上限为 10000 token，`SLIM_SCALE` 读取被注释；Qwen 副本上限为 3880 token。YAML 的 `max_new_tokens` 与 engine 的 `max_model_len` 不能单独确定实际输出预算。
6. **Qwen 配置尚未接通。** `eval_qwen8b.sh` 的默认模型路径仍是 MiMo；`eval_qwen.sh` 设置的 `CHECKPOINT_PATH` 仅由 Qwen 副本读取。Qwen 初始化也未透传多项声明参数。
7. **Excel 预测输入当前未生效。** `batch*.sh` 设置 `EX_PATH`，主文件读取 Excel 的分支被注释。
8. **视觉区域计算需要单独验证。** 启用前应确认图片数量、embedding 排序、`2*i-1` 索引、PIL `(W,H)` 与几何函数 `(H,W)` 的约定，以及批内共享 logits processor 的 `stop_flag`。
9. **OCR 图片格式需匹配。** MathVista 取图要求 JPG，当前 OCR 工具保存红框 PNG。各任务命名和路径需对应，缺图会导致读取失败。
10. **结果比较按行对齐。** [compare.py](../tools/compare.py) 只检查两份结果长度，尚未校验样本 ID。
11. **绘图数据为预设值。** [plot_attention.py](../tools/plot_attention.py) 使用硬编码数组和随机扰动，输出不能作为模型实测 attention 数据。
12. **接口覆盖有限。** MiVLLM 的 `loglikelihood` 与多轮生成尚未实现；仓库只包含相关上游模型和任务的源码子集。

本次完成静态语法、文件引用、模块依赖和公开配置检查。GPU 推理兼容性及 benchmark 效果需要在原实验环境或匹配的定制环境中验证。
