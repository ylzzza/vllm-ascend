# ModelSlim 量化模型适配 Checklist

这份清单面向已经完成浮点模型适配、准备继续适配 **ModelSlim 量化版本** 的场景。

适用范围：

- 量化格式是 `ModelSlim`
- 启动方式对应 `quantization="ascend"` 或 `--quantization ascend`
- 配置入口对应 `vllm_ascend.quantization.modelslim_config.AscendModelSlimConfig`

不适用范围：

- `compressed-tensors` / LLM-Compressor
- 非 Ascend 平台量化接入

---

## 0. 先做判断：这次是轻适配还是重适配

### 轻适配

满足以下条件时，通常只需要补映射和验证：

- [ ] 浮点模型已经在 vLLM Ascend 跑通
- [ ] 量化模型沿用相同的模块结构
- [ ] `quant_model_description.json` 里的量化类型已经被仓内支持
- [ ] 不需要引入新的量化算子或新的权重打包格式

### 重适配

出现以下任一情况时，通常需要新增量化实现：

- [ ] `quant_model_description.json` 中出现了新的 quant type
- [ ] 新 quant type 需要新的 `create_weights / process_weights_after_loading / apply`
- [ ] 某些层在量化态下参数形状与浮点态不同
- [ ] 需要新增 attention / moe / linear 的量化 scheme
- [ ] 需要新的 NPU 自定义算子或权重转换逻辑

---

## 1. 基线前提

- [ ] 浮点模型的结构、前向、权重加载已经适配完成
- [ ] 浮点模型在 Ascend 上至少完成一轮最小推理验证
- [ ] `model_type` 已经稳定，且和量化模型导出的配置一致
- [ ] 如果模型有多模态 / wrapper 结构，已经明确 vLLM 内部真实模块前缀

建议先确认：

- 模型里的 `QKVParallelLinear`、`MergedColumnParallelLinear`、`RowParallelLinear`、`FusedMoE`、`Embedding` 分布
- 哪些层在量化描述文件中会出现

---

## 2. ModelSlim 配置文件与入口

- [ ] 模型目录中存在 `quant_model_description.json`
- [ ] `quant_model_description.json` 可以通过 `maybe_update_config()` 正常读到
- [ ] 本地路径和远端 repo id 两种路径都确认过文件定位逻辑
- [ ] 如果模型不是本地目录，确认 `get_model_file()` 能正确拿到该文件

重点代码：

- `vllm_ascend/quantization/modelslim_config.py`
- `vllm_ascend/quantization/utils.py`

重点检查：

- [ ] `AscendModelSlimConfig.get_config_filenames()` 仍然返回空列表
- [ ] `AscendModelSlimConfig.maybe_update_config()` 可以加载你的量化描述文件
- [ ] 缺文件时的报错信息对新模型仍然合理

---

## 3. `quant_description` 字段完整性

先检查 `quant_model_description.json` 是否包含模型运行真正需要的键。

### 逐层量化键

- [ ] 每个量化线性层都能在 `quant_description` 中找到 `xxx.weight`
- [ ] 对应的 `weight_scale` / `weight_offset` / `weight_scale_second` 等附属键完整
- [ ] 如果某层应当保持浮点，配置中明确写成 `FLOAT`

### 全局量化键

按算法需要检查：

- [ ] `group_size`
- [ ] `version`
- [ ] `ascend_quant_method`
- [ ] `weight_strategy`
- [ ] `fa_quant_type`
- [ ] `model_quant_type`
- [ ] 其他 `optional` 字段

### 兼容性键

仓里已经做了部分兼容转换，但新模型仍要检查：

- [ ] 是否存在 `shared_head` 前缀差异
- [ ] 是否存在 `weight_packed` 到 `weight` 的命名差异
- [ ] 是否还有新的 key alias 需要在 `_apply_extra_quant_adaptations()` 中补充

---

## 4. 前缀映射：`QUANT_MODEL_PREFIX_MAPPINGS`

这是最常见的适配点之一。

当量化文件里的前缀和 vLLM 实际模块前缀不一致时，需要补这里。

重点检查：

- [ ] `quant_model_description.json` 的层名前缀能否和 vLLM 模型模块前缀直接对上
- [ ] 如果不能，是否需要在 `QUANT_MODEL_PREFIX_MAPPINGS` 中新增 `model_type` 条目
- [ ] 多模态模型是否涉及 `visual.`、`language_model.`、`lm_head.` 等前缀重写
- [ ] 是否有 wrapper model 导致的 `model.` / `language_model.` 层级变化

典型信号：

- `get_quant_method()` 查不到 `quant_description[prefix + ".weight"]`
- 实际量化文件里有该层，但运行时前缀不同

重点代码：

- `vllm_ascend/quantization/modelslim_config.py`
- `quant_prefix_mapper()`
- `QUANT_MODEL_PREFIX_MAPPINGS`

---

## 5. Fused 层映射：`packed_modules_model_mapping`

如果浮点模型里使用的是 fused 层，而量化描述文件记录的是拆分后的 shard 名，就必须补映射。

常见场景：

- [ ] `qkv_proj` -> `q_proj / k_proj / v_proj`
- [ ] `gate_up_proj` -> `gate_proj / up_proj`
- [ ] `experts` -> `experts.0.gate_proj / experts.0.up_proj / experts.0.down_proj`
- [ ] 其他类似 `in_proj_*`、`fused_qkv_a_proj`、`attn_qkv_proj`

重点检查：

- [ ] 新模型的 `model_type` 是否已经出现在 `packed_modules_model_mapping`
- [ ] 所有 fused 层都已覆盖
- [ ] shard 顺序是否与模型真实拼接顺序一致
- [ ] fused 层各 shard 在量化文件中使用的是同一种 quant type

典型信号：

- `qkv_proj` / `gate_up_proj` 命中失败
- 某个 fused 层报 “Not all shards ... are quantized with same quant type”
- 运行时回退成非量化路径

重点代码：

- `vllm_ascend/quantization/modelslim_config.py`
- `packed_modules_model_mapping`
- `get_linear_quant_type()`
- `is_layer_skipped_ascend()`

---

## 6. 层级覆盖范围

确认新量化模型涉及到的层类型是否都已经有对应适配。

### Linear

- [ ] 所有量化线性层都能走到 `AscendLinearMethod`
- [ ] 量化后的参数创建逻辑与权重文件匹配

### MoE

- [ ] 如果模型是 MoE，确认 `FusedMoE` 路径已经支持
- [ ] `experts`、shared expert、gate 等路径命名已核对
- [ ] 量化版是否需要特殊 expert 并行处理

### Attention

- [ ] 如果量化描述文件使用了 `fa_quant_type`，确认 attention 量化路径已覆盖
- [ ] KV cache 量化相关逻辑在该模型上成立

### Embedding / LM Head / 其他

- [ ] 是否需要量化 embedding
- [ ] 是否有共享 head 或特殊输出头
- [ ] LayerNorm 是否需要 bias 之类的附加参数

重点代码：

- `vllm_ascend/quantization/modelslim_config.py`
- `vllm_ascend/quantization/method_adapters.py`
- `vllm_ascend/ops/linear.py`
- `vllm_ascend/ops/fused_moe/fused_moe.py`
- `vllm_ascend/ops/vocab_parallel_embedding.py`

---

## 7. Quant Type 是否都已支持

查看 `quant_model_description.json` 中实际出现的 quant type，并逐项核对仓内是否已有实现。

检查项：

- [ ] 所有 `xxx.weight` 对应的 quant type 都有注册
- [ ] 对于每个 quant type，至少覆盖该模型实际用到的 layer type
- [ ] 如果模型用到 linear + moe 两条路径，两者都已实现
- [ ] 如果模型用到 attention 量化，对应 scheme 也已实现

重点代码：

- `vllm_ascend/quantization/methods/registry.py`
- `vllm_ascend/quantization/methods/*.py`

要核对的典型实现：

- [ ] `W8A8`
- [ ] `W8A8_DYNAMIC`
- [ ] `W8A8_MXFP8`
- [ ] `W8A16`
- [ ] `W4A8_DYNAMIC`
- [ ] `W4A16`
- [ ] `W4A4_FLATQUANT_DYNAMIC`
- [ ] `W8A8_MIX`

如果是新 quant type：

- [ ] 新增 `@register_scheme(quant_type, layer_type)`
- [ ] 实现对应 scheme 类
- [ ] 如有需要，补 attention / moe / linear 多种 layer type

---

## 8. Quant Scheme 实现检查

如果需要新增或修改量化算法，实现时至少检查以下接口。

### 基础接口

- [ ] `get_weight()`
- [ ] `get_pertensor_param()`
- [ ] `get_perchannel_param()`
- [ ] `get_pergroup_param()`
- [ ] `process_weights_after_loading()`
- [ ] `apply()`

### 权重与参数布局

- [ ] 权重 shape 与模型分片方式匹配
- [ ] TP / EP / fused layout 下形状正确
- [ ] packing 信息是否需要 `_packed_dim` / `_packed_factor`
- [ ] 后处理后的 weight layout 与 NPU 算子要求一致

### 数据类型

- [ ] 权重 dtype 正确
- [ ] scale / offset dtype 正确
- [ ] output dtype 与模型 dtype 兼容

### 算法专属字段

- [ ] `group_size` 等字段已从 `quant_description` 正确读取
- [ ] `version` 兼容旧导出和新导出
- [ ] `weight_strategy` 等高级字段逻辑正确

重点代码：

- `vllm_ascend/quantization/method_adapters.py`
- `vllm_ascend/quantization/methods/*.py`

---

## 9. 模型初始化与层绑定验证

需要确认模型初始化阶段，所有目标层都绑定到了正确的量化方法。

检查项：

- [ ] `quant_config.get_quant_method(layer, prefix)` 能命中所有目标层
- [ ] `qkv_proj` / `gate_up_proj` / `experts` 等 fused 层能正确展开到 shard
- [ ] 不需要量化的层会回退到 `AscendUnquantizedLinearMethod`
- [ ] 需要量化的层会绑定到 `AscendLinearMethod` / `AscendFusedMoEMethod`
- [ ] 如果存在 attention 量化，能绑定到 `AscendKVCacheMethod`

建议抽样验证：

- [ ] 一层 attention 的 `qkv_proj`
- [ ] 一层 MLP 的 `gate_up_proj`
- [ ] 一层 `down_proj` 或 `o_proj`
- [ ] 一层 MoE expert

---

## 10. 权重加载与后处理验证

很多问题不在绑定阶段，而在 `load_weights` 之后才暴露。

检查项：

- [ ] checkpoint 权重名和层注册参数名匹配
- [ ] `weight_loader` 不会因为 packed / fused 权重出错
- [ ] `process_weights_after_loading()` 能成功执行
- [ ] 量化后权重 shape、layout、dtype 正常
- [ ] 不会因为 TP/EP 分片导致 scale 或 offset 维度错误

建议验证：

- [ ] 打印一层量化层的参数名和 shape
- [ ] 抽一层执行 `process_weights_after_loading()` 后检查结果

---

## 11. 运行时推理验证

至少完成以下最小验证：

- [ ] 单卡最小 prompt 前向跑通
- [ ] 连续 decode 跑通
- [ ] 长一点的 prompt 跑通
- [ ] `enforce_eager=True` 下跑通
- [ ] 常用部署配置下跑通

如果模型涉及特殊能力，再补：

- [ ] TP
- [ ] EP / MoE
- [ ] 多模态
- [ ] speculative / MTP
- [ ] ACL graph / 编译模式

重点检查：

- [ ] 是否出现算子不支持
- [ ] 是否出现 shape mismatch
- [ ] 是否出现某一层被错误回退成 float
- [ ] 是否出现量化精度明显异常

---

## 12. UT / E2E 测试建议

建议至少补以下测试。

### 配置与映射

- [ ] `get_config_filenames()` / `maybe_update_config()` 测试
- [ ] `QUANT_MODEL_PREFIX_MAPPINGS` 命中测试
- [ ] `packed_modules_model_mapping` 命中测试
- [ ] `get_quant_method()` 返回类型测试

### 量化层行为

- [ ] linear 绑定测试
- [ ] moe 绑定测试
- [ ] attention 绑定测试
- [ ] `FLOAT` 层跳过测试

### 端到端

- [ ] 最小模型加载测试
- [ ] 最小生成测试
- [ ] 至少一个真实量化模型回归测试

可参考现有测试：

- `vllm-ascend/tests/ut/quantization/test_modelslim_config.py`
- `vllm-ascend/tests/ut/_310p/quantization/test_modelslim_config_310.py`
- `vllm-ascend/tests/e2e/singlecard/test_quantization.py`

---

## 13. 310P 特殊分支

如果目标硬件是 310P，还要额外检查：

- [ ] 是否走 `_310p/quantization/modelslim_config.py`
- [ ] 310P 分支是否需要独立 `get_quant_method()`
- [ ] 310P 下支持的 quant type 是否和主线一致
- [ ] 保存 / 导出分支是否依赖 `generate_quant_description()`

重点代码：

- `vllm_ascend/_310p/quantization/modelslim_config.py`
- `vllm_ascend/_310p/sharded_state_loader_310p.py`

---

## 14. 文档与交付物

最终建议交付以下内容：

- [ ] 适配代码
- [ ] 最小可跑命令
- [ ] 量化模型目录示例
- [ ] 新增量化类型说明
- [ ] 测试结果
- [ ] 若有必要，补开发文档

如果只是“模型级适配”而不是“算法级适配”，通常文档里至少要说明：

- [ ] 该模型需要补哪些 mapping
- [ ] 该模型使用了哪些 quant type
- [ ] 是否存在已知限制

---

## 15. 最小闭环判定

下面这些项都满足时，通常可以认为 ModelSlim 量化模型已经完成最小适配闭环：

- [ ] `quant_model_description.json` 能成功读取
- [ ] 前缀映射正确
- [ ] fused 层映射正确
- [ ] 所有 quant type 都能命中已实现的 scheme
- [ ] 所有目标层都绑定到正确的 quant method
- [ ] 权重加载和后处理成功
- [ ] 最小推理跑通
- [ ] 至少一个自动化测试覆盖

---

## 16. 一句经验总结

对已经适配好的浮点模型来说，ModelSlim 量化模型最常见的工作量通常不是“重写模型前向”，而是：

- 对齐层名前缀
- 补 fused 层映射
- 确认 quant type 已实现
- 跑通权重加载与后处理

只有当量化模型引入了新的 quant type、特殊 packing、特殊算子时，才需要进入真正的“算法级适配”。
