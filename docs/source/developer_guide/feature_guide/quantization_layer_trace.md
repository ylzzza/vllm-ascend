# Ascend ModelSlim 量化层追踪笔记

这份笔记把一个具体 fused 线性层从 `quant_description["xxx.weight"]` 一路追到最终绑定成 `AscendLinearMethod(...)` 的过程串起来，重点看两个常见例子：

- `qkv_proj`
- `gate_up_proj`

本文主要对应以下代码：

- `vllm_ascend/quantization/modelslim_config.py`
- `vllm_ascend/ops/linear.py`
- `vllm_ascend/quantization/method_adapters.py`
- `vllm_ascend/quantization/methods/registry.py`
- `vllm_ascend/quantization/methods/*.py`

## 1. 先记住两个映射表

### 1.1 `QUANT_MODEL_PREFIX_MAPPINGS`

这个表解决的是：

- ModelSlim 量化描述文件里的层名前缀
- 和 vLLM 实际构图后模块前缀

有时并不完全一致。

所以在 `AscendModelSlimConfig.get_quant_method()` 里，会先根据 `model_type` 调 `quant_prefix_mapper()`，把传进来的 `prefix` 从一种命名风格映射到另一种命名风格。

典型用途：

- `language_model.model.` -> `model.language_model.`
- `language_model.lm_head.` -> `lm_head.`

注意：

- 这个表解决的是“整体前缀对齐”
- 不是 fused 层拆分

### 1.2 `packed_modules_model_mapping`

这个表解决的是 fused 模块和原始 shard 名之间的对应关系。

例如：

```python
"qkv_proj": ["q_proj", "k_proj", "v_proj"]
"gate_up_proj": ["gate_proj", "up_proj"]
```

也就是说：

- vLLM 模型里实际模块名可能是 `...qkv_proj`
- 但 `quant_description` 里记录的往往还是 `...q_proj.weight`、`...k_proj.weight`、`...v_proj.weight`

所以在真正查量化类型时，必须把 fused 名先展开成原始 shard 名。

## 2. 整体调用链

把链路先压缩成一行：

```text
quant_description
-> AscendModelSlimConfig.get_quant_method(layer, prefix)
-> create_scheme_for_layer(...)
-> get_quant_type_for_layer(...)
-> get_linear_quant_type(...)
-> get_scheme_class(quant_type, "linear")
-> 具体 AscendLinearScheme 实例
-> AscendLinearMethod(scheme)
-> 绑定到 layer.quant_method
```

对应的关键位置：

1. `maybe_update_config()` 把 `quant_model_description.json` 读到 `self.quant_description`
2. 模型初始化时创建线性层，线性层带着 `prefix` 调 `quant_config.get_quant_method(...)`
3. `AscendModelSlimConfig` 根据 `prefix` 和 `quant_description` 决定这一层是什么量化类型
4. 根据量化类型从 registry 里拿到对应 scheme
5. 再包一层 `AscendLinearMethod`

## 3. `quant_description` 是什么时候准备好的

`AscendModelSlimConfig` 的量化描述不是走 vLLM 默认的“按固定文件名扫描配置”那条通路，而是自己在 `maybe_update_config()` 中读取：

```text
VllmConfig._get_quantization_config()
-> get_quant_config(...)
-> 返回一个 AscendModelSlimConfig 空实例
-> quant_config.maybe_update_config(model_config.model)
-> 加载 quant_model_description.json
-> self.quant_description = json.load(...)
```

所以等模型真正开始初始化各层时，`self.quant_description` 已经可用了。

## 4. 模型构造时，`prefix` 是怎么传下来的

### 4.1 `qkv_proj`

以 Qwen3 为例，attention 里会构造：

```python
self.qkv_proj = QKVParallelLinear(
    ...,
    prefix=f"{prefix}.qkv_proj",
)
```

如果当前层前缀是：

```text
model.layers.0.self_attn
```

那这里传进线性层的最终前缀就是：

```text
model.layers.0.self_attn.qkv_proj
```

### 4.2 `gate_up_proj`

以 Qwen2/Qwen3 MLP 为例，会构造：

```python
self.gate_up_proj = MergedColumnParallelLinear(
    ...,
    prefix=f"{prefix}.gate_up_proj",
)
```

如果当前 MLP 前缀是：

```text
model.layers.0.mlp
```

那最终前缀就是：

```text
model.layers.0.mlp.gate_up_proj
```

## 5. 绑定点：最终是谁把量化方法挂到层上

在 Ascend 线性层实现中，真正的绑定点在 `AscendLinearBase.__init__()`：

```python
if quant_config is None:
    self.quant_method = AscendUnquantizedLinearMethod()
else:
    self.quant_method = quant_config.get_quant_method(self, prefix=prefix)
```

也就是说：

- 如果没有量化配置，走非量化实现
- 如果有量化配置，就让 `quant_config` 决定这一层该绑定什么 `quant_method`

这个返回值对于线性层最终应当是：

```python
AscendLinearMethod(...)
```

## 6. `qkv_proj` 是怎么从 `quant_description` 查到量化类型的

假设 `quant_description` 里有：

```python
quant_description["model.layers.0.self_attn.q_proj.weight"] = "W8A8_MXFP8"
quant_description["model.layers.0.self_attn.k_proj.weight"] = "W8A8_MXFP8"
quant_description["model.layers.0.self_attn.v_proj.weight"] = "W8A8_MXFP8"
```

### 6.1 调 `get_quant_method()`

`AscendLinearBase.__init__()` 会调用：

```python
quant_config.get_quant_method(layer, prefix="model.layers.0.self_attn.qkv_proj")
```

### 6.2 进入 `AscendModelSlimConfig.get_quant_method()`

它会做几件事：

1. 根据 `model_type` 选出这一类模型对应的 `packed_modules_mapping`
2. 必要时用 `quant_prefix_mapper()` 做整体前缀映射
3. 如果当前层是 `LinearBase`，进入 linear 分支
4. 先检查是不是应该跳过量化
5. 如果不跳过，再调 `create_scheme_for_layer(...)`

### 6.3 `is_layer_skipped_ascend()` 先判断是不是 `FLOAT`

这里如果传入前缀是：

```text
model.layers.0.self_attn.qkv_proj
```

那么因为 `proj_name == "qkv_proj"` 命中了 fused mapping，它会展开成：

```text
model.layers.0.self_attn.q_proj
model.layers.0.self_attn.k_proj
model.layers.0.self_attn.v_proj
```

然后逐个读取：

```python
self.quant_description["model.layers.0.self_attn.q_proj.weight"]
self.quant_description["model.layers.0.self_attn.k_proj.weight"]
self.quant_description["model.layers.0.self_attn.v_proj.weight"]
```

如果它们全是 `"FLOAT"`，就返回 `AscendUnquantizedLinearMethod()`。

如果不是 `"FLOAT"`，继续往下。

### 6.4 `get_linear_quant_type()` 真正取量化类型

`create_scheme_for_layer(...)` 会进一步调用：

```text
get_quant_type_for_layer(...)
-> get_linear_quant_type(...)
```

对于 `qkv_proj`：

- 会再次命中 fused mapping
- 再次把 `qkv_proj` 展开成 `q_proj/k_proj/v_proj`
- 读取这三个 shard 对应的 `xxx.weight`

如果三者都等于：

```text
W8A8_MXFP8
```

那这一层最终量化类型就是：

```text
W8A8_MXFP8
```

如果三者不一致，会直接报错，因为 fused 层的各 shard 必须使用同一种量化类型。

### 6.5 用 registry 找到具体 scheme

拿到量化类型后：

```python
scheme_cls = get_scheme_class("W8A8_MXFP8", "linear")
scheme = scheme_cls()
```

这里的 registry 项来自：

```python
@register_scheme("W8A8_MXFP8", "linear")
class AscendW8A8MXFP8DynamicLinearMethod(AscendLinearScheme):
    ...
```

所以最终拿到的 scheme 实例是：

```python
AscendW8A8MXFP8DynamicLinearMethod()
```

### 6.6 包成 `AscendLinearMethod`

最后 `get_quant_method()` 返回：

```python
AscendLinearMethod(scheme)
```

也就是：

```python
AscendLinearMethod(AscendW8A8MXFP8DynamicLinearMethod())
```

然后这个对象会被挂到：

```python
layer.quant_method
```

## 7. `gate_up_proj` 是怎么查到量化类型的

假设 `quant_description` 里有：

```python
quant_description["model.layers.0.mlp.gate_proj.weight"] = "W4A8_DYNAMIC"
quant_description["model.layers.0.mlp.up_proj.weight"] = "W4A8_DYNAMIC"
```

### 7.1 传入的前缀

MLP 初始化时传入的是：

```text
model.layers.0.mlp.gate_up_proj
```

### 7.2 命中 fused mapping

因为：

```python
"gate_up_proj": ["gate_proj", "up_proj"]
```

所以在 `is_layer_skipped_ascend()` 和 `get_linear_quant_type()` 里都会展开成：

```text
model.layers.0.mlp.gate_proj
model.layers.0.mlp.up_proj
```

然后读取：

```python
quant_description["model.layers.0.mlp.gate_proj.weight"]
quant_description["model.layers.0.mlp.up_proj.weight"]
```

### 7.3 确定量化类型并绑定

如果这两个值都等于：

```text
W4A8_DYNAMIC
```

那就会找到：

```python
@register_scheme("W4A8_DYNAMIC", "linear")
class AscendW4A8DynamicLinearMethod(AscendLinearScheme):
    ...
```

最终绑定成：

```python
AscendLinearMethod(AscendW4A8DynamicLinearMethod())
```

## 8. 绑定完成后，后面怎么继续走

绑定结束后，后续线性层会通过 `AscendLinearMethod` 继续工作。

### 8.1 创建权重

线性层初始化阶段会调用：

```python
self.quant_method.create_weights(...)
```

这里的 `self.quant_method` 是外层包装器 `AscendLinearMethod`。

它内部再把调用转发给真正的 scheme：

```python
self.quant_method.get_weight(...)
self.quant_method.get_pertensor_param(...)
self.quant_method.get_perchannel_param(...)
self.quant_method.get_pergroup_param(...)
```

也就是说：

- `W8A8_MXFP8` 会创建它自己的 `weight`、`weight_scale`
- `W4A8_DYNAMIC` 会创建它自己的 `weight_scale_second`、`weight_offset_second` 等参数

### 8.2 前向执行

真正前向时，还是通过 `AscendLinearMethod.apply(...)` 转发给里面的 scheme：

```python
return self.quant_method.apply(layer, x, bias, tp_rank)
```

因此：

- 外层统一接口是 `AscendLinearMethod`
- 内层真实实现是具体 scheme，例如
  - `AscendW8A8MXFP8DynamicLinearMethod`
  - `AscendW4A8DynamicLinearMethod`

## 9. 一句话总结

对于 `qkv_proj` / `gate_up_proj` 这种 fused 层：

- 传进量化配置的是 fused 名字
- 但真正查 `quant_description` 时，会先通过 `packed_modules_mapping` 展开成原始 shard 名
- 再从 `quant_description["xxx.weight"]` 里取量化类型
- 再通过 registry 找到对应的 linear scheme
- 最后包成 `AscendLinearMethod(...)` 绑定到层上

可以把它压成两条最常用的公式：

```text
qkv_proj
-> q_proj / k_proj / v_proj
-> quant_description["...q_proj.weight" / "...k_proj.weight" / "...v_proj.weight"]
-> quant_type
-> linear scheme
-> AscendLinearMethod(...)
```

```text
gate_up_proj
-> gate_proj / up_proj
-> quant_description["...gate_proj.weight" / "...up_proj.weight"]
-> quant_type
-> linear scheme
-> AscendLinearMethod(...)
```

## 10. 看代码时的建议顺序

如果后面要继续追这条链，建议按这个顺序看：

1. `vllm_ascend/quantization/modelslim_config.py`
   看 `packed_modules_model_mapping`
   看 `get_quant_method()`
   看 `is_layer_skipped_ascend()`
   看 `create_scheme_for_layer()`
2. `vllm_ascend/quantization/methods/registry.py`
   看量化类型和 scheme 的对应关系
3. `vllm_ascend/quantization/methods/*.py`
   看具体 quant type 的实现
4. `vllm_ascend/quantization/method_adapters.py`
   看 `AscendLinearMethod` 怎样把统一接口转发给 scheme
5. `vllm_ascend/ops/linear.py`
   看具体层初始化时怎样调用 `quant_config.get_quant_method(...)`
