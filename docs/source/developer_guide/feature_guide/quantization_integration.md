---
orphan: true
---

# vLLM Ascend 量化接入源码走读（AscendModelSlimConfig）

这份文档只讨论 `AscendModelSlimConfig` / ModelSlim 这条量化接入链路，不展开 `compressed-tensors`。

目标不是写用户手册，而是回答下面几个源码问题：

- Ascend 是怎么把 `"ascend"` 这条量化方法接进 vLLM 主流程的？
- `quant_model_description.json` 是在什么时候、通过什么对象读进来的？
- 模型初始化时，每一层是怎么拿到自己的 `quant_method` 的？
- 真正执行量化前向时，`Config`、`adapter`、`scheme` 三层分别负责什么？

## 1. 一句话结论

`vllm-ascend` 没有绕开 vLLM 的量化主线，而是复用了 vLLM 原生的：

```text
model_config.quantization
  -> QuantizationConfig
  -> quant_config.get_quant_method(layer, prefix)
  -> layer.quant_method
  -> create_weights / process_weights_after_loading / apply
```

`AscendModelSlimConfig` 的职责，就是把 ModelSlim 生成的 `quant_model_description.json` 翻译成每一层真正可执行的 Ascend `quant_method`。

如果把它再压缩一句：

> `AscendModelSlimConfig` 是 ModelSlim 描述文件和 vLLM 层级量化接口之间的桥接层。

> 注：310P 平台会注册 `AscendModelSlimConfig310`，但主链路与本文一致，只是在部分 scheme 选择和实现上做平台特化。

## 2. 先建立一个整体心智模型

可以把这条链路拆成 5 层：

1. 平台层：把 `"ascend"` 注册成可用量化方法，并在启动时做自动探测。
2. 配置层：把 `"ascend"` 变成 `AscendModelSlimConfig` 实例，并加载 `quant_model_description.json`。
3. 层绑定层：模型初始化时，为每个 `Linear` / `Attention` / `FusedMoE` / `Embedding` 选择具体 method。
4. 适配层：把 vLLM 统一的 `QuantizeMethodBase` 接口，适配到 Ascend 自己的线性层、MoE、KV cache 量化实现。
5. 算法实现层：具体的 `W8A8`、`W8A8_DYNAMIC`、`W4A8`、`W8A16` 等 scheme，以及最终 NPU 算子调用。

把整条流程串起来，大致是：

```text
NPUPlatform.pre_register_and_update()
  -> 导入 AscendModelSlimConfig
  -> register_quantization_config("ascend")

NPUPlatform.check_and_update_config()
  -> maybe_auto_detect_quantization()
  -> 发现 quant_model_description.json
  -> model_config.quantization = "ascend"
  -> 重建 vllm_config.quant_config

VllmConfig._get_quantization_config()
  -> get_quant_config(...)
  -> AscendModelSlimConfig()
  -> quant_config.maybe_update_config(model)
  -> 读取 quant_model_description.json

层初始化
  -> quant_config.get_quant_method(layer, prefix)
  -> create_scheme_for_layer(...)
  -> get_scheme_class(quant_type, layer_type)
  -> AscendLinearMethod / AscendKVCacheMethod /
     AscendFusedMoEMethod / AscendEmbeddingMethod

运行时
  -> method.create_weights(...)
  -> method.process_weights_after_loading(...)
  -> method.apply(...)
  -> 具体 Ascend scheme / NPU 算子
```

## 3. 启动阶段：Ascend 怎么把 `"ascend"` 接到 vLLM 里

### 3.1 注册入口

相关文件：

- `vllm_ascend/platform.py`
- `vllm_ascend/quantization/modelslim_config.py`

入口在 `NPUPlatform.pre_register_and_update()`。它做两件和 ModelSlim 直接相关的事：

1. 把 `"ascend"` 加进 CLI `--quantization` 的可选项。
2. 导入 `AscendModelSlimConfig`，触发类上的注册装饰器。

核心注册形式是：

```python
@register_quantization_config("ascend")
class AscendModelSlimConfig(...):
    ...
```

注册完成后，vLLM 后续只要看到：

```python
model_config.quantization == "ascend"
```

就能通过注册表反查到 `AscendModelSlimConfig`。

### 3.2 自动探测入口

相关文件：

- `vllm_ascend/platform.py`
- `vllm_ascend/quantization/utils.py`

自动探测发生在 `NPUPlatform.check_and_update_config()`，它会调用：

```python
maybe_auto_detect_quantization(vllm_config)
```

对 ModelSlim 来说，探测规则非常直接：

- 只要模型目录或远端模型仓里存在 `quant_model_description.json`，就判定量化方法为 `"ascend"`。

这一步只看 JSON 配置，不去扫描 `.bin` 或 `.safetensors` 权重。

### 3.3 为什么探测完还要“重建 quant_config”

这是这条链路里最容易遗漏的一点。

`check_and_update_config()` 执行时，`VllmConfig` 往往已经构造完成了，而 `VllmConfig.__post_init__()` 里已经提前跑过一次 `_get_quantization_config()`。

如果当时：

```python
model_config.quantization is None
```

那么 `vllm_config.quant_config` 也会被初始化成 `None`。所以自动探测成功后，Ascend 不能只写：

```python
model_config.quantization = "ascend"
```

还必须再执行一次：

```python
vllm_config.quant_config = VllmConfig._get_quantization_config(...)
```

否则后面模型层初始化时，`quant_config` 仍然是空的，整条量化绑定链就不会生效。

### 3.4 用户显式指定和自动探测的优先级

`maybe_auto_detect_quantization()` 的优先级是：

- 如果用户显式传了 `--quantization ...`，尊重用户输入。
- 如果用户没传，才使用自动探测结果。
- 如果两者不一致，只打 warning，不强行覆盖用户选择。

因此对 ModelSlim 来说，有两种常见入口：

- 用户显式传 `--quantization ascend`
- 不传参数，但模型目录里存在 `quant_model_description.json`，由 Ascend 自动补上

## 4. 配置阶段：`AscendModelSlimConfig` 是怎么被构造出来的

相关文件：

- `vllm/vllm/config/vllm.py`
- `vllm/vllm/model_executor/model_loader/weight_utils.py`
- `vllm_ascend/quantization/modelslim_config.py`

上游主链路是：

```text
VllmConfig._get_quantization_config()
  -> get_quant_config(model_config, load_config)
  -> 根据 model_config.quantization 找到注册类
  -> 构造 AscendModelSlimConfig
  -> quant_config.maybe_update_config(model)
```

### 4.1 `get_config_filenames()` 为什么返回空列表

`AscendModelSlimConfig.get_config_filenames()` 的实现非常关键：

```python
@classmethod
def get_config_filenames(cls) -> list[str]:
    return []
```

这不是遗漏，而是刻意设计。

在 vLLM 默认逻辑里，`get_quant_config(...)` 会根据 `get_config_filenames()` 返回的文件名列表去模型目录里找量化配置文件；如果找不到，就直接抛：

```text
Cannot find the config file for ascend
```

Ascend 不想走这条默认报错路径，所以让 `get_config_filenames()` 返回空列表。这样 `get_quant_config(...)` 会直接先构造一个空的：

```python
AscendModelSlimConfig()
```

然后把“真正读取文件”和“真正报错”的时机延后到 `maybe_update_config()`。

### 4.2 真正加载 `quant_model_description.json` 的地方

真正的文件读取发生在：

- `AscendModelSlimConfig.maybe_update_config()`

它的逻辑是：

1. 如果 `quant_description` 已经有内容，就直接返回。
2. 否则调用 `get_model_file(model_name, MODELSLIM_CONFIG_FILENAME, revision)`。
3. 如果找到了 `quant_model_description.json`，就读成 `self.quant_description`。
4. 读完再执行 `_apply_extra_quant_adaptations()` 做兼容 key 修正。
5. 如果没找到，就抛出 Ascend 自定义的、对用户更友好的错误信息。

这里的 `get_model_file(...)` 同时支持：

- 本地目录
- HuggingFace 仓
- ModelScope 仓

所以这条逻辑并不只适用于本地模型路径。

### 4.3 `AscendModelSlimConfig` 初始化后手里有什么

核心状态其实很简单：

- `self.quant_description`

这个字典就是 ModelSlim 描述文件的运行时形式。后面几乎所有判断，最终都回到它身上：

- 某一层的量化类型是什么
- 某一层是不是 `FLOAT`
- attention 有没有 `fa_quant_type`
- 某个 fused 层的 shard 是否量化一致

## 5. `quant_model_description.json` 在这条链路里起什么作用

从 `AscendModelSlimConfig` 的代码看，ModelSlim 描述文件最核心的几类信息是：

- 某个 layer prefix 对应的 `*.weight -> quant_type`
- attention 使用的 `fa_quant_type`
- 某层是否被标记成 `FLOAT`

一个简化后的示意可以理解成：

```json
{
  "model.layers.0.self_attn.q_proj.weight": "W8A8_DYNAMIC",
  "model.layers.0.self_attn.k_proj.weight": "W8A8_DYNAMIC",
  "model.layers.0.self_attn.v_proj.weight": "W8A8_DYNAMIC",
  "model.layers.0.mlp.gate_proj.weight": "FLOAT",
  "fa_quant_type": "C8"
}
```

这不是在描述“怎么执行算子”，而是在描述“每一层应该走哪种量化语义”。

`AscendModelSlimConfig` 后面的工作，就是把这些字符串语义变成真正的运行时对象。

### 5.1 `FLOAT` 的含义

对 `AscendModelSlimConfig` 来说：

- `FLOAT` 不是一种量化类型
- 它代表“这一层不要走量化 method，而是回退到未量化实现”

例如在线性层分支里，如果 `is_layer_skipped_ascend()` 判定这一层对应的是 `FLOAT`，就直接返回：

```python
AscendUnquantizedLinearMethod()
```

MoE 和 Embedding 分支也有同样的回退语义。

### 5.2 `fa_quant_type` 的含义

如果描述文件里存在：

```python
"fa_quant_type"
```

且当前层是 `Attention`，`get_quant_method()` 会走 attention 分支，返回 `AscendKVCacheMethod(...)`，而不是 linear / moe 分支。

也就是说，attention 量化在这条链路里不是靠某个 `prefix.weight` 驱动，而是靠全局的 `fa_quant_type` 开关驱动。

## 6. 层绑定阶段：`get_quant_method()` 到底做了什么

相关文件：

- `vllm_ascend/quantization/modelslim_config.py`

`AscendModelSlimConfig.get_quant_method(layer, prefix)` 是整条链路的核心入口。可以把它理解成：

> 给定“当前这一个层对象”和“它在模型里的 prefix”，决定应该绑定哪个 quant method。

这一步主要做 5 类工作。

### 6.1 识别模型类型并做 prefix 归一化

它会先从当前 `vllm_config` 里取出：

```python
model_type = vllm_config.model_config.hf_config.model_type
```

然后按模型类型做 prefix 适配，主要包括：

- `quant_prefix_mapper()` 里基于 `WeightsMapper` 的前缀映射
- 某些多模态模型的 `language_model` / `visual` 路径对齐
- `minimax` / `minimax_m2` 的特殊前缀修正
- 非 `kimi_k2` 模型里对 `language_model.` 前缀的裁剪

这个步骤的本质是：

- ModelSlim 描述文件里的 key 命名
- vLLM 运行时构造层对象时的 prefix 命名

两者不一定天然一致，所以需要先对齐，后面才能拿这个 prefix 去字典里查量化类型。

### 6.2 处理 fused / packed 层映射

很多模型不会把 q/k/v、gate/up、experts 权重完全拆成独立层，而是以 fused / packed 的形式出现。

因此 `AscendModelSlimConfig` 里维护了一张：

- `packed_modules_model_mapping`

它的作用是把类似：

- `qkv_proj`
- `gate_up_proj`
- `experts`
- `in_proj`

这样的 fused 前缀，映射回描述文件里真正的 shard 前缀列表。

例如一个 fused `qkv_proj`，运行时虽然是一个层对象，但 `get_linear_quant_type()` 会把它拆回：

- `q_proj`
- `k_proj`
- `v_proj`

分别检查每个 shard 的量化类型，并要求它们一致。

### 6.3 判断是否应该回退到未量化路径

`is_layer_skipped_ascend()` 负责判断某层是否该跳过量化。

它分两种情况：

- 非 fused 层：看是否存在 `prefix + ".weight"` 且值为 `FLOAT`
- fused 层：把所有 shard 展开，要求所有 shard 的量化状态一致

如果 fused 层出现这种情况：

- 某些 shard 是 `FLOAT`
- 某些 shard 是量化类型

代码会直接抛异常，而不是偷偷选一个结果。这一点很重要，因为 fused 层只量化一部分 shard 在运行时通常是不可收敛的状态。

### 6.4 按 layer 类型选择分支

`get_quant_method()` 会按 `layer` 的 Python 类型走不同分支：

- `LinearBase` -> 线性层
- `Attention` 且存在 `fa_quant_type` -> attention / kv cache
- `FusedMoE` -> MoE
- `VocabParallelEmbedding` -> embedding

其中 `Linear` / `FusedMoE` / `Embedding` 三个分支基本遵循同一套模式：

1. 先判断是否 `FLOAT`，需要时回退到未量化 method。
2. 否则调用 `create_scheme_for_layer(...)` 找到 scheme。
3. 再把 scheme 包进对应的 adapter。

`Attention` 分支稍有不同：

- 它不是依赖 `prefix.weight`
- 而是依赖 `fa_quant_type`
- 命中后直接构造 attention 对应的 scheme 和 `AscendKVCacheMethod`

### 6.5 把“量化字符串”翻译成“运行时对象”

`create_scheme_for_layer(...)` 会先调用：

```python
get_quant_type_for_layer(...)
```

拿到真正的 `quant_type`，例如：

- `W8A8`
- `W8A8_DYNAMIC`
- `W4A8`
- `W8A16`

然后再调用：

```python
get_scheme_class(quant_type, layer_type)
```

用 `(quant_type, layer_type)` 去 registry 里找 scheme class。

找到了就实例化，找不到就抛：

```text
Currently, vLLM Ascend doesn't support {quant_type} for {layer_type}.
```

## 7. 运行时入口：哪些层会真正调用 `get_quant_method()`

这部分很值得补，因为它能回答“绑定动作到底发生在什么时候”。

### 7.1 线性层

相关文件：

- `vllm_ascend/ops/linear.py`

在 `AscendLinearBase.__init__()` 里，如果传入了 `quant_config`，就会执行：

```python
self.quant_method = quant_config.get_quant_method(self, prefix=prefix)
```

这说明线性层的 `quant_method` 绑定发生在层对象初始化阶段，不是在更后面的 `model_runner` 或前向阶段临时决定的。

### 7.2 Embedding

相关文件：

- `vllm_ascend/ops/vocab_parallel_embedding.py`

`AscendVocabParallelEmbedding.__init__()` 里也会做同样的事情：

```python
quant_method = quant_config.get_quant_method(self, prefix=prefix)
```

如果返回 `None`，则回退到 `UnquantizedEmbeddingMethod()`。

这里还保留了一层 embedding 能力检查逻辑：

- 会通过 `method_has_implemented_embedding(...)` 检查 method 是否具备 `embedding()` 接口能力

也就是说，Embedding 分支不只是“名字不同的 Linear”，它在接口能力上也有自己的约束。

### 7.3 FusedMoE

相关文件：

- `vllm_ascend/ops/fused_moe/fused_moe.py`

`AscendFusedMoE.__init__()` 里，如果存在 `quant_config`，就会执行：

```python
self.quant_method = self.quant_config.get_quant_method(self, self.layer_name)
```

然后立刻基于这个 method 去做：

- `supports_eplb` 注入
- expert 相关量化权重创建
- MoE 初始化流程的后续配置

这说明 MoE 分支的量化 method 不是一个“纯前向细节”，它还会影响 MoE 初始化阶段的能力开关。

### 7.4 Attention

Attention 分支同样由 `get_quant_method()` 负责选择，只是分支条件不是 `LinearBase`，而是：

- 当前层类型是 `Attention`
- `quant_description` 里存在 `fa_quant_type`

它返回的是 `AscendKVCacheMethod(...)`，后续由 attention quant scheme 自己处理权重创建和前向调用。

## 8. Adapter 层：为什么不直接把 scheme 挂到 layer 上

相关文件：

- `vllm_ascend/quantization/method_adapters.py`

`AscendModelSlimConfig` 返回的不是裸 scheme，而是 adapter。原因是：

- vLLM 对不同层类型期望的是统一 method 接口
- 具体 Ascend scheme 只关心本身的量化逻辑
- adapter 负责把“vLLM 层对象”与“Ascend scheme”拼起来

可以理解成：

```text
Config 负责“选谁”
adapter 负责“怎么接”
scheme 负责“怎么做”
```

### 8.1 `AscendLinearMethod`

它主要负责 3 件事：

1. `create_weights()`：根据 scheme 提供的权重、per-tensor 参数、per-channel 参数、per-group 参数，在 layer 上注册 `Parameter`。
2. `process_weights_after_loading()`：让 scheme 在权重真正加载完成后做二次处理。
3. `apply()`：前向时选择正确的 TP rank / comm group，再调用 scheme 的 `apply()`。

这层适配里还有一些运行时细节：

- packed 权重会补 `packed_dim` / `packed_factor`
- `PerTensorScaleParameter` 会单独注册
- `RowParallelLinear` 会根据 `o_proj`、`down_proj`、`flashcomm2` 等路径切换 TP group

换句话说，scheme 只需要表达“我需要哪些量化参数、我怎么执行”，而不必关心 vLLM 层对象的参数注册格式。

### 8.2 `AscendFusedMoEMethod`

它负责把 MoE scheme 接到 vLLM 的 `FusedMoEMethodBase` 上。

重点包括：

- 注册 expert 权重
- 注册 dynamic quant 参数
- 暴露 `supports_eplb`
- 把 MoE 前向所需的一大串参数原样转发给 scheme

MoE 场景下 adapter 的价值更明显，因为上层 method 接口和底层量化 scheme 的参数面都更复杂。

### 8.3 `AscendKVCacheMethod`

它的职责最纯粹：

- `create_weights()`
- `process_weights_after_loading()`
- `apply()`

都直接转发给 attention scheme。

这里没有像 linear 那样的参数注册拆分，说明 attention 量化的权重和状态组织方式更适合藏在具体 scheme 里。

### 8.4 `AscendEmbeddingMethod`

`AscendEmbeddingMethod` 本质上继承自 `AscendLinearMethod`，只是语义上明确它被用于 embedding 层。

所以 embedding 量化并没有额外再造一套参数注册流程，而是复用了 linear adapter 的大部分逻辑。

## 9. Scheme 层：`quant_type` 最终如何落到具体实现

相关文件：

- `vllm_ascend/quantization/methods/registry.py`
- `vllm_ascend/quantization/methods/__init__.py`
- `vllm_ascend/quantization/methods/`

scheme 的注册表非常直接：

```python
_SCHEME_REGISTRY[(quant_type, layer_type)] = SchemeClass
```

因此 `create_scheme_for_layer(...)` 的选择逻辑也很直接：

1. 从 `quant_description` 中解析出这一层的 `quant_type`
2. 结合当前分支的 `layer_type`
3. 用 `(quant_type, layer_type)` 去 registry 查类
4. 实例化 scheme

例如：

- `(W8A8, linear)` -> 某个 Linear scheme
- `(W8A8_DYNAMIC, moe)` -> 某个 MoE scheme

这个分层的好处是很明显的：

- `AscendModelSlimConfig` 不需要知道每一种量化算法的实现细节
- scheme 也不需要知道模型结构 prefix 映射、fused 层展开这些“上游语义问题”

## 10. 围绕 `AscendModelSlimConfig` 这条路线的“翻译工作”

如果从整条接入路线看，可以把关键翻译动作概括成 4 类：

### 10.1 从“模型目录状态”翻译成“量化方法”

- 有 `quant_model_description.json`
- 推出 `quantization = "ascend"`

这一步发生在自动探测阶段，由 `vllm_ascend/quantization/utils.py` 负责。

### 10.2 从“JSON 描述”翻译成“层级语义”

- `prefix.weight -> quant_type`
- `fa_quant_type -> attention quant`
- `FLOAT -> skip quantization`

### 10.3 从“模型命名差异”翻译成“可查询 prefix”

- `quant_prefix_mapper()`
- `packed_modules_model_mapping`
- `_apply_extra_quant_adaptations()`

其中 `_apply_extra_quant_adaptations()` 目前额外处理了两类兼容 key：

- `shared_head`
- `weight_packed -> weight`

这一步是为了让运行时查找能兼容不同模型或工具链输出的 key 变化。

### 10.4 从“字符串量化类型”翻译成“method 对象”

- `W8A8_DYNAMIC`
- `W4A8`
- `W8A16`

最终都要落成某个可执行的：

- `AscendLinearMethod(...)`
- `AscendKVCacheMethod(...)`
- `AscendFusedMoEMethod(...)`
- `AscendEmbeddingMethod(...)`

## 11. 从扩展角度看，这条链路的改动点在哪

如果后面要继续扩展 ModelSlim 接入，通常会落在下面几类位置。

### 11.1 新增一种量化类型

例如要新增一种新的 `quant_type`，通常需要：

1. 在 `vllm_ascend/quantization/methods/` 下实现 scheme
2. 用 `@register_scheme(quant_type, layer_type)` 注册
3. 确认 `quant_model_description.json` 会为相关层产出这个字符串

一般不需要改 `AscendModelSlimConfig` 主体逻辑，因为它本来就只负责“解析字符串并查 registry”。

### 11.2 新增一种模型结构

如果某个新模型的层前缀命名和 ModelSlim 输出对不上，通常需要改：

- `QUANT_MODEL_PREFIX_MAPPINGS`
- `packed_modules_model_mapping`
- 必要时在 `get_quant_method()` 里补模型特例

这种场景最典型，因为量化能力本身可能已经有了，问题只是“运行时 prefix 找不到描述文件里的 key”。

### 11.3 新增一种层类型

如果未来需要给当前分支之外的层类型加量化支持，通常需要同时改三处：

1. `AscendModelSlimConfig.get_quant_method()` 增加新的 layer 分支
2. 增加对应 adapter
3. 增加对应 scheme 注册

## 12. 常见报错点，其实都能从这条链路上定位

### 12.1 找不到 `quant_model_description.json`

现象：

- 用户显式传了 `--quantization ascend`
- 但模型目录里没有 ModelSlim 配置文件

定位：

- `AscendModelSlimConfig.maybe_update_config()`

这是配置加载阶段就会抛出的错误，说明还没进入层绑定和前向阶段。

### 12.2 fused 层 shard 量化状态不一致

现象：

- 某个 fused 层对应的 shard 有的 `FLOAT`
- 有的是 `INT8` / `W8A8_DYNAMIC` 等量化类型

定位：

- `get_linear_quant_type()`
- `is_layer_skipped_ascend()`

这类错误本质是描述文件自相矛盾，不是前向算子本身的问题。

### 12.3 `quant_type + layer_type` 不支持

现象：

- 配置文件里给出了某种量化类型
- 但 registry 查不到对应 scheme

定位：

- `create_scheme_for_layer()`
- `get_scheme_class()`

这通常意味着：

- 量化描述文件使用了当前 Ascend 侧还没接入的类型
- 或者接入了 scheme，但没有完成注册

### 12.4 用户指定值与自动探测值不一致

现象：

- 自动探测出来是 `"ascend"`
- 用户显式指定了别的 `--quantization`

定位：

- `maybe_auto_detect_quantization()`

这里不会强改配置，只会告警并尊重用户输入。

## 13. 推荐读代码顺序

如果你想顺着调用链读一遍，建议按下面顺序：

1. `vllm_ascend/platform.py`
2. `vllm_ascend/quantization/utils.py`
3. `vllm/vllm/config/vllm.py`
4. `vllm/vllm/model_executor/model_loader/weight_utils.py`
5. `vllm_ascend/quantization/modelslim_config.py`
6. `vllm_ascend/quantization/method_adapters.py`
7. `vllm_ascend/quantization/methods/registry.py`
8. `vllm_ascend/quantization/methods/`
9. `vllm_ascend/ops/linear.py`
10. `vllm_ascend/ops/fused_moe/fused_moe.py`
11. `vllm_ascend/ops/vocab_parallel_embedding.py`

## 14. 最短总结

如果只记一件事，可以记这句：

> `AscendModelSlimConfig` 的作用，就是把 ModelSlim 生成的 `quant_model_description.json` 转成 vLLM 每一层可直接使用的 `quant_method`；中间通过自动探测、prefix 映射、packed 层映射、scheme registry 和 method adapter 完成对接。
