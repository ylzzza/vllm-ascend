---
orphan: true
---

# vLLM Ascend 量化接入源码走读

这份文档不是用户使用指南，而是从源码角度说明 `vllm-ascend` 是怎样把量化能力接入到 `vllm` 主流程中的。

如果你只想先抓住主结论，可以先记住这一句：

> `vllm-ascend` 并没有在 `model_runner` 里额外发明一套量化框架，而是复用了 vLLM 的 `QuantizationConfig -> get_quant_method -> layer.quant_method` 这条主链，只是在平台初始化、量化配置类、量化方法适配器、量化 scheme 实现这几个关键点替换成了 Ascend 版本。

## 1. 先看整体分层

从高到低，可以把 `vllm-ascend` 的量化接入分成 5 层：

1. 平台层：让 vLLM 知道 Ascend 支持哪些量化方法，并在启动时注册它们。
2. 配置层：把 `--quantization ascend` 或自动探测出来的量化方法，变成 `vllm_config.quant_config`。
3. 层绑定层：在模型初始化时，为每个 `Linear` / `Attention` / `FusedMoE` / `Embedding` 选择对应的 `quant_method`。
4. 适配层：把 vLLM 标准接口适配到 Ascend 的量化实现。
5. 算法实现层：真正的 `W8A8`、`W4A8`、`W8A16` 等量化算法，以及对应的 NPU 算子调用。

你可以把整个过程理解成：

```text
NPUPlatform
  -> 注册 QuantizationConfig
  -> 决定 model_config.quantization
  -> 构造 vllm_config.quant_config
  -> 模型初始化时 quant_config.get_quant_method(...)
  -> layer.quant_method = AscendXXXMethod(...)
  -> scheme.apply(...) 调用 Ascend 量化算子
```

## 2. 平台启动时，Ascend 先把量化类注册进 vLLM

入口在：

- `vllm_ascend/platform.py`
- `NPUPlatform.pre_register_and_update()`

这个函数做了两件和量化直接相关的事情：

1. 把 `ascend` 添加进 CLI 的 `--quantization` 可选项。
2. 导入 Ascend 的量化配置类，让它们在导入时完成注册。

关键代码逻辑：

```python
if parser is not None:
    quant_action = parser._option_string_actions.get("--quantization")
    ...
    quant_action.choices.append("ascend")

from vllm_ascend.quantization import (
    AscendCompressedTensorsConfig,
    AscendModelSlimConfig,
)
```

这里“导入即注册”的关键依赖是 vLLM 的装饰器：

```python
@register_quantization_config("ascend")
class AscendModelSlimConfig(...):
    ...
```

以及：

```python
@register_quantization_config("compressed-tensors")
class AscendCompressedTensorsConfig(...):
    ...
```

对应文件：

- `vllm/vllm/model_executor/layers/quantization/__init__.py`
- `vllm_ascend/quantization/modelslim_config.py`
- `vllm_ascend/quantization/compressed_tensors_config.py`

### 2.1 `register_quantization_config` 干了什么

vLLM 提供的 `register_quantization_config()` 会把“量化方法字符串”映射到具体的 `QuantizationConfig` 类上。

例如：

- `"ascend"` -> `AscendModelSlimConfig`
- `"compressed-tensors"` -> `AscendCompressedTensorsConfig`

注册成功之后，后面只要 vLLM 看到 `model_config.quantization == "ascend"`，就能反查到对应的配置类。

### 2.2 Ascend 为什么要覆盖 `compressed-tensors`

`vllm-ascend` 不只是新增了 `ascend` 这一种量化方式，它还重写了 `compressed-tensors` 在 Ascend 平台上的实现。

在 `vllm_ascend/quantization/compressed_tensors_config.py` 里，先把原本的 `compressed-tensors` 从方法列表里移除，再注册 Ascend 版本：

```python
if "compressed-tensors" in QUANTIZATION_METHODS:
    QUANTIZATION_METHODS.remove("compressed-tensors")

@register_quantization_config("compressed-tensors")
class AscendCompressedTensorsConfig(...):
    ...
```

这样做的含义是：

- 在 CUDA 上，`compressed-tensors` 还是原生 vLLM 的实现。
- 在 Ascend 上，`compressed-tensors` 会走 `vllm-ascend` 自己的实现分支。

## 3. 量化方法是怎么确定的

量化方法的来源有两条：

1. 用户显式指定。
2. Ascend 平台自动探测。

### 3.1 用户显式指定

最直观的路径是：

```bash
vllm serve ... --quantization ascend
```

或者离线：

```python
LLM(..., quantization="ascend")
```

这时 `model_config.quantization` 会直接被设置成 `"ascend"`。

### 3.2 Ascend 自动探测

自动探测入口在：

- `vllm_ascend/platform.py`
- `NPUPlatform.check_and_update_config()`

它会调用：

- `vllm_ascend/quantization/utils.py`
- `maybe_auto_detect_quantization(vllm_config)`

探测规则很轻量，只看 JSON 类配置文件，不检查权重本体：

1. 如果模型目录里有 `quant_model_description.json`，判定为 `ascend`。
2. 如果 `config.json` 里的 `quantization_config.quant_method == "compressed-tensors"`，判定为 `compressed-tensors`。
3. 两者都没有，就认为不是量化模型。

也就是说：

- **ModelSlim** 模型一般需要 `quantization="ascend"`，或者依赖自动探测补上。
- **LLM-Compressor** 模型一般会自动识别成 `compressed-tensors`，通常不需要额外传 `--quantization ascend`。

### 3.3 自动探测为什么要“重建” `quant_config`

这是一个很容易忽略的细节。

`maybe_auto_detect_quantization()` 执行时，`VllmConfig` 往往已经创建完成了。此时如果一开始 `model_config.quantization` 是 `None`，那么 `vllm_config.quant_config` 也已经被初始化成 `None` 了。

所以自动探测到量化方法以后，Ascend 不能只改：

```python
model_config.quantization = detected
```

还必须重新执行一次：

```python
vllm_config.quant_config = VllmConfig._get_quantization_config(...)
```

否则后面的模型初始化阶段仍然拿不到真正的量化配置对象。

## 4. `quant_config` 是怎么构造出来的

真正把字符串量化方法变成对象的逻辑，仍然在 vLLM 主线里：

- `vllm/config/vllm.py`
- `VllmConfig._get_quantization_config()`

整体流程是：

```text
model_config.quantization
  -> get_quant_config(model_config, load_config)
  -> get_quantization_config("ascend" / "compressed-tensors")
  -> 对应 QuantizationConfig.from_config(...)
  -> 得到 vllm_config.quant_config
```

### 4.1 `ascend` 路线：`AscendModelSlimConfig`

`AscendModelSlimConfig` 对应的是 Ascend 自己的 ModelSlim 量化格式。

它有两个很重要的特点：

#### 特点 A：量化描述文件是 `quant_model_description.json`

这个文件不是标准 HuggingFace `quantization_config`，所以它的加载方式和普通量化方法不完全一样。

#### 特点 B：它故意让 `get_config_filenames()` 返回空列表

也就是说，它不让 vLLM 走默认的“从预设文件名里找量化配置”的那条路径，而是把真正的读取放在 `maybe_update_config()` 里自己做。

这样做的目的很直接：

- 避免 vLLM 抛出不友好的“找不到 ascend 配置文件”报错。
- 改由 `vllm-ascend` 自己给出更明确、更面向用户的错误信息。
- 

### 4.2 `compressed-tensors` 路线：`AscendCompressedTensorsConfig`

这一条更贴近 vLLM 原生逻辑。

它会从 HuggingFace 配置里的 `quantization_config` 或 `compression_config` 中解析：

- `config_groups`
- `weights`
- `input_activations`
- `format`
- `ignore`

然后构建出一张 `target_scheme_map`：

```text
层名 / target -> 该层对应的量化 scheme 配置
```

后面在 `get_quant_method()` 时，再根据层类型和层名前缀，把这一层映射到实际的 `linear_scheme` 或 `moe_scheme`。

## 5. 模型初始化时，量化方法是怎么绑定到每一层上的

很多人会以为量化是在 `model_runner_v1.py` 里决定的，但实际上不是。

真正的绑定时机发生在模型初始化阶段：

- `vllm.model_executor.model_loader.utils.initialize_model()`

如果 `vllm_config.quant_config` 不为空，会先做：

```python
configure_quant_config(vllm_config.quant_config, model_class)
```

然后把 `quant_config` 传给模型构造函数。

### 5.1 Linear 层

在 `vllm/model_executor/layers/linear.py` 里，`LinearBase.__init__()` 会做：

```python
if quant_config is None:
    self.quant_method = UnquantizedLinearMethod()
else:
    self.quant_method = quant_config.get_quant_method(self, prefix=prefix)
```

也就是说：

- 有量化配置时，真正决定这一层量化方式的是 `quant_config.get_quant_method(...)`
- 没有量化配置时，直接退化成非量化路径

### 5.2 Attention 层

Attention 的接入点不在 `LinearBase`，而是在：

- `vllm/model_executor/layers/attention/attention.py`
- `_init_kv_cache_quant()`

这里会根据 `quant_config.get_quant_method(layer, prefix)` 的返回值决定：

- 是否为 attention/KV cache 创建量化相关权重
- 是否将 `layer.quant_method` 设置为 `BaseKVCacheMethod` 的子类

### 5.3 FusedMoE 层

在：

- `vllm/model_executor/layers/fused_moe/layer.py`

中，MoE 层会在初始化时做：

```python
quant_method = self.quant_config.get_quant_method(self, prefix)
```

如果没有拿到量化方法，就退回 `UnquantizedFusedMoEMethod`；如果拿到了，就走量化 MoE 的创建和执行路径。

## 6. Ascend 的 `get_quant_method()` 到底返回了什么

这一步是 Ascend 量化接入的核心。

### 6.1 ModelSlim 路线

`AscendModelSlimConfig.get_quant_method()` 会根据：

- `layer` 的类型
- `prefix`
- `model_type`
- `packed_modules_model_mapping`
- `quant_model_description.json`

来决定当前层应该拿到哪一种方法对象。

它大致会返回：

- `AscendLinearMethod`
- `AscendKVCacheMethod`
- `AscendFusedMoEMethod`
- `AscendEmbeddingMethod`
- 对应的非量化实现

#### 这里有两个容易忽略的点

##### 点 A：prefix 可能会先做映射

某些模型在 HuggingFace 结构和 vLLM 结构下，层名前缀不完全一致，所以 `quant_prefix_mapper()` 会先把量化描述文件里的名字和 vLLM 层名对齐。

##### 点 B：fused module 需要特殊处理

比如：

- `qkv_proj`
- `gate_up_proj`
- `experts`

这类 fused module 在权重文件里可能拆成多个 shard，`packed_modules_model_mapping` 的作用就是保证这类 fused 层在量化判断和加载时能保持一致。

### 6.2 `compressed-tensors` 路线

`AscendCompressedTensorsConfig.get_quant_method()` 更像是：

1. 根据 `prefix` 找到当前层匹配的 scheme
2. 判断它是 linear 还是 moe
3. 构造出对应的 `AscendLinearMethod` 或 `AscendFusedMoEMethod`
4. 如果当前层没有匹配到量化 scheme，就退回非量化方法

这里没有像 ModelSlim 那样显式依赖 `quant_model_description.json`，而是依赖 HuggingFace 配置里的 `quantization_config`。

## 7. 方法适配器层：把 vLLM 接口接到 Ascend 实现

`vllm-ascend` 并不是让 `QuantizationConfig` 直接返回最底层算法类，而是先包一层适配器：

- `AscendLinearMethod`
- `AscendKVCacheMethod`
- `AscendFusedMoEMethod`

文件在：

- `vllm_ascend/quantization/method_adapters.py`

这样做的好处是，最底层的算法类只需要关心“本算法怎么拿权重、怎么后处理、怎么 apply”，而不需要关心 vLLM 上层的参数注册方式、TP rank 选择方式、模块类型差异等胶水逻辑。

### 7.1 `AscendLinearMethod` 负责什么

它主要做三件事：

1. `create_weights()`
   - 向 layer 上注册量化权重、scale、offset 等参数
2. `process_weights_after_loading()`
   - 调用底层 scheme 的权重后处理逻辑
3. `apply()`
   - 在 forward 时调用底层 scheme 的矩阵乘实现

此外，它还会根据：

- `o_proj`
- `down_proj`
- 是否启用特定 TP 通信组

来决定当前层使用哪个 TP rank 语义。

### 7.2 `AscendKVCacheMethod` 负责什么

它是 attention 量化的适配层，负责把 vLLM attention 层的：

- `query`
- `key`
- `value`
- `kv_cache`
- `attn_metadata`

这些标准输入传给 Ascend 的 attention quant scheme。

### 7.3 `AscendFusedMoEMethod` 负责什么

它负责：

- 创建量化 MoE 权重
- 注册动态量化相关参数
- 在 forward 时调用底层 MoE quant scheme

## 8. 最底层的量化算法实现在哪里

真正的量化算法并不在 `method_adapters.py` 里，而在：

- `vllm_ascend/quantization/methods/`

这个目录中。

这里又分两层：

1. `registry.py`
   - 维护 `(quant_type, layer_type) -> SchemeClass` 的注册表
2. 各种算法文件
   - `w8a8_dynamic.py`
   - `w4a8.py`
   - `w8a16.py`
   - `w4a16.py`
   - `w8a8_static.py`
   - ...

例如：

```python
@register_scheme("W8A8_DYNAMIC", "linear")
class AscendW8A8DynamicLinearMethod(...):
    ...
```

或者：

```python
@register_scheme("W4A8_DYNAMIC", "moe")
class AscendW4A8DynamicFusedMoEMethod(...):
    ...
```

最终，当 `create_scheme_for_layer(...)` 或 `_get_linear_scheme(...)` 判断出某一层的量化类型是：

- `W8A8_DYNAMIC`
- `W4A8_DYNAMIC`
- `W8A16`
- `W4A16`

它就会去 registry 里拿到对应的 scheme 类实例。

### 8.1 这些 scheme 类通常要实现什么

通常至少包括：

- `get_weight(...)`
- `get_pertensor_param(...)`
- `get_perchannel_param(...)`
- `get_pergroup_param(...)`
- `process_weights_after_loading(...)`
- `apply(...)`

也就是说，scheme 类本质上描述的是：

> 这个量化算法在 Ascend 上，权重长什么样、scale 怎么组织、权重加载后要不要重排、forward 时怎么调用 NPU 算子。

## 9. `model_runner_v1` 和量化是什么关系

`model_runner_v1.py` 本身不是量化接入的入口，它更多是“使用已经初始化完成的模型”。

真正相关的点主要只有一个：

- `NPUModelRunner.load_model()`

里面会调用：

```python
self.model = get_model(vllm_config=self.vllm_config)
```

而 `get_model(...)` 触发的模型构造过程中，量化配置、量化方法绑定、量化权重创建就都已经完成了。

所以更准确地说：

- `model_runner` 不负责决定“要不要量化”
- `model_runner` 也不负责决定“某一层用哪种量化算法”
- `model_runner` 负责执行一个已经按 Ascend 量化方式构建好的模型

## 10. ModelSlim 和 LLM-Compressor 的差异

为了避免把两条线混在一起，可以直接记这张表：

| 维度 | ModelSlim | LLM-Compressor |
| --- | --- | --- |
| 对应 `quantization` 字符串 | `ascend` | `compressed-tensors` |
| 主要配置来源 | `quant_model_description.json` | `config.json` 中的 `quantization_config` / `compression_config` |
| 对应配置类 | `AscendModelSlimConfig` | `AscendCompressedTensorsConfig` |
| 选择量化 scheme 的主要依据 | 权重量化描述字典 | `config_groups -> target_scheme_map` |
| 常见使用方式 | 显式传 `--quantization ascend`，或依赖自动探测 | 通常自动识别，不一定需要手工传参 |
| 是否是 Ascend 自有格式 | 是 | 否，属于通用格式，但在 Ascend 上用了自定义实现 |

## 11. 源码阅读建议

如果你后面准备继续顺着代码深挖，推荐按下面顺序读：

1. `vllm_ascend/platform.py`
   - 先看 `pre_register_and_update()` 和 `check_and_update_config()`
2. `vllm_ascend/quantization/utils.py`
   - 看自动探测是怎么补 `quant_config` 的
3. `vllm_ascend/quantization/modelslim_config.py`
   - 看 `get_quant_method()` 和 `maybe_update_config()`
4. `vllm_ascend/quantization/compressed_tensors_config.py`
   - 看 `target_scheme_map` 怎么构造
5. `vllm_ascend/quantization/method_adapters.py`
   - 看标准 vLLM 接口是怎么接到底层 scheme 的
6. `vllm_ascend/quantization/methods/registry.py`
   - 看 scheme 注册方式
7. 任选一个具体算法文件
   - 例如 `w8a8_dynamic.py` 或 `w4a8.py`
8. 最后回头看 `vllm_ascend/worker/model_runner_v1.py`
   - 这时再看 `load_model()` 和 forward 路径，会更容易把“初始化期”和“运行期”分开

## 12. 最后用一句话收束

`vllm-ascend` 接入量化的方式可以概括成：

> 在平台初始化时注册 Ascend 量化配置类，在配置阶段决定 `quantization` 和 `quant_config`，在模型构造阶段由 `quant_config.get_quant_method()` 把每一层绑定到 Ascend 的量化方法适配器，再由适配器把调用落到 `quantization/methods/` 下的具体 NPU 量化实现上。

