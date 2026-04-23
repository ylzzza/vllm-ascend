---
orphan: true
---

# vLLM Ascend KV Cache 量化接入源码走读

这份文档只讨论 `vllm-ascend` 如何把 **KV Cache 量化** 接进 vLLM 主流程。

重点覆盖两条实现路径：

- Dense Attention 的 `C8(INT8 KV cache)` 路径
- MLA / DSA 模型相关的 `fa_quant` / `Sparse C8` 路径

不展开：

- 普通线性层 / MoE 权重量化
- `compressed-tensors` 量化链路
- 具体 NPU 算子的数学细节

## 1. 一句话结论

`vllm-ascend` 没有绕开 vLLM 的 Attention / KV cache 主线，而是复用了上游的：

```text
Attention.__init__
  -> _init_kv_cache_quant(layer, quant_config, prefix)
  -> quant_config.get_quant_method(layer, prefix)
  -> BaseKVCacheMethod.create_weights / process_weights_after_loading
  -> attention backend forward
```

Ascend 做的事情主要有四类：

1. 在 `AscendModelSlimConfig.get_quant_method()` 里识别哪些 Attention 层需要 KV cache 量化。
2. 返回 `AscendKVCacheMethod(...)`，把 vLLM 的通用接口适配到 Ascend 自己的 Attention quant scheme。
3. 在 scheme 里注册额外参数，例如 `k_cache_scale` / `v_cache_scale` / `offset`。
4. 在 Ascend attention backend 里真正执行 `量化 -> 写 cache -> 解量化 / 直接 antiquant -> attention`。

如果再压缩成一句：

> vLLM 负责提供 KV cache 量化的“挂点”，`vllm-ascend` 负责决定哪些层命中、需要哪些参数，以及 NPU 上怎么真正跑起来。

## 2. 先建立一个整体心智模型

可以把这条链路拆成 5 层：

1. 上游入口层：`Attention` 初始化时调用 `_init_kv_cache_quant(...)`
2. 配置选择层：`AscendModelSlimConfig.get_quant_method(...)`
3. 适配层：`AscendKVCacheMethod`
4. scheme 层：`AscendC8KVCacheAttentionMethod`、`AscendFAQuantAttentionMethod`、`AscendSFAQuantAttentionMethod`
5. backend 层：`AscendC8AttentionBackendImpl`、`AscendMLABackendImpl`

整体调用关系大致如下：

```text
模型初始化
  -> Attention.__init__()
  -> _init_kv_cache_quant(self, quant_config, prefix)
  -> quant_config.get_quant_method(self, prefix)
  -> AscendModelSlimConfig.get_quant_method(...)
  -> AscendKVCacheMethod(...)
  -> scheme.create_weights(layer)

权重加载
  -> AutoWeightsLoader / model.load_weights(...)
  -> scheme 注册的 weight_loader
  -> patch_gqa_c8.py 补充加载 C8 scale / offset

运行时
  -> Attention.forward(...)
  -> layer.impl.forward(...)
  -> AscendC8AttentionBackendImpl.forward(...)
  -> 量化新 K/V
  -> reshape_and_cache(...)
  -> 根据 attn_state 走 decode / prefill / chunked prefill 分支
```

## 3. 上游 vLLM 给了什么挂点

### 3.1 `Attention.__init__()` 会初始化 KV cache 量化

Dense Attention 入口在：

- `vllm/vllm/model_executor/layers/attention/attention.py`

核心点有两个：

1. `Attention` 初始化时会确定 `kv_cache_dtype`、attention backend 和 backend impl。
2. `_init_kv_cache_quant(layer, quant_config, prefix)` 会尝试从 `quant_config` 获取当前层的 KV cache 量化方法。

可以把它理解成：

```text
Attention 层创建好了
  -> 问 quant_config：我这层要不要接 KV cache quant？
  -> 如果要，就把 quant_method 绑定到 layer 上
  -> quant_method.create_weights(layer)
```

### 3.2 vLLM 原生的抽象是 `BaseKVCacheMethod`

上游的 `BaseKVCacheMethod` 负责提供一套统一接口：

- `create_weights(layer)`
- `process_weights_after_loading(layer)`
- `apply(...)`

它本身更偏通用抽象，尤其是面向 `fp8` 这类需要 `q_scale` / `k_scale` / `v_scale` 的路径。

Ascend 并没有重写整个协议，而是继续沿用这个基类，再在自己的 adapter / scheme 里做扩展。

## 4. Ascend 是怎么把 KV Cache 量化接进来的

### 4.1 适配层：`AscendKVCacheMethod`

文件：

- `vllm_ascend/quantization/method_adapters.py`

`AscendKVCacheMethod` 的职责很简单：

- 自己不实现量化算法
- 只负责把 vLLM 调进来的 `create_weights / process_weights_after_loading / apply`
  转发给具体的 `AscendAttentionScheme`

也就是说，它是一个壳：

```text
vLLM 只认识 QuantizeMethodBase / BaseKVCacheMethod
Ascend 想接自己的一套 attention quant scheme
=> 用 AscendKVCacheMethod 做中间适配
```

### 4.2 配置层：`AscendModelSlimConfig.get_quant_method()`

文件：

- `vllm_ascend/quantization/modelslim_config.py`

这里是整条链路最关键的分派入口。

对 Attention 来说，主要有三种分支：

1. `is_fa_quant_layer(prefix)` 或 `is_indexer_quant_layer(prefix)`：
   返回 `AscendKVCacheMethod(create_scheme_for_layer(...))`
2. `quant_description["kv_cache_type"] == "C8"`：
   返回 `AscendKVCacheMethod(AscendC8KVCacheAttentionMethod(...))`
3. 其他情况：
   当前层不走 Ascend 的 KV cache 量化分支

这三种分支对应的含义可以这样理解：

- `kv_cache_type == "C8"`：
  主要是 **Dense Attention / GQA** 的 INT8 KV cache 路径
- `fa_quant_type`：
  主要是 **MLA** 相关的 attention quant 路径
- `indexer_quant_type`：
  主要是 **DSA / Sparse indexer** 相关的量化路径

## 5. Dense Attention 的 C8 接入链路

这一节是最值得先读透的主线。

### 5.1 命中条件

`AscendModelSlimConfig.get_quant_method()` 中，如果：

```python
self.quant_description.get("kv_cache_type") == "C8"
```

当前层又是 `AttentionLayerBase`，就会返回：

```python
AscendKVCacheMethod(AscendC8KVCacheAttentionMethod(...))
```

这代表：

- 当前层的 KV cache 不是普通 BF16/FP16 存储
- 而是要走 Ascend 定制的 `C8 INT8 KV cache` 路径

### 5.2 scheme 初始化时做了什么

文件：

- `vllm_ascend/quantization/methods/kv_c8.py`

`AscendC8KVCacheAttentionMethod.create_weights(layer)` 里做了三件关键事：

1. 在非 KV producer 场景下，把 `layer.kv_cache_torch_dtype` 设成 `torch.int8`
2. 把 `layer.impl` 的类切换成 `AscendC8AttentionBackendImpl`
3. 在 layer 上注册四个参数

具体是：

- `k_cache_scale`
- `k_cache_offset`
- `v_cache_scale`
- `v_cache_offset`

这四个参数就是 C8 KV cache 的核心元数据。

它们描述的不是普通线性层权重，而是：

- K cache 的反量化 scale / offset
- V cache 的反量化 scale / offset

### 5.3 为什么要打 `patch_gqa_c8.py`

文件：

- `vllm_ascend/patch/worker/patch_gqa_c8.py`

这是 Dense C8 路径里非常关键、也很容易忽略的一步。

问题在于：

- C8 模型里的 KV cache scale / offset 张量
- 在 checkpoint 里的名字通常是：
  - `k_proj.kv_cache_scale`
  - `k_proj.kv_cache_offset`
  - `v_proj.kv_cache_scale`
  - `v_proj.kv_cache_offset`
- 这些名字不属于上游 vLLM 默认会识别的参数集合

如果不打补丁，这些张量会在加载时被悄悄忽略。

Ascend 的解决办法是：

1. `AscendModelSlimConfig.get_cache_scale(name)` 先把 checkpoint 名字映射到 layer 内部参数名
2. `patch_gqa_c8.py` 再 hook 掉部分模型的 `load_weights(...)`
3. 在权重流进入原始 loader 之前，先把这些 C8 scale / offset 张量拦下来，塞进：
   - `attn.k_cache_scale`
   - `attn.k_cache_offset`
   - `attn.v_cache_scale`
   - `attn.v_cache_offset`

如果没有这一步：

- cache 还是会被量化成 `int8`
- 但 decode / prefill 时无法正确反量化
- 最后表现为输出明显异常或精度严重下降

### 5.4 runtime 主入口：`AscendC8AttentionBackendImpl.forward()`

文件：

- `vllm_ascend/attention/attention_v1.py`

这是 Dense C8 的真正运行时入口。

它的执行顺序大致是：

```text
1. _prepare_c8_scales(layer, device)
2. 如果当前步有新 key/value：
   2.1 _quantize_kv_to_int8(...)
   2.2 reshape_and_cache(...)
3. 按 attn_state 选择具体前向分支
```

其中 `_prepare_c8_scales(...)` 会做两件事：

1. 把 `k_cache_scale / offset`、`v_cache_scale / offset` 按 TP 分片
2. 预先整理成 NPU FIA 算子直接能吃的 antiquant 形状

例如它会构造：

- `layer._c8_k_aq_scale`
- `layer._c8_k_aq_offset`
- `layer._c8_v_aq_scale`
- `layer._c8_v_aq_offset`

这些张量会在 decode fast path 中直接传给
`torch_npu.npu_fused_infer_attention_score(...)`。

### 5.5 新产生的 K/V 是怎么量化进 cache 的

函数：

- `AscendC8AttentionBackendImpl._quantize_kv_to_int8(...)`

公式很直接：

```text
k_int8 = round(k_float / k_scale + k_offset)
v_int8 = round(v_float / v_scale + v_offset)
```

代码里为了省一次除法，会先算：

- `inv_scale = 1.0 / scale`

所以实际写法是：

```python
round(actual_key * layer._c8_k_inv_scale + layer._c8_k_offset)
round(actual_value * layer._c8_v_inv_scale + layer._c8_v_offset)
```

随后再 `clamp` 到 `[-128, 127]` 并转成 `torch.int8`。

### 5.6 `reshape_and_cache(...)` 在这里扮演什么角色

`reshape_and_cache(...)` 不是 C8 专有函数，它是 attention backend 的通用步骤。

它的职责是：

- 把当前步的新 `key/value`
- 按 block / page 布局写进真正的 KV cache tensor

在 C8 路径里，它写进去的已经不是 BF16/FP16，而是量化后的 `int8` K/V。

所以可以把 Dense C8 的 runtime 理解成：

```text
当前步浮点 K/V
  -> 量化成 int8
  -> 按 paged KV cache 布局写入 cache
  -> 后续 decode / prefill 再从 cache 中读取并反量化
```

## 6. Dense C8 的三个前向分支

### 6.1 `_forward_c8_decode()`

作用：

- 处理 `DecodeOnly` 场景
- 直接消费 **paged INT8 KV cache**
- 不先把整段 cache gather 成 dense K/V

这是 C8 路径里最“原生”的 decode fast path。

它的关键特点是：

- 输入使用 `input_layout="BNSD"`
- `key` / `value` 直接来自 `self.key_cache` / `self.value_cache`
- 同时把 `key_antiquant_scale` / `offset`、`value_antiquant_scale` / `offset`
  直接交给 `npu_fused_infer_attention_score`

也就是说，这条路径不是：

```text
先整体反量化 KV cache
再做 attention
```

而是：

```text
算子直接读取 paged INT8 KV cache
边 antiquant 边做 attention
```

这就是它存在的意义：

- 少一次显式 gather / dequant
- 更贴近 decode 的 cache-native 访问方式
- 性能和访存都更合理

还有一个明显约束：

- `block_size` 必须是 `32` 的倍数

### 6.2 `_forward_c8_fused_infer_attention()`

作用：

- 处理 `PrefillNoCache` / `PrefillCacheHit` 这类 prefill 场景
- 统一走 `TND` 形式的 FIA 路径

它和 `_forward_c8_decode()` 最大的不同在于：

- decode 更适合直接吃 paged INT8 cache
- prefill 更适合拿到 dense K/V 后，按普通 attention 方式计算

所以 `_forward_c8_fused_infer_attention()` 的核心逻辑是：

1. 先用 `_get_fia_params(...)` 统一拿到
   - `key`
   - `value`
   - `block_table`
   - `actual_seq_lengths_kv`
2. 如果当前 `key.dtype == torch.int8`：
   - 若 `block_table is not None`，说明拿到的是 paged INT8 cache
     - 先 `_dequant_paged_kv_to_dense(...)`
   - 若 `block_table is None`，说明拿到的是连续 INT8 tensor
     - 直接按 scale / offset 做反量化
3. 最后把浮点 dense K/V 交给 `npu_fused_infer_attention_score(...)`

可以把它理解成：

```text
prefill 需要的是连续的 K/V 视图
所以先把量化 cache 还原成 dense K/V
再按 TND attention 正常算
```

### 6.3 `_forward_c8_chunked_prefill()`

作用：

- 处理 `ChunkedPrefill`

它本质上是上面两条路径的混合版：

- decode 那部分 token：
  继续走 paged INT8 cache + BNSD + antiquant
- prefill 那部分 token：
  走 dense K/V + TND

为什么要单独做一条函数，而不是复用前两个？

因为 `ChunkedPrefill` 的 batch 里同时存在：

- decode token
- prefill token

两部分的最佳执行方式不同，硬拼成一个统一 kernel 反而不合适，所以 Ascend 直接拆成“两段式”执行。

## 7. MLA / DSA 的 attention quant 与 Sparse C8

Dense C8 只覆盖了一部分模型。对 DeepSeek / GLM5 一类 MLA / DSA 模型，`vllm-ascend` 还接了另一条路径。

### 7.1 入口不是 `kv_cache_type == "C8"`

这条路径更多依赖：

- `fa_quant_type`
- `indexer_quant_type`

对应的 scheme 注册在：

- `AscendFAQuantAttentionMethod`
- `AscendSFAQuantAttentionMethod`

它们也在：

- `vllm_ascend/quantization/methods/kv_c8.py`

但和 Dense C8 不是同一条分支。

`create_scheme_for_layer(...)` 在 attention 场景下会优先看：

1. `prefix + ".indexer.quant_type"`
2. 全局 `fa_quant_type`
3. 全局 `indexer_quant_type`

然后再从 registry 里拿到对应的 scheme 类。

### 7.2 `AscendFAQuantAttentionMethod` 做了什么

它主要服务 MLA 的 `fa_quant` 路径。

它会给 layer 注册：

- `fa_q.scale`
- `fa_k.scale`
- `fa_v.scale`
- `fa_q.offset`
- `fa_k.offset`
- `fa_v.offset`

然后在 `process_weights_after_loading(...)` 里把这些参数整理成 MLA backend 更容易消费的形式，例如：

- `fak_descale_float`
- `fak_descale`
- `fak_offset`
- `quant_kscale`

后面 `mla_v1.py` 里的 fused 路径会直接用这些参数。

### 7.3 `AscendSFAQuantAttentionMethod` 做了什么

它主要服务 indexer 相关的动态 INT8 路径。

当前实现里主要会给 `indexer` 注册旋转矩阵：

- `indexer.q_rot`
- `indexer.k_rot`

也就是说，这条路径不是简单地把 Dense Attention 的 C8 再复制一遍，而是和 DSA / sparse 结构本身耦合。

### 7.4 `Sparse C8` 改的是 KV cache spec

文件：

- `vllm_ascend/patch/platform/patch_kv_cache_interface.py`

这里把上游 `MLAAttentionSpec` patch 成 `AscendMLAAttentionSpec`，新增了：

- `cache_sparse_c8`
- `c8_k_cache_dtype = torch.int8`
- `c8_k_scale_cache_dtype = torch.float16`

这意味着：

- MLA 场景下，KV cache 的物理布局可以不再只是普通浮点张量
- 当 `cache_sparse_c8=True` 时，KV cache tuple 会多出专门存放 sparse key 和 key scale 的条目

这条 patch 的意义，不是修改 attention 算法本身，而是：

> 把 “KV cache 里到底存什么、每页占多少字节、不同 entry 各自是什么 dtype” 这件事编码进 KV cache spec。

### 7.5 `ModelRunner` 怎样知道要创建 Sparse C8 的 KV cache

文件：

- `vllm_ascend/worker/model_runner_v1.py`
- `vllm_ascend/ascend_config.py`

`NPUModelRunner._get_kv_cache_spec()` 在 MLA 场景下会构造 `AscendMLAAttentionSpec`。

其中关键参数：

- `cache_sparse_c8=self.ascend_config.is_sparse_c8_layer(layer_name)`

也就是说，是否启用 Sparse C8，不是 backend 临时猜的，而是在 **KV cache 初始化阶段** 就已经决定了。

`AscendConfig` 里还有两层约束：

1. 需要 `additional_config["enable_sparse_c8"] = True`
2. 当前平台不能是 `A5`

此外，如果 `quant_description` 里存在 `.indexer.quant_type`，还会进一步按 layer 粒度过滤哪些层启用 Sparse C8。

### 7.6 MLA backend 怎样消费这些量化参数

文件：

- `vllm_ascend/attention/mla_v1.py`

MLA backend 里有个关键布尔值：

```python
self.fa_quant_layer = enable_fa_quant(self.vllm_config, self.layer_name)
```

如果命中：

- `self.dtype` 会切到 `torch.int8`
- `process_weights_after_loading(...)` 会走 `_process_weights_for_fused_fa_quant()`
- 后续 forward / graph capture 路径会带上 `fak_descale_float`、`quant_kscale` 等参数

所以 MLA 这条线和 Dense C8 的最大区别是：

- Dense C8：更像“标准 attention 的 KV cache int8 化”
- MLA / Sparse C8：更像“模型结构、KV cache spec、kernel 参数”一起变

## 8. 一个完整的 Dense C8 调用链

如果只看 Dense Attention C8，可以把整条链路压成下面这个流程：

```text
1. 模型构建
   Attention.__init__()
     -> _init_kv_cache_quant(...)
     -> quant_config.get_quant_method(...)
     -> AscendModelSlimConfig.get_quant_method(...)
     -> AscendKVCacheMethod(AscendC8KVCacheAttentionMethod)

2. 创建参数
   AscendC8KVCacheAttentionMethod.create_weights(layer)
     -> 注册 k_cache_scale / k_cache_offset / v_cache_scale / v_cache_offset
     -> 把 backend impl 切到 AscendC8AttentionBackendImpl

3. 加载权重
   patch_gqa_c8.py
     -> 拦截 checkpoint 中的 kv_cache_scale / kv_cache_offset
     -> 填充到 layer.attn.* 参数

4. 运行时
   AscendC8AttentionBackendImpl.forward(...)
     -> _prepare_c8_scales(...)
     -> _quantize_kv_to_int8(...)
     -> reshape_and_cache(...)
     -> 按 attn_state 走：
        - _forward_c8_decode()
        - _forward_c8_chunked_prefill()
        - _forward_c8_fused_infer_attention()
```

## 9. 调试时最值得先看的文件

建议按这个顺序读：

1. `vllm/vllm/model_executor/layers/attention/attention.py`
   先看上游怎样给 KV cache quant 留挂点
2. `vllm_ascend/quantization/modelslim_config.py`
   看 Ascend 怎样决定当前层命中哪种量化分支
3. `vllm_ascend/quantization/method_adapters.py`
   看 adapter 层怎样承接 vLLM 接口
4. `vllm_ascend/quantization/methods/kv_c8.py`
   看 Dense C8 / MLA attention scheme 怎样注册参数
5. `vllm_ascend/patch/worker/patch_gqa_c8.py`
   看 checkpoint 中额外 KV cache 参数怎样加载
6. `vllm_ascend/attention/attention_v1.py`
   看 Dense C8 runtime 真正怎样量化、写 cache、decode / prefill
7. `vllm_ascend/patch/platform/patch_kv_cache_interface.py`
   看 MLA / Sparse C8 怎样改 KV cache spec
8. `vllm_ascend/worker/model_runner_v1.py`
   看 KV cache tensor 初始化阶段怎样使用这些 spec
9. `vllm_ascend/attention/mla_v1.py`
   看 MLA backend 怎样消费 `fa_quant` / Sparse C8 参数

## 10. 初学时最容易搞混的几个点

### 10.1 `kv_cache_type == "C8"` 和 `fa_quant_type` 不是一回事

- `kv_cache_type == "C8"`：
  主要是 Dense Attention 的 C8 INT8 KV cache
- `fa_quant_type` / `indexer_quant_type`：
  主要是 MLA / DSA attention 的量化路径

虽然它们都落在 attention quant 目录里，但不是同一个 runtime 分支。

### 10.2 `AscendC8KVCacheAttentionMethod.apply()` 为什么直接报错

因为 Dense C8 真正的执行逻辑不在 scheme 的 `apply()` 里，而在 backend：

- `AscendC8AttentionBackendImpl.forward()`

scheme 更像“参数注册器 + backend 切换器”。

### 10.3 `process_weights_after_loading()` 不等于“开始量化”

这一步通常只做：

- reshape
- flatten
- TP 分片准备
- 构造 dequant / antiquant 所需辅助参数

真正把当前 step 的 K/V 量化成 int8，发生在 runtime 的：

- `_quantize_kv_to_int8(...)`

### 10.4 `Sparse C8` 不只是改 dtype

它还改了：

- KV cache tuple 的 entry 个数
- page size 计算方式
- 各 entry 的 dtype 和相对字节占比

所以这条路径必须从 `KVCacheSpec` 层就开始接入，不能只在 forward 时临时改 tensor dtype。

## 11. 常见排查清单

如果你在调 KV cache 量化时遇到问题，可以先按下面顺序查：

1. `quant_description` 里是否真的有：
   - `kv_cache_type`
   - `fa_quant_type`
   - `indexer.quant_type`
2. `AscendModelSlimConfig.get_quant_method(...)` 是否真的命中了 Attention 分支
3. `layer.impl` 是否已经切成 `AscendC8AttentionBackendImpl`
4. `k_cache_scale / offset`、`v_cache_scale / offset` 是否真的加载成功
5. `block_size` 是否满足 C8 decode 对 `32` 对齐的要求
6. MLA 场景下 `enable_sparse_c8` 是否真的开启，且当前设备不是 `A5`
7. `ModelRunner` 构造出来的 `KVCacheSpec` 是否已经带上 `cache_sparse_c8=True`

## 12. 对照测试

如果想边读边验证，最值得配合看的测试是：

- `tests/ut/quantization/test_modelslim_config.py`
  看 `get_quant_method()` 是否正确返回 `AscendKVCacheMethod(...)`
- `tests/ut/quantization/test_kv_c8.py`
  看 Dense C8 的参数注册、scale 处理和 backend helper 行为

## 13. 最后再压缩一次

如果你只想记住最核心的 4 句话，可以记这组：

1. 上游 vLLM 在 `Attention._init_kv_cache_quant()` 给 KV cache 量化留了挂点。
2. `vllm-ascend` 在 `AscendModelSlimConfig.get_quant_method()` 决定当前 attention 层是否走 KV cache quant。
3. Dense C8 的核心是：
   `注册 scale/offset -> 把新 K/V 量化成 int8 -> 写入 paged KV cache -> decode/prefill 再反量化或直接 antiquant`
4. MLA / Sparse C8 的核心是：
   `不仅改 forward，还从 KVCacheSpec 和 KV cache 布局层就开始改`
