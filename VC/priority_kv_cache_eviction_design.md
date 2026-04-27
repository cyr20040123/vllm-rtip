# 基于 Priority 的双 LRU 队列 KV Cache 驱逐策略设计

## 1. 背景与目标

当前 vLLM v1 中存在两类 KV Cache 驱逐路径：

- 非卸载场景：GPU KV Cache prefix cache 驱逐，核心位于 `vllm/v1/core`，主要由 `BlockPool.free_block_queue` 维护可复用 / 可驱逐 GPU block 的 LRU 顺序。
- 卸载场景：CPU KV Cache offload 驱逐，核心位于 `vllm/v1/kv_offload`，由 `CPUOffloadingManager` 通过 `CachePolicy` 抽象接入 `lru` / `arc` 等策略。

本设计目标是在两个场景中统一引入基于请求 `priority` 的双 LRU 队列驱逐策略，并通过同一个 `vllm serve` 开关启用：

```bash
--use-priority-eviction
```

启用后：

- `priority == 0` 的推理请求，其 KV Cache 归属到高优先级 LRU 队列。
- `priority > 0` 的推理请求，其 KV Cache 归属到低优先级 LRU 队列。
- 需要驱逐时，优先从低优先级 LRU 队列选择 victim；低优先级队列不足时，再从高优先级 LRU 队列选择 victim。
- 非卸载 GPU KV Cache 与 CPU offload KV Cache 都启用该策略。

未开启 `--use-priority-eviction` 时，保持现有默认行为：

- 非卸载场景仍使用单队列 `FreeKVCacheBlockQueue`。
- 卸载场景仍默认使用 `lru`，除非用户显式配置其它 offload eviction policy。

## 2. 现有链路梳理

### 2.1 非卸载 GPU KV Cache 驱逐链路

相关文件：

- `vllm/v1/core/kv_cache_utils.py`
- `vllm/v1/core/block_pool.py`
- `vllm/v1/core/kv_cache_manager.py`
- `vllm/v1/core/kv_cache_coordinator.py`
- `vllm/v1/core/single_type_kv_cache_manager.py`

核心结构是 `FreeKVCacheBlockQueue`。它用 `KVCacheBlock.prev_free_block` 和 `KVCacheBlock.next_free_block` 在 block 对象上直接维护一条双向链表，避免为队列节点分配额外 Python 对象。

当前 LRU 行为：

1. `BlockPool` 初始化时，所有 GPU blocks 进入 `free_block_queue`。
2. `BlockPool.get_new_blocks(num_blocks)` 从 `free_block_queue` 队头取 block。
3. 如果被取出的 block 已经带 `block_hash`，说明它是 prefix cache 中的可驱逐 block，`_maybe_evict_cached_block()` 会清理 `cached_block_hash_to_block` 并发出 KV event。
4. 请求命中 prefix cache 时，`BlockPool.touch()` 会对命中的 block 增加 `ref_cnt`，如果该 block 原本在 free queue 中，会先从队列移除，避免被驱逐。
5. 请求结束或滑窗跳过 block 时，`SingleTypeKVCacheManager.free()` / `remove_skipped_blocks()` 经由 `BlockPool.free_blocks()` 把 `ref_cnt` 降到 0 的 block 追加回 free queue。
6. `free()` 会以 reverse order 释放请求 block，使同一请求的尾部 block 更靠近队头，更早被驱逐。

因此非卸载场景的“驱逐策略”本质上由 `free_block_queue` 的顺序决定：队头是最先被分配复用的 block，也就是最先被 prefix cache 驱逐的 block。

### 2.2 CPU KV Cache Offload 驱逐链路

相关文件：

- `vllm/v1/kv_offload/abstract.py`
- `vllm/v1/kv_offload/cpu/manager.py`
- `vllm/v1/kv_offload/cpu/policies/abstract.py`
- `vllm/v1/kv_offload/cpu/policies/lru.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py`

`CPUOffloadingManager` 使用 `_CACHE_POLICIES` 注册策略，目前包括：

- `lru`
- `arc`

`LRUCachePolicy` 使用一个 `OrderedDict[OffloadKey, BlockStatus]` 保存所有 offloaded blocks：

- `insert()` 插入新 block。
- `touch()` 将命中 block 移到队尾。
- `evict()` 从队头扫描，跳过 `ref_cnt != 0` 和 `protected` keys，选满 victim 后再删除，保证失败时不改变状态。

`ReqContext` 当前只包含 `kv_transfer_params`。offload scheduler 在 `RequestOffloadState.__post_init__()` 中构造 context，后续 `lookup()`、`prepare_load()`、`prepare_store()` 都会携带该 context 调用 manager。

### 2.3 请求 priority 来源

`Request` 已有 `priority: int` 字段，位于 `vllm/v1/request.py`。vLLM 现有 priority scheduling 语义是数值越小优先级越高。本设计按用户需求只划分两档：

- `priority == 0`：高优先级 KV Cache。
- `priority > 0`：低优先级 KV Cache。

## 3. 总体设计

引入一个统一配置开关：

```python
CacheConfig.use_priority_eviction: bool = False
```

当 `--use-priority-eviction` 开启时：

1. 非卸载 GPU KV Cache：
   - `BlockPool` 使用 priority-aware 双队列 free block queue。
   - 释放 `priority == 0` 请求的 blocks 时，进入高优先级 free queue。
   - 释放 `priority > 0` 请求的 blocks 时，进入低优先级 free queue。
   - 分配 / 驱逐时优先从低优先级 free queue 队头取 block；低优队列不足时再从高优队列取。

2. CPU KV Cache offload：
   - 注册新的 `priority_lru` offload policy。
   - `CPUOffloadingManager` 使用 `PriorityLRUCachePolicy`。
   - `priority == 0` 请求 store 的 offloaded blocks 进入高优先级 LRU。
   - `priority > 0` 请求 store 的 offloaded blocks 进入低优先级 LRU。
   - offload cache 空间不足时优先驱逐低优先级 LRU。

两个场景共享同一用户开关，但实现入口不同：

- GPU prefix cache 的队列在 `vllm/v1/core`。
- CPU offload cache 的策略在 `vllm/v1/kv_offload`。

## 4. 非卸载场景设计：GPU KV Cache 双 LRU

### 4.1 新增 PriorityAwareFreeKVCacheBlockQueue

建议在 `vllm/v1/core/kv_cache_utils.py` 中新增一个队列实现：

```python
class PriorityAwareFreeKVCacheBlockQueue:
    def __init__(self, blocks: list[KVCacheBlock]) -> None:
        self.high_priority_queue = FreeKVCacheBlockQueue([])
        self.low_priority_queue = FreeKVCacheBlockQueue([])
        ...
```

不过 `FreeKVCacheBlockQueue` 当前构造函数会直接初始化传入 blocks 的链表，并且 `KVCacheBlock` 只提供一组 `prev_free_block` / `next_free_block` 指针。为了保持低风险，推荐不要嵌套两个完整 `FreeKVCacheBlockQueue`，而是抽出一个内部链表 helper，或实现一个与现有方法兼容的新类，内部维护两套 fake head / fake tail：

```python
class PriorityAwareFreeKVCacheBlockQueue:
    num_free_blocks: int
    high_num_free_blocks: int
    low_num_free_blocks: int
    high_fake_head: KVCacheBlock
    high_fake_tail: KVCacheBlock
    low_fake_head: KVCacheBlock
    low_fake_tail: KVCacheBlock
```

为了能在 O(1) remove 时知道 block 位于哪个队列，需要给 `KVCacheBlock` 增加一个轻量字段：

```python
free_queue_priority: int | None = None
```

含义：

- `None`：block 当前不在 free queue 中。
- `0`：block 当前在高优先级 free queue 中。
- `1`：block 当前在低优先级 free queue 中。

这里的 `1` 不代表请求原始 priority，只代表低优队列。所有 `priority > 0` 都映射为低优队列。

### 4.2 BlockPool 初始化

建议扩展 `BlockPool.__init__()`：

```python
def __init__(
    self,
    num_gpu_blocks: int,
    enable_caching: bool,
    hash_block_size: int,
    enable_kv_cache_events: bool = False,
    metrics_collector: KVCacheMetricsCollector | None = None,
    use_priority_eviction: bool = False,
):
    ...
    queue_cls = (
        PriorityAwareFreeKVCacheBlockQueue
        if use_priority_eviction
        else FreeKVCacheBlockQueue
    )
    self.free_block_queue = queue_cls(self.blocks)
```

初始化时所有未归属请求的 blocks 建议放入高优先级队列，原因：

- 初始空闲 block 没有 request priority。
- 初始空闲 block 没有 `block_hash`，被分配时不会造成 prefix cache eviction。
- 放入高优队列可以让已有单队列初始 block id 顺序更容易保持；实际在有低优可驱逐 cached blocks 时，分配仍会优先消耗低优队列。

也可以把初始空闲 blocks 放入低优队列以优先消耗“无归属空闲块”。这两种方式对 cache eviction 的影响有限，因为初始空闲块没有 hash。推荐在实现前确认是否希望最大限度保持现有 block id 分配顺序。

### 4.3 释放 blocks 时携带 priority

当前 `KVCacheManager.free(request)` 只向下传 `request.request_id`：

```python
self.coordinator.free(request.request_id)
```

为了把已结束请求的 blocks 放入正确队列，需要把 priority 传到 `BlockPool.free_blocks()`：

推荐签名变更：

```python
KVCacheManager.free(request: Request) -> None
KVCacheCoordinator.free(request_id: str, priority: int = 0) -> None
SingleTypeKVCacheManager.free(request_id: str, priority: int = 0) -> None
BlockPool.free_blocks(
    ordered_blocks: Iterable[KVCacheBlock],
    priority: int = 0,
) -> None
```

`KVCacheManager.free()` 修改为：

```python
self.coordinator.free(request.request_id, priority=request.priority)
```

`BlockPool.free_blocks()` 中：

```python
queue_priority = 0 if priority == 0 else 1
self.free_block_queue.append_n(free_blocks, priority=queue_priority)
```

对未开启 priority eviction 的普通 `FreeKVCacheBlockQueue`，可以让 `append_n()` 接受可选 `priority` 参数并忽略，或者在 `BlockPool` 内根据 `use_priority_eviction` 分支调用。推荐前者，接口更平滑。

### 4.4 滑窗 / local attention 跳过 blocks 的 priority

`remove_skipped_blocks()` 会在请求仍运行时释放滑窗外 blocks。这些 blocks 也属于原请求，因此同样应进入该请求 priority 对应的队列。

当前链路只传 `request_id`，因此有两种设计：

1. 在 `SingleTypeKVCacheManager` 中维护 `req_to_priority: dict[str, int]`。
   - 第一次分配请求 blocks 时记录 priority。
   - `remove_skipped_blocks(request_id, ...)` 可以根据 `request_id` 找到 priority。

2. 把 `Request` 或 `priority` 继续下传到 `remove_skipped_blocks()`。
   - `KVCacheManager.allocate_slots()` 已经持有 `request`。
   - 可以改为 `self.coordinator.remove_skipped_blocks(request.request_id, total_computed_tokens, request.priority)`。

推荐方案 2，原因是显式、局部、避免额外状态：

```python
KVCacheCoordinator.remove_skipped_blocks(
    request_id: str,
    total_computed_tokens: int,
    priority: int = 0,
)

SingleTypeKVCacheManager.remove_skipped_blocks(
    request_id: str,
    total_computed_tokens: int,
    priority: int = 0,
)
```

在真正调用 `BlockPool.free_blocks()` 时传入该 priority。

### 4.5 Prefix cache 命中时不迁移队列

当一个 block 已经在 free queue 中且 `ref_cnt == 0`，如果新请求命中该 prefix cache，`BlockPool.touch()` 会把该 block 从 free queue 中移除并增加引用计数。后续该新请求结束时，block 会随新请求 priority 重新进入队列。

这意味着非卸载场景天然采用“最后一个释放该 block 的请求决定队列归属”的规则，而不是“首次缓存归属”。

这个行为与非卸载 block 的 ref-count 生命周期更匹配：

- 命中后 block 不再是 free / evictable block。
- 当所有引用释放后，最后释放路径才决定它下一次成为 victim 的优先级。
- 如果高优请求命中低优 block，运行期间它不会被驱逐；高优请求结束后可以进入高优队列。

这与 CPU offload 场景不同。CPU offload block 的 key 是共享的 offloaded object，命中不会重新 insert，因此本设计默认采用“首次 offload 归属”。两者差异需要在实现和测试中明确。

### 4.6 分配 / 驱逐顺序

`BlockPool.get_new_blocks(num_blocks)` 仍调用：

```python
ret = self.free_block_queue.popleft_n(num_blocks)
```

Priority-aware queue 的 `popleft_n()` 语义：

1. 优先从低优先级队列头部 pop。
2. 如果低优队列数量不足，再从高优先级队列头部 pop。
3. 返回顺序为低优 victim 在前，高优 victim 在后。

这样 `_maybe_evict_cached_block()` 会优先清理低优队列中的 cached blocks。

### 4.7 与 ref_cnt 的关系

GPU free queue 中的 block 理论上都满足：

- `ref_cnt == 0`
- `not block.is_null`

因此 priority-aware queue 不需要在 `popleft_n()` 中扫描 `ref_cnt`。`ref_cnt` 保护已经由 `touch()` / `free_blocks()` 维护：

- 命中 prefix cache 时，如果 block 在 free queue 中，会被 remove。
- 只有 `ref_cnt` 降为 0 的 block 才 append 回 free queue。

### 4.8 reset_prefix_cache / evict_blocks

`reset_prefix_cache()` 会清空 hash，但不改变 free queue 顺序。priority-aware queue 可以保持两个队列不变。

`evict_blocks(block_ids)` 是按 connector 上报 block id 清理 prefix cache hash，不从 free queue 移除 block。它不需要感知 priority。

## 5. 卸载场景设计：CPU Offload 双 LRU

### 5.1 扩展 ReqContext

建议把 `ReqContext` 扩展为：

```python
@dataclass
class ReqContext:
    kv_transfer_params: dict[str, Any] | None = None
    priority: int = 0
```

并在 `RequestOffloadState.__post_init__()` 中传入：

```python
self.req_context = ReqContext(
    kv_transfer_params=self.req.kv_transfer_params,
    priority=self.req.priority,
)
```

### 5.2 扩展 CachePolicy.insert

现有 `CachePolicy.insert(key, block)` 无法获取请求 priority。推荐扩展为：

```python
def insert(
    self,
    key: OffloadKey,
    block: BlockStatus,
    req_context: ReqContext,
) -> None:
    ...
```

同步修改：

- `CachePolicy` 抽象定义。
- `LRUCachePolicy.insert()` 忽略 `req_context`。
- `ARCCachePolicy.insert()` 忽略 `req_context`。
- `CPUOffloadingManager.prepare_store()` 调用 `self._policy.insert(key, block, req_context)`。

### 5.3 新增 PriorityLRUCachePolicy

建议新增文件：

`vllm/v1/kv_offload/cpu/policies/priority_lru.py`

核心结构：

```python
class PriorityLRUCachePolicy(CachePolicy):
    def __init__(self, cache_capacity: int):
        self.high_priority_blocks: OrderedDict[OffloadKey, BlockStatus] = OrderedDict()
        self.low_priority_blocks: OrderedDict[OffloadKey, BlockStatus] = OrderedDict()
```

`insert()` 根据 `req_context.priority` 决定目标队列：

```python
queue = (
    self.high_priority_blocks
    if req_context.priority == 0
    else self.low_priority_blocks
)
queue[key] = block
```

### 5.4 get / touch / remove

`get(key)` 同时查两个队列。

`touch(keys)` 在 key 所属队列内执行 `move_to_end()`，不跨队列迁移。建议沿用现有 LRU 的 reversed 遍历方式，保持输入 keys 的 recency 语义。

`remove(key)` 从 key 所在队列删除。若两个队列都没有，保持与现有策略一致抛出错误。

### 5.5 evict

`evict(n, protected)`：

1. `n == 0` 返回空列表。
2. 先按 LRU 顺序扫描低优先级队列。
3. 跳过 `block.ref_cnt != 0` 和 `protected` keys。
4. 低优候选不足时，再扫描高优先级队列。
5. 候选不足返回 `None`，不修改任何队列。
6. 候选足够时，统一从对应队列删除并返回 victims。

伪代码：

```python
def evict(self, n: int, protected: set[OffloadKey]):
    if n == 0:
        return []

    candidates = []
    for queue in (self.low_priority_blocks, self.high_priority_blocks):
        for key, block in queue.items():
            if block.ref_cnt == 0 and key not in protected:
                candidates.append((queue, key, block))
                if len(candidates) == n:
                    break
        if len(candidates) == n:
            break

    if len(candidates) < n:
        return None

    for queue, key, _ in candidates:
        del queue[key]

    return [(key, block) for _, key, block in candidates]
```

### 5.6 Offload block 共享归属规则

CPU offload key 基于 block hash 与 group index，不包含 request id。多个请求共享相同 prefix 时，会共享同一个 offloaded block。

本设计默认：

- offload block 首次 store 时由当前请求 priority 决定队列。
- 后续其它 priority 请求命中该 offloaded block，只更新所属队列内 recency，不迁移队列。

如果要改成“高优请求命中低优 offload block 后提升到高优队列”，需要额外定义跨请求共享 block 的归属规则，并修改 `lookup()` 或 `touch()` 使其携带 `ReqContext`。

## 6. CLI 与配置链路设计

### 6.1 CacheConfig 新增字段

在 `vllm/config/cache.py` 的 `CacheConfig` 中新增：

```python
use_priority_eviction: bool = False
"""Whether to use priority-aware dual-LRU KV cache eviction."""
```

该字段不影响模型计算图，不需要加入 `compute_hash()` factors。

### 6.2 EngineArgs 新增字段与参数

在 `vllm/engine/arg_utils.py` 中：

```python
use_priority_eviction: bool = CacheConfig.use_priority_eviction
```

cache argument group 增加：

```python
cache_group.add_argument(
    "--use-priority-eviction",
    **cache_kwargs["use_priority_eviction"],
)
```

并在构造 `CacheConfig` 时传入：

```python
use_priority_eviction=self.use_priority_eviction
```

### 6.3 传入非卸载 KVCacheManager

`Scheduler` 创建 `KVCacheManager` 时传入：

```python
self.kv_cache_manager = KVCacheManager(
    ...
    use_priority_eviction=self.cache_config.use_priority_eviction,
)
```

`KVCacheManager` 再把该参数传给 `get_kv_cache_coordinator()`，最终传给 `BlockPool`：

```python
self.coordinator = get_kv_cache_coordinator(
    ...
    use_priority_eviction=use_priority_eviction,
)
```

需要同步扩展：

- `KVCacheManager.__init__`
- `KVCacheCoordinator.__init__`
- `get_kv_cache_coordinator()`
- `BlockPool.__init__`

### 6.4 传入 CPU Offload 策略

在 `VllmConfig._post_init_kv_transfer_config()` 中，native KV offload 当前会设置：

```python
self.kv_transfer_config.kv_connector_extra_config.update(
    {"cpu_bytes_to_use": kv_offloading_size * (1 << 30)}
)
```

当 `self.cache_config.use_priority_eviction` 为 true 且 backend 为 native 时，追加：

```python
self.kv_transfer_config.kv_connector_extra_config.update(
    {"eviction_policy": "priority_lru"}
)
```

`CPUOffloadingSpec` 已读取：

```python
self.eviction_policy = self.extra_config.get("eviction_policy", "lru")
```

因此只需在 `CPUOffloadingManager` 注册新策略：

```python
_CACHE_POLICIES = {
    "lru": LRUCachePolicy,
    "arc": ARCCachePolicy,
    "priority_lru": PriorityLRUCachePolicy,
}
```

### 6.5 开关生效范围

`--use-priority-eviction` 的生效范围建议如下：

- 总是影响非卸载 GPU KV Cache prefix cache 驱逐，只要 prefix caching 开启且存在可驱逐 cached blocks。
- 当 `--kv-offloading-size` 启用且 `--kv-offloading-backend native` 时，同时影响 CPU offload cache 驱逐。
- 当 KV offload 未启用时，不创建 CPU offload manager，因此只影响 GPU KV Cache。
- 当 `kv_offloading_backend == "lmcache"` 时，不强行修改 LMCache 的 eviction policy；只影响 vLLM 内部 GPU KV Cache。

## 7. 与现有功能的交互

### 7.1 与 priority scheduling

`--use-priority-eviction` 只使用请求对象上的 `priority` 字段，不强制要求 `--scheduling-policy priority`。

但是实际线上使用时，建议与 `--scheduling-policy priority` 配合，否则请求调度与 cache 驱逐优先级可能不一致。

### 7.2 与 prefix caching

非卸载 GPU KV Cache 的驱逐只对 prefix-cached blocks 有实际 cache eviction 意义。没有 `block_hash` 的空闲 blocks 被复用时不会触发 `_maybe_evict_cached_block()`。

当 prefix caching 关闭时：

- `BlockPool` 仍会分配 / 释放 blocks。
- 但没有 prefix cache hash 需要驱逐，priority-aware queue 对 cache hit/miss 无影响。
- 可以仍允许该开关存在，不需要报错。

### 7.3 与 sliding window / Mamba / local attention

这些场景可能在请求未结束时释放被跳过的 blocks。释放时应使用当前请求 priority，让这些 blocks 进入对应队列。

需要特别测试：

- `remove_skipped_blocks()` 释放低优请求 blocks 后，后续分配优先复用这些低优 blocks。
- null block 不进入任何 priority queue。

### 7.4 与 CPU offload store_threshold

`FilterReusedOffloadingManager` 是 offload manager decorator，会先过滤不满足复用阈值的 keys，再调用 backing manager。扩展 `ReqContext.priority` 不影响它。

priority-aware offload policy 仍位于 backing `CPUOffloadingManager` 内部。

### 7.5 与 KV events / metrics

非卸载场景 `_maybe_evict_cached_block()` 仍是唯一产生 `BlockRemoved` event 的地方。priority-aware queue 只改变 victim 顺序，不改变 event 结构。

CPU offload 场景 `CPUOffloadingManager.prepare_store()` 仍负责产生 removed/stored events。新策略只改变 `evict()` 返回顺序。

如后续希望观测高低优队列效果，可新增 debug metrics：

- high priority queue size
- low priority queue size
- high priority evictions
- low priority evictions

本设计第一阶段不要求新增 metrics。

## 8. 测试计划

### 8.1 非卸载 GPU KV Cache 单元测试

建议新增或扩展 `tests/v1/core` 下的 block pool / kv cache manager 测试。

1. `test_priority_free_queue_pops_low_priority_first`
   - 构造 priority-aware queue。
   - high 队列加入 blocks `[1, 2]`，low 队列加入 `[3, 4]`。
   - `popleft_n(3)` 预期返回 `[3, 4, 1]`。

2. `test_priority_free_queue_remove_from_correct_queue`
   - 将 block 加入 low 队列。
   - 调用 `remove(block)`。
   - 验证 low 队列长度和总长度正确，block 指针与 `free_queue_priority` 被清空。

3. `test_block_pool_free_blocks_uses_request_priority`
   - 启用 `use_priority_eviction`。
   - 释放 priority 0 请求 blocks 与 priority 1 请求 blocks。
   - 后续 `get_new_blocks()` 优先返回 priority 1 请求释放的 blocks。

4. `test_gpu_prefix_cache_priority_eviction_prefers_low_priority`
   - 构造小容量 block pool / KVCacheManager。
   - 让 high 和 low 请求各自产生 cached full blocks 并释放。
   - 再分配新 blocks 触发 `_maybe_evict_cached_block()`。
   - 预期低优请求的 cached block 先被移除。

5. `test_priority_eviction_remove_skipped_blocks`
   - 覆盖 sliding window / local attention 释放路径。
   - 验证被跳过的低优 blocks 进入低优队列并优先被复用。

6. `test_priority_eviction_disabled_keeps_existing_order`
   - 未启用开关时，仍使用现有单 LRU 顺序。

### 8.2 CPU Offload 单元测试

扩展 `tests/v1/kv_offload/test_cpu_manager.py`：

1. `test_priority_lru_eviction_prefers_low_priority`
   - capacity = 4。
   - priority 0 store `[1, 2]`，priority 1 store `[3, 4]`。
   - 再 store `[5]`。
   - 预期驱逐 `[3]`。

2. `test_priority_lru_falls_back_to_high_priority`
   - 低优队列为空或无可驱逐 block。
   - 触发 eviction。
   - 预期 fallback 到高优队列。

3. `test_priority_lru_protected_keys_apply_across_queues`
   - protected key 在低优队列头部。
   - 预期跳过 protected，选择后续低优 block 或 fallback high。

4. `test_priority_lru_ref_cnt_blocks_eviction`
   - 对低优 block 执行 `prepare_load()` 增加 `ref_cnt`。
   - 触发 store。
   - 预期不驱逐加载中的 block。

5. `test_priority_lru_touch_keeps_queue_membership`
   - touch 高优 block 不改变队列归属。

### 8.3 配置链路测试

建议新增或扩展 engine args / config 测试：

1. parser 接收 `--use-priority-eviction`。
2. `EngineArgs.create_engine_config()` 后 `CacheConfig.use_priority_eviction=True`。
3. `Scheduler` 创建 `KVCacheManager` 时，`use_priority_eviction` 被传到 `BlockPool`。
4. native KV offload 启用时，`kv_connector_extra_config["eviction_policy"] == "priority_lru"`。
5. 未启用开关时，非卸载和卸载路径均保持默认策略。

### 8.4 集成测试建议

第一阶段优先用单元测试覆盖核心行为。若后续要加集成测试，建议覆盖两个方向：

- 非卸载：用小 GPU block 数量和 prefix caching 构造 high/low 请求，验证低优 cached blocks 更早被 evict。
- 卸载：用小 CPU offload capacity 构造 high/low 请求，验证低优 offloaded blocks 更早被 evict。

## 9. 实施步骤建议

1. 在 `CacheConfig` / `EngineArgs` / parser / config 构造链路中新增 `use_priority_eviction`。
2. 将 `use_priority_eviction` 从 `Scheduler` 传到 `KVCacheManager`、`KVCacheCoordinator`、`BlockPool`。
3. 在 `KVCacheBlock` 增加 `free_queue_priority` 字段，或以等价方式记录 block 所属 priority queue。
4. 新增 `PriorityAwareFreeKVCacheBlockQueue`，兼容 `popleft()`、`popleft_n()`、`remove()`、`append()`、`append_n()`、`get_all_free_blocks()` 等现有调用。
5. 修改 `BlockPool.free_blocks()` 支持传入 request priority。
6. 修改 `KVCacheManager.free()`、`KVCacheCoordinator.free()`、`SingleTypeKVCacheManager.free()` 传递 priority。
7. 修改 `remove_skipped_blocks()` 相关链路传递 priority。
8. 扩展 `ReqContext` 增加 offload request priority。
9. 扩展 offload `CachePolicy.insert()` 签名，并更新 LRU / ARC。
10. 新增 `PriorityLRUCachePolicy` 并在 `CPUOffloadingManager` 注册。
11. 在 `VllmConfig._post_init_kv_transfer_config()` 中，当 native KV offload 且开启 `use_priority_eviction` 时写入 `eviction_policy="priority_lru"`。
12. 补齐非卸载、卸载、配置链路测试。

建议测试命令：

```bash
.venv/bin/python -m pytest tests/v1/core -k priority -v
.venv/bin/python -m pytest tests/v1/kv_offload/test_cpu_manager.py -v
```

实际测试文件名以实现时新增测试位置为准。

## 10. 风险与待确认点

### 10.1 已知风险

- 非卸载路径的 `FreeKVCacheBlockQueue` 当前高度依赖 `KVCacheBlock` 上的一组链表指针。双队列实现必须保证同一个 block 同一时刻只在一个队列中，否则 remove 会破坏链表。
- `free()` 与 `remove_skipped_blocks()` 都需要传 priority，漏改任一路径都会导致部分 blocks 落回默认队列。
- CPU offload 的 `CachePolicy.insert()` 签名变更会影响 LRU、ARC 和测试。
- 非卸载场景采用“最后释放请求决定队列归属”，CPU offload 场景采用“首次 offload 决定队列归属”，两者语义不同，需要在代码注释和测试中明确。

### 10.2 待确认语义

1. 初始无归属 GPU free blocks 应进入高优队列还是低优队列？
   - 本设计推荐高优队列，以尽量保持现有初始分配顺序。

2. CPU offload 中，低优队列 block 被高优请求命中后是否需要提升？
   - 本设计默认不提升，只更新原队列 recency。

3. `--use-priority-eviction` 与用户手动配置 `kv_connector_extra_config.eviction_policy` 冲突时如何处理？
   - 本设计推荐 CLI 显式开关覆盖为 `priority_lru`；也可以选择报错，需要产品侧确认。

4. 是否允许负数 priority？
   - 当前需求只定义 `priority == 0` 和 `priority > 0`。建议实现中严格按 `priority == 0` 为高优，其它值为低优；如果未来要支持负数，需要单独定义。

## 11. 启动示例

非卸载场景：

```bash
vllm serve <model> \
  --use-priority-eviction \
  --scheduling-policy priority
```

卸载场景：

```bash
vllm serve <model> \
  --kv-offloading-size 8 \
  --kv-offloading-backend native \
  --use-priority-eviction \
  --scheduling-policy priority
```

说明：

- `--use-priority-eviction` 同时控制 GPU KV Cache prefix cache 驱逐和 native CPU offload cache 驱逐。
- `--kv-offloading-size` 只决定是否启用 CPU KV offload；未启用 offload 时，开关仍对非卸载 GPU KV Cache 生效。
- `--scheduling-policy priority` 不是该驱逐策略的硬依赖，但建议配合使用，使调度与 cache 保护策略一致。

# 双 LRU 队列 KV Cache 卸载驱逐策略设计

## 1. 背景与目标

当前 vLLM v1 原生 KV Cache CPU offload 的 scheduler 侧驱逐逻辑位于 `vllm/v1/kv_offload`。CPU offload manager 通过 `CachePolicy` 抽象接入具体驱逐策略，现有可选策略包括：

- `LRUCachePolicy`：单个 `OrderedDict` 保存全部 offloaded block，按 LRU 顺序驱逐。
- `ARCCachePolicy`：ARC 策略，维护 T1/T2/B1/B2 等结构。

本设计目标是在参考现有 LRU 策略的基础上，新增一个双 LRU 队列策略，并通过 `vllm serve` 参数 `--use-priority-eviction` 启用：

- `priority = 0` 的推理请求，其 KV Cache 归属到高优先级 LRU 队列。
- `priority > 0` 的推理请求，其 KV Cache 归属到低优先级 LRU 队列。
- 发生 CPU offload cache 空间不足时，优先从低优先级 LRU 队列驱逐；低优先级队列无可驱逐 block 时，再从高优先级 LRU 队列驱逐。
- 未开启 `--use-priority-eviction` 时，保持现有默认 LRU 行为不变。

## 2. 现有链路梳理

### 2.1 策略抽象

相关文件：

- `vllm/v1/kv_offload/cpu/policies/abstract.py`
- `vllm/v1/kv_offload/cpu/policies/lru.py`
- `vllm/v1/kv_offload/cpu/manager.py`

`CachePolicy` 当前接口包括：

- `get(key)`
- `insert(key, block)`
- `remove(key)`
- `touch(keys)`
- `evict(n, protected)`

`CPUOffloadingManager.prepare_store()` 的关键流程：

1. 过滤已经存在于 policy 中的 key。
2. 计算需要驱逐的 block 数量。
3. 调用 `self._policy.evict(num_blocks_to_evict, protected)` 获取被驱逐 block。
4. 回收被驱逐 block 的 CPU slot。
5. 为新 key 分配 CPU slot。
6. 调用 `self._policy.insert(key, block)` 把新 block 放入策略结构。

现有 `LRUCachePolicy` 用一个 `OrderedDict[OffloadKey, BlockStatus]` 保存所有 block：

- `insert()` 直接写入 dict。
- `touch()` 对命中的 key 执行 `move_to_end()`。
- `evict()` 从 dict 头部开始扫描，跳过 `ref_cnt != 0` 和 `protected` key，找到足够数量后再统一删除，保证原子性。

### 2.2 请求 priority 来源

相关文件：

- `vllm/v1/request.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py`

`Request` 已有 `priority: int` 字段，且 vLLM 优先级调度语义为数值越小越优先。用户需求明确只划分两档：

- `priority == 0`：高优先级 KV Cache 队列。
- `priority > 0`：低优先级 KV Cache 队列。

offload scheduler 当前在 `RequestOffloadState.__post_init__()` 中创建：

```python
self.req_context = ReqContext(kv_transfer_params=self.req.kv_transfer_params)
```

后续 `lookup()`、`prepare_load()`、`prepare_store()` 都会把该 `ReqContext` 传给 `OffloadingManager`。但当前 `ReqContext` 只包含 `kv_transfer_params`，策略层无法获知请求 priority。

## 3. 总体方案

新增 `PriorityLRUCachePolicy`，内部维护两个 `OrderedDict`：

- `high_priority_blocks`：保存 `priority == 0` 请求写入的 block。
- `low_priority_blocks`：保存 `priority > 0` 请求写入的 block。

驱逐时按队列级别做优先级：

1. 先扫描低优先级 LRU 队列，从最旧 block 开始选 victim。
2. 如果低优先级队列可驱逐数量不足，再扫描高优先级 LRU 队列。
3. 如果两个队列合计可驱逐数量仍不足，返回 `None`，并且不修改任何队列。
4. 成功选满 `n` 个 victim 后，再从对应队列删除，保持与现有 LRU `evict()` 相同的原子性语义。

新增 CLI 开关 `--use-priority-eviction`，当用户通过 `vllm serve` 启动并启用 KV offload 时：

- 设置 `CacheConfig.use_priority_eviction = True`。
- 在 `VllmConfig._post_init_kv_transfer_config()` 中，如果 backend 为 native offload，则写入 `kv_connector_extra_config["eviction_policy"] = "priority_lru"`。
- `CPUOffloadingSpec` 继续从 `kv_connector_extra_config["eviction_policy"]` 读取策略名。
- `CPUOffloadingManager` 注册并实例化 `PriorityLRUCachePolicy`。

这样可以复用现有 offloading connector 配置路径，避免在 worker 或 connector metadata 中新增不必要的字段。

## 4. 接口与数据结构设计

### 4.1 扩展 ReqContext

建议把 `ReqContext` 扩展为：

```python
@dataclass
class ReqContext:
    kv_transfer_params: dict[str, Any] | None = None
    priority: int = 0
```

并在 `RequestOffloadState.__post_init__()` 中传入：

```python
self.req_context = ReqContext(
    kv_transfer_params=self.req.kv_transfer_params,
    priority=self.req.priority,
)
```

理由：

- `ReqContext` 已经是 offloading manager 的每请求上下文载体。
- `lookup()`、`prepare_load()`、`prepare_store()` 都已有 `req_context` 参数，不需要扩大外部接口面。
- 对现有测试和调用方兼容，默认 `priority=0` 表示高优先级。

### 4.2 扩展 CachePolicy.insert

现有 `CachePolicy.insert(key, block)` 没有 `req_context` 参数，策略无法在 insert 时知道新 block 应放入哪个队列。这里有两种实现选择。

推荐方案：扩展接口为 `insert(key, block, req_context)`。

```python
def insert(
    self,
    key: OffloadKey,
    block: BlockStatus,
    req_context: ReqContext,
) -> None:
    ...
```

同步修改：

- `CachePolicy` 抽象定义。
- `LRUCachePolicy.insert()`，忽略 `req_context`。
- `ARCCachePolicy.insert()`，忽略 `req_context`。
- `CPUOffloadingManager.prepare_store()` 调用 `self._policy.insert(key, block, req_context)`。

理由：

- 队列归属发生在新 block 首次加入 CPU offload cache 时，`insert()` 是最自然的决策点。
- 避免在 `CPUOffloadingManager` 中硬编码 priority 策略细节。
- 保持策略封装，后续如果需要更多基于请求上下文的策略，可以复用该接口。

备选方案：新增可选方法 `insert_with_context()` 或在 policy 构造时传入外部分类器。该方案兼容性略强，但接口复杂度更高，不推荐。

### 4.3 PriorityLRUCachePolicy 内部结构

建议新增文件：

`vllm/v1/kv_offload/cpu/policies/priority_lru.py`

核心字段：

```python
class PriorityLRUCachePolicy(CachePolicy):
    def __init__(self, cache_capacity: int):
        self.high_priority_blocks: OrderedDict[OffloadKey, BlockStatus] = OrderedDict()
        self.low_priority_blocks: OrderedDict[OffloadKey, BlockStatus] = OrderedDict()
```

关键辅助方法：

```python
def _queue_for_priority(self, priority: int) -> OrderedDict[OffloadKey, BlockStatus]:
    return self.high_priority_blocks if priority == 0 else self.low_priority_blocks
```

注意：需求只定义了 `priority > 0` 进入低优先级队列。若未来支持负数 priority，应另行明确语义。本设计建议现阶段把 `priority <= 0` 视作高优先级，或在 API 层沿用 vLLM 当前约束，实际只允许 `0` 和正数进入该策略。为了严格贴合需求，文档和测试应覆盖 `0` 与 `>0` 两类。

## 5. 策略行为细节

### 5.1 get

`get(key)` 需要同时查两个队列：

1. 查 `high_priority_blocks`。
2. 未命中再查 `low_priority_blocks`。

由于同一个 `OffloadKey` 只能存在一份 CPU offload 数据，正常情况下不会同时出现在两个队列。为了调试安全，可以在开发阶段断言不存在双队列重复。

### 5.2 insert

`insert(key, block, req_context)`：

1. 根据 `req_context.priority` 选择目标队列。
2. 若 key 已在另一个队列，先从旧队列删除，再插入目标队列。
3. 将 block 插入目标队列尾部。

第 2 点是为了处理同一 prefix block 可能被不同 priority 请求复用的情况。虽然 `CPUOffloadingManager.prepare_store()` 会先过滤已经存在的 key，通常不会对已存在 key 重复 insert，但在异常恢复或未来行为变化时，保持“同一 key 只属于一个队列”的不变量更稳妥。

对于已存在 block 被后续更高或更低 priority 请求命中时，本设计不迁移队列，仅通过 `touch()` 更新 recency。原因是：

- 需求描述的是“推理请求的 KV Cache 归属”，归属应由 block 首次 offload 的请求决定。
- 同一 prefix block 可能被多个请求共享，频繁按访问者 priority 迁移会让队列语义不稳定。
- 当前 offload key 只包含 block hash 和 group index，不包含 request id，无法表达“同一物理 block 同时归属多个请求”。

如果希望“高优请求命中低优队列 block 后提升该 block”，可作为后续增强，但需要明确跨请求共享 block 的归属规则。

### 5.3 touch

`touch(keys)` 需要保持现有 LRU 的“输入顺序整体最近”语义：

- 对每个 key，在所属队列中 `move_to_end(key)`。
- 不跨队列迁移。
- 和现有 LRU 一样，建议遍历 `reversed(list(keys))`，保持与当前行为一致。

### 5.4 remove

`remove(key)`：

- 如果 key 在高优队列，从高优队列删除。
- 否则从低优队列删除。
- 如果两个队列都没有，保持与现有策略一致，可抛出 `KeyError`，避免吞掉状态错误。

### 5.5 evict

`evict(n, protected)`：

1. 若 `n == 0`，返回空列表。
2. 初始化 `candidates = []`。
3. 扫描低优先级队列：
   - 按 LRU 顺序遍历。
   - 跳过 `block.ref_cnt != 0`。
   - 跳过在 `protected` 中的 key。
   - 记录候选 `(queue_name, key, block)`。
4. 若候选不足，再扫描高优先级队列。
5. 若候选数量仍小于 `n`，返回 `None`，不修改任何队列。
6. 若候选足够，从对应队列删除前 `n` 个候选，返回 `list[tuple[OffloadKey, BlockStatus]]`。

伪代码：

```python
def evict(self, n: int, protected: set[OffloadKey]):
    if n == 0:
        return []

    candidates = []
    for queue in (self.low_priority_blocks, self.high_priority_blocks):
        for key, block in queue.items():
            if block.ref_cnt == 0 and key not in protected:
                candidates.append((queue, key, block))
                if len(candidates) == n:
                    break
        if len(candidates) == n:
            break

    if len(candidates) < n:
        return None

    for queue, key, _ in candidates:
        del queue[key]

    return [(key, block) for _, key, block in candidates]
```

该逻辑确保：

- 低优先级 block 被优先驱逐。
- 高优先级 block 只有在低优先级队列无法满足驱逐数量时才被驱逐。
- `protected` 与 `ref_cnt` 语义和现有 LRU 一致。
- 失败时不改变策略状态。

## 6. CLI 与配置链路设计

### 6.1 CacheConfig 新增字段

建议在 `vllm/config/cache.py` 的 `CacheConfig` 中新增：

```python
use_priority_eviction: bool = False
"""Whether to use priority-aware dual-LRU eviction for native KV offloading."""
```

该字段不影响模型计算图，不需要加入 `compute_hash()` 的 factors。

### 6.2 EngineArgs 新增字段与参数

在 `vllm/engine/arg_utils.py` 中：

1. `EngineArgs` 增加字段：

```python
use_priority_eviction: bool = CacheConfig.use_priority_eviction
```

2. cache argument group 增加：

```python
cache_group.add_argument(
    "--use-priority-eviction",
    **cache_kwargs["use_priority_eviction"],
)
```

vLLM 的 `get_kwargs()` 对 bool 字段通常会设置 `argparse.BooleanOptionalAction`，因此理论上会同时支持：

- `--use-priority-eviction`
- `--no-use-priority-eviction`

如实际生成行为不符合预期，可显式指定 `action=argparse.BooleanOptionalAction`。

3. 构造 `CacheConfig` 时传入：

```python
use_priority_eviction=self.use_priority_eviction
```

### 6.3 VllmConfig post-init 注入 offload extra config

在 `VllmConfig._post_init_kv_transfer_config()` 中，native KV offload 当前会设置：

```python
self.kv_transfer_config.kv_connector_extra_config.update(
    {"cpu_bytes_to_use": kv_offloading_size * (1 << 30)}
)
```

建议在 native backend 且启用 `use_priority_eviction` 时追加：

```python
if self.cache_config.use_priority_eviction:
    self.kv_transfer_config.kv_connector_extra_config.update(
        {"eviction_policy": "priority_lru"}
    )
```

约束：

- 仅当 `kv_offloading_backend == "native"` 时生效。
- 若 `kv_offloading_size is None`，KV offload 未启用，此开关没有实际效果。建议不报错，只在 debug 或 warning 中提示也可接受。
- 若用户同时通过 `--kv-transfer-config` 手工设置了 `eviction_policy`，需要明确优先级。推荐 `--use-priority-eviction` 覆盖为 `priority_lru`，因为这是显式 CLI 开关。若希望避免覆盖用户自定义配置，也可改为已有 `eviction_policy` 时抛出配置错误。这个细节需要产品侧确认。

### 6.4 Manager 注册新策略

在 `vllm/v1/kv_offload/cpu/manager.py` 中：

```python
from vllm.v1.kv_offload.cpu.policies.priority_lru import PriorityLRUCachePolicy

_CACHE_POLICIES = {
    "lru": LRUCachePolicy,
    "arc": ARCCachePolicy,
    "priority_lru": PriorityLRUCachePolicy,
}
```

`CPUOffloadingSpec` 无需改动策略读取逻辑，因为它已读取：

```python
self.eviction_policy = self.extra_config.get("eviction_policy", "lru")
```

## 7. 与现有功能的交互

### 7.1 与 prefix caching / block 共享

offload key 基于 block hash 与 group index，不包含 request id。多个请求如果共享相同 prefix block，会共享同一个 offloaded block。

本设计采用“首次 offload 归属”规则：

- block 首次由 `priority == 0` 请求 offload，则进入高优队列。
- block 首次由 `priority > 0` 请求 offload，则进入低优队列。
- 后续其他 priority 请求命中该 block，只更新该 block 在所属队列中的 recency，不迁移队列。

这能避免共享 prefix 在不同 priority 请求之间来回迁移，保持实现简单且可预测。

### 7.2 与 protected keys

`CPUOffloadingManager.prepare_store()` 会把本次输入的 `keys_list` 作为 `protected`，防止“已存 block 被同一次 store 调用驱逐”。双队列策略必须完整继承该语义：

- 低优队列扫描时跳过 protected。
- 高优队列扫描时也跳过 protected。
- 如果 protected 导致候选不足，返回 `None`。

### 7.3 与 ref_cnt

`prepare_load()` 会对加载中的 block `ref_cnt += 1`，`complete_load()` 再减回。双队列策略驱逐时必须跳过 `ref_cnt != 0` 的 block，避免驱逐正在作为 load source 的 CPU block。

### 7.4 与 ARC 策略

`--use-priority-eviction` 是一个显式启用新策略的开关。启用后应使用 `priority_lru`，不与 ARC 组合。

如果未来要支持 priority-aware ARC，应设计独立策略，不建议把 ARC 和双 LRU 混在一个开关下。

### 7.5 与 `store_threshold` 复用过滤

`FilterReusedOffloadingManager` 是 manager decorator，会在 `prepare_store()` 之前过滤不满足复用次数阈值的 block。双 LRU 策略位于 backing `CPUOffloadingManager` 内部，两者兼容：

1. `FilterReusedOffloadingManager.prepare_store()` 先过滤 eligible keys。
2. backing manager 对 eligible keys 执行 priority-aware insert 和 eviction。

需要注意的是 `FilterReusedOffloadingManager.lookup()` 也接收 `ReqContext`，扩展 `ReqContext.priority` 不影响该 decorator。

## 8. 测试计划

### 8.1 单元测试：策略行为

新增或扩展 `tests/v1/kv_offload/test_cpu_manager.py`：

1. `test_priority_lru_eviction_prefers_low_priority`
   - capacity = 4。
   - 用 priority 0 store `[1, 2]`，用 priority 1 store `[3, 4]`。
   - 再用 priority 0 store `[5]`。
   - 预期驱逐 `[3]`，不是 `[1]`。

2. `test_priority_lru_falls_back_to_high_priority`
   - capacity = 2。
   - 只 store high `[1, 2]`。
   - 再 store high `[3]`。
   - 预期驱逐 high 队列的 LRU `[1]`。

3. `test_priority_lru_protected_keys_apply_across_queues`
   - 构造低优队列中最旧 key 被 protected 的场景。
   - 预期跳过 protected，驱逐下一个可驱逐低优 block，必要时再 fallback high。

4. `test_priority_lru_ref_cnt_blocks_eviction`
   - 对低优 block 调用 `prepare_load()` 增加 `ref_cnt`。
   - 再触发 store。
   - 预期不驱逐正在加载的低优 block。

5. `test_priority_lru_touch_keeps_queue_membership`
   - store high 和 low block。
   - touch high block 后触发驱逐。
   - 预期仍优先驱逐 low block，且 high block 不迁移。

6. `test_priority_lru_insert_uses_req_context_priority`
   - 用不同 `ReqContext(priority=...)` 插入。
   - 验证驱逐顺序体现队列归属。

### 8.2 单元测试：配置链路

建议新增或扩展 config/arg 相关测试：

1. `--use-priority-eviction` 能被 parser 接收，并写入 `EngineArgs.use_priority_eviction=True`。
2. `EngineArgs.create_engine_config()` 后 `CacheConfig.use_priority_eviction=True`。
3. 当 `kv_offloading_size` 设置且 backend 为 `native` 时，`VllmConfig.kv_transfer_config.kv_connector_extra_config["eviction_policy"] == "priority_lru"`。
4. 未设置 `--use-priority-eviction` 时，不写入 `priority_lru`，默认仍为 `lru`。

### 8.3 集成测试建议

可基于 `tests/v1/kv_offload/test_cpu_offloading.py` 增加小规模集成测试：

- 启用 native KV offload。
- 构造 priority 0 和 priority 1 的请求。
- 使用较小 CPU offload capacity 触发驱逐。
- 验证低优请求产生的 offloaded blocks 更早被 evict。

由于真实 KV offload 集成测试成本较高，第一阶段可以先以 manager 单元测试覆盖核心逻辑，配置链路测试覆盖 `vllm serve` 参数入口。

## 9. 实施步骤建议

1. 扩展 `ReqContext`，增加 `priority` 字段。
2. 在 `RequestOffloadState.__post_init__()` 中传入 `Request.priority`。
3. 扩展 `CachePolicy.insert()` 签名，给现有 LRU/ARC 策略补齐兼容参数。
4. 新增 `PriorityLRUCachePolicy`。
5. 在 `CPUOffloadingManager` 的 `_CACHE_POLICIES` 注册 `"priority_lru"`。
6. 在 `CacheConfig`、`EngineArgs`、arg parser、`CacheConfig` 构造链路中增加 `use_priority_eviction`。
7. 在 `VllmConfig._post_init_kv_transfer_config()` 中把开关转成 native KV offload 的 `eviction_policy`。
8. 补齐 manager 与配置链路测试。
9. 运行相关测试：
   - `.venv/bin/python -m pytest tests/v1/kv_offload/test_cpu_manager.py -v`
   - 根据新增配置测试位置运行对应 pytest 文件。

## 10. 风险与待确认点

### 10.1 已知风险

- `CachePolicy.insert()` 签名变更会影响 LRU、ARC 和相关测试，需要一次性同步修改。
- 共享 prefix block 的队列归属采用“首次 offload 归属”，可能与“当前访问请求 priority 决定保护程度”的直觉不同，但更符合当前 offload key 设计。
- 若用户通过 `--kv-transfer-config` 手工设置 `eviction_policy`，同时又传入 `--use-priority-eviction`，需要明确覆盖还是报错。

### 10.2 需要确认的产品语义

1. 当已存在低优队列的共享 prefix block 被 `priority=0` 请求命中时，是否需要提升到高优队列？
   - 本设计默认不提升，只更新 recency。

2. 当 `--use-priority-eviction` 与手动 `kv_connector_extra_config.eviction_policy` 冲突时，期望行为是 CLI 覆盖、报错，还是保留用户自定义策略？
   - 本设计推荐 CLI 显式开关覆盖为 `priority_lru`。

3. 是否只支持 `priority >= 0`？
   - 当前需求只定义 `priority=0` 和 `priority>0`。若允许负数 priority，需要确认其队列归属。

## 11. 启动示例

示例：

```bash
vllm serve <model> \
  --kv-offloading-size 8 \
  --kv-offloading-backend native \
  --use-priority-eviction \
  --scheduling-policy priority
```

说明：

- `--kv-offloading-size` 用于启用 KV Cache CPU offload。
- `--kv-offloading-backend native` 使用 vLLM 原生 offload connector。
- `--use-priority-eviction` 启用双 LRU 队列策略。
- `--scheduling-policy priority` 与请求 priority 的调度语义相关；双 LRU 驱逐策略本身只依赖请求上携带的 `priority` 字段。

