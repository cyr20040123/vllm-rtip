# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import OrderedDict
from collections.abc import Iterable

from vllm.v1.kv_offload.abstract import OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu.policies.abstract import BlockStatus, CachePolicy


class PriorityLRUCachePolicy(CachePolicy):
    """Priority-aware LRU cache policy backed by two OrderedDict queues."""

    def __init__(self, cache_capacity: int):
        # cache_capacity unused by LRU but accepted for a uniform constructor.
        self.high_priority_blocks: OrderedDict[OffloadKey, BlockStatus] = (
            OrderedDict()
        )
        self.low_priority_blocks: OrderedDict[OffloadKey, BlockStatus] = OrderedDict()

    def _queue_for_priority(
        self, priority: int
    ) -> OrderedDict[OffloadKey, BlockStatus]:
        return self.high_priority_blocks if priority == 0 else self.low_priority_blocks

    def _queue_for_key(self, key: OffloadKey) -> OrderedDict[OffloadKey, BlockStatus]:
        if key in self.high_priority_blocks:
            return self.high_priority_blocks
        if key in self.low_priority_blocks:
            return self.low_priority_blocks
        raise KeyError(key)

    def get(self, key: OffloadKey) -> BlockStatus | None:
        return self.high_priority_blocks.get(key) or self.low_priority_blocks.get(key)

    def insert(
        self,
        key: OffloadKey,
        block: BlockStatus,
        req_context: ReqContext,
    ) -> None:
        # Defensively enforce that a key belongs to exactly one queue.
        self.high_priority_blocks.pop(key, None)
        self.low_priority_blocks.pop(key, None)
        self._queue_for_priority(req_context.priority)[key] = block

    def remove(self, key: OffloadKey) -> None:
        queue = self._queue_for_key(key)
        del queue[key]

    def touch(self, keys: Iterable[OffloadKey]) -> None:
        for key in reversed(list(keys)):
            if key in self.high_priority_blocks:
                self.high_priority_blocks.move_to_end(key)
            elif key in self.low_priority_blocks:
                self.low_priority_blocks.move_to_end(key)

    def clear(self) -> list[tuple[OffloadKey, BlockStatus]]:
        blocks = list(self.low_priority_blocks.items())
        blocks.extend(self.high_priority_blocks.items())
        self.low_priority_blocks.clear()
        self.high_priority_blocks.clear()
        return blocks

    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, BlockStatus]] | None:
        if n == 0:
            return []

        candidates: list[
            tuple[OrderedDict[OffloadKey, BlockStatus], OffloadKey, BlockStatus]
        ] = []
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
