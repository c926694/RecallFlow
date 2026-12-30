import threading
import time
from typing import Annotated

from pydantic import PlainSerializer

EPOCH_MS = 1704067200000
NODE_BITS = 10
SEQUENCE_BITS = 12
MAX_NODE_ID = (1 << NODE_BITS) - 1
MAX_SEQUENCE = (1 << SEQUENCE_BITS) - 1
NODE_SHIFT = SEQUENCE_BITS
TIMESTAMP_SHIFT = NODE_BITS + SEQUENCE_BITS

StrInt = Annotated[int, PlainSerializer(str, return_type=str)]


class SnowflakeGenerator:
    def __init__(self, node_id: int = 1) -> None:
        if node_id < 0 or node_id > MAX_NODE_ID:
            raise ValueError(f"node_id 必须介于 0 和 {MAX_NODE_ID} 之间")
        self._node_id = node_id
        self._lock = threading.Lock()
        self._last_ms = -1
        self._sequence = 0

    @property
    def node_id(self) -> int:
        return self._node_id

    def next_id(self) -> int:
        with self._lock:
            now_ms = int(time.time() * 1000)
            if now_ms < self._last_ms:
                now_ms = self._last_ms
            if now_ms == self._last_ms:
                self._sequence = (self._sequence + 1) & MAX_SEQUENCE
                if self._sequence == 0:
                    while now_ms <= self._last_ms:
                        now_ms = int(time.time() * 1000)
            else:
                self._sequence = 0
            self._last_ms = now_ms
            return ((now_ms - EPOCH_MS) << TIMESTAMP_SHIFT) | (self._node_id << NODE_SHIFT) | self._sequence


_default_lock = threading.Lock()
_default_generator = SnowflakeGenerator(node_id=1)


def configure_default_node(node_id: int) -> int:
    # 按进程配置雪花节点号，避免测试/压测/服务多进程并发写入同一数据库时主键冲突
    global _default_generator
    if node_id < 0 or node_id > MAX_NODE_ID:
        raise ValueError(f"node_id 必须介于 0 和 {MAX_NODE_ID} 之间")
    with _default_lock:
        if _default_generator.node_id != node_id:
            _default_generator = SnowflakeGenerator(node_id=node_id)
        return _default_generator.node_id


def current_node_id() -> int:
    with _default_lock:
        return _default_generator.node_id


def next_id() -> int:
    return _default_generator.next_id()
