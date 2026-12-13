"""Redis 缓存编排（Batch 4）：会话最近消息缓存 + 幂等键。低层读写见 db/redis_client。

- 会话缓存（cache-aside）：conversation_id → 最近 N 条消息，payload 带 user_id 做归属校验
  （防越权命中他人会话）；写路径失效（追加/删除消息后 DEL），读路径未命中回源 DB 并回填。
- 幂等键：客户端可选携带 run_id，SET NX 占锁；重复 run_id 拒绝重放（409）。
- 不做 memory 快照缓存：build_memory 是词面计算（毫秒级），缓存收益小且随档案版本
  失效难管，方案已明确排除。
"""

from ..db import redis_client

RECENT_MSG_COUNT = 20        # 会话缓存保留最近消息条数（≥4 轮问答所需）
CONV_CACHE_TTL = 1800        # 30 分钟，写路径主动失效兜底
IDEM_TTL = 86400             # 幂等键 24 小时


def _conv_key(conv_id: str) -> str:
    return f"medical:conv:{conv_id}:recent"


def _idem_key(user_id: str, run_id: str) -> str:
    return f"medical:idem:{user_id}:{run_id}"


def get_recent_messages(user_id: str, conv_id: str):
    """缓存命中且归属一致时返回消息列表；未命中/降级返回 None（调用方回源 DB）。"""
    payload = redis_client.get_json(_conv_key(conv_id))
    if payload and payload.get("user_id") == user_id:
        return payload.get("messages")
    return None


def put_recent_messages(user_id: str, conv_id: str, messages: list) -> None:
    redis_client.set_json(_conv_key(conv_id),
                          {"user_id": user_id, "messages": messages[-RECENT_MSG_COUNT:]},
                          CONV_CACHE_TTL)


def invalidate_conversation(conv_id: str) -> None:
    redis_client.delete(_conv_key(conv_id))


def claim_run(user_id: str, run_id: str) -> bool:
    """幂等占锁；重复 run_id 返回 False（调用方回 409），Redis 不可用 fail-open 返回 True。"""
    return redis_client.acquire(_idem_key(user_id, run_id), ttl=IDEM_TTL)


def release_run(user_id: str, run_id: str) -> None:
    """执行失败时释放幂等键，允许客户端用同一 run_id 重试。"""
    redis_client.release(_idem_key(user_id, run_id))
