"""Redis 客户端（Batch 4，可选依赖）：会话热数据缓存 + 幂等键的低层读写。

降级策略（fail-open，Redis 缺席不阻断业务）：
- 读（get_json）不可用返回 None → 上层回源数据库；
- 幂等锁（acquire）不可用返回 True → 允许执行，仅失去防重放保护；
- 写（set_json/delete）静默忽略。
连接失败只探测一次（_client_failed），本进程内不再重试，重启后自动恢复。

redis 包为函数内懒加载：未安装 redis-py 的测试环境仍可导入本模块。
配置直接读环境变量（与 database.py 同一理由：不 import config，避免 JWT_SECRET 校验）。
"""

import json as _json
import logging
import os

logger = logging.getLogger("medical-backend")

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
REDIS_SOCKET_TIMEOUT = 0.5  # 缓存不可用快速失败，不让请求挂在连接上

_client = None
_client_failed = False


def _get_client():
    global _client, _client_failed
    if _client_failed:
        return None
    if _client is None:
        try:
            import redis
        except ImportError:
            logger.info("未安装 redis 包，会话缓存/幂等键不启用")
            _client_failed = True
            return None
        try:
            _client = redis.Redis.from_url(
                REDIS_URL,
                socket_connect_timeout=REDIS_SOCKET_TIMEOUT,
                socket_timeout=REDIS_SOCKET_TIMEOUT,
                decode_responses=True)
            _client.ping()
        except Exception as e:
            logger.warning("Redis 连接失败（%s），会话缓存/幂等键降级", e)
            _client = None
            _client_failed = True
    return _client


def get_json(key: str):
    """读取 JSON 值；未命中或不可用返回 None（上层回源 DB）。"""
    client = _get_client()
    if not client:
        return None
    try:
        raw = client.get(key)
        return _json.loads(raw) if raw else None
    except Exception:
        logger.warning("Redis GET 失败: %s", key, exc_info=True)
        return None


def set_json(key: str, value, ttl: int) -> None:
    client = _get_client()
    if not client:
        return
    try:
        client.set(key, _json.dumps(value, ensure_ascii=False), ex=ttl)
    except Exception:
        logger.warning("Redis SET 失败: %s", key, exc_info=True)


def delete(key: str) -> None:
    client = _get_client()
    if not client:
        return
    try:
        client.delete(key)
    except Exception:
        logger.warning("Redis DEL 失败: %s", key, exc_info=True)


def acquire(key: str, value: str = "1", ttl: int = 86400) -> bool:
    """SET NX EX 原子占锁：True=拿到锁可执行，False=键已存在（重复提交）。
    Redis 不可用时 fail-open 返回 True（降级为无幂等保护，不阻断请求）。"""
    client = _get_client()
    if not client:
        return True
    try:
        return bool(client.set(key, value, nx=True, ex=ttl))
    except Exception:
        logger.warning("Redis SETNX 失败: %s", key, exc_info=True)
        return True


def release(key: str) -> None:
    """释放幂等键（执行失败时调用，允许客户端用同一 run_id 重试）。"""
    delete(key)
