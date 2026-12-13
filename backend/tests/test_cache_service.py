"""Batch 4 Redis 缓存编排确定性测试（无需 redis/fastapi/pydantic，工作区 python 可跑）。

覆盖：会话缓存归属校验（防越权命中）/ 最近 N 条截断 / 写路径失效键 /
幂等键占锁与释放（键含 user_id 隔离）/ redis 缺席时 fail-open 降级
（读返回 None、幂等锁放行、写不抛错）。

运行（工作区 shell 即可）：
  /d/anaconda/python.exe -X utf8 backend/tests/test_cache_service.py
"""

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.db import redis_client as rc          # noqa: E402
from app.services import cache_service as cs   # noqa: E402

PASSED = []


def check(name, cond, detail=""):
    assert cond, f"FAIL: {name} {detail}"
    PASSED.append(name)
    print(f"  PASS {name}")


class FakeRedis:
    """内存版 redis_client：按 key 存 JSON，记录删除。"""

    def __init__(self):
        self.store = {}
        self.deleted = []

    def get_json(self, key):
        return self.store.get(key)

    def set_json(self, key, value, ttl):
        self.store[key] = value

    def delete(self, key):
        self.deleted.append(key)
        self.store.pop(key, None)

    def acquire(self, key, value="1", ttl=86400):
        if key in self.store:
            return False
        self.store[key] = value
        return True

    def release(self, key):
        self.delete(key)


def with_fake():
    """把 redis_client 的五个公开函数替换为 FakeRedis 实现，返回 fake（用完恢复）。"""
    fake = FakeRedis()
    originals = {name: getattr(rc, name)
                 for name in ("get_json", "set_json", "delete", "acquire", "release")}
    for name in ("get_json", "set_json", "delete", "acquire", "release"):
        setattr(rc, name, getattr(fake, name))
    return fake, originals


def restore(originals):
    for name, fn in originals.items():
        setattr(rc, name, fn)


def test_conv_cache_lifecycle():
    print("[1] 会话缓存：归属校验 + 截断 + 写路径失效")
    fake, originals = with_fake()
    try:
        u1, u2, conv = "u1", "u2", "conv-1"
        msgs = [{"role": "user", "text": f"m{i}"} for i in range(30)]
        cs.put_recent_messages(u1, conv, msgs)
        check("最近 20 条截断",
              len(fake.store[cs._conv_key(conv)]["messages"]) == cs.RECENT_MSG_COUNT)
        check("payload 带 user_id 归属", fake.store[cs._conv_key(conv)]["user_id"] == u1)

        got = cs.get_recent_messages(u1, conv)
        check("本人命中返回消息", got is not None and len(got) == 20 and got[0]["text"] == "m10")
        check("他人访问视为未命中（越权隔离）", cs.get_recent_messages(u2, conv) is None)
        check("无缓存返回 None", cs.get_recent_messages(u1, "conv-none") is None)

        cs.invalidate_conversation(conv)
        check("失效键删除", cs._conv_key(conv) in fake.deleted)
        check("失效后读取 None", cs.get_recent_messages(u1, conv) is None)
    finally:
        restore(originals)


def test_idempotency_key():
    print("[2] 幂等键：占锁/重复/释放/用户隔离")
    fake, originals = with_fake()
    try:
        check("首次 claim 成功", cs.claim_run("u1", "run-1") is True)
        check("同用户同 run_id 重复被拒", cs.claim_run("u1", "run-1") is False)
        check("不同用户同 run_id 不冲突（键隔离）", cs.claim_run("u2", "run-1") is True)

        cs.release_run("u1", "run-1")
        check("释放后可重新 claim", cs.claim_run("u1", "run-1") is True)
        check("幂等键含 user_id", cs._idem_key("u1", "run-1").endswith("u1:run-1"))
    finally:
        restore(originals)


def test_redis_absent_fail_open():
    print("[3] redis 缺席降级：读 None / 锁放行 / 写不抛错（真实模块路径）")
    saved_client, saved_failed = rc._client, rc._client_failed
    rc._client, rc._client_failed = None, True  # 模拟连接失败后的禁用态
    try:
        check("get_json 返回 None", rc.get_json("k") is None)
        check("acquire fail-open 放行", rc.acquire("k") is True)
        check("set_json/delete/release 不抛错",
              rc.set_json("k", {}, 60) is None
              and rc.delete("k") is None
              and rc.release("k") is None)
    finally:
        rc._client, rc._client_failed = saved_client, saved_failed


def main():
    test_conv_cache_lifecycle()
    test_idempotency_key()
    test_redis_absent_fail_open()
    print(f"\n全部通过: {len(PASSED)} 项")


if __name__ == "__main__":
    main()
