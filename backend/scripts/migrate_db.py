"""SQLite → PostgreSQL 一次性数据迁移（Batch 3）。

用法（运行机）：
  python backend/scripts/migrate_db.py --source backend/data/medical_assistant.db
环境：DATABASE_URL 指向目标 PostgreSQL（写在 backend/.env 或进程环境变量均可，脚本自动加载 .env）

流程：目标库建表（幂等，含 records 版本/冲突列迁移）→ 按外键依赖顺序逐表拷贝 →
逐表行数校验。幂等：目标表已有数据则跳过（存在即跳过）；--force 清空目标表后重拷
（按外键依赖逆序删除，conversations/threads 的级联会自动清掉 messages/events）。
"""

import argparse
import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from sqlalchemy import create_engine, inspect, text  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from app.db import database as db  # noqa: E402

load_dotenv(BACKEND_DIR / ".env")  # 独立运行时读 backend/.env（服务进程由 config.py 加载）

# 拷贝顺序（外键依赖：先父后子）
TABLES = ["users", "conversations", "messages", "threads", "events",
          "approvals", "records", "medication_reminders"]

# records 源库可能缺版本/冲突列（旧 schema 导出）：缺列时按迁移默认值补齐
_RECORD_DEFAULTS = {"status": "active", "version": 1,
                    "supersedes_id": None, "updated_at": "created_at"}


def main():
    parser = argparse.ArgumentParser(description="SQLite → PostgreSQL 数据迁移")
    parser.add_argument("--source", default=str(BACKEND_DIR / "data" / "medical_assistant.db"),
                        help="源 SQLite 文件路径（默认 backend/data/medical_assistant.db）")
    parser.add_argument("--force", action="store_true",
                        help="目标表已有数据时清空重拷（默认跳过）")
    args = parser.parse_args()

    target_url = os.environ.get("DATABASE_URL", "").strip()
    if not target_url:
        sys.exit("请设置 DATABASE_URL 指向目标 PostgreSQL"
                 "（如 postgresql+psycopg://user:pass@localhost:5432/medical）")
    if not target_url.startswith("postgresql"):
        sys.exit(f"DATABASE_URL 必须为 postgresql 连接串（收到 {target_url.split(':')[0]}）")

    source_path = Path(args.source).resolve()
    if not source_path.exists():
        sys.exit(f"源 SQLite 文件不存在: {source_path}")

    source = create_engine(f"sqlite:///{source_path.as_posix()}")
    db.configure(target_url)
    db.init_db()          # 目标库建表（幂等）+ records 列迁移
    target = db._get_engine()

    src_insp = inspect(source)
    with source.connect() as sconn, target.begin() as tconn:
        for table in TABLES:
            n_target = tconn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar()
            if n_target and not args.force:
                print(f"[跳过] {table}: 目标已有 {n_target} 行（--force 清空重拷）")
                continue
            if n_target and args.force:
                tconn.execute(text(f"DELETE FROM {table}"))
                print(f"[清空] {table}: 原 {n_target} 行已删除")
            src_cols = [c["name"] for c in src_insp.get_columns(table)]
            rows = [dict(r) for r in sconn.execute(text(f"SELECT * FROM {table}")).mappings()]
            if table == "records":
                for r in rows:
                    for col, default in _RECORD_DEFAULTS.items():
                        if r.get(col) is None:
                            r[col] = r["created_at"] if default == "created_at" else default
            if rows:
                tconn.execute(db.metadata.tables[table].insert(), rows)
            print(f"[拷贝] {table}: {len(rows)} 行")

    with target.connect() as tconn:
        for table in TABLES:
            n = tconn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar()
            print(f"[校验] {table}: {n}")
    print("迁移完成")


if __name__ == "__main__":
    main()
