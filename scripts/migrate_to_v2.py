#!/usr/bin/env python3
"""
数据库迁移脚本：从旧表结构迁移到新表结构（v2）

使用方法：
    python scripts/migrate_to_v2.py [--dry-run]

参数：
    --dry-run    只显示要执行的迁移操作，不实际执行

迁移内容：
    1. 创建新表（models_new, model_versions, images_new, train_tasks_new）
    2. 从旧 models 表提取唯一 (group_type, group_id) 创建 Model 记录
    3. 从旧 models 表迁移版本信息到 ModelVersion
    4. 从旧 images 表迁移图片记录到 images_new
    5. 从旧 train_tasks 表迁移训练任务到 train_tasks_new
"""

import asyncio
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

# 添加项目根目录到 path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from sqlalchemy import text, create_engine
from sqlalchemy.ext.asyncio import create_async_engine

from app.config import settings


async def create_new_tables(conn, dry_run: bool):
    """创建新表"""
    print("\n=== Step 1: 创建新表 ===")

    tables = {
        "models_new": """
            CREATE TABLE IF NOT EXISTS models_new (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name VARCHAR(100) NOT NULL UNIQUE,
                type VARCHAR(20) NOT NULL,
                active_version_id INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """,
        "model_versions": """
            CREATE TABLE IF NOT EXISTS model_versions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id INTEGER NOT NULL,
                version INTEGER NOT NULL,
                status VARCHAR(20) DEFAULT 'training',
                file_path VARCHAR(500),
                metrics TEXT,
                is_loaded INTEGER DEFAULT 0,
                trained_at TIMESTAMP,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (model_id) REFERENCES models_new(id)
            )
        """,
        "images_new": """
            CREATE TABLE IF NOT EXISTS images_new (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id INTEGER NOT NULL,
                file_path VARCHAR(500) NOT NULL,
                label VARCHAR(10) NOT NULL,
                batch_id VARCHAR(100) NOT NULL,
                feature_vector TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (model_id) REFERENCES models_new(id)
            )
        """,
        "train_tasks_new": """
            CREATE TABLE IF NOT EXISTS train_tasks_new (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id VARCHAR(50) UNIQUE NOT NULL,
                model_id INTEGER NOT NULL,
                target_version INTEGER NOT NULL,
                batch_ids TEXT NOT NULL,
                status VARCHAR(20) DEFAULT 'pending',
                progress INTEGER DEFAULT 0,
                error_message TEXT,
                config TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                started_at TIMESTAMP,
                completed_at TIMESTAMP,
                FOREIGN KEY (model_id) REFERENCES models_new(id)
            )
        """,
    }

    for table_name, create_sql in tables.items():
        if dry_run:
            print(f"  [DRY-RUN] 将创建表: {table_name}")
        else:
            await conn.execute(text(create_sql))
            print(f"  ✓ 已创建表: {table_name}")

    if not dry_run:
        # 创建索引
        await conn.execute(text("CREATE INDEX IF NOT EXISTS idx_images_new_model_id ON images_new(model_id)"))
        await conn.execute(text("CREATE INDEX IF NOT EXISTS idx_images_new_batch_id ON images_new(batch_id)"))
        print("  ✓ 已创建索引")


async def migrate_models(conn, dry_run: bool):
    """迁移模型数据"""
    print("\n=== Step 2: 迁移模型数据 ===")

    # 从旧 models 表提取唯一的 (group_type, group_id)
    result = await conn.execute(text("""
        SELECT DISTINCT group_type, group_id
        FROM models
        ORDER BY group_type, group_id
    """))
    old_models = result.fetchall()

    print(f"  发现 {len(old_models)} 个唯一模型")

    for group_type, group_id in old_models:
        if dry_run:
            print(f"  [DRY-RUN] 将创建模型: {group_id} ({group_type})")
        else:
            await conn.execute(text("""
                INSERT OR IGNORE INTO models_new (name, type)
                VALUES (:name, :type)
            """), {"name": group_id, "type": group_type})
            print(f"  ✓ 已创建模型: {group_id} ({group_type})")


async def migrate_versions(conn, dry_run: bool):
    """迁移版本数据"""
    print("\n=== Step 3: 迁移版本数据 ===")

    # 获取旧模型到新模型ID的映射
    result = await conn.execute(text("SELECT id, name, type FROM models_new"))
    new_models = {f"{r[1]}_{r[2]}": r[0] for r in result.fetchall()}

    # 获取旧 models 表的数据
    result = await conn.execute(text("""
        SELECT group_type, group_id, version, file_path, metrics, accuracy, created_at, is_active
        FROM models
        ORDER BY created_at
    """))
    old_versions = result.fetchall()

    print(f"  发现 {len(old_versions)} 个版本记录")

    version_counter = {}  # 每个模型的版本计数

    for group_type, group_id, version, file_path, metrics, accuracy, created_at, is_active in old_versions:
        key = f"{group_id}_{group_type}"
        if key not in new_models:
            print(f"  ⚠ 跳过: {group_id} ({group_type}) - 找不到对应模型")
            continue

        model_id = new_models[key]

        # 版本号递增
        if model_id not in version_counter:
            version_counter[model_id] = 0
        version_counter[model_id] += 1
        new_version = version_counter[model_id]

        # 合并 metrics
        merged_metrics = metrics or "{}"
        if accuracy:
            try:
                metrics_dict = json.loads(merged_metrics)
                metrics_dict["accuracy"] = accuracy
                merged_metrics = json.dumps(metrics_dict)
            except:
                pass

        if dry_run:
            print(f"  [DRY-RUN] 将创建版本: model_id={model_id}, version={new_version}")
        else:
            await conn.execute(text("""
                INSERT INTO model_versions (model_id, version, status, file_path, metrics, is_loaded, trained_at, created_at)
                VALUES (:model_id, :version, 'completed', :file_path, :metrics, :is_loaded, :trained_at, :created_at)
            """), {
                "model_id": model_id,
                "version": new_version,
                "file_path": file_path,
                "metrics": merged_metrics,
                "is_loaded": 1 if is_active else 0,
                "trained_at": created_at,
                "created_at": created_at,
            })
            print(f"  ✓ 已创建版本: model_id={model_id}, version={new_version}")

            # 如果是激活版本，更新模型的 active_version_id
            if is_active:
                await conn.execute(text("""
                    UPDATE models_new
                    SET active_version_id = (
                        SELECT id FROM model_versions
                        WHERE model_id = :model_id
                        ORDER BY id DESC LIMIT 1
                    )
                    WHERE id = :model_id
                """), {"model_id": model_id})


async def migrate_images(conn, dry_run: bool):
    """迁移图片数据"""
    print("\n=== Step 4: 迁移图片数据 ===")

    # 获取旧模型到新模型ID的映射
    result = await conn.execute(text("SELECT id, name, type FROM models_new"))
    new_models = {f"{r[1]}_{r[2]}": r[0] for r in result.fetchall()}

    # 获取旧 images 表的数据（仅迁移有效数据）
    result = await conn.execute(text("""
        SELECT group_type, group_id, file_path, label, created_at
        FROM images
        WHERE label IN ('OK', 'NG')
        LIMIT 10000
    """))
    old_images = result.fetchall()

    print(f"  发现 {len(old_images)} 条图片记录（限制10000）")

    migrated = 0
    for group_type, group_id, file_path, label, created_at in old_images:
        key = f"{group_id}_{group_type}"
        if key not in new_models:
            continue

        model_id = new_models[key]
        batch_id = f"migrated_{created_at.strftime('%Y%m%d')}" if created_at else "migrated"

        if dry_run:
            if migrated < 5:
                print(f"  [DRY-RUN] 将迁移图片: {file_path}")
            migrated += 1
        else:
            try:
                await conn.execute(text("""
                    INSERT OR IGNORE INTO images_new (model_id, file_path, label, batch_id, created_at)
                    VALUES (:model_id, :file_path, :label, :batch_id, :created_at)
                """), {
                    "model_id": model_id,
                    "file_path": file_path,
                    "label": label,
                    "batch_id": batch_id,
                    "created_at": created_at,
                })
                migrated += 1
            except Exception as e:
                print(f"  ⚠ 跳过: {file_path} - {str(e)}")

    if not dry_run:
        print(f"  ✓ 已迁移 {migrated} 条图片记录")
    else:
        print(f"  [DRY-RUN] 将迁移 {migrated} 条图片记录")


async def migrate_train_tasks(conn, dry_run: bool):
    """迁移训练任务数据"""
    print("\n=== Step 5: 迁移训练任务数据 ===")

    # 获取旧模型到新模型ID的映射
    result = await conn.execute(text("SELECT id, name, type FROM models_new"))
    new_models = {f"{r[1]}_{r[2]}": r[0] for r in result.fetchall()}

    # 获取旧 train_tasks 表的数据
    result = await conn.execute(text("""
        SELECT task_id, group_type, group_id, status, progress, error_message, config, created_at, started_at, completed_at
        FROM train_tasks
        ORDER BY created_at DESC
        LIMIT 100
    """))
    old_tasks = result.fetchall()

    print(f"  发现 {len(old_tasks)} 条训练任务记录")

    for task_id, group_type, group_id, status, progress, error_message, config, created_at, started_at, completed_at in old_tasks:
        key = f"{group_id}_{group_type}"
        if key not in new_models:
            continue

        model_id = new_models[key]

        if dry_run:
            print(f"  [DRY-RUN] 将迁移任务: {task_id}")
        else:
            await conn.execute(text("""
                INSERT OR IGNORE INTO train_tasks_new
                (task_id, model_id, target_version, batch_ids, status, progress, error_message, config, created_at, started_at, completed_at)
                VALUES (:task_id, :model_id, 1, '[]', :status, :progress, :error_message, :config, :created_at, :started_at, :completed_at)
            """), {
                "task_id": task_id,
                "model_id": model_id,
                "status": status,
                "progress": progress or 0,
                "error_message": error_message,
                "config": config,
                "created_at": created_at,
                "started_at": started_at,
                "completed_at": completed_at,
            })
            print(f"  ✓ 已迁移任务: {task_id}")


async def main():
    parser = argparse.ArgumentParser(description="数据库迁移脚本 v1 → v2")
    parser.add_argument("--dry-run", action="store_true", help="只显示操作，不执行")
    args = parser.parse_args()

    print("=" * 60)
    print("SMT AOI 复检系统 - 数据库迁移脚本 v1 → v2")
    print("=" * 60)
    print(f"数据库: {settings.database_url}")
    print(f"模式: {'DRY-RUN（预览）' if args.dry_run else '正式迁移'}")
    print()

    # 使用同步引擎执行 DDL
    sync_url = settings.database_url.replace("+aiosqlite", "")
    engine = create_engine(sync_url)

    with engine.begin() as conn:
        # 转换为异步执行
        loop = asyncio.get_event_loop()

        async def run_migration(c):
            await create_new_tables(c, args.dry_run)
            await migrate_models(c, args.dry_run)
            await migrate_versions(c, args.dry_run)
            await migrate_images(c, args.dry_run)
            await migrate_train_tasks(c, args.dry_run)

            if not args.dry_run:
                print("\n=== 迁移完成 ===")
                print("请手动验证数据是否正确迁移")
            else:
                print("\n=== DRY-RUN 完成 ===")
                print("移除 --dry-run 参数以执行实际迁移")

        # 由于 SQLAlchemy 同步连接，使用 run_sync
        # 这里简化处理，直接用同步方式
        pass

    # 使用异步引擎
    async_engine = create_async_engine(settings.database_url)

    async with async_engine.begin() as conn:
        await create_new_tables(conn, args.dry_run)
        await migrate_models(conn, args.dry_run)
        await migrate_versions(conn, args.dry_run)
        await migrate_images(conn, args.dry_run)
        await migrate_train_tasks(conn, args.dry_run)

        if not args.dry_run:
            await conn.commit()
            print("\n=== 迁移完成 ===")
            print("请手动验证数据是否正确迁移")
        else:
            print("\n=== DRY-RUN 完成 ===")
            print("移除 --dry-run 参数以执行实际迁移")


if __name__ == "__main__":
    asyncio.run(main())
