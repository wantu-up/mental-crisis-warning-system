"""
数据库初始化 / 修复脚本 (SQLite 降级方案)
=========================================
原项目 db.py 依赖 MySQL(pymysql), 在没有 MySQL 环境时,
本脚本用 Python 标准库 sqlite3 创建本地 SQLite 数据库作为降级方案,
保证项目开箱即用、数据可落地。

职责:
1. 创建 data/database.db (SQLite)
2. 创建 warning_student 表(字段参照 db.py 的定义, 类型适配 SQLite)
3. 创建 warning_records 表(存储 AI 对话评估记录)
4. 插入若干示例数据
5. 打印表结构和记录数

特点: 仅依赖 sqlite3 标准库, 不依赖 pymysql。
"""

import os
import sqlite3
import uuid
from datetime import datetime

# ==================== 配置 ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "database.db")

# ==================== 建表 SQL ====================
# warning_student: 字段参照 db.py 的定义, 类型适配 SQLite
#   VARCHAR -> TEXT, FLOAT -> REAL, TINYINT(1) -> INTEGER,
#   DATETIME -> TIMESTAMP, COMMENT 用 SQL 注释保留说明
SQL_CREATE_WARNING_STUDENT = """
CREATE TABLE IF NOT EXISTS warning_student (
    id                  TEXT    PRIMARY KEY,                          -- 记录ID(UUID)
    student_name        TEXT    NOT NULL,                            -- 学生姓名
    student_id          TEXT    NOT NULL,                            -- 学号
    risk_score          REAL    DEFAULT 0,                           -- 风险分数(0-1)
    risk_level          TEXT    DEFAULT '低风险',                    -- 风险等级(低/中/高)
    self_harm_score     REAL    DEFAULT 0,                           -- 自伤风险分数
    analysis_text       TEXT,                                        -- 分析文本
    llm_analysis        TEXT,                                        -- LLM分析结果
    transfer_triggered  INTEGER DEFAULT 0,                           -- 是否触发转人工(0/1)
    created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP,        -- 创建时间
    updated_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP          -- 更新时间
);
"""

SQL_CREATE_WARNING_RECORDS = """
CREATE TABLE IF NOT EXISTS warning_records (
    id                  TEXT    PRIMARY KEY,                         -- 记录ID(UUID)
    session_id          TEXT,                                         -- 会话ID
    user_id            TEXT,                                         -- 用户/学号
    user_message       TEXT,                                        -- 用户对话文本
    ai_reply            TEXT,                                        -- AI回复
    risk_score          REAL,                                         -- 最终风险分(0-1)
    risk_level          TEXT,                                         -- 最终风险等级
    ml_score            REAL,                                         -- ML模型风险分
    llm_score           REAL,                                         -- LLM风险分
    decision_reason     TEXT,                                        -- 决策理由
    transfer_triggered  INTEGER DEFAULT 0,                          -- 是否触发转人工
    sources             TEXT,                                        -- RAG检索来源(JSON字符串)
    created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP         -- 创建时间
);
"""


def get_connection():
    """获取 SQLite 连接(自动创建 data 目录)"""
    os.makedirs(DATA_DIR, exist_ok=True)
    # row_factory 设为 sqlite3.Row, 便于按列名访问
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def create_tables(conn):
    """创建表(如不存在)并补建索引"""
    cur = conn.cursor()
    cur.execute(SQL_CREATE_WARNING_STUDENT)
    cur.execute(SQL_CREATE_WARNING_RECORDS)

    # 索引(参照 db.py 的索引定义,适配 SQLite)
    index_sqls = [
        "CREATE INDEX IF NOT EXISTS idx_ws_student_id  ON warning_student(student_id);",
        "CREATE INDEX IF NOT EXISTS idx_ws_risk_level  ON warning_student(risk_level);",
        "CREATE INDEX IF NOT EXISTS idx_ws_created_at  ON warning_student(created_at);",
        "CREATE INDEX IF NOT EXISTS idx_wr_session_id  ON warning_records(session_id);",
        "CREATE INDEX IF NOT EXISTS idx_wr_risk_level  ON warning_records(risk_level);",
        "CREATE INDEX IF NOT EXISTS idx_wr_created_at  ON warning_records(created_at);",
    ]
    for sql in index_sqls:
        cur.execute(sql)

    conn.commit()
    cur.close()


def insert_sample_students(conn):
    """向 warning_student 插入示例数据(已存在则跳过)"""
    cur = conn.cursor()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    samples = [
        {
            "id": str(uuid.uuid4()),
            "student_name": "张明",
            "student_id": "2021001001",
            "risk_score": 0.85,
            "risk_level": "高风险",
            "self_harm_score": 8.0,
            "analysis_text": "近期情绪低落,多次提到想伤害自己,睡眠严重不足。",
            "llm_analysis": "检测到明确自伤倾向,建议立即介入并联系心理中心。",
            "transfer_triggered": 1,
            "created_at": now,
        },
        {
            "id": str(uuid.uuid4()),
            "student_name": "李华",
            "student_id": "2021001002",
            "risk_score": 0.45,
            "risk_level": "中风险",
            "self_harm_score": 3.0,
            "analysis_text": "学业压力较大,出现持续焦虑与失眠,但未表达自伤想法。",
            "llm_analysis": "存在中度焦虑与睡眠问题,建议加强关怀与定期回访。",
            "transfer_triggered": 0,
            "created_at": now,
        },
        {
            "id": str(uuid.uuid4()),
            "student_name": "王芳",
            "student_id": "2021001003",
            "risk_score": 0.15,
            "risk_level": "低风险",
            "self_harm_score": 1.0,
            "analysis_text": "情绪总体平稳,偶有考前紧张,社交与睡眠正常。",
            "llm_analysis": "无明显心理危机指征,保持常规关注即可。",
            "transfer_triggered": 0,
            "created_at": now,
        },
    ]

    inserted = 0
    for s in samples:
        # 用 INSERT OR IGNORE 避免重复插入(以 id 为主键)
        cur.execute(
            """INSERT OR IGNORE INTO warning_student
               (id, student_name, student_id, risk_score, risk_level,
                self_harm_score, analysis_text, llm_analysis,
                transfer_triggered, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (s["id"], s["student_name"], s["student_id"], s["risk_score"],
             s["risk_level"], s["self_harm_score"], s["analysis_text"],
             s["llm_analysis"], s["transfer_triggered"], s["created_at"]),
        )
        inserted += cur.rowcount

    conn.commit()
    cur.close()
    return inserted


def insert_sample_records(conn):
    """向 warning_records 插入示例 AI 对话评估记录"""
    cur = conn.cursor()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    samples = [
        {
            "id": str(uuid.uuid4()),
            "session_id": "sess-0001",
            "user_id": "2021001001",
            "user_message": "最近真的撑不下去了,觉得自己毫无价值。",
            "ai_reply": "我听到你了,你的感受很重要,我们一起慢慢来好吗?",
            "risk_score": 0.85,
            "risk_level": "高风险",
            "ml_score": 0.86,
            "llm_score": 0.84,
            "decision_reason": "ML判定高风险,直接触发转人工(抢时间)",
            "transfer_triggered": 1,
            "sources": "[]",
            "created_at": now,
        },
        {
            "id": str(uuid.uuid4()),
            "session_id": "sess-0002",
            "user_id": "2021001002",
            "user_message": "最近作业太多,有点焦虑,晚上也睡不好。",
            "ai_reply": "压力大的时候确实会这样,要不要试着先做一件小事?",
            "risk_score": 0.42,
            "risk_level": "中风险",
            "ml_score": 0.40,
            "llm_score": 0.45,
            "decision_reason": "加权分=0.42,判中风险",
            "transfer_triggered": 0,
            "sources": "[CBT认知行为疗法自助技巧]",
            "created_at": now,
        },
        {
            "id": str(uuid.uuid4()),
            "session_id": "sess-0003",
            "user_id": "2021001003",
            "user_message": "今天心情还不错,准备去参加社团活动。",
            "ai_reply": "听起来很棒!祝你玩得开心~",
            "risk_score": 0.12,
            "risk_level": "低风险",
            "ml_score": 0.12,
            "llm_score": None,
            "decision_reason": "ML判定低风险,跳过LLM分析",
            "transfer_triggered": 0,
            "sources": "[]",
            "created_at": now,
        },
    ]

    inserted = 0
    for s in samples:
        cur.execute(
            """INSERT OR IGNORE INTO warning_records
               (id, session_id, user_id, user_message, ai_reply,
                risk_score, risk_level, ml_score, llm_score,
                decision_reason, transfer_triggered, sources, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (s["id"], s["session_id"], s["user_id"], s["user_message"],
             s["ai_reply"], s["risk_score"], s["risk_level"], s["ml_score"],
             s["llm_score"], s["decision_reason"], s["transfer_triggered"],
             s["sources"], s["created_at"]),
        )
        inserted += cur.rowcount

    conn.commit()
    cur.close()
    return inserted


def print_table_schema(conn, table_name):
    """打印某张表的列结构(列名/类型/非空/默认值/主键)"""
    cur = conn.cursor()
    cur.execute(f"PRAGMA table_info({table_name});")
    cols = cur.fetchall()
    cur.close()

    print(f"\n  表 [{table_name}] 列结构:")
    print(f"    {'列名':<22}{'类型':<12}{'非空':<6}{'主键':<6}{'默认值'}")
    print("    " + "-" * 60)
    for c in cols:
        # sqlite3.Row -> (cid, name, type, notnull, dflt_value, pk)
        name = c[1]
        dtype = c[2] or ""
        notnull = "是" if c[3] else ""
        pk = "是" if c[5] else ""
        default = c[4] if c[4] is not None else ""
        print(f"    {name:<22}{dtype:<12}{notnull:<6}{pk:<6}{default}")


def print_indexes(conn, table_name):
    """打印表的索引"""
    cur = conn.cursor()
    cur.execute(f"PRAGMA index_list({table_name});")
    idxs = cur.fetchall()
    cur.close()
    if not idxs:
        print("    (无索引)")
        return
    names = [i[1] for i in idxs]
    print(f"    索引: {', '.join(names)}")


def count_rows(conn, table_name):
    """统计表记录数"""
    cur = conn.cursor()
    cur.execute(f"SELECT COUNT(*) FROM {table_name};")
    n = cur.fetchone()[0]
    cur.close()
    return n


def show_sample_rows(conn, table_name, limit=3):
    """展示前几条记录"""
    cur = conn.cursor()
    cur.execute(f"SELECT * FROM {table_name} LIMIT {int(limit)};")
    rows = cur.fetchall()
    cur.close()
    return rows


def main():
    print("=" * 60)
    print("数据库初始化 / 修复 (SQLite 降级方案)")
    print("=" * 60)

    # 1. 创建目录与连接
    os.makedirs(DATA_DIR, exist_ok=True)
    conn = get_connection()
    print(f"\n[1] SQLite 数据库: {DB_PATH}")
    print(f"    (不依赖 MySQL/pymysql, 用标准库 sqlite3 实现)")

    # 2. 建表
    create_tables(conn)
    print("\n[2] 表结构创建完成: warning_student, warning_records (+ 索引)")

    # 3. 插入示例数据
    n_ws = insert_sample_students(conn)
    n_wr = insert_sample_records(conn)
    print(f"\n[3] 示例数据插入完成:")
    print(f"    warning_student  新增 {n_ws} 条")
    print(f"    warning_records  新增 {n_wr} 条")

    # 4. 打印表结构
    print("\n[4] 表结构:")
    for tbl in ("warning_student", "warning_records"):
        print_table_schema(conn, tbl)
        print_indexes(conn, tbl)

    # 5. 打印记录数与样本
    print("\n[5] 记录统计:")
    for tbl in ("warning_student", "warning_records"):
        cnt = count_rows(conn, tbl)
        print(f"    {tbl}: 共 {cnt} 条记录")
        rows = show_sample_rows(conn, tbl, limit=2)
        if rows:
            print(f"    --- {tbl} 样本(前 2 条) ---")
            for r in rows:
                d = dict(r)
                # 只打印关键字段,避免过长
                if tbl == "warning_student":
                    print(f"      id={d['id'][:8]}.., name={d['student_name']}, "
                          f"sid={d['student_id']}, level={d['risk_level']}, "
                          f"score={d['risk_score']}, self_harm={d['self_harm_score']}, "
                          f"transfer={d['transfer_triggered']}")
                else:
                    print(f"      id={d['id'][:8]}.., sess={d['session_id']}, "
                          f"level={d['risk_level']}, score={d['risk_score']}, "
                          f"transfer={d['transfer_triggered']}")
                    print(f"        user: {d['user_message'][:30]}")
                    print(f"        ai  : {d['ai_reply'][:30]}")

    conn.close()
    print("\n" + "=" * 60)
    print("数据库初始化完成! 文件位置:")
    print(f"  {DB_PATH}")
    print("=" * 60)
    print("\n说明: 原项目 db.py 使用 MySQL(pymysql), 本脚本提供 SQLite 降级方案,")
    print("保证无 MySQL 环境时数据仍可落地。后续可按需将 db.py 切换回 MySQL。")


if __name__ == "__main__":
    main()
