"""
数据库连接模块
================
MySQL 数据库连接管理,用于存储心理测评记录和预警信息

原有功能:
- get_db_connection(): 获取数据库连接
- 表结构: warning_student (心理预警学生表)
"""

import logging
import pymysql
from config import settings

logger = logging.getLogger(__name__)


def get_db_connection():
    """
    获取 MySQL 数据库连接

    使用 config.settings 中的数据库配置:
    - DB_HOST: 主机地址
    - DB_PORT: 端口
    - DB_USER: 用户名
    - DB_PASSWORD: 密码
    - DB_NAME: 数据库名

    Returns:
        pymysql.Connection: 数据库连接对象

    Raises:
        pymysql.Error: 数据库连接失败
    """
    try:
        conn = pymysql.connect(
            host=settings.DB_HOST,
            port=settings.DB_PORT,
            user=settings.DB_USER,
            password=settings.DB_PASSWORD,
            database=settings.DB_NAME,
            charset="utf8mb4",
            cursorclass=pymysql.cursors.DictCursor,
        )
        logger.debug(f"数据库连接成功: {settings.DB_HOST}:{settings.DB_PORT}/{settings.DB_NAME}")
        return conn
    except pymysql.Error as e:
        logger.error(f"数据库连接失败: {e}")
        raise


def init_database():
    """
    初始化数据库表结构

    创建 warning_student 表(如果不存在)
    用于存储心理危机预警记录
    """
    conn = get_db_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS warning_student (
            id VARCHAR(64) PRIMARY KEY,
            student_name VARCHAR(100) NOT NULL COMMENT '学生姓名',
            student_id VARCHAR(50) NOT NULL COMMENT '学号',
            risk_score FLOAT DEFAULT 0 COMMENT '风险分数(0-1)',
            risk_level VARCHAR(20) DEFAULT '低风险' COMMENT '风险等级',
            self_harm_score FLOAT DEFAULT 0 COMMENT '自伤风险分数',
            analysis_text TEXT COMMENT '分析文本',
            llm_analysis TEXT COMMENT 'LLM分析结果',
            transfer_triggered TINYINT(1) DEFAULT 0 COMMENT '是否触发转人工',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
            INDEX idx_student_id (student_id),
            INDEX idx_risk_level (risk_level),
            INDEX idx_created_at (created_at)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='心理预警学生表'
    """)

    conn.commit()
    cur.close()
    conn.close()
    logger.info("数据库表初始化完成")


def save_warning_record(
    student_name: str,
    student_id: str,
    risk_score: float,
    risk_level: str,
    self_harm_score: float = 0,
    analysis_text: str = "",
    llm_analysis: str = "",
    transfer_triggered: bool = False,
) -> str:
    """
    保存预警记录到数据库

    Args:
        student_name: 学生姓名
        student_id: 学号
        risk_score: 风险分数
        risk_level: 风险等级
        self_harm_score: 自伤风险分数
        analysis_text: 分析文本
        llm_analysis: LLM分析结果
        transfer_triggered: 是否触发转人工

    Returns:
        record_id: 记录ID
    """
    import uuid

    conn = get_db_connection()
    cur = conn.cursor()

    record_id = str(uuid.uuid4())

    cur.execute(
        """INSERT INTO warning_student
           (id, student_name, student_id, risk_score, risk_level,
            self_harm_score, analysis_text, llm_analysis, transfer_triggered, created_at)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
        (record_id, student_name, student_id, risk_score, risk_level,
         self_harm_score, analysis_text, llm_analysis, 1 if transfer_triggered else 0,
         None),
    )

    conn.commit()
    cur.close()
    conn.close()

    logger.info(f"预警记录已保存: id={record_id}, student={student_name}, level={risk_level}")
    return record_id


def get_warning_records(student_id: str = None, limit: int = 100) -> list:
    """
    查询预警记录

    Args:
        student_id: 学号(可选,不传则查全部)
        limit: 返回条数上限

    Returns:
        记录列表
    """
    conn = get_db_connection()
    cur = conn.cursor()

    if student_id:
        cur.execute(
            "SELECT * FROM warning_student WHERE student_id = %s ORDER BY created_at DESC LIMIT %s",
            (student_id, limit),
        )
    else:
        cur.execute(
            "SELECT * FROM warning_student ORDER BY created_at DESC LIMIT %s",
            (limit,),
        )

    records = cur.fetchall()
    cur.close()
    conn.close()

    return records


if __name__ == "__main__":
    # 测试数据库连接
    try:
        conn = get_db_connection()
        print("数据库连接成功!")
        conn.close()
    except Exception as e:
        print(f"数据库连接失败: {e}")
        print("请检查 .env 文件中的 DB_HOST, DB_PORT, DB_USER, DB_PASSWORD, DB_NAME 配置")
