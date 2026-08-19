"""
会话记忆管理器
================
基于内存字典的短期会话状态管理 (无Redis依赖的降级方案)

功能:
1. 存储和读取对话历史
2. 管理会话状态(风险等级、转人工状态等)
3. 超过最大轮数时自动截断(不调用LLM压缩,保持轻量)

如需启用Redis版本,安装redis后替换实现即可
"""

import json
import logging
from typing import List, Dict, Optional
from collections import OrderedDict

from config import settings

logger = logging.getLogger(__name__)

# LRU缓存: 最多保留100个会话,每个会话最多保留MAX_HISTORY_TURNS*2条消息
_MAX_SESSIONS = 100


class SessionMemory:
    """
    基于内存的会话记忆管理

    降级方案: 当Redis不可用时,用内存字典替代
    - 优点: 无外部依赖,启动即用
    - 缺点: 重启后丢失,不支持多实例共享
    - 适用: 开发/演示/单机部署
    """

    def __init__(self):
        self._sessions: OrderedDict = OrderedDict()
        self._states: Dict[str, dict] = {}
        logger.info("内存版会话记忆管理器已初始化 (Redis降级模式)")

    def _session_key(self, session_id: str) -> str:
        return f"session:{session_id}:messages"

    def _state_key(self, session_id: str) -> str:
        return f"session:{session_id}:state"

    def add_message(self, session_id: str, role: str, content: str):
        """添加一条对话消息"""
        key = self._session_key(session_id)
        if key not in self._sessions:
            self._sessions[key] = []
        self._sessions[key].append({"role": role, "content": content})

        # LRU淘汰: 超过最大会话数时删除最旧的
        if len(self._sessions) > _MAX_SESSIONS:
            self._sessions.popitem(last=False)

        # 消息数超限时截断(保留最近的)
        max_msgs = settings.MAX_HISTORY_TURNS * 2
        if len(self._sessions[key]) > max_msgs:
            self._sessions[key] = self._sessions[key][-max_msgs:]

    def get_history(self, session_id: str, last_n: int = None) -> List[Dict]:
        """获取对话历史"""
        key = self._session_key(session_id)
        messages = self._sessions.get(key, [])
        if last_n:
            return messages[-last_n:]
        return list(messages)

    def set_state(self, session_id: str, state: dict):
        """设置会话状态"""
        self._states[self._state_key(session_id)] = state

    def get_state(self, session_id: str) -> dict:
        """获取会话状态"""
        return self._states.get(self._state_key(session_id), {})

    def clear_session(self, session_id: str):
        """清除会话"""
        key = self._session_key(session_id)
        if key in self._sessions:
            del self._sessions[key]
        state_key = self._state_key(session_id)
        if state_key in self._states:
            del self._states[state_key]
        logger.info(f"会话 {session_id} 已清除")
