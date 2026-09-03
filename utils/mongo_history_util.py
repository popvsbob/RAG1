
import os
import logging
import time
import threading
from typing import List, Dict, Any
from datetime import datetime
from pymongo import MongoClient, DESCENDING
from bson import ObjectId
from dotenv import load_dotenv

load_dotenv()

class HistoryMongoTool:
    """
    MongoDB 历史对话记录读写工具 (原生 PyMongo 实现)
    并增加了转换为 LangChain 消息对象的功能

    两个集合：
    - chat_message：逐条对话消息
    - chat_session：会话级意图 + 参数快照（每轮合并覆盖写）
    """

    def __init__(self):
        """
        初始化 MongoDB 连接
        """
        try:
            self.mongo_url = os.getenv("MONGO_URL")
            self.db_name = os.getenv("MONGO_DB_NAME")

            self.client = MongoClient(self.mongo_url)
            self.db = self.client[self.db_name]
            self.chat_message = self.db["chat_message"]
            self.chat_session = self.db["chat_session"]

            # 创建索引以加速查询
            self.chat_message.create_index([("session_id", 1), ("ts", -1)])
            self.chat_session.create_index([("session_id", 1)], unique=True)

            logging.info(f"Successfully connected to MongoDB: {self.db_name}")
        except Exception as e:
            logging.error(f"Failed to connect to MongoDB: {e}")
            raise




def clear_history( session_id: str) -> int:
    """
    6. 清空指定会话的历史记录
    """
    try:
        mongo_tool = get_history_mongo_tool()
        result = mongo_tool.chat_message.delete_many({"session_id": session_id})
        logging.info(f"Deleted {result.deleted_count} messages for session {session_id}")
        return result.deleted_count
    except Exception as e:
        logging.error(f"Error clearing history for session {session_id}: {e}")
        return 0

def save_chat_message( session_id: str, role: str, text: str, rewritten_query: str = "",
                       destinations: List[str] = None, intent: str = None, message_id: str = None) -> str:
    """
    写入一条会话记录
    :param message_id: 主键
    :param rewritten_query: 改写后查询（"; ".join 子查询）
    :param session_id: 会话 ID
    :param role: 角色 (user/assistant)
    :param text: 对话内容
    :param destinations: 关联的目的地城市（可选、可多个）
    :param intent: 本轮意图（planning/qa/chitchat）
    :return: 插入记录的 ObjectId 字符串
    """

    ts = datetime.now().timestamp()

    document = {
        "session_id": session_id,
        "role": role,
        "text": text,
        "rewritten_query": rewritten_query,
        "destinations": destinations,
        "intent": intent,
        "ts": ts
    }

    mongo_tool = get_history_mongo_tool()
    if message_id:
        result = mongo_tool.chat_message.update_one(
            {"_id": ObjectId(message_id)},
            {"$set": document}
        )
        return message_id
    else:
        result = mongo_tool.chat_message.insert_one(document)
        return str(result.inserted_id)


def update_message_destinations( ids: List[str], destinations: List[str]) -> int:
    """
    批量更新历史会话记录的目的地（仅回填尚无目的地的记录）
    """
    try:
        mongo_tool = get_history_mongo_tool()
        object_ids = [ObjectId(i) for i in ids]
        result = mongo_tool.chat_message.update_many(
            {"_id": {"$in": object_ids},
             "$or": [
                 {"destinations": {"$exists": False}},
                 {"destinations": []},
                 {"destinations": None}
             ]
             },
            {"$set": {"destinations": destinations}}
        )
        logging.info(f"Updated {result.modified_count} records to destinations: {destinations}")
        return result.modified_count
    except Exception as e:
        logging.error(f"Error updating history destinations: {e}")
        return 0

def get_recent_messages( session_id: str, limit: int = 10) -> List[Dict[str, Any]]:
    """
     查询最近 N 条对话记录 (返回原始字典格式)
    逻辑：
    - 必须匹配 session_id

    :param session_id: 会话 ID
    :param limit: 条数限制
    :return: 记录列表 (按时间正序排列，方便直接喂给 LLM)
    """
    try:
        mongo_tool = get_history_mongo_tool()
        query = {"session_id": session_id}

        # 按时间倒序取最近 limit 条，再反转为正序返回（修复此前 ASCENDING 取到最早 N 条的 bug）
        cursor = mongo_tool.chat_message.find(query).sort("ts", DESCENDING).limit(limit)
        messages = list(cursor)
        messages.reverse()

        return messages
    except Exception as e:
        logging.error(f"Error getting recent messages: {e}")
        return []


# ==================== chat_session：意图 + 参数快照 ====================

def load_session_params( session_id: str) -> Dict[str, Any]:
    """
    读取会话级意图与参数快照（chat_session 集合）。
    :param session_id: 会话 ID
    :return: {"intent": str|None, "params": dict}；记录不存在时返回 {"intent": None, "params": {}}
    """
    try:
        mongo_tool = get_history_mongo_tool()
        doc = mongo_tool.chat_session.find_one({"session_id": session_id})
        if not doc:
            return {"intent": None, "params": {}}
        return {"intent": doc.get("intent"), "params": doc.get("params") or {}}
    except Exception as e:
        logging.error(f"Error loading session params for {session_id}: {e}")
        return {"intent": None, "params": {}}


def _slots_of_intent(intent: str) -> List[str]:
    """按意图取该意图的槽位键列表（来自 config 槽位 schema）。"""
    from conf.config import get_config
    cfg = get_config()
    if intent == "planning":
        return list(cfg.planning_slots_required) + list(cfg.planning_slots_optional)
    if intent == "qa":
        return list(cfg.qa_slots_required) + list(cfg.qa_slots_optional)
    return []


def merge_and_save_session_params( session_id: str, intent: str, params_delta: Dict[str, Any]) -> Dict[str, Any]:
    """
    合并本轮参数 delta 并覆盖写回 chat_session（每轮都落库，与是否反问解耦）。
    合并规则：
    - delta 值为 None/"" → 删除该槽位（用户取消/否定）
    - 未提及的键不动
    - 旧 intent != 新 intent → 先清空旧意图的全部槽位再合并（意图切换）
    - upsert 写回 {session_id, intent, params, updated_ts}
    :return: 合并后的完整参数 dict
    """
    try:
        mongo_tool = get_history_mongo_tool()
        old = load_session_params(session_id)
        old_intent = old.get("intent")
        old_params = dict(old.get("params") or {})

        delta = params_delta if isinstance(params_delta, dict) else {}
        # 规整 delta：值为 None/"" 的键视为取消项；其余转字符串
        cancel_keys = [k for k, v in delta.items() if v is None or (isinstance(v, str) and not v.strip())]
        update_keys = {k: str(v).strip() for k, v in delta.items() if k not in cancel_keys}

        # 意图切换：清空旧意图槽位
        if old_intent and intent and old_intent != intent:
            for key in _slots_of_intent(old_intent):
                old_params.pop(key, None)

        new_params = dict(old_params)
        for key in cancel_keys:
            new_params.pop(key, None)
        new_params.update(update_keys)

        now = datetime.now().timestamp()
        mongo_tool.chat_session.update_one(
            {"session_id": session_id},
            {"$set": {"session_id": session_id, "intent": intent,
                      "params": new_params, "updated_ts": now}},
            upsert=True,
        )
        return new_params
    except Exception as e:
        logging.error(f"Error merging session params for {session_id}: {e}")
        return {}


# ==================== 会话管理（API 层，§5.5） ====================

def create_session( session_id: str) -> bool:
    """创建（upsert）一个会话初始文档到 chat_session。

    不覆盖已有会话（仅当不存在时插入）。返回是否新建成功。
    :param session_id: 会话 ID
    """
    now = datetime.now().timestamp()
    try:
        mongo_tool = get_history_mongo_tool()
        result = mongo_tool.chat_session.update_one(
            {"session_id": session_id},
            {"$setOnInsert": {"session_id": session_id, "intent": None,
                              "params": {}, "created_ts": now, "updated_ts": now}},
            upsert=True,
        )
        return bool(result.upserted_id)
    except Exception as e:
        logging.error(f"Error creating session {session_id}: {e}")
        return False


def _title_from_text(text: str, limit: int = 10) -> str:
    """取消息文本前 limit 字作为会话标题（去掉首尾空白）。"""
    text = (text or "").strip()
    if not text:
        return ""
    return text[:limit]


def list_sessions( limit: int = 50) -> List[Dict[str, Any]]:
    """列出会话列表（以 chat_session 为主体，按 updated_ts 倒序）。

    对每个会话聚合 chat_message：取最近一条用户消息前 10 字作 title、消息数、最后活跃时间。
    无消息的会话 title 为空串（前端显示"新会话"）。
    :param limit: 返回条数上限
    :return: [{session_id, title, message_count, last_active_ts}]
    """
    try:
        mongo_tool = get_history_mongo_tool()
        sessions = list(
            mongo_tool.chat_session.find().sort("updated_ts", DESCENDING).limit(limit)
        )
        items = []
        for s in sessions:
            sid = s.get("session_id", "")
            # 聚合该会话最近一条用户消息 + 消息数
            latest_user = mongo_tool.chat_message.find_one(
                {"session_id": sid, "role": "user"},
                {"text": 1},
                sort=[("ts", DESCENDING)],
            )
            msg_count = mongo_tool.chat_message.count_documents({"session_id": sid})
            last_ts = s.get("updated_ts") or 0
            # 若 updated_ts 缺失，用最新一条消息时间兜底
            if not last_ts:
                latest_msg = mongo_tool.chat_message.find_one(
                    {"session_id": sid}, {"ts": 1}, sort=[("ts", DESCENDING)])
                last_ts = (latest_msg or {}).get("ts") or 0
            items.append({
                "session_id": sid,
                "title": _title_from_text((latest_user or {}).get("text", "")),
                "message_count": msg_count,
                "last_active_ts": last_ts,
            })
        return items
    except Exception as e:
        logging.error(f"Error listing sessions: {e}")
        return []


def get_session_messages( session_id: str, limit: int = 20, before_ts: float = None) -> List[Dict[str, Any]]:
    """分页取会话消息（按 ts 倒序取 limit 条再正序返回；before_ts 支持向上翻页）。

    :param session_id: 会话 ID
    :param limit: 返回条数上限
    :param before_ts: 仅取 ts < before_ts 的消息（翻页游标）；None 表示取最新
    :return: [{role, text, rewritten_query, destinations, intent, ts}]
    """
    try:
        mongo_tool = get_history_mongo_tool()
        query: Dict[str, Any] = {"session_id": session_id}
        if before_ts is not None:
            query["ts"] = {"$lt": before_ts}
        cursor = mongo_tool.chat_message.find(query).sort("ts", DESCENDING).limit(limit)
        msgs = list(cursor)
        msgs.reverse()  # 正序返回，便于前端展示
        out = []
        for m in msgs:
            out.append({
                "role": m.get("role", ""),
                "text": m.get("text", ""),
                "rewritten_query": m.get("rewritten_query", ""),
                "destinations": m.get("destinations", []),
                "intent": m.get("intent", ""),
                "ts": m.get("ts", 0),
            })
        return out
    except Exception as e:
        logging.error(f"Error getting session messages for {session_id}: {e}")
        return []


def delete_session( session_id: str) -> bool:
    """删除会话（顺序删 chat_message + chat_session 两集合）。

    :param session_id: 会话 ID
    :return: 是否成功（chat_session 存在并删除）
    """
    try:
        mongo_tool = get_history_mongo_tool()
        mongo_tool.chat_message.delete_many({"session_id": session_id})
        result = mongo_tool.chat_session.delete_one({"session_id": session_id})
        return result.deleted_count > 0
    except Exception as e:
        logging.error(f"Error deleting session {session_id}: {e}")
        return False


def session_exists( session_id: str) -> bool:
    """判断会话文档是否存在（chat_session 集合）。

    :param session_id: 会话 ID
    :return: True 表示存在
    """
    try:
        mongo_tool = get_history_mongo_tool()
        return mongo_tool.chat_session.find_one({"session_id": session_id}) is not None
    except Exception as e:
        logging.error(f"Error checking session {session_id}: {e}")
        return False


# ==================== 惰性单例 + 失败短路缓存（R7） ====================
# 设计：
# 1. 惰性初始化——模块加载不再连接 Mongo（此前模块级初始化导致 api.main 导入耗时 ~32s）；
# 2. 失败短路——连接失败后 _FAIL_COOLDOWN_SECONDS 内的调用直接快速失败（抛 RuntimeError），
#    不再每次请求都阻塞 ~30s 重试；异常由各调用方既有的 try/except 降级吸收。
_FAIL_COOLDOWN_SECONDS = 60
_history_mongo_tool = None
_last_fail_ts = 0.0          # 最近一次连接失败的 time.time()
_init_lock = threading.Lock()


def _cooldown_active() -> bool:
    """是否处于失败冷却期（近期连接失败过且未超冷却窗口）。"""
    return (time.time() - _last_fail_ts) < _FAIL_COOLDOWN_SECONDS


def get_history_mongo_tool() -> HistoryMongoTool:
    """获取历史 Mongo 工具单例（惰性 + 失败短路）。

    - 首次调用才真正建连（含建索引）；
    - 连接失败后进入冷却期，冷却期内的调用直接抛 RuntimeError 快速失败；
    - 冷却期过后由下一个调用触发重试。
    """
    global _history_mongo_tool, _last_fail_ts

    if _history_mongo_tool is not None:
        return _history_mongo_tool

    # 冷却期短路：快速失败，不触发连接重试
    if _cooldown_active():
        raise RuntimeError(
            f"MongoDB 连接近期失败，冷却期内（{_FAIL_COOLDOWN_SECONDS}s）快速失败，暂不重试"
        )

    with _init_lock:
        # 双重检查：等锁期间可能已被其他线程成功初始化
        if _history_mongo_tool is not None:
            return _history_mongo_tool
        # 等锁期间可能有其他线程刚失败并进入冷却
        if _cooldown_active():
            raise RuntimeError(
                f"MongoDB 连接近期失败，冷却期内（{_FAIL_COOLDOWN_SECONDS}s）快速失败，暂不重试"
            )
        try:
            _history_mongo_tool = HistoryMongoTool()
        except Exception as e:
            _last_fail_ts = time.time()  # 记录失败时间，进入冷却期
            logging.error(f"MongoDB 连接失败（进入 {_FAIL_COOLDOWN_SECONDS}s 冷却期）: {e}")
            raise
        return _history_mongo_tool
