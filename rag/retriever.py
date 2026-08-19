"""
RAG 心理知识库 - 检索器
======================
Multi-Query 扩展 + 向量检索 + 候选去重 + LLM Rerank
"""

import logging
from typing import List, Dict, Optional

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from config import settings

logger = logging.getLogger(__name__)

# Multi-Query 扩展的 Prompt
MULTI_QUERY_PROMPT = """你是一个心理危机干预领域的检索助手。
用户的原始问题是: {question}

请生成 {num_queries} 个语义相同但表述不同的变体问题,用于提升检索召回率。
要求:
1. 每个变体换一种问法(口语化/书面化/从不同角度)
2. 保持原始问题的核心意图不变
3. 每行一个变体,不要编号,不要额外说明

变体问题:"""

# Rerank 的 Prompt
RERANK_PROMPT = """你是一个心理危机干预领域的专家。
用户问题: {question}

以下是从知识库检索到的候选内容(按编号排列):

{candidates}

请根据与用户问题的相关性,对这些候选内容重新排序。
只输出编号,从最相关到最不相关,用逗号分隔。
例如: 3,1,4,2

排序结果:"""


class RAGRetriever:
    """
    RAG 检索器

    实现完整检索链路:
    1. Multi-Query 扩展: 用LLM对用户query生成3个变体,并行检索
    2. 候选去重: 合并结果,按内容hash去重
    3. LLM Rerank: 用LLM对候选内容重新排序,取top-K
    4. 引用溯源: 返回每个结果带来源标注
    """

    def __init__(self, vectorstore):
        self.vectorstore = vectorstore
        self.llm = self._init_llm()

    def _init_llm(self) -> ChatOpenAI:
        """初始化 LLM 用于 Multi-Query 和 Rerank"""
        return ChatOpenAI(
            api_key=settings.LLM_API_KEY,
            base_url=settings.LLM_BASE_URL,
            model=settings.LLM_MODEL,
            temperature=0.3,  # 低温度保证输出稳定
            max_tokens=500,
        )

    def generate_multi_queries(self, question: str, num_queries: int = None) -> List[str]:
        """
        Multi-Query 扩展

        选型理由:
        - 单次向量检索可能因为用户表述差异导致召回不全
        - 用LLM生成多个语义变体,并行检索,提升召回率
        - 例如"我最近老失眠" → "睡眠障碍怎么处理" "失眠的心理干预方法" "大学生睡眠问题"
        """
        num = num_queries or settings.MULTI_QUERY_COUNT
        prompt = ChatPromptTemplate.from_template(MULTI_QUERY_PROMPT)
        chain = prompt | self.llm | StrOutputParser()

        try:
            result = chain.invoke({"question": question, "num_queries": num})
            queries = [q.strip() for q in result.strip().split("\n") if q.strip()]
            # 确保原query也在列表里
            all_queries = [question] + queries[:num]
            logger.info(f"Multi-Query 扩展: {len(all_queries)} 个查询")
            return all_queries
        except Exception as e:
            logger.warning(f"Multi-Query 扩展失败,使用原始查询: {e}")
            return [question]

    def retrieve_and_dedup(self, queries: List[str], top_k: int = None) -> List[Document]:
        """
        多路检索 + 去重

        对每个query做向量检索,合并结果,按内容去重
        """
        top_k = top_k or settings.RETRIEVAL_TOP_K
        all_docs = []
        seen_contents = set()

        for query in queries:
            try:
                docs = self.vectorstore.similarity_search(
                    query=query,
                    k=top_k,
                )
                for doc in docs:
                    # 用内容前100字符做去重key
                    content_key = doc.page_content[:100]
                    if content_key not in seen_contents:
                        all_docs.append(doc)
                        seen_contents.add(content_key)
            except Exception as e:
                logger.error(f"检索失败 (query={query[:30]}...): {e}")

        logger.info(f"多路检索: {len(queries)} 个query, 去重后 {len(all_docs)} 个候选")
        return all_docs

    def rerank(self, question: str, candidates: List[Document], top_k: int = None) -> List[Document]:
        """
        LLM Rerank 精排

        选型理由:
        - 向量检索的相似度排序不完全可靠(语义相似≠回答相关)
        - 用LLM做精排,判断每个候选与问题的实际相关性
        - Rerank后只取top-K,减少传给生成LLM的上下文,降低噪声
        """
        top_k = top_k or settings.RERANK_TOP_K

        if len(candidates) <= top_k:
            return candidates

        # 构造候选文本
        candidates_text = ""
        for i, doc in enumerate(candidates, 1):
            # 截取每个候选的前200字,避免Prompt过长
            content = doc.page_content[:200]
            candidates_text += f"[{i}] {content}\n\n"

        prompt = ChatPromptTemplate.from_template(RERANK_PROMPT)
        chain = prompt | self.llm | StrOutputParser()

        try:
            result = chain.invoke({
                "question": question,
                "candidates": candidates_text,
            }).strip()

            # 解析排序结果: "3,1,4,2" → [2, 0, 3, 1]
            rank_indices = []
            for part in result.replace("，", ",").split(","):
                part = part.strip().strip("[]")
                if part.isdigit():
                    idx = int(part) - 1  # 转为0-based
                    if 0 <= idx < len(candidates):
                        rank_indices.append(idx)

            # 按排序结果取top-K
            reranked = [candidates[i] for i in rank_indices[:top_k]]

            # 如果解析失败或结果不足,用原始排序兜底
            if len(reranked) < top_k:
                existing = set(rank_indices)
                for i in range(len(candidates)):
                    if i not in existing:
                        reranked.append(candidates[i])
                    if len(reranked) >= top_k:
                        break

            logger.info(f"Rerank: {len(candidates)} → {len(reranked)} 个结果")
            return reranked[:top_k]

        except Exception as e:
            logger.warning(f"Rerank 失败,使用原始排序: {e}")
            return candidates[:top_k]

    def retrieve(self, question: str, top_k: int = None) -> Dict:
        """
        完整 RAG 检索流程

        Returns:
            {
                "context": "拼接的知识上下文",
                "sources": [{"source_file": "xxx", "content": "xxx"}, ...],
                "num_candidates": 去重后候选数,
                "num_returned": 最终返回数
            }
        """
        # 1. Multi-Query 扩展
        queries = self.generate_multi_queries(question)

        # 2. 多路检索 + 去重
        candidates = self.retrieve_and_dedup(queries)

        # 3. LLM Rerank
        reranked = self.rerank(question, candidates, top_k=top_k)

        # 4. 拼接上下文 + 引用溯源
        context_parts = []
        sources = []
        for i, doc in enumerate(reranked, 1):
            content = doc.page_content.strip()
            source_file = doc.metadata.get("source_file", "未知来源")
            context_parts.append(f"[{i}] (来源: {source_file})\n{content}")
            sources.append({
                "index": i,
                "source_file": source_file,
                "content": content[:150] + "..." if len(content) > 150 else content,
            })

        context = "\n\n".join(context_parts)

        logger.info(f"RAG 检索完成: {len(reranked)} 条知识, 上下文 {len(context)} 字符")

        return {
            "context": context,
            "sources": sources,
            "num_candidates": len(candidates),
            "num_returned": len(reranked),
        }
