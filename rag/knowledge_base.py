"""
RAG 心理知识库 - 知识库管理
===========================
负责文档解析、语义切块、Embedding、写入ChromaDB
"""

import os
import logging
from typing import List, Optional
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    UnstructuredMarkdownLoader,
    DirectoryLoader,
)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from config import settings

logger = logging.getLogger(__name__)


class KnowledgeBase:
    """
    心理干预知识库管理器

    负责:
    1. 加载心理干预知识文档(PDF/Markdown/TXT)
    2. 语义切块(RecursiveCharacterTextSplitter,保留语义完整性)
    3. 向量化(bge-large-zh)
    4. 写入 ChromaDB 持久化存储
    """

    def __init__(self):
        self.embeddings = self._init_embeddings()
        self.vectorstore: Optional[Chroma] = None
        self._load_existing_store()

    def _init_embeddings(self) -> HuggingFaceEmbeddings:
        """初始化 bge-large-zh Embedding 模型"""
        model_name = settings.EMBEDDING_MODEL
        logger.info(f"加载 Embedding 模型: {model_name}")
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    def _load_existing_store(self):
        """如果已有持久化的 ChromaDB,直接加载"""
        persist_dir = settings.CHROMA_PERSIST_DIR
        if os.path.exists(persist_dir) and os.listdir(persist_dir):
            logger.info(f"加载已有向量库: {persist_dir}")
            self.vectorstore = Chroma(
                collection_name=settings.CHROMA_COLLECTION_NAME,
                embedding_function=self.embeddings,
                persist_directory=persist_dir,
            )

    def load_documents(self, file_paths: List[str] = None, directory: str = None) -> List:
        """
        加载文档

        Args:
            file_paths: 指定文件路径列表
            directory: 目录路径(加载该目录下所有文档)

        Returns:
            documents: 加载的文档列表
        """
        documents = []

        if directory:
            logger.info(f"从目录加载文档: {directory}")
            # 按文件类型加载
            for ext, loader_cls in [
                ("*.pdf", PyPDFLoader),
                ("*.md", UnstructuredMarkdownLoader),
                ("*.txt", TextLoader),
            ]:
                for fp in Path(directory).glob(ext):
                    try:
                        loader = loader_cls(str(fp))
                        docs = loader.load()
                        # 给每个文档加来源元数据
                        for doc in docs:
                            doc.metadata["source_file"] = fp.name
                        documents.extend(docs)
                        logger.info(f"  加载 {fp.name}: {len(docs)} 个文档段")
                    except Exception as e:
                        logger.error(f"  加载失败 {fp}: {e}")

        elif file_paths:
            for fp in file_paths:
                ext = Path(fp).suffix.lower()
                loader_cls = {
                    ".pdf": PyPDFLoader,
                    ".md": UnstructuredMarkdownLoader,
                    ".txt": TextLoader,
                }.get(ext, TextLoader)
                try:
                    loader = loader_cls(fp)
                    docs = loader.load()
                    for doc in docs:
                        doc.metadata["source_file"] = Path(fp).name
                    documents.extend(docs)
                    logger.info(f"加载 {fp}: {len(docs)} 个文档段")
                except Exception as e:
                    logger.error(f"加载失败 {fp}: {e}")

        logger.info(f"总共加载 {len(documents)} 个文档段")
        return documents

    def split_documents(self, documents: List) -> List:
        """
        语义切块

        选型理由:
        - 用 RecursiveCharacterTextSplitter 而非固定长度切分
        - 心理干预知识需要完整语义段,不能粗暴按字数切
        - chunk_size=400 token, overlap=60 token(约15%重叠)
        - 重叠避免关键信息被切断
        """
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""],
            length_function=len,
        )
        chunks = text_splitter.split_documents(documents)
        logger.info(f"切分为 {len(chunks)} 个知识块 (chunk_size={settings.CHUNK_SIZE}, overlap={settings.CHUNK_OVERLAP})")
        return chunks

    def build_vectorstore(self, documents: List = None, directory: str = None):
        """
        构建/更新向量库

        流程: 加载文档 → 语义切块 → 向量化 → 写入 ChromaDB
        """
        # 1. 加载文档
        if documents is None:
            src_dir = directory or settings.KNOWLEDGE_BASE_DIR
            documents = self.load_documents(directory=src_dir)

        if not documents:
            logger.warning("没有找到任何文档,跳过向量库构建")
            return

        # 2. 语义切块
        chunks = self.split_documents(documents)

        # 3. 写入 ChromaDB(持久化)
        logger.info("向量化并写入 ChromaDB...")
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            collection_name=settings.CHROMA_COLLECTION_NAME,
            persist_directory=settings.CHROMA_PERSIST_DIR,
        )
        # Chroma 0.5+ 自动持久化,不需要手动 persist()
        logger.info(f"向量库构建完成,共 {len(chunks)} 个知识块,持久化到 {settings.CHROMA_PERSIST_DIR}")

    def get_vectorstore(self) -> Chroma:
        """获取向量库实例"""
        if self.vectorstore is None:
            self._load_existing_store()
        if self.vectorstore is None:
            raise RuntimeError("向量库未初始化,请先调用 build_vectorstore()")
        return self.vectorstore
