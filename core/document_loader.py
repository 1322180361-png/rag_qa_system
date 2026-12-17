"""
文档加载器模块，用于加载PDF、Word、TXT、CSV、HTML、Markdown等文件
步骤：
1.使用合适的加载器加载文档，可以选择是否添加元数据，更好的管理数据
2.分割文档，将文档分割成多个片段，方便后续处理
"""
import logging
from pathlib import Path

from config.settings import settings

logger = logging.getLogger(__name__)
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    UnstructuredExcelLoader,
    UnstructuredMarkdownLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentLoader:
    """统一文档加载器类"""
    # 支持的文档扩展名映射
    LOADER_MAP = {
        ".pdf": PyPDFLoader,
        ".txt": TextLoader,
        ".doc": Docx2txtLoader,
        ".docx": Docx2txtLoader,
        ".md": UnstructuredMarkdownLoader,
        ".xls": UnstructuredExcelLoader,
        ".xlsx": UnstructuredExcelLoader,
    }

    def __init__(self, chunk_size=None, chunk_overlap=None):
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
            length_function=len
        )

    def load_file(self, file_path: str, metadata: dict = None) -> list:
        """
        加载单个文件
        :param file_path: 文件路径
        :param metadata: 可选的元数据字典
        :return: 文档片段列表
        """
        # 1.检查文件是否存在
        file_path = Path(file_path)
        if not file_path.exists():
            logger.error(f"文件不存在：{file_path}")
            return []
        # 2.检查文件类型
        file_type = file_path.suffix.lower()
        if file_type not in self.LOADER_MAP:
            logger.error(f"不支持的文件类型：{file_type}")
            return []
        try:
            # 3.加载文档
            loader_class = self.LOADER_MAP[file_type]
            if file_type == ".txt":
                loader = loader_class(str(file_path), encoding="utf-8")
            else:
                loader = loader_class(str(file_path))
            documents = loader.load()
            logger.info(f"成功加载文件: {file_path}， 原始文档书段数: {len(documents)}")
            # 4.添加自定义元数据
            base_metadata = {
                # 必须转成 str：Chroma 只接受 str/int/float/bool/None 等基础类型作为元数据，
                # 直接存 Path 对象会在 upsert 时报 "Expected metadata value to be a str ..."
                "source": str(file_path),
                "file_name": file_path.name,
                "file_type": file_type[1:], # 过于前缀.
            }
            if metadata:
                base_metadata.update(metadata)
            for document in documents:
                document.metadata.update(base_metadata)
            # 5.分割文档
            split_doc = self.text_splitter.split_documents(documents)
            logger.info(f"成功分割文档:{file_path},分割后的文档数:{len(split_doc)}")
            return split_doc
        except Exception as e:
            logger.error(f"加载文档失败{e}")
            return []


    def load_directory(self, dir_path: str, recursive: bool = True) -> list:
        """
        加载整个目录下的所有文件
        :param dir_path: 目录路径
        :param recursive: 是否递归加载子目录
        :return: 文档片段列表
        """
        dir_path = Path(dir_path)
        if not dir_path.exists():
            logger.error(f"目录不存在: {dir_path}")
            return []
        # 遍历目录下的所有文件
        all_docs = []
        pattern = "**/*" if recursive else "*"
        for file_path in dir_path.rglob(pattern):
            if file_path.is_file() and file_path.suffix.lower() in self.LOADER_MAP:
                docs = self.load_file(str(file_path))
                all_docs.extend(docs)
        logger.info(f"成功加载目录: {dir_path}, 共 {len(all_docs)} 个文档片段")
        return all_docs
