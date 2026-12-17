"""
日志配置模块
帮助我们了解程序的运行情况，快速定位程序问题
日志级别：DEBUG、INFO、ERROR、CRITICAL
"""
import logging
import sys

from config.settings import settings
from logging.handlers import RotatingFileHandler


def set_logger():
    """配置全局配置的函数"""
    log_format = '[%(asctime)s] [%(levelname)s] %(message)s'
    date_format = '%Y-%m-%d %H:%M:%S'

    # 根日志器
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, settings.LOG_LEVEL))

    # 控制台处理器
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, settings.LOG_LEVEL))
    console_handler.setFormatter(logging.Formatter(log_format, date_format))
    root_logger.addHandler(console_handler)

    # 文件处理器(带轮转)
    # 设置日志文件的大小，当达到大小时，会自动轮转
    file_handler = RotatingFileHandler(settings.LOG_FILE,
                                       maxBytes=10 * 1024 * 1024,
                                       backupCount=5,
                                       encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(log_format, date_format))
    root_logger.addHandler(file_handler)

    # 减少第三方日志的噪声
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("chroma").setLevel(logging.WARNING)

    # 测试日志
    root_logger.info(f"日志系统初始化完成，级别是{settings.LOG_LEVEL}")
