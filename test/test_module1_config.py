"""
验证配置管理和日志系统
"""
import sys

# 想要导入自定义的包或者模块，建议将项目根目录加入系统路径
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import settings
from config.logging_config import set_logger

# 初始化日志
set_logger()

# 测试配置
def test_settings():
    print("===测试配置管理===")
    print(f"项目名称：{settings.PROJECT_NAME}")
    print(f"向量库目录：{settings.VECTORS_DIR}")
    print(f"LLM供应商：{settings.LLM_PROVIDER}")
    print("配置成功！\n")

if __name__ == "__main__":
    test_settings()