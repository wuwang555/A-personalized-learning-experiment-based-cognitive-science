"""
工具模块 - 包含数据保存和可视化工具
"""

from .data_saver import CognitiveDataSaver

__all__ = [
    'CognitiveDataSaver'
]

# 版本信息
__version__ = '1.0.0'
__author__ = 'Cognitive Education System'

print(f"🛠️ 加载工具模块 v{__version__}")