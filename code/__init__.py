"""
认知教育系统 - Cognitive Education System

一个基于认知科学的个性化学习路径推荐系统，
通过概念网络、能量最小化模型和多种优化算法，
实现智能化的学习路径规划。
"""

__version__ = '2.0.0'
__author__ = 'Mingjia Zeng'
__email__ = '2401620659@qq.com'

# 导出主要模块
import core
import optimizers
import trainers
import config
import utils

__all__ = ['core', 'optimizers', 'trainers', 'config', 'utils']

def get_version():
    """获取系统版本信息"""
    return __version__

def get_system_info():
    """获取系统信息"""
    return {
        'name': 'Cognitive Education System',
        'version': __version__,
        'author': __author__,
        'modules': ['core', 'optimizers', 'trainers', 'config', 'utils']
    }

print(f"""
🧠 认知教育系统 v{__version__}
================================
系统模块加载完成:
• 核心模块 (core)
• 优化器模块 (optimizers) 
• 训练器模块 (trainers)
• 配置模块 (config)
• 工具模块 (utils)

开始您的认知学习之旅吧！
""")