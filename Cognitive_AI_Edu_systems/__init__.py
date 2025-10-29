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
import advisors
import unitary

__all__ = ['core', 'optimizers', 'trainers', 'config', 'utils', 'advisors', 'unitary']

def get_version():
    """获取系统版本信息"""
    return __version__

def get_system_info():
    """获取系统信息"""
    return {
        'name': 'Cognitive Education System',
        'version': __version__,
        'author': __author__,
        'modules': ['core', 'optimizers', 'trainers', 'config', 'utils', 'advisors', 'unitary'],
        'description': '基于认知科学的个性化学习路径推荐系统'
    }

print(f"""
🧠 认知教育系统 v{__version__}
================================
系统模块加载完成:
• 核心算法模块 (core)
• 优化器模块 (optimizers) 
• 训练器模块 (trainers)
• 配置管理模块 (config)
• 工具函数模块 (utils)
• 建议系统模块 (advisors)
• 统一工具模块 (unitary)

主要功能:
✓ 概念网络构建与分析
✓ 能量最小化优化
✓ 多模式训练 (基础/AI/分支/混合)
✓ 个性化学习建议生成
✓ 学习效率评估与报告

开始您的认知学习之旅吧！
""")