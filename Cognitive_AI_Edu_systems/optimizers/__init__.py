"""
优化器模块 - 包含AI优化器和分支探索优化器
"""

from .AI_Cognitive_optimizer import CognitiveAIOptimizer
from .branch_explorer import (
    BranchExplorationOptimizer,
    ExplorationBranch
)

__all__ = [
    'CognitiveAIOptimizer',
    'BranchExplorationOptimizer',
    'ExplorationBranch'
]

# 版本信息
__version__ = '1.0.0'
__author__ = 'Cognitive Education System'

print(f"⚡ 加载优化器模块 v{__version__}")