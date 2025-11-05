"""
统一工具模块 - 包含配置管理、训练分发和通用分析工具
"""
from .common_utils import *
from unitary.config_unitary.config_manager import ConfigManager
from unitary.trainer_unitary.trainer_interface import TrainingResult, BaseTrainer
from unitary.trainer_unitary.training_dispatcher import TrainingDispatcher
from analysis.analysis_core import AnalysisCore
from .interaction_handler import InteractionHandler
from unitary.trainer_unitary.training_utils import TrainingUtils
from unitary.multi_person_orchestrator import MultiPersonOrchestrator  # 新增
# 延迟导入以避免循环依赖
__all__ = [
    'AnalysisCore',
    'ConfigManager',
    'TrainingDispatcher',
    'InteractionHandler',
    'TrainingUtils',
    'BaseTrainer',
    'TrainingResult',
    'MultiPersonOrchestrator'  # 新增
]

def import_analysis_core():
    """延迟导入 AnalysisCore"""
    from analysis.analysis_core import AnalysisCore
    return AnalysisCore

def import_config_manager():
    """延迟导入 ConfigManager"""
    from unitary.config_unitary.config_manager import ConfigManager
    return ConfigManager

def import_training_dispatcher():
    """延迟导入 TrainingDispatcher"""
    from unitary.trainer_unitary.training_dispatcher import TrainingDispatcher
    return TrainingDispatcher

def import_interaction_handler():
    """延迟导入 InteractionHandler"""
    from .interaction_handler import InteractionHandler
    return InteractionHandler

def import_training_utils():
    """延迟导入 TrainingUtils"""
    from unitary.trainer_unitary.training_utils import TrainingUtils
    return TrainingUtils

def import_trainer_interface():
    """延迟导入训练器接口"""
    from unitary.trainer_unitary.trainer_interface import BaseTrainer, TrainingResult
    return BaseTrainer, TrainingResult

# 版本信息
__version__ = '1.0.0'
__author__ = 'Cognitive Education System'

def get_unitary_info():
    """获取统一工具模块信息"""
    return {
        'module': 'unitary',
        'version': __version__,
        'components': [
            'AnalysisCore - 统一分析核心',
            'ConfigManager - 配置管理器',
            'TrainingDispatcher - 训练分发器',
            'InteractionHandler - 交互处理器',
            'TrainingUtils - 训练工具函数',
            'BaseTrainer - 训练器基础接口',
            'TrainingResult - 训练结果容器'
        ]
    }

print(f"🔧 加载统一工具模块 v{__version__}")