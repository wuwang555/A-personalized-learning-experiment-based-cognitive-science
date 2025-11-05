"""
配置模块 - 包含所有系统配置参数
"""

import jieba
import matplotlib.pyplot as plt

# 解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 初始化jieba
jieba.initialize()

# 只导入基础配置，避免循环
from .base_params import BASE_PARAMETERS, VARIATION_RANGES
from config.core_config.concept_definitions import CORE_CONCEPT_DEFINITIONS, CONCEPT_DOMAINS
from config.core_config.semantic_config import SEMANTIC_CONFIG, SEMANTIC_SIMILARITY_CONFIG, META_STRUCTURE_MAP

# 延迟导入其他配置，避免循环
def get_network_config():
    """延迟获取网络配置"""
    from config.core_config.network_config import NETWORK_CONFIG, ENERGY_CONFIG, EMERGENCE_THRESHOLDS
    return NETWORK_CONFIG, ENERGY_CONFIG, EMERGENCE_THRESHOLDS

def get_training_config():
    """延迟获取训练配置"""
    from config.core_config.training_config import (
        KEYWORD_CONFIG, EXPERIMENT_CONFIG, CROSS_DOMAIN_PREFERENCES,
        STATE_TRANSITION_MATRIX, STATE_ENERGY_RANGES
    )
    return KEYWORD_CONFIG, EXPERIMENT_CONFIG, CROSS_DOMAIN_PREFERENCES, STATE_TRANSITION_MATRIX, STATE_ENERGY_RANGES

def get_chinese_semantic_config():
    """延迟获取中文语义配置"""
    from config.core_config.chinese_semantic import (
        CHINESE_META_STRUCTURE_MAP, CHINESE_META_SEMANTICS,
        CHINESE_SEMANTIC_ENHANCEMENT, CHINESE_SEMANTIC_RELATIONS,
        CHINESE_CONCEPT_HIERARCHY
    )
    return (
        CHINESE_META_STRUCTURE_MAP, CHINESE_META_SEMANTICS,
        CHINESE_SEMANTIC_ENHANCEMENT, CHINESE_SEMANTIC_RELATIONS,
        CHINESE_CONCEPT_HIERARCHY
    )

# 版本信息
__version__ = '1.0.0'
__author__ = 'Cognitive Education System'

print(f"⚙️ 加载配置模块 v{__version__}")