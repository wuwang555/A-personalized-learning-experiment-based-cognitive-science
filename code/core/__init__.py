"""
核心模块 - 包含认知模型、数据加载器和语义网络
"""

# 延迟导入，避免循环依赖
__all__ = [
    'CognitiveGraphDataset',
    'EnergyMinimizationModel',
    'SemanticConceptNetwork',
    'EnhancedSemanticConceptNetwork',
    'MetaStructureSimilarity'
]

# 版本信息
__version__ = '1.0.0'
__author__ = 'Cognitive Education System'

def import_cognitive_dataset():
    """延迟导入 CognitiveGraphDataset"""
    from .data_loader import CognitiveGraphDataset
    return CognitiveGraphDataset

def import_energy_model():
    """延迟导入 EnergyMinimizationModel"""
    from .model import EnergyMinimizationModel
    return EnergyMinimizationModel

def import_semantic_network():
    """延迟导入语义网络相关类"""
    from .semantic_network import (
        SemanticConceptNetwork,
        EnhancedSemanticConceptNetwork,
        MetaStructureSimilarity
    )
    return SemanticConceptNetwork, EnhancedSemanticConceptNetwork, MetaStructureSimilarity

print(f"🧠 加载核心模块 v{__version__}")