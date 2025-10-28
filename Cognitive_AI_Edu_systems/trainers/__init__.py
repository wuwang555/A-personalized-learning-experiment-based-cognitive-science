"""
训练器模块 - 包含多种训练模式
"""

# 只定义导出，不实际导入，避免循环依赖
__all__ = [
    # 基础训练器
    'CognitiveTrainer',

    # 增强训练器
    'AIEnhancedCognitiveTrainer',
    'BranchEnhancedCognitiveTrainer',
    'HybridCognitiveTrainer',

    # 分析工具函数
    'analyze_migration_patterns_statistical',
    'analyze_compression_centers_optimized',
    'generate_enhanced_learning_paths_optimized',
    'analyze_chinese_semantic_patterns',

    # 主函数
    'main',
    'test_statistical_migration'
]

# 延迟导入函数
def import_cognitive_trainer():
    """延迟导入 CognitiveTrainer"""
    from .train import CognitiveTrainer
    return CognitiveTrainer

def import_ai_trainer():
    """延迟导入 AIEnhancedCognitiveTrainer"""
    from .AI_enhanced_trainer import AIEnhancedCognitiveTrainer
    return AIEnhancedCognitiveTrainer

def import_branch_trainer():
    """延迟导入 BranchEnhancedCognitiveTrainer"""
    from .branch_enhanced_trainer import BranchEnhancedCognitiveTrainer
    return BranchEnhancedCognitiveTrainer

def import_hybrid_trainer():
    """延迟导入 HybridCognitiveTrainer"""
    from .hybrid_trainer import HybridCognitiveTrainer
    return HybridCognitiveTrainer

def import_analysis_functions():
    """延迟导入分析函数"""
    from .train import (
        analyze_migration_patterns_statistical,
        analyze_compression_centers_optimized,
        generate_enhanced_learning_paths_optimized,
        analyze_chinese_semantic_patterns
    )
    return (
        analyze_migration_patterns_statistical,
        analyze_compression_centers_optimized,
        generate_enhanced_learning_paths_optimized,
        analyze_chinese_semantic_patterns
    )

# 版本信息
__version__ = '1.0.0'
__author__ = 'Cognitive Education System'

print(f"🎯 加载训练器模块 v{__version__}")