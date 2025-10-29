"""
统一的训练模式分发器
整合 main.py 中的模式分发逻辑
"""

from typing import Dict, List, Any
from unitary.config_manager import ConfigManager
from unitary.trainer_interface import BaseTrainer, TrainingResult
from trainers.train import CognitiveTrainer
from trainers.AI_enhanced_trainer import AIEnhancedCognitiveTrainer
from trainers.branch_enhanced_trainer import BranchEnhancedCognitiveTrainer
from trainers.hybrid_trainer import HybridCognitiveTrainer


class TrainingDispatcher:
    """统一训练模式分发器"""

    def __init__(self, config_manager: ConfigManager):
        self.config = config_manager

    def create_trainer(self, mode: str, learning_profile: Dict = None) -> BaseTrainer:
        """创建训练器实例"""
        if mode == 'basic':
            return CognitiveTrainer()
        elif mode == 'ai':
            return AIEnhancedCognitiveTrainer(learning_profile)
        elif mode == 'branch':
            return BranchEnhancedCognitiveTrainer(learning_profile)
        elif mode == 'hybrid':
            return HybridCognitiveTrainer(learning_profile)
        else:
            raise ValueError(f"未知的训练模式: {mode}")

    def dispatch_training(self, mode: str, concepts: List[str], learning_profile: Dict = None,
                         custom_config: Dict = None) -> Dict[str, Any]:
        """分发训练任务"""
        # 更新配置
        if custom_config:
            self.config.update_saving_config(**custom_config)

        # 创建训练器
        trainer = self.create_trainer(mode, learning_profile)
        trainer.dataset.set_semantic_mode(self.config.semantic_mode)

        # 执行训练
        if mode == 'basic':
            return self._run_basic_trainer(trainer, concepts)
        elif mode == 'ai':
            return self._run_ai_trainer(trainer, concepts, learning_profile)
        elif mode == 'branch':
            return self._run_branch_trainer(trainer, concepts, learning_profile)
        elif mode == 'hybrid':
            return self._run_hybrid_trainer(trainer, concepts, learning_profile)
        else:
            raise ValueError(f"不支持的训练模式: {mode}")

    def _run_basic_trainer(self, trainer, concepts: List[str]) -> Dict:
        """运行基础训练器"""
        graph, improvement, migration_types = trainer.train(concepts, iterations=self.config.iterations)

        # 深度分析
        from trainers.train import analyze_compression_centers_optimized, analyze_migration_patterns_statistical
        compression_ranking = analyze_compression_centers_optimized(trainer, graph)
        migration_ranking = analyze_migration_patterns_statistical(trainer, migration_types)

        return {
            'graph': graph,
            'improvement': improvement,
            'compression_ranking': compression_ranking,
            'migration_ranking': migration_ranking,
            'energy_history': trainer.energy_history,
            'compression_history': trainer.compression_history,
            'migration_types': migration_types
        }

    def _run_ai_trainer(self, trainer, concepts: List[str], learning_profile: Dict) -> Dict:
        """运行AI训练器"""
        results = trainer.train_with_ai_optimization(concepts, iterations=self.config.iterations)
        return results

    def _run_branch_trainer(self, trainer, concepts: List[str], learning_profile: Dict) -> Dict:
        """运行分支训练器"""
        results = trainer.train_with_branch_exploration(concepts, iterations=self.config.iterations)
        return results

    def _run_hybrid_trainer(self, trainer, concepts: List[str], learning_profile: Dict) -> Dict:
        """运行混合训练器"""
        results = trainer.train_hybrid(concepts, iterations=self.config.iterations)
        return results

    def format_training_result(self, raw_results: Dict, mode: str, learning_profile: Dict) -> TrainingResult:
        """格式化训练结果"""
        result = TrainingResult()

        # 基础字段映射
        result.graph = raw_results.get('graph')
        result.improvement = raw_results.get('improvement', 0.0)
        result.compression_history = raw_results.get('compression_history', [])
        result.migration_history = raw_results.get('migration_history', [])

        # 确保能耗历史是列表且不为空
        energy_history = raw_results.get('energy_history', [])
        if not isinstance(energy_history, list):
            energy_history = [energy_history] if energy_history is not None else []
        result.energy_history = energy_history

        # 模式特定的额外数据
        additional_data = {}

        # 复制原始结果中的所有额外字段
        for key, value in raw_results.items():
            if key not in ['graph', 'improvement', 'compression_history', 'migration_history', 'energy_history']:
                additional_data[key] = value

        # 添加学习档案和训练模式
        if learning_profile is not None:
            additional_data['learning_profile'] = learning_profile
        additional_data['training_mode'] = mode

        # 特别处理压缩和迁移排名
        if 'compression_ranking' in raw_results:
            additional_data['compression_ranking'] = raw_results['compression_ranking']
        if 'migration_ranking' in raw_results:
            additional_data['migration_ranking'] = raw_results['migration_ranking']

        result.additional_data = additional_data

        return result
