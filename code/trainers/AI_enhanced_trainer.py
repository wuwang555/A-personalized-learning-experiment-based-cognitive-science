from core.model import EnergyMinimizationModel
from core.data_loader import CognitiveGraphDataset
from optimizers.AI_Cognitive_optimizer import CognitiveAIOptimizer
from typing import Dict,List
import numpy as np

class AIEnhancedCognitiveTrainer:
    """AI增强的认知训练器"""
    def __init__(self, learning_profile: Dict = None, semantic_mode: str = 'chinese'):
        self.dataset = CognitiveGraphDataset(semantic_mode=semantic_mode)
        self.model = EnergyMinimizationModel()
        self.ai_optimizer = CognitiveAIOptimizer(learning_profile)

        # 训练状态
        self.energy_history = []
        self.compression_history = []
        self.migration_history = []
        self.performance_metrics = []

    def train_with_ai_optimization(self, concept_list: List[str], iterations: int = 10000):
        """AI优化的训练过程"""
        print("🚀 启动AI优化认知训练...")
        print(f"学习风格档案: {self.ai_optimizer.learning_profile}")

        # 初始化
        concepts = self.dataset.load_concepts(concept_list)
        graph = self.dataset.build_initial_graph(concepts)

        initial_energy = self.model._calculate_network_energy(graph)
        self.energy_history.append(initial_energy)

        print(f"初始网络能耗: {initial_energy:.3f}")
        print("开始AI优化训练循环...\n")

        for i in range(iterations):
            # 应用当前AI优化参数到模型
            current_params = self.ai_optimizer.adaptive_parameters
            self._apply_parameters_to_model(current_params)

            # 执行认知迭代
            current_energy, compressions, migrations = self.model.forward(graph)
            self.energy_history.append(current_energy)

            # 记录事件
            self._record_events(i, current_energy, compressions, migrations)

            # 定期性能评估和优化
            if i % 500 == 0 and i > 1000:  # 每500次迭代优化一次
                metrics = self._collect_performance_metrics(i)
                analysis = self.ai_optimizer.analyze_performance(i, metrics)
                new_params = self.ai_optimizer.apply_optimization(analysis)

                # 更新性能记录
                self.performance_metrics.append({
                    'iteration': i,
                    'metrics': metrics,
                    'parameters': new_params.copy()
                })

            # 进度报告
            if i % 1000 == 0:
                improvement = ((initial_energy - current_energy) / initial_energy * 100)
                unique_migrations = len(set((m['principle_node'], m['from_node'], m['to_node'])
                                            for m in self.migration_history))
                print(f"迭代 {i}: 能耗={current_energy:.3f}, 改善={improvement:.1f}%, 迁移类型={unique_migrations}")

        return self._final_analysis(graph, initial_energy)

    def _apply_parameters_to_model(self, params: Dict):
        """将AI优化参数应用到认知模型"""
        # 学习参数
        self.model.learning_rate = params['learning_rate']
        self.model.forgetting_rate = params['forgetting_rate']

        # 压缩参数
        self.model.compression_thresholds['compression_score_threshold'] = params['compression_threshold']

        # 迁移参数
        self.model.migration_thresholds['efficiency_threshold'] = params['migration_efficiency_threshold']

        # 探索参数
        self.model.cognitive_temperature = params['cognitive_temperature']
        # 注意：exploration_ratio需要映射到硬/软遍历比例

    def _collect_performance_metrics(self, iteration: int) -> Dict:
        """收集性能指标"""
        recent_energy = self.energy_history[-100:] if len(self.energy_history) >= 100 else self.energy_history
        recent_compressions = [c for c in self.compression_history if c['iteration'] >= iteration - 100]
        recent_migrations = [m for m in self.migration_history if m['iteration'] >= iteration - 100]

        return {
            'energy_improvement': ((self.energy_history[0] - np.mean(recent_energy)) / self.energy_history[0]),
            'compression_rate': len(recent_compressions) / 100.0,
            'migration_diversity': len(set((m['principle_node'], m['from_node'], m['to_node'])
                                           for m in recent_migrations)),
            'learning_efficiency': self._calculate_learning_efficiency(recent_energy),
            'compression_quality': np.mean([c.get('compression_score', 0.5) for c in recent_compressions])
            if recent_compressions else 0.5
        }

    def _calculate_learning_efficiency(self, recent_energy: List[float]) -> float:
        """计算学习效率"""
        if len(recent_energy) < 2:
            return 0.5
        energy_reduction = (recent_energy[0] - recent_energy[-1]) / recent_energy[0]
        stability = 1.0 - (np.std(recent_energy) / np.mean(recent_energy))
        return (energy_reduction + stability) / 2

    def _record_events(self, iteration: int, energy: float, compressions: List, migrations: List):
        """记录认知事件"""
        for compression in compressions:
            record = compression.copy()
            record['iteration'] = iteration
            record['global_energy'] = energy
            self.compression_history.append(record)

        for migration in migrations:
            record = migration.copy()
            record['iteration'] = iteration
            record['global_energy'] = energy
            self.migration_history.append(record)

    def _final_analysis(self, graph, initial_energy):
        """最终分析"""
        final_energy = self.model._calculate_network_energy(graph)
        total_improvement = ((initial_energy - final_energy) / initial_energy * 100)

        print(f"\n🎉 AI优化训练完成!")
        print("=" * 60)
        print(f"最终结果:")
        print(f"  • 能耗改善: {total_improvement:.1f}%")
        print(f"  • 压缩事件: {len(self.compression_history)}")
        print(f"  • 迁移事件: {len(self.migration_history)}")
        print(f"  • 优化次数: {len(self.ai_optimizer.optimization_log)}")
        print(f"  • 最终参数: {self.ai_optimizer.adaptive_parameters}")

        return {
            'graph': graph,
            'improvement': total_improvement,
            'compression_history': self.compression_history,
            'migration_history': self.migration_history,
            'optimization_log': self.ai_optimizer.optimization_log,
            'final_parameters': self.ai_optimizer.adaptive_parameters.copy()
        }