from optimizers.branch_explorer import BranchExplorationOptimizer
from typing import Dict, List
from core.model import EnergyMinimizationModel
from core.data_loader import CognitiveGraphDataset
import networkx as nx
import numpy as np
import random

class BranchEnhancedCognitiveTrainer:
    """分支增强的认知训练器"""

    def __init__(self, learning_profile: Dict = None, semantic_mode: str = 'chinese'):
        self.dataset = CognitiveGraphDataset(semantic_mode)
        self.model = EnergyMinimizationModel()
        self.branch_optimizer = None
        self.learning_profile = learning_profile or {}

        # 训练状态
        self.energy_history = []
        self.compression_history = []
        self.migration_history = []
        self.branch_switch_log = []

    def _get_base_parameters(self) -> Dict:
        """获取基础参数配置"""
        return {
            'learning_rate': 0.10,
            'forgetting_rate': 0.002,
            'compression_threshold': 0.4,
            'migration_efficiency_threshold': 0.18,
            'cognitive_temperature': 1.0,
            'exploration_ratio': 0.4
        }

    def _apply_branch_parameters(self, parameters: Dict):
        """应用分支参数到认知模型"""
        # 学习参数
        self.model.learning_rate = parameters['learning_rate']
        self.model.forgetting_rate = parameters['forgetting_rate']

        # 压缩参数
        self.model.compression_thresholds['compression_score_threshold'] = parameters['compression_threshold']

        # 迁移参数
        self.model.migration_thresholds['efficiency_threshold'] = parameters['migration_efficiency_threshold']

        # 探索参数 - 需要映射到硬/软遍历比例
        self.model.cognitive_temperature = parameters['cognitive_temperature']

        # 探索比例影响遍历策略
        exploration_ratio = parameters['exploration_ratio']
        if exploration_ratio > 0.6:
            # 高探索性：增加软遍历概率
            self.model.compression_thresholds['detection_frequency'] = 0.4
        elif exploration_ratio < 0.3:
            # 低探索性：增加硬遍历概率
            self.model.compression_thresholds['detection_frequency'] = 0.2

    def _record_events(self, iteration: int, energy: float, compressions: List, migrations: List):
        """记录认知事件"""
        for compression in compressions:
            if isinstance(compression, dict) and 'center' in compression:
                record = compression.copy()
                record['iteration'] = iteration
                record['global_energy'] = energy
                record['active_branch'] = self.branch_optimizer.active_branch_id
                self.compression_history.append(record)

        for migration in migrations:
            if isinstance(migration, dict) and 'principle_node' in migration:
                record = migration.copy()
                record['iteration'] = iteration
                record['global_energy'] = energy
                record['active_branch'] = self.branch_optimizer.active_branch_id
                self.migration_history.append(record)

    def _final_analysis(self, graph, initial_energy):
        """最终分析"""
        final_energy = self.model._calculate_network_energy(graph)
        total_improvement = ((initial_energy - final_energy) / initial_energy * 100)

        # 分支表现统计
        branch_performance = {}
        for branch_id, branch in self.branch_optimizer.branches.items():
            if branch.performance_history:
                final_fitness = branch.calculate_fitness(self.branch_optimizer.iteration_count)
                branch_performance[branch_id] = {
                    'fitness': final_fitness,
                    'direction': branch.exploration_direction,
                    'performance_count': len(branch.performance_history)
                }

        print(f"\n🎉 分支探索训练完成!")
        print("=" * 60)
        print(f"最终结果:")
        print(f"  • 能耗改善: {total_improvement:.1f}%")
        print(f"  • 压缩事件: {len(self.compression_history)}")
        print(f"  • 迁移事件: {len(self.migration_history)}")
        print(f"  • 分支切换: {len(self.branch_switch_log)}次")
        print(f"  • 最终分支: {self.branch_optimizer.active_branch_id}")
        print(f"  • 总分支数: {len(self.branch_optimizer.branches)}")

        # 显示分支排名
        if branch_performance:
            sorted_branches = sorted(branch_performance.items(),
                                     key=lambda x: x[1]['fitness'], reverse=True)
            print(f"\n🏆 分支表现排名:")
            for i, (branch_id, data) in enumerate(sorted_branches[:3]):
                print(f"  {i + 1}. {branch_id} ({data['direction']}): {data['fitness']:.3f}")

        return {
            'graph': graph,
            'improvement': total_improvement,
            'compression_history': self.compression_history,
            'migration_history': self.migration_history,
            'branch_switch_log': self.branch_switch_log,
            'branch_performance': branch_performance,
            'final_branch': self.branch_optimizer.active_branch_id
        }

    def train_with_branch_exploration(self, concept_list: List[str], iterations: int = 10000):
        """基于分支探索的训练"""
        print("🌳 启动分支探索认知训练...")

        # 初始化
        concepts = self.dataset.load_concepts(concept_list)
        graph = self.dataset.build_initial_graph(concepts)

        initial_energy = self.model._calculate_network_energy(graph)
        self.energy_history.append(initial_energy)

        # 初始化分支优化器
        base_params = self._get_base_parameters()
        self.branch_optimizer = BranchExplorationOptimizer(base_params, self.learning_profile)

        print(f"初始网络能耗: {initial_energy:.3f}")
        print("开始分支探索训练...\n")

        for i in range(iterations):
            self.branch_optimizer.iteration_count = i

            # 获取当前活跃分支的参数
            current_branch = self.branch_optimizer.branches[self.branch_optimizer.active_branch_id]
            self._apply_branch_parameters(current_branch.parameters)

            # 执行认知迭代
            current_energy, compressions, migrations = self.model.forward(graph)
            self.energy_history.append(current_energy)

            # 记录事件
            self._record_events(i, current_energy, compressions, migrations)

            # 更新分支性能
            self._update_branch_performance(i, current_energy, compressions, migrations)

            # 分支管理：评估、创建、切换、修剪
            if i % self.branch_optimizer.branch_evaluation_interval == 0 and i > 1000:
                self._manage_branches(i, graph)

            # 进度报告
            if i % 1000 == 0:
                self._report_progress(i, initial_energy, current_energy)

        return self._final_analysis(graph, initial_energy)

    def _manage_branches(self, iteration: int, graph: nx.Graph):
        """分支管理：评估、创建、切换、修剪"""
        print(f"\n🌿 分支管理 (迭代 {iteration})")
        print("=" * 50)

        # 1. 评估所有分支
        branch_fitness = {}
        for branch_id, branch in self.branch_optimizer.branches.items():
            fitness = branch.calculate_fitness(iteration)
            branch_fitness[branch_id] = fitness
            print(f"  分支 {branch_id}: 适应度 {fitness:.3f}")

        # 2. 选择最佳分支
        best_branch_id = max(branch_fitness, key=branch_fitness.get)
        if best_branch_id != self.branch_optimizer.active_branch_id:
            old_branch = self.branch_optimizer.active_branch_id
            self.branch_optimizer.active_branch_id = best_branch_id
            self.branch_switch_log.append({
                'iteration': iteration,
                'from_branch': old_branch,
                'to_branch': best_branch_id,
                'reason': 'higher_fitness'
            })
            print(f"  🔄 切换到分支: {best_branch_id}")

        # 3. 创建新分支（如果适应度足够高）
        best_branch = self.branch_optimizer.branches[best_branch_id]
        if (branch_fitness[best_branch_id] > self.branch_optimizer.branch_creation_threshold and
                len(self.branch_optimizer.branches) < self.branch_optimizer.max_branches):

            # 创建探索方向分支
            exploration_directions = [
                "aggressive_exploration",
                "conservative_focus",
                "migration_focused",
                "energy_focused",
                "balanced_adaptation"
            ]

            # 随机选择2个方向创建新分支
            selected_directions = random.sample(exploration_directions, 2)
            for direction in selected_directions:
                new_branch = self.branch_optimizer.create_new_branch(best_branch, direction)
                self.branch_optimizer.branches[new_branch.branch_id] = new_branch
                print(f"  🌱 创建新分支: {new_branch.branch_id} ({direction})")

        # 4. 修剪弱分支
        branches_to_prune = []
        for branch_id, fitness in branch_fitness.items():
            if (fitness < self.branch_optimizer.branch_pruning_threshold and
                    branch_id != "root" and
                    branch_id != best_branch_id and
                    len(self.branch_optimizer.branches) > 2):  # 保持至少2个分支
                branches_to_prune.append(branch_id)

        for branch_id in branches_to_prune:
            del self.branch_optimizer.branches[branch_id]
            print(f"  🗑️  修剪分支: {branch_id}")

        print(f"  当前分支数: {len(self.branch_optimizer.branches)}")
        print("=" * 50)

    def _update_branch_performance(self, iteration: int, energy: float, compressions: List, migrations: List):
        """更新当前分支的性能记录"""
        current_branch = self.branch_optimizer.branches[self.branch_optimizer.active_branch_id]

        # 计算性能指标
        recent_energy = self.energy_history[-50:] if len(self.energy_history) >= 50 else self.energy_history
        energy_improvement = ((self.energy_history[0] - np.mean(recent_energy)) / self.energy_history[0])

        recent_migrations = [m for m in self.migration_history if m['iteration'] >= iteration - 50]
        migration_diversity = len(set((m['principle_node'], m['from_node'], m['to_node'])
                                      for m in recent_migrations))

        # 计算稳定性（能量变化的平滑度）
        if len(recent_energy) > 1:
            energy_changes = np.diff(recent_energy)
            stability = 1.0 - (np.std(energy_changes) / (np.mean(np.abs(energy_changes)) + 1e-8))
        else:
            stability = 1.0

        performance_record = {
            'iteration': iteration,
            'energy_improvement': max(0, energy_improvement),  # 确保非负
            'migration_diversity': migration_diversity,
            'stability': stability,
            'compression_count': len(compressions),
            'global_energy': energy
        }

        current_branch.performance_history.append(performance_record)

        # 限制历史记录长度
        if len(current_branch.performance_history) > 100:
            current_branch.performance_history = current_branch.performance_history[-100:]

    def _report_progress(self, iteration: int, initial_energy: float, current_energy: float):
        """报告进度 - 包含分支信息"""
        improvement = ((initial_energy - current_energy) / initial_energy * 100)
        current_branch = self.branch_optimizer.branches[self.branch_optimizer.active_branch_id]

        unique_migrations = len(set((m['principle_node'], m['from_node'], m['to_node'])
                                    for m in self.migration_history))

        print(f"迭代 {iteration}:")
        print(f"  能耗={current_energy:.3f}, 改善={improvement:.1f}%")
        print(f"  迁移类型={unique_migrations}, 分支={current_branch.branch_id}")
        print(f"  分支方向={current_branch.exploration_direction}")
        print(f"  总分支数={len(self.branch_optimizer.branches)}")