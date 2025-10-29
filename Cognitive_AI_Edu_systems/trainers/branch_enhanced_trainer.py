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
        """最终分析 - 确保分析结果保存到返回数据中"""
        final_energy = self.model._calculate_network_energy(graph)
        total_improvement = ((initial_energy - final_energy) / initial_energy * 100)

        # 🆕 修改：生成并捕获详细分析结果
        print(f"\n🎯 概念压缩中心质量排名")
        print("=" * 50)
        compression_ranking = self._generate_compression_ranking(graph)

        print(f"\n🌉 原理迁移模式统计分析")
        print("=" * 50)
        migration_ranking = self._generate_migration_ranking()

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

        # 🆕 新增：显示排名数据
        if compression_ranking:
            print(f"\n🏆 核心概念排名 (前3):")
            for i, (concept, score, count, cohesion, diversity, type_diversity, strength) in enumerate(
                    compression_ranking[:3]):
                print(f"  {i + 1}. {concept}: 得分{score:.1f}, 压缩{count}次")

        if migration_ranking:
            print(f"\n🌉 关键原理排名 (前2):")
            for i, (principle, score, freq, efficiency, domain_span, duration) in enumerate(migration_ranking[:2]):
                print(f"  {i + 1}. {principle}: 得分{score:.1f}, 频次{freq}次")

        return {
            'graph': graph,
            'improvement': total_improvement,
            'compression_history': self.compression_history,
            'migration_history': self.migration_history,
            'energy_history': self.energy_history,
            # 🆕 关键修复：确保包含详细分析结果
            'compression_ranking': compression_ranking,
            'migration_ranking': migration_ranking,
            'branch_switch_log': self.branch_switch_log,
            'branch_performance': branch_performance,
            'final_branch': self.branch_optimizer.active_branch_id,
            'branch_data': {
                'branches': branch_performance,
                'switch_log': self.branch_switch_log,
                'compression_ranking': compression_ranking,
                'migration_ranking': migration_ranking
            }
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


    def _generate_compression_ranking(self, graph):
        """生成压缩中心排名 - 类似混合训练器的实现"""
        if not self.compression_history:
            return []

        compression_quality = {}
        for event in self.compression_history:
            center = event.get('center', '')
            if not center:
                continue

            cohesion = event.get('cohesion', 0.5)
            compression_score = event.get('compression_score', 0.5)
            compression_strength = event.get('compression_strength', 0.5)
            cluster_type = event.get('cluster_type', 'unknown')

            if center not in compression_quality:
                compression_quality[center] = {
                    'count': 0,
                    'total_cohesion': 0,
                    'total_score': 0,
                    'total_strength': 0,
                    'iterations': [],
                    'cluster_types': set(),
                    'related_nodes_sets': []
                }

            compression_quality[center]['count'] += 1
            compression_quality[center]['total_cohesion'] += cohesion
            compression_quality[center]['total_score'] += compression_score
            compression_quality[center]['total_strength'] += compression_strength
            compression_quality[center]['iterations'].append(event.get('iteration', 0))
            compression_quality[center]['cluster_types'].add(cluster_type)

            related_nodes = tuple(sorted(event.get('related_nodes', [])))
            if related_nodes not in compression_quality[center]['related_nodes_sets']:
                compression_quality[center]['related_nodes_sets'].append(related_nodes)

        # 计算综合得分
        center_scores = []
        for center, data in compression_quality.items():
            if data['count'] > 0:
                avg_cohesion = data['total_cohesion'] / data['count']
                avg_score = data['total_score'] / data['count']
                avg_strength = data['total_strength'] / data['count']
            else:
                continue

            # 计算稳定性
            iterations = data['iterations']
            if len(iterations) > 1:
                time_spread = max(iterations) - min(iterations)
                total_iterations = max(self.branch_optimizer.iteration_count, 1)
                stability = min(1.0, time_spread / total_iterations * 2)
            else:
                stability = 0.2

            # 计算多样性
            diversity = len(data['related_nodes_sets']) / max(1, data['count'])
            type_diversity = len(data['cluster_types'])

            # 综合得分
            base_score = data['count'] * avg_score * avg_strength
            quality_bonus = avg_cohesion * 2 + diversity * 1.5 + type_diversity * 1.2
            stability_factor = stability * 1.5

            score = base_score * (1 + quality_bonus) * stability_factor

            center_scores.append((center, score, data['count'], avg_cohesion, diversity, type_diversity, avg_strength))

        # 按综合得分排序
        center_scores.sort(key=lambda x: x[1], reverse=True)
        return center_scores

    def _generate_migration_ranking(self):
        """生成迁移模式排名 - 类似混合训练器的实现"""
        if not self.migration_history:
            return []

        # 统计迁移类型
        migration_types = {}
        for migration in self.migration_history:
            key = (migration['principle_node'], migration['from_node'], migration['to_node'])
            if key not in migration_types:
                migration_types[key] = {
                    'principle_node': migration['principle_node'],
                    'from_node': migration['from_node'],
                    'to_node': migration['to_node'],
                    'count': 0,
                    'total_efficiency': 0.0,
                    'total_domain_span': 0.0,
                    'first_detection': migration['iteration'],
                    'last_detection': migration['iteration']
                }
            migration_types[key]['count'] += 1
            migration_types[key]['total_efficiency'] += migration['efficiency']
            migration_types[key]['total_domain_span'] += migration['domain_span']
            migration_types[key]['last_detection'] = migration['iteration']

        # 转换为列表并计算平均指标
        migration_list = []
        for key, data in migration_types.items():
            avg_efficiency = data['total_efficiency'] / data['count']
            avg_domain_span = data['total_domain_span'] / data['count']

            migration_list.append({
                'principle_node': data['principle_node'],
                'from_node': data['from_node'],
                'to_node': data['to_node'],
                'count': data['count'],
                'avg_efficiency': avg_efficiency,
                'avg_domain_span': avg_domain_span,
                'first_detection': data['first_detection'],
                'last_detection': data['last_detection'],
                'duration': data['last_detection'] - data['first_detection']
            })

        # 按出现次数排序
        migration_list.sort(key=lambda x: x['count'], reverse=True)

        # 计算综合得分
        principle_scores = []
        for migration in migration_list:
            # 计算综合得分
            frequency_score = min(1.0, migration['count'] / 10)
            efficiency_score = migration['avg_efficiency']
            span_score = migration['avg_domain_span'] / 3.0

            score = (frequency_score * 0.4 +
                     efficiency_score * 0.4 +
                     span_score * 0.2) * 100

            principle_scores.append((
                migration['principle_node'],
                score,
                migration['count'],
                migration['avg_efficiency'],
                migration['avg_domain_span'],
                migration['duration']
            ))

        return principle_scores
