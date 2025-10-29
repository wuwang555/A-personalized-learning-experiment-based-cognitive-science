import numpy as np
from typing import Dict, List, Tuple, Optional
from core.model import EnergyMinimizationModel
from core.data_loader import CognitiveGraphDataset
from trainers.AI_enhanced_trainer import AIEnhancedCognitiveTrainer
from trainers.branch_enhanced_trainer import BranchEnhancedCognitiveTrainer
from optimizers.branch_explorer import BranchExplorationOptimizer


class HybridCognitiveTrainer:
    """AI-分支混合训练器 - 增强版本"""

    def __init__(self, learning_profile: Dict = None, semantic_mode: str = 'chinese'):
        self.dataset = CognitiveGraphDataset(semantic_mode)
        self.model = EnergyMinimizationModel()
        self.learning_profile = learning_profile or {}

        # 初始化两个训练器
        self.ai_trainer = AIEnhancedCognitiveTrainer(learning_profile)
        self.branch_trainer = BranchEnhancedCognitiveTrainer(learning_profile)

        # 混合训练状态
        self.current_mode = "ai"
        self.mode_switch_log = []
        self.energy_history = []
        self.compression_history = []  # 🆕 新增：记录压缩事件
        self.migration_history = []  # 🆕 新增：记录迁移事件
        self.stagnation_count = 0
        self.best_energy = float('inf')
        self.iteration_count = 0

        # 增强的切换阈值配置
        self.switch_thresholds = {
            'stagnation_iterations': 600,
            'energy_improvement_threshold': 0.003,
            'min_ai_phase': 800,
            'min_branch_phase': 400,
            'max_stagnation_before_switch': 2
        }

    def train_hybrid(self, concept_list: List[str], iterations: int = 15000) -> Dict:
        """增强的混合训练主函数"""
        print("🔄 启动AI-分支混合训练...")
        print(f"学习风格: {self.learning_profile}")

        # 初始化
        concepts = self.dataset.load_concepts(concept_list)
        graph = self.dataset.build_initial_graph(concepts)

        initial_energy = self.model._calculate_network_energy(graph)
        self.energy_history.append(initial_energy)
        self.best_energy = initial_energy

        print(f"初始网络能耗: {initial_energy:.3f}")
        print("开始混合训练循环...\n")

        # 主训练循环
        for i in range(iterations):
            self.iteration_count = i

            # 决定当前模式
            self._decide_training_mode(i)

            # 执行当前模式的训练
            if self.current_mode == "ai":
                graph, energy_improvement, compressions, migrations = self._run_ai_phase(graph, i)
            else:
                graph, energy_improvement, compressions, migrations = self._run_branch_phase(graph, i)

            # 🆕 记录认知事件
            self._record_cognitive_events(i, compressions, migrations)

            # 更新能量历史
            current_energy = self.model._calculate_network_energy(graph)
            self.energy_history.append(current_energy)

            # 检查能量改善
            improvement = self.best_energy - current_energy
            if improvement > self.switch_thresholds['energy_improvement_threshold']:
                self.best_energy = current_energy
                self.stagnation_count = 0
            else:
                self.stagnation_count += 1

            # 增强的进度报告
            if i % 500 == 0:
                total_improvement = ((initial_energy - current_energy) / initial_energy * 100)
                unique_migrations = len(set((m['principle_node'], m['from_node'], m['to_node'])
                                            for m in self.migration_history))
                print(f"迭代 {i}: 模式={self.current_mode.upper()}, 能耗={current_energy:.3f}, "
                      f"改善={total_improvement:.1f}%, 迁移类型={unique_migrations}, 停滞={self.stagnation_count}")

        return self._enhanced_final_analysis(graph, initial_energy, concepts)

    def _record_cognitive_events(self, iteration: int, compressions: List, migrations: List):
        """记录认知事件"""
        for compression in compressions:
            if isinstance(compression, dict) and 'center' in compression:
                record = compression.copy()
                record['iteration'] = iteration
                record['global_energy'] = self.energy_history[-1] if self.energy_history else 0
                record['active_mode'] = self.current_mode
                self.compression_history.append(record)

        for migration in migrations:
            if isinstance(migration, dict) and 'principle_node' in migration:
                record = migration.copy()
                record['iteration'] = iteration
                record['global_energy'] = self.energy_history[-1] if self.energy_history else 0
                record['active_mode'] = self.current_mode
                self.migration_history.append(record)

    def _decide_training_mode(self, current_iteration: int):
        """增强的模式决策"""
        # 初始阶段使用AI优化
        if current_iteration < self.switch_thresholds['min_ai_phase']:
            if self.current_mode != "ai":
                self._switch_mode("ai", current_iteration, "初始AI优化阶段")
            return

        # 动态调整切换阈值
        recent_improvement = self._calculate_recent_improvement()
        dynamic_threshold = self.switch_thresholds['stagnation_iterations']
        if recent_improvement < 0.001:  # 近期改善很小
            dynamic_threshold = max(200, dynamic_threshold * 0.7)

        # 检查是否需要切换
        if self.current_mode == "ai":
            if (self.stagnation_count >= dynamic_threshold and
                    current_iteration - self._get_last_mode_switch() > self.switch_thresholds['min_ai_phase']):
                self._switch_mode("branch", current_iteration,
                                  f"AI停滞({self.stagnation_count}次)，启动分支探索")

        elif self.current_mode == "branch":
            branch_duration = current_iteration - self._get_last_mode_switch()
            if branch_duration > self.switch_thresholds['min_branch_phase']:
                self._switch_mode("ai", current_iteration,
                                  f"分支探索完成({branch_duration}次)，回归AI优化")

    def _calculate_recent_improvement(self) -> float:
        """计算近期能量改善"""
        if len(self.energy_history) < 20:
            return 0.0
        recent_energies = self.energy_history[-20:]
        return (recent_energies[0] - recent_energies[-1]) / recent_energies[0]

    def _switch_mode(self, new_mode: str, iteration: int, reason: str):
        """增强的模式切换"""
        old_mode = self.current_mode
        self.current_mode = new_mode

        current_energy = self.energy_history[-1] if self.energy_history else 0

        self.mode_switch_log.append({
            'iteration': iteration,
            'from_mode': old_mode,
            'to_mode': new_mode,
            'reason': reason,
            'energy': current_energy,
            'stagnation_count': self.stagnation_count
        })

        print(f"🔄 模式切换: {old_mode.upper()} → {new_mode.upper()}")
        print(f"   原因: {reason}")
        print(f"   当前能耗: {current_energy:.3f}")

        # 重置停滞计数
        self.stagnation_count = 0

    def _get_last_mode_switch(self) -> int:
        """获取最后一次模式切换的迭代"""
        if not self.mode_switch_log:
            return 0
        return self.mode_switch_log[-1]['iteration']

    def _run_ai_phase(self, graph, current_iteration: int) -> Tuple:
        """增强的AI优化阶段"""
        # 应用当前AI参数
        current_params = self.ai_trainer.ai_optimizer.adaptive_parameters
        self._apply_parameters_to_model(current_params)

        # 执行认知迭代
        current_energy, compressions, migrations = self.model.forward(graph)

        # 定期AI优化
        if current_iteration % 200 == 0 and current_iteration > 500:
            metrics = self._collect_performance_metrics(current_iteration)
            analysis = self.ai_trainer.ai_optimizer.analyze_performance(current_iteration, metrics)
            self.ai_trainer.ai_optimizer.apply_optimization(analysis)

        return graph, current_energy, compressions, migrations

    def _run_branch_phase(self, graph, current_iteration: int) -> Tuple:
        """增强的分支探索阶段"""
        # 获取当前最佳参数作为分支起点
        base_params = self.ai_trainer.ai_optimizer.adaptive_parameters.copy()

        # 初始化分支优化器
        if not hasattr(self, 'branch_optimizer') or self.branch_optimizer is None:
            self.branch_optimizer = BranchExplorationOptimizer(base_params, self.learning_profile)

        # 获取当前活跃分支参数并应用
        current_branch = self.branch_optimizer.branches[self.branch_optimizer.active_branch_id]
        self._apply_parameters_to_model(current_branch.parameters)

        # 执行认知迭代
        current_energy, compressions, migrations = self.model.forward(graph)

        # 更新分支性能
        self._update_branch_performance(current_iteration, current_energy, compressions, migrations)

        # 分支管理
        if current_iteration % 400 == 0 and current_iteration > 1000:
            self._manage_branches(current_iteration, graph)

        return graph, current_energy, compressions, migrations

    def _apply_parameters_to_model(self, params: Dict):
        """将参数应用到认知模型"""
        self.model.learning_rate = params.get('learning_rate', 0.1)
        self.model.forgetting_rate = params.get('forgetting_rate', 0.002)
        self.model.compression_thresholds['compression_score_threshold'] = params.get('compression_threshold', 0.4)
        self.model.migration_thresholds['efficiency_threshold'] = params.get('migration_efficiency_threshold', 0.18)
        self.model.cognitive_temperature = params.get('cognitive_temperature', 1.0)

    def _collect_performance_metrics(self, iteration: int) -> Dict:
        """收集性能指标"""
        recent_energy = self.energy_history[-50:] if len(self.energy_history) >= 50 else self.energy_history
        recent_compressions = [c for c in self.compression_history if c['iteration'] >= iteration - 100]
        recent_migrations = [m for m in self.migration_history if m['iteration'] >= iteration - 100]

        energy_improvement = ((self.energy_history[0] - np.mean(recent_energy)) / self.energy_history[
            0]) if self.energy_history else 0

        return {
            'energy_improvement': max(0, energy_improvement),
            'compression_rate': len(recent_compressions) / 100.0,
            'migration_diversity': len(set((m['principle_node'], m['from_node'], m['to_node'])
                                           for m in recent_migrations)),
            'learning_efficiency': self._calculate_learning_efficiency(recent_energy)
        }

    def _calculate_learning_efficiency(self, recent_energy: List[float]) -> float:
        """计算学习效率"""
        if len(recent_energy) < 2:
            return 0.5
        energy_reduction = (recent_energy[0] - recent_energy[-1]) / recent_energy[0]
        stability = 1.0 - (np.std(recent_energy) / np.mean(recent_energy))
        return (energy_reduction + stability) / 2

    def _update_branch_performance(self, iteration: int, energy: float, compressions: List, migrations: List):
        """更新分支性能记录"""
        if not hasattr(self, 'branch_optimizer'):
            return

        current_branch = self.branch_optimizer.branches[self.branch_optimizer.active_branch_id]

        # 计算性能指标
        recent_energy = self.energy_history[-20:] if len(self.energy_history) >= 20 else self.energy_history
        energy_improvement = ((self.energy_history[0] - np.mean(recent_energy)) / self.energy_history[
            0]) if self.energy_history else 0

        performance_record = {
            'iteration': iteration,
            'energy_improvement': max(0, energy_improvement),
            'migration_diversity': len(set((m['principle_node'], m['from_node'], m['to_node'])
                                           for m in migrations)),
            'stability': 0.8,
            'compression_count': len(compressions),
            'global_energy': energy
        }

        current_branch.performance_history.append(performance_record)

        # 限制历史记录长度
        if len(current_branch.performance_history) > 50:
            current_branch.performance_history = current_branch.performance_history[-50:]

    def _manage_branches(self, iteration: int, graph):
        """分支管理"""
        if not hasattr(self, 'branch_optimizer'):
            return

        try:
            # 评估分支
            branch_fitness = {}
            for branch_id, branch in self.branch_optimizer.branches.items():
                fitness = branch.calculate_fitness(iteration)
                branch_fitness[branch_id] = fitness

            if branch_fitness:
                best_branch_id = max(branch_fitness, key=branch_fitness.get)
                if best_branch_id != self.branch_optimizer.active_branch_id:
                    old_branch = self.branch_optimizer.active_branch_id
                    self.branch_optimizer.active_branch_id = best_branch_id
                    print(f"  🌿 分支切换: {old_branch} → {best_branch_id}")

        except Exception as e:
            print(f"分支管理错误: {e}")

    def _enhanced_final_analysis(self, graph, initial_energy, concepts):
        """增强的最终分析 - 确保分析结果保存到返回数据中"""
        final_energy = self.model._calculate_network_energy(graph)
        total_improvement = ((initial_energy - final_energy) / initial_energy * 100)

        # 🆕 修改：捕获详细分析结果
        print(f"\n🌉 原理迁移模式统计分析")
        print("=" * 50)
        migration_ranking = self._report_detailed_migration_analysis()

        print(f"\n🎯 概念压缩中心质量排名")
        print("=" * 50)
        compression_ranking = self._report_detailed_compression_analysis(graph)

        print(f"\n🎉 混合训练完成!")
        print("=" * 60)
        print(f"最终结果:")
        print(f"  • 能耗改善: {total_improvement:.1f}%")
        print(f"  • 压缩事件: {len(self.compression_history)}")
        print(f"  • 迁移事件: {len(self.migration_history)}")
        print(f"  • 模式切换: {len(self.mode_switch_log)}次")

        # 🆕 新增：混合模式特有分析
        hybrid_analysis = self._report_hybrid_specific_analysis()

        return {
            'graph': graph,
            'improvement': total_improvement,
            'final_energy': final_energy,
            'mode_switches': len(self.mode_switch_log),
            'switch_log': self.mode_switch_log,
            'energy_history': self.energy_history,
            'compression_history': self.compression_history,
            'migration_history': self.migration_history,
            # 🆕 关键修复：确保包含详细分析结果
            'compression_ranking': compression_ranking or [],
            'migration_ranking': migration_ranking or [],
            'hybrid_analysis': hybrid_analysis,
            'learning_profile': self.learning_profile,
            'training_mode': 'hybrid',
            'hybrid_data': {
                'mode_switch_log': self.mode_switch_log,
                'compression_ranking': compression_ranking or [],
                'migration_ranking': migration_ranking or []
            }
        }

    def _report_detailed_migration_analysis(self):
        """详细的迁移类型分析 - 类似模式2"""
        if not self.migration_history:
            print(f"\n📊 迁移类型分析: 未检测到迁移事件")
            return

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
                    'sample_path': migration.get('path', []),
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
                'sample_path': data['sample_path'],
                'first_detection': data['first_detection'],
                'last_detection': data['last_detection'],
                'duration': data['last_detection'] - data['first_detection']
            })

        # 按出现次数排序
        migration_list.sort(key=lambda x: x['count'], reverse=True)

        print(f"\n🌉 原理迁移模式统计分析")
        print("=" * 50)
        print(f"检测到 {len(migration_list)} 种迁移模式")

        principle_scores = []
        for i, migration in enumerate(migration_list[:10]):  # 显示前10个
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

            # 质量评估
            quality_indicators = []
            if migration['count'] >= 5:
                quality_indicators.append("🔥 高频")
            if migration['avg_efficiency'] > 0.6:
                quality_indicators.append("⚡ 高效")
            if migration['avg_domain_span'] > 2.0:
                quality_indicators.append("🌍 宽跨度")
            if migration['duration'] > 1000:
                quality_indicators.append("⏳ 持续")

            quality_desc = " | ".join(quality_indicators) if quality_indicators else "📊 标准"

            print(f"  {i + 1:2d}. {migration['principle_node']:12s} -> {migration['to_node']:12s}")
            print(
                f"       频次: {migration['count']:3d}次, 效率: {migration['avg_efficiency']:.3f}, 跨度: {migration['avg_domain_span']:.1f}领域")
            if migration['sample_path']:
                print(
                    f"       路径: {' → '.join(migration['sample_path'][:4])}{'...' if len(migration['sample_path']) > 4 else ''}")
            print(f"       质量: {quality_desc}")

        return principle_scores

    def _report_detailed_compression_analysis(self, graph):
        """详细的压缩质量分析 - 类似模式2"""
        if not self.compression_history:
            print(f"\n📊 压缩质量分析: 未检测到压缩事件")
            return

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

        # 优化的评分计算
        center_scores = []
        for center, data in compression_quality.items():
            if data['count'] > 0:
                avg_cohesion = data['total_cohesion'] / data['count']
                avg_score = data['total_score'] / data['count']
                avg_strength = data['total_strength'] / data['count']
            else:
                avg_cohesion = 0
                avg_score = 0
                avg_strength = 0

            # 计算稳定性
            iterations = data['iterations']
            if len(iterations) > 1:
                time_spread = max(iterations) - min(iterations)
                total_iterations = max(self.iteration_count, 1)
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

        print(f"\n🎯 概念压缩中心质量排名")
        print("=" * 50)
        for concept, score, count, cohesion, diversity, type_diversity, strength in center_scores[:10]:
            cluster_types = compression_quality[concept]['cluster_types']
            type_str = "/".join(list(cluster_types)[:2])

            # 质量评估
            quality_indicators = []
            if strength > 0.7:
                quality_indicators.append("💪 强压缩")
            if cohesion > 0.6:
                quality_indicators.append("🔗 高内聚")
            if count >= 5:
                quality_indicators.append("🔄 高频")
            if diversity > 0.5:
                quality_indicators.append("🎯 多样化")

            quality_desc = " | ".join(quality_indicators) if quality_indicators else "📊 标准"

            print(f"{concept:12s}: 得分{score:6.1f} (次数:{count:2d}, 内聚性:{cohesion:.3f}, 强度:{strength:.3f})")
            print(f"               类型: {type_str:15s} | 质量: {quality_desc}")

        return center_scores

    def _report_hybrid_specific_analysis(self):
        """混合模式特有分析 - 返回分析数据而不只是打印"""
        analysis_data = {}

        # 分析各模式的性能
        ai_compressions = [c for c in self.compression_history if c.get('active_mode') == 'ai']
        branch_compressions = [c for c in self.compression_history if c.get('active_mode') == 'branch']
        ai_migrations = [m for m in self.migration_history if m.get('active_mode') == 'ai']
        branch_migrations = [m for m in self.migration_history if m.get('active_mode') == 'branch']

        analysis_data['phase_contributions'] = {
            'ai_compressions': len(ai_compressions),
            'branch_compressions': len(branch_compressions),
            'ai_migrations': len(ai_migrations),
            'branch_migrations': len(branch_migrations)
        }

        # 分析切换效果
        if len(self.mode_switch_log) >= 2:
            avg_switch_interval = self.iteration_count / len(self.mode_switch_log)
            analysis_data['switch_analysis'] = {
                'total_switches': len(self.mode_switch_log),
                'avg_switch_interval': round(avg_switch_interval),
                'ai_to_branch': len([s for s in self.mode_switch_log if s.get('to_mode') == 'branch']),
                'branch_to_ai': len([s for s in self.mode_switch_log if s.get('to_mode') == 'ai'])
            }

        # 分析学习效率
        if len(self.energy_history) > 100:
            recent_improvement = (self.energy_history[0] - self.energy_history[-1]) / self.energy_history[0]
            analysis_data['efficiency_analysis'] = {
                'overall_improvement_percent': round(recent_improvement * 100, 1),
                'final_energy': self.energy_history[-1],
                'initial_energy': self.energy_history[0]
            }

        return analysis_data

    def _generate_hybrid_learning_suggestions(self, graph, concepts):
        """生成混合模式专属的学习建议"""
        print(f"\n💡 混合模式学习建议")
        print("=" * 50)

        # 基于学习风格的建议
        focus = self.learning_profile.get('focus_strength', 0.5)
        exploration = self.learning_profile.get('exploration_tendency', 0.5)

        if focus > 0.7:
            print("  • 🎯 利用你的高度专注力，在AI优化阶段深度学习")
        elif focus < 0.4:
            print("  • ⏱️  采用番茄工作法，在分支探索阶段保持注意力")

        if exploration > 0.7:
            print("  • 🌍 发挥探索优势，在分支阶段大胆尝试新连接")
        elif exploration < 0.4:
            print("  • 🔍 在AI阶段积累信心，逐步拓展认知边界")

        # 基于训练结果的分析
        unique_migrations = len(set((m['principle_node'], m['from_node'], m['to_node'])
                                    for m in self.migration_history))

        if unique_migrations < 3:
            print("  • 🌉 建议增加跨领域思考，培养原理迁移能力")
        else:
            print(f"  • ✅ 检测到{unique_migrations}种迁移模式，跨领域连接良好")

        # 模式切换建议
        if len(self.mode_switch_log) > 3:
            print("  • 🔄 系统频繁切换模式，建议关注学习节奏稳定性")
        else:
            print("  • ⚡ 模式切换合理，学习过程高效")

        # 最终参数建议
        final_params = self.ai_trainer.ai_optimizer.adaptive_parameters
        print(f"\n🎛️  最终参数配置:")
        print(f"  学习率: {final_params['learning_rate']:.3f} | "
              f"探索比例: {final_params['exploration_ratio']:.3f} | "
              f"认知温度: {final_params['cognitive_temperature']:.3f}")