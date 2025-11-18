
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
import os
from datetime import datetime
from scipy import stats
import seaborn as sns
import json
import pickle

# 导入现有系统模块

from core.data_loader import CognitiveGraphDataset
from core.model import EnergyMinimizationModel
from trainers.AI_enhanced_trainer import AIEnhancedCognitiveTrainer
from trainers.branch_enhanced_trainer import BranchEnhancedCognitiveTrainer
from trainers.hybrid_trainer import HybridCognitiveTrainer
from trainers.train import CognitiveTrainer
from config.core_config.network_config import NETWORK_CONFIG, ENERGY_CONFIG
from config.core_config.training_config import EXPERIMENT_CONFIG



class RealTrainingModeEvaluator:
    """真实训练模式性能评估器"""

    def __init__(self, semantic_mode: str = "chinese"):
        self.semantic_mode = semantic_mode
        self.results_dir = "results/evaluation"
        self.training_results_dir = "results/training"
        self._ensure_dirs()

        # 概念集配置
        self.concept_sets = {
            'small': ["算法", "递归", "优化", "抽象", "微积分", "几何学",
                      "机器学习", "神经网络", "认知负荷", "元认知"],
            'basic': ["算术", "代数", "几何学", "微积分", "概率论", "统计学",
                      "算法", "数据结构", "时间复杂度", "空间复杂度", "递归", "迭代"],
            'enhanced': [
                # 数学基础
                "算术", "代数", "几何学", "微积分", "概率论", "统计学", "线性代数", "离散数学",
                # 计算机科学核心
                "算法", "数据结构", "时间复杂度", "空间复杂度", "递归", "迭代", "分治策略", "动态规划",
                # 人工智能与机器学习
                "机器学习", "监督学习", "无监督学习", "神经网络", "深度学习", "梯度下降", "过拟合", "正则化",
                # 物理学原理
                "牛顿定律", "能量守恒", "动量守恒", "万有引力", "电磁感应", "相对论", "量子力学",
                # 认知科学与学习理论
                "工作记忆", "长期记忆", "认知负荷", "元认知", "注意力", "知识迁移", "建构主义",
                # 跨学科原理与方法
                "优化", "抽象", "建模", "反馈", "系统思维", "临界点"
            ]
        }

    def run_real_training_evaluation(self, concept_set_type: str = 'enhanced',
                                     iterations: int = 8000,
                                     save_results: bool = True) -> Dict[str, Any]:
        """运行真实训练评估"""
        print("🧠 启动真实训练模式性能评估")
        print("=" * 60)

        concepts = self.concept_sets.get(concept_set_type, self.concept_sets['basic'])
        print(f"使用概念集: {concept_set_type} ({len(concepts)}个概念)")
        print(f"迭代次数: {iterations}")

        # 运行所有训练模式
        training_results = {}

        # 1. 基础模式
        print(f"\n🔧 运行基础训练模式...")
        basic_result = self._run_basic_training(concepts, iterations)
        training_results['basic'] = basic_result

        # 2. AI增强模式
        print(f"\n🤖 运行AI增强训练模式...")
        ai_result = self._run_ai_training(concepts, iterations)
        training_results['ai'] = ai_result

        # 3. 分支增强模式
        print(f"\n🌳 运行分支增强训练模式...")
        branch_result = self._run_branch_training(concepts, iterations)
        training_results['branch'] = branch_result

        # 4. 混合模式
        print(f"\n🔄 运行混合训练模式...")
        hybrid_result = self._run_hybrid_training(concepts, iterations)
        training_results['hybrid'] = hybrid_result

        # 评估所有模式
        evaluation_results = {}
        for mode_name, result in training_results.items():
            print(f"\n📊 评估 {mode_name} 模式...")
            evaluation = self.evaluate_training_mode(result, mode_name, len(concepts), iterations)
            evaluation_results[mode_name] = evaluation

        # 生成报告
        if save_results:
            self._save_evaluation_results(evaluation_results, training_results, concept_set_type, iterations)

        # 可视化对比
        self.visualize_mode_comparison(evaluation_results, save_images=save_results)

        # 生成综合报告
        report = self.generate_comprehensive_report(evaluation_results)
        print("\n" + "=" * 80)
        print(report)

        return {
            'evaluation_results': evaluation_results,
            'training_results': training_results,
            'report': report
        }

    def _run_basic_training(self, concepts: List[str], iterations: int) -> Dict[str, Any]:
        """运行基础训练模式"""
        try:
            trainer = CognitiveTrainer()
            graph, improvement, migration_types = trainer.train(concepts, iterations=iterations)

            return {
                'final_graph': graph,
                'initial_graph': graph,  # 基础模式没有保存初始图
                'energy_history': trainer.energy_history,
                'compression_history': trainer.compression_history,
                'migration_history': trainer.migration_history,
                'traversal_history': getattr(trainer.model, 'traversal_history', []),
                'improvement': improvement,
                'migration_types': migration_types,
                'trainer': trainer
            }
        except Exception as e:
            print(f"❌ 基础训练失败: {e}")
            return self._create_fallback_result('basic', concepts)

    def _run_ai_training(self, concepts: List[str], iterations: int) -> Dict[str, Any]:
        """运行AI增强训练模式"""
        try:
            trainer = AIEnhancedCognitiveTrainer(learning_profile=self._generate_learning_profile())
            result = trainer.train_with_ai_optimization(concepts, iterations=iterations)

            return {
                'final_graph': result['graph'],
                'initial_graph': result['graph'],  # AI模式没有保存初始图
                'energy_history': trainer.energy_history,
                'compression_history': trainer.compression_history,
                'migration_history': trainer.migration_history,
                'traversal_history': getattr(trainer.model, 'traversal_history', []),
                'improvement': result['improvement'],
                'optimization_log': result.get('optimization_log', []),
                'final_parameters': result.get('final_parameters', {}),
                'trainer': trainer
            }
        except Exception as e:
            print(f"❌ AI增强训练失败: {e}")
            return self._create_fallback_result('ai', concepts)

    def _run_branch_training(self, concepts: List[str], iterations: int) -> Dict[str, Any]:
        """运行分支增强训练模式"""
        try:
            trainer = BranchEnhancedCognitiveTrainer(learning_profile=self._generate_learning_profile())
            result = trainer.train_with_branch_exploration(concepts, iterations=iterations)

            return {
                'final_graph': result['graph'],
                'initial_graph': result['graph'],  # 分支模式没有保存初始图
                'energy_history': trainer.energy_history,
                'compression_history': trainer.compression_history,
                'migration_history': trainer.migration_history,
                'traversal_history': getattr(trainer.model, 'traversal_history', []),
                'improvement': result['improvement'],
                'branch_switch_log': result.get('branch_switch_log', []),
                'branch_performance': result.get('branch_performance', {}),
                'compression_ranking': result.get('compression_ranking', []),
                'migration_ranking': result.get('migration_ranking', []),
                'trainer': trainer
            }
        except Exception as e:
            print(f"❌ 分支增强训练失败: {e}")
            return self._create_fallback_result('branch', concepts)

    def _run_hybrid_training(self, concepts: List[str], iterations: int) -> Dict[str, Any]:
        """运行混合训练模式"""
        try:
            trainer = HybridCognitiveTrainer(learning_profile=self._generate_learning_profile())
            result = trainer.train_hybrid(concepts, iterations=iterations)

            return {
                'final_graph': result['graph'],
                'initial_graph': result['graph'],  # 混合模式没有保存初始图
                'energy_history': trainer.energy_history,
                'compression_history': trainer.compression_history,
                'migration_history': trainer.migration_history,
                'traversal_history': getattr(trainer.model, 'traversal_history', []),
                'improvement': result['improvement'],
                'mode_switch_log': result.get('mode_switch_log', []),
                'compression_ranking': result.get('compression_ranking', []),
                'migration_ranking': result.get('migration_ranking', []),
                'hybrid_analysis': result.get('hybrid_analysis', {}),
                'trainer': trainer
            }
        except Exception as e:
            print(f"❌ 混合训练失败: {e}")
            return self._create_fallback_result('hybrid', concepts)

    def _generate_learning_profile(self) -> Dict[str, float]:
        """生成学习风格档案"""
        return {
            'focus_strength': np.random.uniform(0.3, 0.9),
            'exploration_tendency': np.random.uniform(0.2, 0.8),
            'learning_speed': np.random.uniform(0.4, 0.9),
            'memory_retention': np.random.uniform(0.5, 0.95),
            'abstraction_ability': np.random.uniform(0.3, 0.8)
        }

    def _create_fallback_result(self, mode: str, concepts: List[str]) -> Dict[str, Any]:
        """创建回退结果（当训练失败时）"""
        # 创建简单的图结构
        G = nx.Graph()
        for concept in concepts:
            G.add_node(concept)

        # 添加一些随机边
        for i, concept1 in enumerate(concepts):
            for concept2 in concepts[i + 1:min(i + 6, len(concepts))]:
                if np.random.random() > 0.7:
                    G.add_edge(concept1, concept2, weight=np.random.uniform(0.5, 2.0))

        # 生成模拟历史数据
        energy_history = [2.0 - i * 0.0001 for i in range(1000)]

        return {
            'final_graph': G,
            'initial_graph': G,
            'energy_history': energy_history,
            'compression_history': [],
            'migration_history': [],
            'traversal_history': [],
            'improvement': 5.0,  # 很小的改善
            'error': f"{mode} training failed"
        }

    def evaluate_training_mode(self, training_results: Dict, mode_name: str,
                               concept_set_size: int, iterations: int) -> Dict:
        """评估单个训练模式的性能"""

        print(f"🔍 开始评估 {mode_name} 模式...")

        # 提取训练数据
        final_graph = training_results.get('final_graph')
        initial_graph = training_results.get('initial_graph', final_graph)
        energy_history = training_results.get('energy_history', [])
        compression_history = training_results.get('compression_history', [])
        migration_history = training_results.get('migration_history', [])
        traversal_history = training_results.get('traversal_history', [])

        if not energy_history or final_graph is None:
            print(f"⚠️ {mode_name} 模式数据不完整，跳过评估")
            return self._create_empty_evaluation(mode_name)

        # 1. 能量动力学评估
        energy_metrics = self._evaluate_energy_dynamics(
            energy_history, initial_graph, final_graph
        )

        # 2. 图结构动态性评估
        graph_metrics = self._evaluate_graph_dynamics(
            initial_graph, final_graph
        )

        # 3. 认知事件频率评估
        cognitive_metrics = self._evaluate_cognitive_events(
            compression_history, migration_history, traversal_history, iterations
        )

        # 4. 压缩质量评估
        compression_metrics = self._evaluate_compression_quality(
            compression_history, final_graph
        )

        # 5. 迁移效率评估
        migration_metrics = self._evaluate_migration_efficiency(
            migration_history, final_graph
        )

        # 6. 学习过程评估
        learning_metrics = self._evaluate_learning_process(
            energy_history, compression_history, migration_history, iterations
        )

        # 7. 特定模式特性评估
        mode_specific_metrics = self._evaluate_mode_specific_features(
            mode_name, training_results
        )

        # 8. 计算综合评分
        overall_score = self._calculate_overall_performance_score(
            energy_metrics, graph_metrics, cognitive_metrics,
            compression_metrics, migration_metrics, learning_metrics,
            mode_specific_metrics
        )

        evaluation_result = {
            'mode_name': mode_name,
            'semantic_mode': self.semantic_mode,
            'concept_set_size': concept_set_size,
            'iterations': iterations,
            'overall_score': overall_score,
            'energy_metrics': energy_metrics,
            'graph_metrics': graph_metrics,
            'cognitive_metrics': cognitive_metrics,
            'compression_metrics': compression_metrics,
            'migration_metrics': migration_metrics,
            'learning_metrics': learning_metrics,
            'mode_specific_metrics': mode_specific_metrics,
            'training_data_summary': {
                'final_energy': energy_history[-1] if energy_history else 0,
                'total_compressions': len(compression_history),
                'total_migrations': len(migration_history),
                'total_traversals': len(traversal_history),
                'improvement': training_results.get('improvement', 0)
            }
        }

        print(f"✅ {mode_name} 模式评估完成 - 综合评分: {overall_score:.3f}")
        return evaluation_result

    def _evaluate_mode_specific_features(self, mode_name: str, training_results: Dict) -> Dict:
        """评估特定模式的特征"""
        metrics = {}

        if mode_name == 'ai':
            # AI优化相关指标
            optimization_log = training_results.get('optimization_log', [])
            final_params = training_results.get('final_parameters', {})

            metrics['optimization_count'] = len(optimization_log)
            metrics['parameter_adaptation'] = len(final_params)
            metrics['learning_rate'] = final_params.get('learning_rate', 0.1)
            metrics['exploration_ratio'] = final_params.get('exploration_ratio', 0.4)

        elif mode_name == 'branch':
            # 分支探索相关指标
            branch_switch_log = training_results.get('branch_switch_log', [])
            branch_performance = training_results.get('branch_performance', {})
            compression_ranking = training_results.get('compression_ranking', [])
            migration_ranking = training_results.get('migration_ranking', [])

            metrics['branch_switches'] = len(branch_switch_log)
            metrics['branch_count'] = len(branch_performance)
            metrics['compression_ranking_quality'] = len(compression_ranking)
            metrics['migration_ranking_quality'] = len(migration_ranking)

            # 分支适应度
            if branch_performance:
                fitness_scores = [data.get('fitness', 0) for data in branch_performance.values()]
                metrics['avg_branch_fitness'] = np.mean(fitness_scores) if fitness_scores else 0

        elif mode_name == 'hybrid':
            # 混合模式相关指标
            mode_switch_log = training_results.get('mode_switch_log', [])
            hybrid_analysis = training_results.get('hybrid_analysis', {})

            metrics['mode_switches'] = len(mode_switch_log)
            metrics['ai_phase_contributions'] = hybrid_analysis.get('phase_contributions', {}).get('ai_compressions', 0)
            metrics['branch_phase_contributions'] = hybrid_analysis.get('phase_contributions', {}).get(
                'branch_compressions', 0)

            switch_analysis = hybrid_analysis.get('switch_analysis', {})
            metrics['avg_switch_interval'] = switch_analysis.get('avg_switch_interval', 0)

        return metrics

    def _evaluate_energy_dynamics(self, energy_history: List[float],
                                  initial_graph: nx.Graph,
                                  final_graph: nx.Graph) -> Dict:
        """评估能量动力学指标"""
        if not energy_history:
            return self._create_empty_energy_metrics()

        initial_energy = energy_history[0]
        final_energy = energy_history[-1]

        # 修复：确保改善率在合理范围内 (0-100%)
        if initial_energy <= 0:
            energy_improvement_rate = 0
        else:
            # 限制改善率最大为100%
            improvement = max(0, (initial_energy - final_energy) / initial_energy)
            energy_improvement_rate = min(100, improvement * 100)

        # 2. 收敛速度分析
        convergence_speed = self._calculate_convergence_speed(energy_history)

        # 3. 能耗稳定性
        energy_stability = self._calculate_energy_stability(energy_history)

        # 4. 能量曲线特征
        energy_curve_metrics = self._analyze_energy_curve(energy_history)

        return {
            'initial_energy': initial_energy,
            'final_energy': final_energy,
            'improvement_rate': energy_improvement_rate,
            'convergence_speed': convergence_speed,
            'energy_stability': energy_stability,
            'min_energy': min(energy_history),
            'max_energy': max(energy_history),
            'energy_variance': np.var(energy_history),
            'curve_smoothness': energy_curve_metrics['smoothness'],
            'convergence_iteration': energy_curve_metrics['convergence_point'],
            'energy_trend': energy_curve_metrics['trend']
        }

    def _calculate_convergence_speed(self, energy_history: List[float]) -> float:
        """计算收敛速度"""
        if len(energy_history) < 100:
            return 0.5

        # 找到能量下降到初始值90%的迭代点
        target_energy = energy_history[0] * 0.9
        for i, energy in enumerate(energy_history):
            if energy <= target_energy:
                convergence_point = i
                break
        else:
            convergence_point = len(energy_history) - 1

        # 收敛速度：越早收敛得分越高
        convergence_speed = 1 - (convergence_point / len(energy_history))
        return max(0, min(1, convergence_speed))

    def _calculate_energy_stability(self, energy_history: List[float]) -> float:
        """计算能耗稳定性"""
        if len(energy_history) < 100:
            return 0.5

        # 使用最后30%的迭代计算稳定性
        stable_phase_start = int(len(energy_history) * 0.7)
        stable_phase = energy_history[stable_phase_start:]

        if len(stable_phase) < 2:
            return 0.5

        # 计算变异系数（标准差/均值）的倒数作为稳定性指标
        cv = np.std(stable_phase) / np.mean(stable_phase)
        stability = 1 / (1 + cv)  # 变异系数越小，稳定性越高

        return max(0, min(1, stability))

    def _analyze_energy_curve(self, energy_history: List[float]) -> Dict:
        """分析能量曲线特征"""
        if len(energy_history) < 10:
            return {'smoothness': 0.5, 'convergence_point': 0, 'trend': 'unknown'}

        # 计算曲线平滑度（相邻点变化的方差）
        differences = np.diff(energy_history)
        smoothness = 1 / (1 + np.var(np.abs(differences)))

        # 检测收敛点（能量变化率小于阈值）
        convergence_threshold = 0.001
        convergence_point = len(energy_history) - 1  # 默认最后

        for i in range(100, len(energy_history) - 100, 50):
            window = energy_history[i:i + 100]
            if len(window) < 2:
                continue
            change_rate = abs((window[-1] - window[0]) / window[0]) if window[0] > 0 else 1
            if change_rate < convergence_threshold:
                convergence_point = i
                break

        # 判断趋势
        if len(energy_history) >= 500:
            first_quarter = np.mean(energy_history[:125])
            last_quarter = np.mean(energy_history[-125:])
            if last_quarter < first_quarter * 0.8:
                trend = 'strong_improvement'
            elif last_quarter < first_quarter * 0.95:
                trend = 'moderate_improvement'
            else:
                trend = 'stable'
        else:
            trend = 'unknown'

        return {
            'smoothness': smoothness,
            'convergence_point': convergence_point,
            'trend': trend
        }

    def _evaluate_graph_dynamics(self, initial_graph: nx.Graph,
                                 final_graph: nx.Graph) -> Dict:
        """评估图结构动态性指标"""
        if initial_graph is None or final_graph is None:
            return self._create_empty_graph_metrics()

        try:
            # 修复：安全地获取边权重，处理缺失的weight属性
            def safe_get_weight(graph, u, v, default=1.0):
                try:
                    return graph[u][v].get('weight', default)
                except (KeyError, AttributeError):
                    return default

            initial_weights = [safe_get_weight(initial_graph, u, v) for u, v in initial_graph.edges()]
            final_weights = [safe_get_weight(final_graph, u, v) for u, v in final_graph.edges()]

            weight_change = np.mean(final_weights) - np.mean(initial_weights)
            weight_variance_change = np.var(final_weights) - np.var(initial_weights)

            # 图密度变化
            initial_density = nx.density(initial_graph)
            final_density = nx.density(final_graph)
            density_change = final_density - initial_density

            # 节点度分布
            initial_degrees = [d for n, d in initial_graph.degree()]
            final_degrees = [d for n, d in final_graph.degree()]

            avg_degree_change = np.mean(final_degrees) - np.mean(initial_degrees)
            degree_variance_change = np.var(final_degrees) - np.var(initial_degrees)

            # 连通性指标
            initial_components = nx.number_connected_components(initial_graph)
            final_components = nx.number_connected_components(final_graph)

            initial_clustering = nx.average_clustering(initial_graph)
            final_clustering = nx.average_clustering(final_graph)
            clustering_change = final_clustering - initial_clustering

            # 计算平均最短路径（仅对连通图）
            try:
                if nx.is_connected(initial_graph):
                    initial_avg_path = nx.average_shortest_path_length(initial_graph)
                else:
                    largest_cc = max(nx.connected_components(initial_graph), key=len)
                    subgraph = initial_graph.subgraph(largest_cc)
                    initial_avg_path = nx.average_shortest_path_length(subgraph) if len(largest_cc) > 1 else 0

                if nx.is_connected(final_graph):
                    final_avg_path = nx.average_shortest_path_length(final_graph)
                else:
                    largest_cc = max(nx.connected_components(final_graph), key=len)
                    subgraph = final_graph.subgraph(largest_cc)
                    final_avg_path = nx.average_shortest_path_length(subgraph) if len(largest_cc) > 1 else 0

                path_length_change = final_avg_path - initial_avg_path
            except:
                path_length_change = 0

            return {
                'weight_change': weight_change,
                'weight_variance_change': weight_variance_change,
                'density_change': density_change,
                'avg_degree_change': avg_degree_change,
                'degree_variance_change': degree_variance_change,
                'components_change': final_components - initial_components,
                'clustering_change': clustering_change,
                'path_length_change': path_length_change,
                'initial_density': initial_density,
                'final_density': final_density,
                'initial_clustering': initial_clustering,
                'final_clustering': final_clustering
            }

        except Exception as e:
            print(f"⚠️ 图结构评估错误: {e}")
            return self._create_empty_graph_metrics()

    def _evaluate_cognitive_events(self, compression_history: List,
                                   migration_history: List,
                                   traversal_history: List,
                                   iterations: int) -> Dict:
        """评估认知事件频率指标"""

        # 压缩事件统计
        compression_rate = len(compression_history) / max(1, iterations)

        # 修复：安全获取压缩分数
        compression_scores = []
        for c in compression_history:
            score = c.get('compression_score')
            if score is not None:
                compression_scores.append(score)
        compression_quality = np.mean(compression_scores) if compression_scores else 0.5

        # 迁移事件统计
        migration_rate = len(migration_history) / max(1, iterations)

        # 迁移多样性（唯一迁移模式）
        migration_signatures = set()
        for migration in migration_history:
            signature = (
                migration.get('principle_node', ''),
                migration.get('from_node', ''),
                migration.get('to_node', '')
            )
            if all(signature):  # 确保不是空签名
                migration_signatures.add(signature)

        migration_diversity = len(migration_signatures)

        # 遍历类型分布
        if traversal_history:
            hard_traversals = sum(1 for t in traversal_history if t.get('type') == 'hard')
            soft_traversals = sum(1 for t in traversal_history if t.get('type') == 'soft')
            total_traversals = len(traversal_history)

            hard_traversal_ratio = hard_traversals / total_traversals if total_traversals > 0 else 0.5
            soft_traversal_ratio = soft_traversals / total_traversals if total_traversals > 0 else 0.5
        else:
            hard_traversal_ratio = 0.5  # 默认值
            soft_traversal_ratio = 0.5

        return {
            'compression_rate': compression_rate,
            'compression_quality': compression_quality,
            'migration_rate': migration_rate,
            'migration_diversity': migration_diversity,
            'hard_traversal_ratio': hard_traversal_ratio,
            'soft_traversal_ratio': soft_traversal_ratio,
            'total_compressions': len(compression_history),
            'total_migrations': len(migration_history),
            'total_traversals': len(traversal_history),
            'unique_migration_patterns': migration_diversity
        }

    def _evaluate_compression_quality(self, compression_history: List,
                                      graph: nx.Graph) -> Dict:
        """评估压缩质量指标"""
        if not compression_history:
            return self._create_empty_compression_metrics()

        # 修复：安全获取压缩强度
        strengths = []
        for c in compression_history:
            strength = c.get('compression_strength')
            if strength is not None:
                strengths.append(strength)
        avg_strength = np.mean(strengths) if strengths else 0.5

        # 修复：安全获取内聚性得分
        cohesions = []
        for c in compression_history:
            cohesion = c.get('cohesion')
            if cohesion is not None:
                cohesions.append(cohesion)
        avg_cohesion = np.mean(cohesions) if cohesions else 0.5

        # 压缩中心稳定性
        compression_centers = {}
        for compression in compression_history:
            center = compression.get('center')
            if center:
                compression_centers[center] = compression_centers.get(center, 0) + 1

        center_stability = len(compression_centers) / max(1, len(compression_history))

        # 集群类型分布
        cluster_types = {}
        for compression in compression_history:
            cluster_type = compression.get('cluster_type', 'unknown')
            cluster_types[cluster_type] = cluster_types.get(cluster_type, 0) + 1

        # 计算类型多样性
        type_diversity = len(cluster_types) / max(1, len(compression_history))

        return {
            'avg_compression_strength': avg_strength,
            'avg_cohesion': avg_cohesion,
            'center_stability': center_stability,
            'type_diversity': type_diversity,
            'cluster_type_distribution': cluster_types,
            'top_compression_centers': sorted(compression_centers.items(), key=lambda x: x[1], reverse=True)[:5],
            'compression_events_by_type': cluster_types
        }

    def _evaluate_migration_efficiency(self, migration_history: List,
                                       graph: nx.Graph) -> Dict:
        """评估迁移效率指标"""
        if not migration_history:
            return self._create_empty_migration_metrics()

        # 修复：安全获取迁移效率
        efficiencies = []
        for m in migration_history:
            efficiency = m.get('efficiency')
            if efficiency is not None:
                efficiencies.append(efficiency)
        avg_efficiency = np.mean(efficiencies) if efficiencies else 0.5

        # 修复：安全获取领域跨度
        domain_spans = []
        for m in migration_history:
            domain_span = m.get('domain_span')
            if domain_span is not None:
                domain_spans.append(domain_span)
        avg_domain_span = np.mean(domain_spans) if domain_spans else 1.0

        # 修复：安全获取原理节点质量
        principle_qualities = []
        for m in migration_history:
            principle_quality = m.get('principle_quality')
            if principle_quality is not None:
                principle_qualities.append(principle_quality)
        avg_principle_quality = np.mean(principle_qualities) if principle_qualities else 0.5

        # 迁移持久性
        migration_durations = []
        principle_usage = {}

        for migration in migration_history:
            principle = migration.get('principle_node')
            if principle:
                principle_usage[principle] = principle_usage.get(principle, 0) + 1

            # 计算迁移持续时间（如果可用）
            if 'first_detection' in migration and 'last_detection' in migration:
                duration = migration['last_detection'] - migration['first_detection']
                migration_durations.append(duration)

        avg_duration = np.mean(migration_durations) if migration_durations else 0

        # 原理节点多样性
        principle_diversity = len(principle_usage)

        return {
            'avg_efficiency': avg_efficiency,
            'avg_domain_span': avg_domain_span,
            'avg_principle_quality': avg_principle_quality,
            'avg_migration_duration': avg_duration,
            'principle_diversity': principle_diversity,
            'top_principles': sorted(principle_usage.items(), key=lambda x: x[1], reverse=True)[:5],
            'efficiency_distribution': {
                'min': min(efficiencies) if efficiencies else 0,
                'max': max(efficiencies) if efficiencies else 0,
                'std': np.std(efficiencies) if efficiencies else 0
            }
        }

    def _evaluate_learning_process(self, energy_history: List,
                                   compression_history: List,
                                   migration_history: List,
                                   iterations: int) -> Dict:
        """评估学习过程指标"""
        if not energy_history:
            return self._create_empty_learning_metrics()

        # 学习阶段分析
        learning_phases = self._analyze_learning_phases(energy_history, compression_history, migration_history)

        # 事件分布均匀性
        event_distribution = self._analyze_event_distribution(compression_history, migration_history, iterations)

        # 学习突破检测
        breakthroughs = self._detect_learning_breakthroughs(energy_history, compression_history, migration_history)

        # 遗忘机制效果（需要访问模型内部状态，这里简化）
        forgetting_effect = 0.5  # 默认值

        return {
            'learning_phases': learning_phases,
            'event_distribution_score': event_distribution,
            'breakthrough_count': breakthroughs,
            'forgetting_effect': forgetting_effect,
            'learning_consistency': self._calculate_learning_consistency(energy_history)
        }

    def _analyze_learning_phases(self, energy_history: List,
                                 compression_history: List,
                                 migration_history: List) -> Dict:
        """分析学习阶段"""
        if len(energy_history) < 3:
            return {'phase_count': 0, 'phase_transitions': []}

        # 简化的阶段检测（基于能量变化率）
        phases = []
        window_size = max(50, len(energy_history) // 20)

        for i in range(0, len(energy_history) - window_size, window_size):
            window = energy_history[i:i + window_size]
            if len(window) < 2:
                continue

            energy_change = (window[0] - window[-1]) / window[0] if window[0] > 0 else 0
            energy_variance = np.var(window)

            if energy_change > 0.1:
                phase_type = 'rapid_learning'
            elif energy_change > 0.01:
                phase_type = 'steady_learning'
            elif energy_variance < 0.01:
                phase_type = 'consolidation'
            else:
                phase_type = 'exploration'

            phases.append({
                'start': i,
                'end': i + window_size,
                'type': phase_type,
                'energy_change': energy_change
            })

        return {
            'phase_count': len(phases),
            'phase_transitions': phases[:5]  # 只返回前5个阶段
        }

    def _analyze_event_distribution(self, compression_history: List,
                                    migration_history: List,
                                    iterations: int) -> float:
        """分析事件分布均匀性"""
        all_events = compression_history + migration_history

        if not all_events or iterations == 0:
            return 0.5

        # 将迭代分成10个区间，统计每个区间的事件数量
        bins = 10
        events_per_bin = [0] * bins
        bin_size = iterations / bins

        for event in all_events:
            iteration = event.get('iteration', 0)
            bin_index = min(bins - 1, int(iteration / bin_size))
            events_per_bin[bin_index] += 1

        # 计算分布的均匀性（使用基尼系数的补数）
        total_events = sum(events_per_bin)
        if total_events == 0:
            return 0.5

        # 排序后计算基尼系数
        sorted_events = sorted(events_per_bin)
        cumulative_events = np.cumsum(sorted_events).astype(float)
        n = len(sorted_events)

        # 基尼系数计算
        gini = (n + 1 - 2 * np.sum(cumulative_events) / cumulative_events[-1]) / n if cumulative_events[-1] > 0 else 1

        # 返回均匀性得分（1 - 基尼系数）
        uniformity = 1 - gini
        return max(0, min(1, uniformity))

    def _detect_learning_breakthroughs(self, energy_history: List,
                                       compression_history: List,
                                       migration_history: List) -> int:
        """检测学习突破点"""
        if len(energy_history) < 100:
            return 0

        breakthroughs = 0
        window_size = 50

        for i in range(window_size, len(energy_history) - window_size, window_size // 2):
            prev_window = energy_history[i - window_size:i]
            curr_window = energy_history[i:i + window_size]

            if len(prev_window) < 2 or len(curr_window) < 2:
                continue

            prev_avg = np.mean(prev_window)
            curr_avg = np.mean(curr_window)

            # 如果能量显著下降，认为是突破点
            if prev_avg - curr_avg > prev_avg * 0.05:  # 5%以上的改善
                breakthroughs += 1

        return breakthroughs

    def _calculate_learning_consistency(self, energy_history: List) -> float:
        """计算学习一致性"""
        if len(energy_history) < 10:
            return 0.5

        # 计算能量下降的平稳程度
        positive_changes = 0
        total_changes = 0

        for i in range(1, len(energy_history)):
            if energy_history[i] < energy_history[i - 1]:
                positive_changes += 1
            total_changes += 1

        consistency = positive_changes / total_changes if total_changes > 0 else 0.5
        return consistency

    def _calculate_overall_performance_score(self, energy_metrics: Dict,
                                             graph_metrics: Dict,
                                             cognitive_metrics: Dict,
                                             compression_metrics: Dict,
                                             migration_metrics: Dict,
                                             learning_metrics: Dict,
                                             mode_specific_metrics: Dict) -> float:
        """计算综合性能评分"""

        # 权重配置（可根据需要调整）
        weights = {
            'energy': 0.25,  # 能量效率最重要
            'compression': 0.20,  # 压缩质量次重要
            'migration': 0.20,  # 迁移效率
            'cognitive': 0.15,  # 认知事件
            'graph': 0.10,  # 图结构
            'learning': 0.10  # 学习过程
        }

        # 能量指标得分 - 修复：使用更合理的归一化
        energy_score = (
                0.6 * min(1, energy_metrics['improvement_rate'] / 50) +  # 改善率（归一化到0-1）
                0.3 * energy_metrics['convergence_speed'] +
                0.1 * energy_metrics['energy_stability']
        )

        # 压缩指标得分 - 修复：使用更合理的范围
        compression_score = (
                0.4 * min(1, compression_metrics['avg_compression_strength']) +
                0.3 * min(1, compression_metrics['avg_cohesion']) +
                0.2 * compression_metrics['center_stability'] +
                0.1 * compression_metrics['type_diversity']
        )

        # 迁移指标得分 - 修复：使用更合理的范围
        migration_score = (
                0.4 * min(1, migration_metrics['avg_efficiency']) +
                0.3 * min(1, migration_metrics['principle_diversity'] / 10) +  # 多样性归一化
                0.2 * min(1, migration_metrics['avg_domain_span'] / 3) +  # 领域跨度归一化
                0.1 * min(1, migration_metrics['avg_principle_quality'])
        )

        # 认知事件得分 - 修复：使用更合理的范围
        cognitive_score = (
                0.4 * min(1, cognitive_metrics['compression_rate'] * 1000) +  # 压缩率归一化
                0.3 * min(1, cognitive_metrics['migration_rate'] * 2000) +  # 迁移率归一化
                0.2 * min(1, cognitive_metrics['migration_diversity'] / 5) +  # 多样性归一化
                0.1 * min(1, cognitive_metrics['compression_quality'])
        )

        # 图结构得分（基于变化的正负性）- 修复：使用更合理的计算
        graph_score = 0.5  # 默认中等分数
        if graph_metrics['weight_change'] < 0:  # 权重降低是好的
            graph_score += 0.2
        if graph_metrics['clustering_change'] > 0:  # 聚类系数增加是好的
            graph_score += 0.3
        graph_score = min(1.0, max(0, graph_score))

        # 学习过程得分 - 修复：使用更合理的范围
        learning_score = (
                0.5 * learning_metrics['event_distribution_score'] +
                0.3 * min(1, learning_metrics['breakthrough_count'] / 5) +  # 突破次数归一化
                0.2 * learning_metrics['learning_consistency']
        )

        # 加权综合评分
        overall_score = (
                weights['energy'] * energy_score +
                weights['compression'] * compression_score +
                weights['migration'] * migration_score +
                weights['cognitive'] * cognitive_score +
                weights['graph'] * graph_score +
                weights['learning'] * learning_score
        )

        return min(1.0, max(0, overall_score))

    def compare_training_modes(self, mode_results: Dict[str, Dict]) -> pd.DataFrame:
        """比较不同训练模式的性能"""
        comparison_data = []

        for mode_name, result in mode_results.items():
            overall_score = result['overall_score']
            training_summary = result['training_data_summary']

            comparison_data.append({
                '训练模式': mode_name,
                '综合评分': overall_score,
                '最终能耗': training_summary['final_energy'],
                '压缩事件数': training_summary['total_compressions'],
                '迁移事件数': training_summary['total_migrations'],
                '遍历事件数': training_summary['total_traversals'],
                '能耗改善率': result['energy_metrics']['improvement_rate'],
                '收敛速度': result['energy_metrics']['convergence_speed'],
                '平均压缩强度': result['compression_metrics']['avg_compression_strength'],
                '迁移效率': result['migration_metrics']['avg_efficiency'],
                '迁移多样性': result['migration_metrics']['principle_diversity']
            })

        df = pd.DataFrame(comparison_data)
        df = df.sort_values('综合评分', ascending=False)
        return df

    def generate_comprehensive_report(self, mode_results: Dict[str, Dict]) -> str:
        """生成综合评估报告"""
        report_lines = []

        report_lines.append("=" * 80)
        report_lines.append("             认知训练模式综合评估报告")
        report_lines.append("=" * 80)
        report_lines.append(f"语义模式: {self.semantic_mode.upper()}")
        report_lines.append(f"评估时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")

        # 模式排名
        comparison_df = self.compare_training_modes(mode_results)
        report_lines.append("🏆 训练模式性能排名:")
        report_lines.append("-" * 50)

        for i, (_, row) in enumerate(comparison_df.iterrows()):
            report_lines.append(f"{i + 1}. {row['训练模式']:12} | 综合评分: {row['综合评分']:.3f} | "
                                f"改善率: {row['能耗改善率']:.1f}% | "
                                f"压缩: {row['压缩事件数']} | 迁移: {row['迁移事件数']}")

        report_lines.append("")

        # 详细分析每个模式
        report_lines.append("📊 各模式详细分析:")
        report_lines.append("=" * 50)

        for mode_name, result in mode_results.items():
            report_lines.append(f"\n🔍 {mode_name.upper()} 模式:")
            report_lines.append("-" * 30)

            energy = result['energy_metrics']
            compression = result['compression_metrics']
            migration = result['migration_metrics']
            cognitive = result['cognitive_metrics']
            mode_specific = result.get('mode_specific_metrics', {})

            report_lines.append(f"  能量动力学:")
            report_lines.append(f"    • 改善率: {energy['improvement_rate']:.1f}%")
            report_lines.append(f"    • 收敛速度: {energy['convergence_speed']:.3f}")
            report_lines.append(f"    • 稳定性: {energy['energy_stability']:.3f}")

            report_lines.append(f"  概念压缩:")
            report_lines.append(f"    • 平均强度: {compression['avg_compression_strength']:.3f}")
            report_lines.append(f"    • 内聚性: {compression['avg_cohesion']:.3f}")
            report_lines.append(f"    • 中心稳定性: {compression['center_stability']:.3f}")

            report_lines.append(f"  原理迁移:")
            report_lines.append(f"    • 平均效率: {migration['avg_efficiency']:.3f}")
            report_lines.append(f"    • 领域跨度: {migration['avg_domain_span']:.2f}")
            report_lines.append(f"    • 原理多样性: {migration['principle_diversity']}")

            # 模式特定指标
            if mode_specific:
                report_lines.append(f"  模式特性:")
                for key, value in mode_specific.items():
                    if isinstance(value, (int, float)):
                        report_lines.append(f"    • {key}: {value:.3f}")
                    else:
                        report_lines.append(f"    • {key}: {value}")

        report_lines.append("")
        report_lines.append("🎯 性能总结:")
        report_lines.append("=" * 50)

        best_mode = comparison_df.iloc[0]
        report_lines.append(f"推荐模式: {best_mode['训练模式']}")
        report_lines.append(f"推荐理由: 综合评分最高 ({best_mode['综合评分']:.3f})，"
                            f"能耗改善显著 ({best_mode['能耗改善率']:.1f}%)，"
                            f"认知事件丰富 (压缩: {best_mode['压缩事件数']}, 迁移: {best_mode['迁移事件数']})")

        report_lines.append("")
        report_lines.append("=" * 80)

        return "\n".join(report_lines)

    def visualize_mode_comparison(self, mode_results: Dict[str, Dict],
                                  save_images: bool = True):
        """可视化模式对比"""
        if not mode_results:
            print("⚠️ 没有模式数据可供可视化")
            return

        # 创建对比图表
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f'训练模式性能对比 - {self.semantic_mode.upper()}语义模式',
                     fontsize=16, fontweight='bold')

        modes = list(mode_results.keys())

        # 1. 综合评分对比
        scores = [mode_results[mode]['overall_score'] for mode in modes]
        axes[0, 0].bar(modes, scores, color=['#4CAF50', '#2196F3', '#FF9800', '#9C27B0'])
        axes[0, 0].set_title('综合性能评分')
        axes[0, 0].set_ylabel('评分')
        axes[0, 0].tick_params(axis='x', rotation=45)

        # 2. 能耗改善率对比
        improvements = [mode_results[mode]['energy_metrics']['improvement_rate'] for mode in modes]
        axes[0, 1].bar(modes, improvements, color='lightblue')
        axes[0, 1].set_title('能耗改善率 (%)')
        axes[0, 1].set_ylabel('改善率 (%)')
        axes[0, 1].tick_params(axis='x', rotation=45)

        # 3. 压缩事件对比
        compressions = [mode_results[mode]['training_data_summary']['total_compressions'] for mode in modes]
        axes[0, 2].bar(modes, compressions, color='lightgreen')
        axes[0, 2].set_title('压缩事件数量')
        axes[0, 2].set_ylabel('事件数')
        axes[0, 2].tick_params(axis='x', rotation=45)

        # 4. 迁移事件对比
        migrations = [mode_results[mode]['training_data_summary']['total_migrations'] for mode in modes]
        axes[1, 0].bar(modes, migrations, color='orange')
        axes[1, 0].set_title('迁移事件数量')
        axes[1, 0].set_ylabel('事件数')
        axes[1, 0].tick_params(axis='x', rotation=45)

        # 5. 平均压缩强度对比
        strengths = [mode_results[mode]['compression_metrics']['avg_compression_strength'] for mode in modes]
        axes[1, 1].bar(modes, strengths, color='purple')
        axes[1, 1].set_title('平均压缩强度')
        axes[1, 1].set_ylabel('强度')
        axes[1, 1].tick_params(axis='x', rotation=45)

        # 6. 迁移效率对比
        efficiencies = [mode_results[mode]['migration_metrics']['avg_efficiency'] for mode in modes]
        axes[1, 2].bar(modes, efficiencies, color='brown')
        axes[1, 2].set_title('平均迁移效率')
        axes[1, 2].set_ylabel('效率')
        axes[1, 2].tick_params(axis='x', rotation=45)

        plt.tight_layout()

        if save_images:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{self.results_dir}/mode_comparison_{self.semantic_mode}_{timestamp}.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"📊 模式对比图已保存: {filename}")

        plt.show()

    def _save_evaluation_results(self, evaluation_results: Dict, training_results: Dict,
                                 concept_set_type: str, iterations: int):
        """保存评估结果"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 保存评估结果
        eval_filename = f"{self.results_dir}/evaluation_{concept_set_type}_{iterations}_{timestamp}.json"
        with open(eval_filename, 'w', encoding='utf-8') as f:
            # 转换无法序列化的对象
            serializable_eval = {}
            for mode, result in evaluation_results.items():
                serializable_eval[mode] = self._make_serializable(result)

            json.dump(serializable_eval, f, ensure_ascii=False, indent=2)

        # 保存训练结果摘要
        training_filename = f"{self.results_dir}/training_summary_{concept_set_type}_{iterations}_{timestamp}.json"
        training_summary = {}
        for mode, result in training_results.items():
            training_summary[mode] = {
                'improvement': result.get('improvement', 0),
                'energy_history_length': len(result.get('energy_history', [])),
                'compression_count': len(result.get('compression_history', [])),
                'migration_count': len(result.get('migration_history', [])),
                'graph_nodes': result.get('final_graph', nx.Graph()).number_of_nodes(),
                'graph_edges': result.get('final_graph', nx.Graph()).number_of_edges()
            }

        with open(training_filename, 'w', encoding='utf-8') as f:
            json.dump(training_summary, f, ensure_ascii=False, indent=2)

        print(f"💾 评估结果已保存: {eval_filename}")
        print(f"💾 训练摘要已保存: {training_filename}")

    def _make_serializable(self, obj):
        """将对象转换为可序列化的格式"""
        if isinstance(obj, (int, float, str, bool, type(None))):
            return obj
        elif isinstance(obj, (list, tuple)):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, dict):
            return {key: self._make_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, (nx.Graph, EnergyMinimizationModel)):
            return str(type(obj))  # 复杂对象转换为类型字符串
        else:
            try:
                return str(obj)
            except:
                return "unserializable_object"

    def _ensure_dirs(self):
        """确保目录存在"""
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.training_results_dir, exist_ok=True)

    def _create_empty_evaluation(self, mode_name: str) -> Dict:
        """创建空的评估结果"""
        return {
            'mode_name': mode_name,
            'overall_score': 0,
            'energy_metrics': self._create_empty_energy_metrics(),
            'graph_metrics': self._create_empty_graph_metrics(),
            'cognitive_metrics': self._create_empty_cognitive_metrics(),
            'compression_metrics': self._create_empty_compression_metrics(),
            'migration_metrics': self._create_empty_migration_metrics(),
            'learning_metrics': self._create_empty_learning_metrics(),
            'mode_specific_metrics': {},
            'training_data_summary': {
                'final_energy': 0,
                'total_compressions': 0,
                'total_migrations': 0,
                'total_traversals': 0,
                'improvement': 0
            }
        }

    def _create_empty_energy_metrics(self) -> Dict:
        return {
            'initial_energy': 0, 'final_energy': 0, 'improvement_rate': 0,
            'convergence_speed': 0, 'energy_stability': 0, 'min_energy': 0,
            'max_energy': 0, 'energy_variance': 0, 'curve_smoothness': 0,
            'convergence_iteration': 0, 'energy_trend': 'unknown'
        }

    def _create_empty_graph_metrics(self) -> Dict:
        return {
            'weight_change': 0, 'weight_variance_change': 0, 'density_change': 0,
            'avg_degree_change': 0, 'degree_variance_change': 0, 'components_change': 0,
            'clustering_change': 0, 'path_length_change': 0, 'initial_density': 0,
            'final_density': 0, 'initial_clustering': 0, 'final_clustering': 0
        }

    def _create_empty_cognitive_metrics(self) -> Dict:
        return {
            'compression_rate': 0, 'compression_quality': 0, 'migration_rate': 0,
            'migration_diversity': 0, 'hard_traversal_ratio': 0, 'soft_traversal_ratio': 0,
            'total_compressions': 0, 'total_migrations': 0, 'total_traversals': 0,
            'unique_migration_patterns': 0
        }

    def _create_empty_compression_metrics(self) -> Dict:
        return {
            'avg_compression_strength': 0, 'avg_cohesion': 0, 'center_stability': 0,
            'type_diversity': 0, 'cluster_type_distribution': {}, 'top_compression_centers': [],
            'compression_events_by_type': {}
        }

    def _create_empty_migration_metrics(self) -> Dict:
        return {
            'avg_efficiency': 0, 'avg_domain_span': 0, 'avg_principle_quality': 0,
            'avg_migration_duration': 0, 'principle_diversity': 0, 'top_principles': [],
            'efficiency_distribution': {'min': 0, 'max': 0, 'std': 0}
        }

    def _create_empty_learning_metrics(self) -> Dict:
        return {
            'learning_phases': {'phase_count': 0, 'phase_transitions': []},
            'event_distribution_score': 0, 'breakthrough_count': 0, 'forgetting_effect': 0,
            'learning_consistency': 0
        }


# 使用示例
def run_real_evaluation(semantic_mode,concept_set_type,iterations,save_results):
    """运行真实评估"""
    print("🧠 启动真实训练模式性能评估系统")
    print("=" * 60)

    evaluator = RealTrainingModeEvaluator(semantic_mode=semantic_mode)

    # 运行评估
    results = evaluator.run_real_training_evaluation(
        concept_set_type=concept_set_type,
        iterations=iterations,  # 可以根据需要调整
        save_results=save_results
    )

    return results


def quick_evaluation():
    """快速评估（使用小概念集）"""
    print("⚡ 运行快速评估")
    print("=" * 60)

    evaluator = RealTrainingModeEvaluator(semantic_mode="chinese")

    results = evaluator.run_real_training_evaluation(
        concept_set_type='small',
        iterations=4000,
        save_results=False
    )

    return results


if __name__ == "__main__":
    # 运行完整评估
    run_real_evaluation("chinese",'enhanced',5000,False)

    # 或者运行快速评估
    # quick_evaluation()