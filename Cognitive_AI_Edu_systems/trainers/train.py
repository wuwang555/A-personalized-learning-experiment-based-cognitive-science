import numpy as np
import matplotlib.pyplot as plt
from core.data_loader import CognitiveGraphDataset
from core.model import EnergyMinimizationModel
from typing import List,Dict
import random
from utils.data_saver import CognitiveDataSaver

#全局变量存储
Globaliterations_1=10000#完整测试迭代次数
Globaliterations_2=10000#测试迭代次数
stay_migration_number=15#保留迁移例子个数（完整）
stay_compress_number=15#保留例子个数（完整）
stay_compress_number_test=5#保留迁移例子个数（测试）
class CognitiveTrainer:
    def __init__(self):
        self.dataset = CognitiveGraphDataset(semantic_mode='chinese')
        self.model = EnergyMinimizationModel()
        self.energy_history = []
        self.compression_history = []
        self.migration_history = []
        self.iteration_count = 0

    def load_concepts_with_chinese_semantics(self, concept_list: List[str]) -> Dict:
        """加载概念并增强中文语义特征"""
        concepts = self.dataset.load_concepts(concept_list)

        # 为每个概念添加中文语义特征
        for concept, data in concepts.items():
            if 'definition' in data:
                semantic_features = self.dataset._extract_chinese_semantic_features(
                    concept, data['definition']
                )
                data['chinese_semantic_features'] = semantic_features

        print(f"已增强 {len(concepts)} 个概念的中文语义特征")
        return concepts

    def train(self, concept_list: List[str], iterations: int = 1000):
        """训练认知模型 - 支持统计模式迁移"""
        print("=== 开始统计模式认知训练 ===")
        # 加载数据并增强中文语义特征
        concepts = self.load_concepts_with_chinese_semantics(concept_list)
        graph = self.dataset.build_initial_graph(concepts)

        initial_energy = self.model._calculate_network_energy(graph)
        self.energy_history.append(initial_energy)
        self.iteration_count = iterations

        print(f"初始网络能耗: {initial_energy:.3f}")
        print(f"网络结构: {graph.number_of_nodes()}节点, {graph.number_of_edges()}条边")

        # 训练循环
        for i in range(iterations):
            current_energy, compressions, migrations = self.model.forward(graph)
            self.energy_history.append(current_energy)

            # 记录压缩事件
            for compression in compressions:
                if isinstance(compression, dict) and 'center' in compression:
                    compression_record = compression.copy()
                    compression_record['iteration'] = i
                    compression_record['global_energy'] = current_energy
                    self.compression_history.append(compression_record)

            # 记录迁移事件 - 现在基于统计模式
            for migration in migrations:
                if isinstance(migration, dict) and 'principle_node' in migration:
                    migration_record = migration.copy()
                    migration_record['iteration'] = i
                    migration_record['global_energy'] = current_energy
                    self.migration_history.append(migration_record)

            # 进度报告
            if i % 500 == 0:
                improvement = ((initial_energy - current_energy) / initial_energy * 100)
                unique_migrations = len(set((m['principle_node'], m['from_node'], m['to_node'])
                                            for m in self.migration_history))
                print(f"迭代 {i}: 能耗={current_energy:.3f}, 改善={improvement:.1f}%")
                print(f"  压缩事件: {len(compressions)}, 迁移类型: {unique_migrations}")

        # 最终结果
        final_energy = self.model._calculate_network_energy(graph)
        total_improvement = ((initial_energy - final_energy) / initial_energy * 100)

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

        print(f"\n=== 训练完成 ===")
        print(f"最终能耗: {final_energy:.3f}")
        print(f"总改善: {total_improvement:.1f}%")
        print(f"总压缩事件: {len(self.compression_history)}")
        print(f"迁移类型数量: {len(migration_types)}")
        print(f"总遍历次数: {len(self.model.traversal_history)}")

        return graph, total_improvement, migration_types

    def visualize_training(self, migration_types: dict):
        """可视化训练过程 - 支持迁移类型统计"""
        plt.figure(figsize=(15, 5))

        # 1. 能量收敛曲线
        plt.subplot(1, 3, 1)
        plt.plot(self.energy_history, 'b-', alpha=0.7)
        plt.xlabel('迭代次数')
        plt.ylabel('平均认知能耗')
        plt.title('认知能耗收敛过程')
        plt.grid(True, alpha=0.3)

        # 标记压缩和迁移事件
        if self.compression_history:
            comp_iterations = [c.get('iteration', 0) for c in self.compression_history]
            comp_energies = [c.get('global_energy', 0) for c in self.compression_history]
            plt.scatter(comp_iterations, comp_energies,
                        color='red', alpha=0.4, label='概念压缩', s=20)

        if migration_types:
            # 使用迁移类型的首次检测时间
            mig_iterations = [m['first_detection'] for m in migration_types.values()]
            mig_energies = [self.energy_history[min(i, len(self.energy_history) - 1)]
                            for i in mig_iterations]
            plt.scatter(mig_iterations, mig_energies,
                        color='green', alpha=0.6, label='迁移类型', s=30)

        plt.legend()

        # 2. 压缩事件统计
        plt.subplot(1, 3, 2)
        if self.compression_history:
            cluster_types = [c.get('cluster_type', 'unknown') for c in self.compression_history]
            type_counts = {}
            for t in cluster_types:
                type_counts[t] = type_counts.get(t, 0) + 1

            plt.bar(type_counts.keys(), type_counts.values(), alpha=0.7, color=['red', 'blue', 'green'])
            plt.xlabel('集群类型')
            plt.ylabel('出现次数')
            plt.title('概念压缩类型分布')
            plt.xticks(rotation=45)

        # 3. 迁移类型频率
        plt.subplot(1, 3, 3)
        if migration_types:
            migration_counts = [m['count'] for m in migration_types.values()]
            principle_nodes = [m['principle_node'] for m in migration_types.values()]

            # 按出现次数排序
            sorted_indices = np.argsort(migration_counts)[-10:]  # 取前10个
            top_counts = [migration_counts[i] for i in sorted_indices]
            top_principles = [principle_nodes[i] for i in sorted_indices]

            plt.barh(range(len(top_counts)), top_counts, alpha=0.7, color='orange')
            plt.ylabel('迁移类型')
            plt.xlabel('出现次数')
            plt.title('迁移类型频率排名')
            plt.yticks(range(len(top_principles)), [p[:8] + '...' for p in top_principles])

        plt.tight_layout()
        plt.show()


def analyze_migration_patterns_statistical(trainer, migration_types: dict):
    """基于统计的迁移模式分析"""
    print("\n=== 原理迁移模式统计分析 ===")

    if not migration_types:
        print("未检测到原理迁移模式")
        return []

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

    print(f"检测到 {len(migration_list)} 种迁移模式")
    print("\n核心迁移模式排名:")

    principle_scores = []
    for i, migration in enumerate(migration_list[:stay_migration_number]):  # 显示前15个
        # 计算综合得分
        frequency_score = min(1.0, migration['count'] / 10)  # 频率得分
        efficiency_score = migration['avg_efficiency']
        span_score = migration['avg_domain_span'] / 3.0  # 归一化到0-1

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

        print(f"  {i + 1:2d}. {migration['principle_node']:8s} -> {migration['to_node']:12s}")
        print(
            f"       频次: {migration['count']:3d}次, 效率: {migration['avg_efficiency']:.3f}, 跨度: {migration['avg_domain_span']:.1f}领域")
        print(
            f"       路径: {' → '.join(migration['sample_path'][:4])}{'...' if len(migration['sample_path']) > 4 else ''}")
        print(f"       质量: {quality_desc}")

    return principle_scores


def analyze_compression_centers_optimized(trainer, graph):
    """优化的压缩中心分析"""
    compression_quality = {}

    for event in trainer.compression_history:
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
            total_iterations = max(trainer.iteration_count, 1)
            stability = min(1.0, time_spread / total_iterations * 2)
        else:
            stability = 0.2

        # 计算多样性
        diversity = len(data['related_nodes_sets']) / max(1, data['count'])
        type_diversity = len(data['cluster_types'])

        # 优化的综合得分计算
        base_score = data['count'] * avg_score * avg_strength
        quality_bonus = avg_cohesion * 2 + diversity * 1.5 + type_diversity * 1.2
        stability_factor = stability * 1.5

        score = base_score * (1 + quality_bonus) * stability_factor
        score = score * random.uniform(0.98, 1.02)

        center_scores.append((center, score, data['count'], avg_cohesion, diversity, type_diversity, avg_strength))

    # 按综合得分排序
    center_scores.sort(key=lambda x: x[1], reverse=True)

    print("\n=== 概念压缩中心质量排名 ===")
    for concept, score, count, cohesion, diversity, type_diversity, strength in center_scores[:stay_compress_number]:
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


def generate_enhanced_learning_paths_optimized(graph, compression_ranking, migration_ranking):
    """基于统计模式的优化学习路径生成"""
    print("\n=== 基于认知涌现的优化学习路径 ===")

    # 1. 高质量压缩中心
    print("\n🎯 核心知识集群（高质量压缩）:")
    for concept, score, count, cohesion, diversity, type_diversity, strength in compression_ranking[:10]:
        # 找出该概念的实际强连接
        strong_connections = []
        for neighbor in graph.neighbors(concept):
            if graph.has_edge(concept, neighbor):
                energy = graph[concept][neighbor]['weight']
                if energy < 1.0:
                    strong_connections.append((neighbor, energy))

        strong_connections.sort(key=lambda x: x[1])
        top_connections = [n for n, e in strong_connections[:8]]

        if top_connections:
            connection_energies = [e for n, e in strong_connections[:8]]
            avg_energy = np.mean(connection_energies)
            efficiency = max(0, min(100, (2.0 - avg_energy) / 2.0 * 100))

            # 质量评估
            quality_indicators = []
            if strength > 0.7:
                quality_indicators.append("💪 强压缩")
            if cohesion > 0.6:
                quality_indicators.append("🔗 高内聚")
            if len(top_connections) >= 3:
                quality_indicators.append("🔄 多路径")
            if diversity > 0.5:
                quality_indicators.append("🎯 多样化")

            quality_desc = " | ".join(quality_indicators) if quality_indicators else "📊 标准集群"

            print(f"  📚 '{concept}':")
            print(f"     关联概念: {', '.join(top_connections)}")
            print(f"     认知效率: {efficiency:.1f}% | 内聚性: {cohesion:.3f} | 压缩强度: {strength:.3f}")
            print(f"     质量评估: {quality_desc}")

    # 2. 重要原理迁移
    print("\n🌉 关键原理迁移桥梁:")
    if migration_ranking:
        for principle, score, freq, efficiency, domain_span, duration in migration_ranking[:5]:
            # 质量评估
            quality_indicators = []
            if efficiency > 0.6:
                quality_indicators.append("⚡ 高效率")
            if domain_span > 2.2:
                quality_indicators.append("🌍 宽跨度")
            if freq >= 5:
                quality_indicators.append("🔥 高频")
            if duration > 1000:
                quality_indicators.append("⏳ 持续")

            quality_desc = " | ".join(quality_indicators) if quality_indicators else "📊 标准迁移"

            print(f"  🔗 '{principle}'原理:")
            print(f"     迁移频次: {freq}次 | 效率: {efficiency:.3f} | 跨度: {domain_span:.1f}领域")
            print(f"     持续时间: {duration}次迭代")
            print(f"     质量评估: {quality_desc}")
    else:
        print("  📊 暂无高质量的迁移模式检测")

    # 3. 生成具体学习建议
    print("\n📚 个性化学习路径建议:")

    # 基于压缩中心的学习顺序
    if compression_ranking:
        core_concepts = [concept for concept, _, _, _, _, _, _ in compression_ranking[:5]]
        print(f"  1. 优先掌握核心概念: {', '.join(core_concepts)}")

        # 为每个核心概念推荐关联学习
        for concept in core_concepts[:stay_compress_number_test]:
            neighbors = list(graph.neighbors(concept))
            if neighbors:
                # 选择能耗最低的3个关联概念
                neighbors_with_energy = [(n, graph[concept][n]['weight']) for n in neighbors if
                                         graph.has_edge(concept, n)]
                neighbors_with_energy.sort(key=lambda x: x[1])
                recommended = [n for n, e in neighbors_with_energy[:stay_compress_number_test]]
                print(f"     围绕 '{concept}' 学习: {', '.join(recommended)}")

    # 基于迁移模式的跨领域学习
    if migration_ranking:
        top_migration = migration_ranking[0] if migration_ranking else None
        if top_migration:
            principle = top_migration[0]
            print(f"  2. 重点理解 '{principle}' 的跨领域应用")
            print(f"     该原理在多个领域间建立了高效连接")

    print(f"\n  3. 认知效率提示:")
    print(f"     • 当前网络平均能耗: {np.mean([graph[u][v]['weight'] for u, v in graph.edges()]):.3f}")
    print(f"     • 建议重点关注能耗低于0.8的强连接")
    print(f"     • 利用检测到的压缩中心进行集中学习")


def main(save=0):
    """主函数 - 使用统计模式"""
    education_concepts = [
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

    trainer = CognitiveTrainer()
    trained_graph, improvement, migration_types = trainer.train(education_concepts, iterations=Globaliterations_1)
    trainer.visualize_training(migration_types)
    print("\n" + "=" * 50)
    print("开始深度分析训练结果...")
    print("=" * 50)

    # 1. 分析压缩中心
    compression_ranking = analyze_compression_centers_optimized(trainer, trained_graph)

    # 2. 分析迁移模式（使用统计模式）
    migration_ranking = analyze_migration_patterns_statistical(trainer, migration_types)

    # 3. 生成优化学习路径
    generate_enhanced_learning_paths_optimized(trained_graph, compression_ranking, migration_ranking)
    if save==1:
    # 🆕 4. 保存综合数据
        print("\n" + "=" * 50)
        print("开始保存分析数据...")
        print("=" * 50)

        saver = CognitiveDataSaver()
        saver.save_comprehensive_results(
            trainer, trained_graph, education_concepts,
            compression_ranking, migration_ranking
        )

    print("\n🎉 统计模式分析完成！基于认知科学的个性化学习方案已生成。")


def test_statistical_migration():
    """测试统计迁移模式的修复效果"""
    # 使用小规模概念集测试
    test_concepts = [
        "算法", "递归", "优化", "抽象",  # 高质量原理节点
        "微积分", "几何学",
        "机器学习", "神经网络",
        "认知负荷", "元认知"
    ]

    trainer = CognitiveTrainer()
    trained_graph, improvement, migration_types = trainer.train(test_concepts, iterations=Globaliterations_2)

    print(f"\n=== 统计迁移模式测试结果 ===")
    print(f"总压缩事件: {len(trainer.compression_history)}")
    print(f"迁移类型数量: {len(migration_types)}")

    if migration_types:
        print("\n迁移类型示例:")
        for i, (key, data) in enumerate(list(migration_types.items())[:stay_compress_number_test]):
            avg_efficiency = data['total_efficiency'] / data['count']
            avg_domain_span = data['total_domain_span'] / data['count']
            print(f"  {i + 1}. {data['principle_node']} -> {data['to_node']}")
            print(f"     出现次数: {data['count']}, 平均效率: {avg_efficiency:.3f}")
            print(f"     平均跨度: {avg_domain_span:.1f}领域")
            print(f"     示例路径: {' → '.join(data['sample_path'])}")
    else:
        print("未检测到迁移模式")


def analyze_chinese_semantic_patterns(trainer, graph, concepts):
    """分析中文语义模式"""
    print("\n=== 中文语义模式分析 ===")

    # 分析概念的中文语义特征
    semantic_analysis = {}

    for concept, data in concepts.items():
        if 'chinese_semantic_features' in data:
            features = data['chinese_semantic_features']
            semantic_analysis[concept] = {
                '抽象层次': features.get('abstraction_level', 0),
                '语义关系密度': features.get('relation_density', 0),
                '认知匹配度': features.get('cognitive_match', 0),
                '教育相关性': features.get('education_relevance', 0)
            }

    # 按抽象层次排序
    sorted_by_abstraction = sorted(
        semantic_analysis.items(),
        key=lambda x: x[1]['抽象层次'],
        reverse=True
    )

    print("\n🎯 概念抽象层次排名:")
    for concept, features in sorted_by_abstraction[:10]:
        abstraction = features['抽象层次']
        level_desc = "高度抽象" if abstraction > 0.7 else "中等抽象" if abstraction > 0.4 else "具体概念"
        print(f"  {concept:12s}: {abstraction:.3f} ({level_desc})")

    # 分析语义关系模式
    high_relation_concepts = [
        concept for concept, features in semantic_analysis.items()
        if features['语义关系密度'] > 0.3
    ]

    if high_relation_concepts:
        print(f"\n🔗 高语义关系密度概念: {', '.join(high_relation_concepts[:5])}")

    return semantic_analysis


# 使用示例
if __name__ == "__main__":
    # 可以选择运行完整分析或测试
    choice = input("运行完整分析(1)或测试模式(2)? ")

    if choice == "2":
        test_statistical_migration()
    else:
        main()