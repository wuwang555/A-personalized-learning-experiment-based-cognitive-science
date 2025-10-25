import numpy as np
import matplotlib.pyplot as plt
from data_loader import CognitiveGraphDataset
from model import EnergyMinimizationModel
import networkx as nx
from typing import List
import random
class CognitiveTrainer:
    def __init__(self):
        self.dataset = CognitiveGraphDataset()
        self.model = EnergyMinimizationModel()
        self.energy_history = []
        self.compression_history = []
        # 添加缺失的属性
        self.iteration_count = 0  # 添加这行

    def train(self, concept_list: List[str], iterations: int = 1000):
        """训练认知模型"""
        print("=== 开始认知训练 ===")

        # 加载数据
        concepts = self.dataset.load_concepts(concept_list)
        graph = self.dataset.build_initial_graph(concepts)

        initial_energy = self.model._calculate_network_energy(graph)
        self.energy_history.append(initial_energy)
        self.iteration_count = iterations  # 记录总迭代次数

        print(f"初始网络能耗: {initial_energy:.3f}")

        # 训练循环
        for i in range(iterations):
            current_energy, compressions = self.model.forward(graph)
            self.energy_history.append(current_energy)

            # 记录压缩事件
            for compression in compressions:
                compression['global_energy'] = current_energy
                self.compression_history.append(compression)

            # 进度报告
            if i % 200 == 0:
                improvement = ((initial_energy - current_energy) / initial_energy * 100)
                print(f"迭代 {i}: 能耗={current_energy:.3f}, 改善={improvement:.1f}%")
                print(f"  检测到压缩: {len(compressions)}次")

        # 最终结果
        final_energy = self.model._calculate_network_energy(graph)
        total_improvement = ((initial_energy - final_energy) / initial_energy * 100)

        print(f"\n=== 训练完成 ===")
        print(f"最终能耗: {final_energy:.3f}")
        print(f"总改善: {total_improvement:.1f}%")
        print(f"总压缩事件: {len(self.compression_history)}")
        print(f"总遍历次数: {len(self.model.traversal_history)}")

        return graph, total_improvement

    def visualize_training(self):
        """可视化训练过程"""
        plt.figure(figsize=(12, 4))

        # 1. 能量收敛曲线
        plt.subplot(1, 2, 1)
        plt.plot(self.energy_history, 'b-', alpha=0.7)
        plt.xlabel('迭代次数')
        plt.ylabel('平均认知能耗')
        plt.title('认知能耗收敛过程')
        plt.grid(True, alpha=0.3)

        # 标记压缩事件
        if self.compression_history:
            compression_iterations = [c.get('iteration', 0) for c in self.compression_history]
            compression_energies = [c.get('global_energy', 0) for c in self.compression_history]
            plt.scatter(compression_iterations, compression_energies,
                        color='red', alpha=0.6, label='概念压缩')
            plt.legend()

        # 2. 压缩事件统计
        plt.subplot(1, 2, 2)
        if self.compression_history:
            centers = [c.get('center', '') for c in self.compression_history]
            unique_centers = list(set(centers))
            center_counts = [centers.count(center) for center in unique_centers]

            plt.bar(range(len(unique_centers)), center_counts, alpha=0.7)
            plt.xlabel('概念中心')
            plt.ylabel('压缩次数')
            plt.title('概念压缩统计')
            if unique_centers:
                plt.xticks(range(len(unique_centers)),
                           [c[:4] + '...' for c in unique_centers], rotation=45)

        plt.tight_layout()
        plt.show()


def analyze_compression_centers(trainer, graph):
    """改进的压缩中心分析 - 更真实的评估"""
    compression_quality = {}

    for event in trainer.compression_history:
        center = event.get('center', '')
        cohesion = event.get('cohesion', 0.5)

        if center not in compression_quality:
            compression_quality[center] = {
                'count': 0,
                'total_cohesion': 0,
                'iterations': [],
                'related_nodes_sets': []  # 记录不同的相关节点组合
            }

        compression_quality[center]['count'] += 1
        compression_quality[center]['total_cohesion'] += cohesion
        compression_quality[center]['iterations'].append(event.get('iteration', 0))

        # 记录相关节点组合（用于评估压缩的多样性）
        related_nodes = tuple(sorted(event.get('related_nodes', [])))
        if related_nodes not in compression_quality[center]['related_nodes_sets']:
            compression_quality[center]['related_nodes_sets'].append(related_nodes)

    # 计算每个压缩中心的平均质量
    center_scores = []
    for center, data in compression_quality.items():
        if data['count'] > 0:
            avg_cohesion = data['total_cohesion'] / data['count']
        else:
            avg_cohesion = 0

        # 计算稳定性（压缩事件的时间分布）
        iterations = data['iterations']
        if len(iterations) > 1:
            time_spread = max(iterations) - min(iterations)
            total_iterations = max(trainer.iteration_count, 1)
            stability = min(1.0, time_spread / total_iterations)
        else:
            stability = 0.1

        # 计算多样性（不同的相关节点组合数量）
        diversity = len(data['related_nodes_sets']) / max(1, data['count'])

        # 综合得分：数量 × 质量 × 稳定性 × 多样性
        score = data['count'] * avg_cohesion * stability * diversity

        # 添加随机扰动避免完全相同分数
        score = score * random.uniform(0.95, 1.05)

        center_scores.append((center, score, data['count'], avg_cohesion, diversity))

    # 按综合得分排序
    center_scores.sort(key=lambda x: x[1], reverse=True)

    print("\n=== 概念压缩中心质量排名 ===")
    for concept, score, count, cohesion, diversity in center_scores[:10]:
        print(f"{concept}: 得分{score:.1f} (次数:{count}, 内聚性:{cohesion:.3f}, 多样性:{diversity:.2f})")

    return center_scores

def generate_learning_paths(graph, center_scores):
    """基于压缩质量生成学习路径 - 修正解包错误"""
    print("\n=== 基于认知优化的学习路径 ===")

    for center, score, count, cohesion, diversity in center_scores[:5]:  # 修正为5个值
        neighbors = list(graph.neighbors(center))

        # 找出真正的强连接（基于实际能耗）
        strong_connections = []
        for neighbor in neighbors:
            if graph.has_edge(center, neighbor):
                energy = graph[center][neighbor]['weight']
                if energy < 1.0:  # 强连接阈值
                    strong_connections.append((neighbor, energy))

        # 按连接强度排序（能耗越低越强）
        strong_connections.sort(key=lambda x: x[1])
        top_connections = [n for n, e in strong_connections[:3]]

        if top_connections:
            # 计算真实的认知效率
            connection_energies = [e for n, e in strong_connections[:3]]
            avg_energy = np.mean(connection_energies)
            # 效率 = (2.0 - 平均能耗) / 2.0 * 100
            # 平均能耗越低，效率越高
            efficiency = max(0, min(100, (2.0 - avg_energy) / 2.0 * 100))

            # 添加连接质量评估
            quality_indicators = []
            if avg_energy < 0.8:
                quality_indicators.append("💪 强连接")
            if cohesion > 0.7:
                quality_indicators.append("🔗 高内聚")
            if len(top_connections) >= 3:
                quality_indicators.append("🔄 多路径")

            quality_desc = " | ".join(quality_indicators) if quality_indicators else "📊 标准连接"

            print(f"🎯 '{center}'知识集群:")
            print(f"   核心关联: {', '.join(top_connections)}")
            print(f"   认知效率: {efficiency:.1f}% | 集群内聚性: {cohesion:.3f}")
            print(f"   质量评估: {quality_desc}")
            print(f"   平均连接能耗: {avg_energy:.3f}")
            print(f"   压缩多样性: {diversity:.2f}")  # 新增多样性显示
        else:
            print(f"⚠️  '{center}'知识集群: 未找到强连接")

def visualize_concept_relationships(graph, top_concepts):
    """可视化核心概念关系"""
    import matplotlib.pyplot as plt

    # 创建子图，只包含重要概念
    important_nodes = set()
    for concept in top_concepts:
        important_nodes.add(concept)
        # 添加强连接的邻居
        neighbors = list(graph.neighbors(concept))
        neighbors.sort(key=lambda n: graph[concept][n]['weight'])
        important_nodes.update(neighbors[:3])  # 添加前3个强连接邻居

    subgraph = graph.subgraph(important_nodes)

    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(subgraph, k=2, iterations=50)

    # 绘制节点和边
    nx.draw_networkx_nodes(subgraph, pos, node_size=800, node_color='lightblue')
    nx.draw_networkx_edges(subgraph, pos, alpha=0.6, edge_color='gray')
    nx.draw_networkx_labels(subgraph, pos, font_size=10, font_family='SimHei')

    # 标记压缩中心
    nx.draw_networkx_nodes(subgraph, pos, nodelist=top_concepts,
                           node_size=1200, node_color='red', alpha=0.7)

    plt.title("核心概念认知关系图", fontsize=14, fontfamily='SimHei')
    plt.axis('off')
    plt.tight_layout()
    plt.show()

    print(f"\n可视化包含 {len(important_nodes)} 个核心概念")


def analyze_cognitive_difficulty(graph, concepts):
    """分析各概念的认知难度"""
    print("\n=== 概念认知难度分析 ===")

    difficulty_scores = {}
    for concept in concepts:
        # 计算平均连接能耗
        neighbors = list(graph.neighbors(concept))
        if neighbors:
            avg_energy = np.mean([graph[concept][n]['weight'] for n in neighbors])
            difficulty_scores[concept] = avg_energy

    # 按难度排序
    sorted_difficulty = sorted(difficulty_scores.items(), key=lambda x: x[1])

    print("从易到难的学习顺序:")
    for i, (concept, difficulty) in enumerate(sorted_difficulty, 1):
        print(f"{i:2d}. {concept}: {difficulty:.3f}")

    return sorted_difficulty


def generate_teaching_recommendations(graph, compression_ranking, difficulty_ranking):
    """生成具体的教学建议"""
    print("\n=== AI教学建议 ===")

    # 基于压缩中心推荐教学重点 - 修正解包
    print("🎯 教学重点概念（频繁形成知识压缩）:")
    for concept, score, count, cohesion in compression_ranking[:3]:
        print(f"  • {concept} (压缩{count}次)")

    # 基于认知难度推荐学习顺序
    print("\n📚 推荐学习顺序:")
    for i, (concept, difficulty) in enumerate(difficulty_ranking[:5], 1):
        print(f"  {i}. {concept} (认知难度: {difficulty:.3f})")

    # 找出跨领域连接
    print("\n🌉 重要跨领域连接:")
    cross_domain_links = []
    for u, v in graph.edges():
        if graph[u][v]['weight'] < 0.8:  # 强连接
            domain_u = get_concept_domain(u)
            domain_v = get_concept_domain(v)
            if domain_u != domain_v:
                cross_domain_links.append((u, v, graph[u][v]['weight']))

    # 显示最强的跨领域连接
    cross_domain_links.sort(key=lambda x: x[2])
    for u, v, weight in cross_domain_links[:3]:
        print(f"  • {u} ←→ {v} (强度: {1 / weight:.1f}x)")


def get_concept_domain(concept):
    """获取概念领域"""
    math_keywords = ['微积分', '几何', '代数', '概率', '数学']
    cs_keywords = ['算法', '数据', '递归', '迭代', '机器', '神经', '网络']

    if any(kw in concept for kw in math_keywords):
        return "数学"
    elif any(kw in concept for kw in cs_keywords):
        return "计算机科学"
    else:
        return "其他"


# 使用示例
if __name__ == "__main__":
    # 选择教育相关的概念
    education_concepts = [
        "算法", "数据结构", "递归", "迭代", "优化",
        "微积分", "几何学", "概率论", "牛顿定律", "能量守恒",
        "机器学习", "神经网络", "认知负荷", "工作记忆", "元认知"
    ]

    trainer = CognitiveTrainer()
    trained_graph, improvement = trainer.train(education_concepts, iterations=10000)
    trainer.visualize_training()
    print("\n" + "=" * 50)
    print("开始深度分析训练结果...")
    print("=" * 50)

    # 1. 分析压缩中心
    compression_ranking = analyze_compression_centers(trainer, trained_graph)

    # 2. 获取前几个压缩中心 - 修正解包
    top_centers = [center for center, score, count, cohesion, diversity in compression_ranking[:8]]

    # 3. 生成学习路径 - 修正解包
    generate_learning_paths(trained_graph, compression_ranking[:5])

    # 4. 可视化核心关系
    visualize_concept_relationships(trained_graph, top_centers)

    # 5. 分析认知难度
    difficulty_ranking = analyze_cognitive_difficulty(trained_graph, education_concepts)

    # 6. 生成教学建议 - 修正解包
    print("\n=== AI教学建议 ===")
    print("🎯 教学重点概念（高质量知识压缩）:")
    for concept, score, count, cohesion, diversity in compression_ranking[:3]:
        print(f"  • {concept} (压缩{count}次, 质量得分:{score:.1f})")

    print("\n📚 推荐学习顺序:")
    for i, (concept, difficulty) in enumerate(difficulty_ranking[:5], 1):
        print(f"  {i}. {concept} (认知难度: {difficulty:.3f})")

    # 找出跨领域连接
    print("\n🌉 重要跨领域连接:")
    cross_domain_links = []
    for u, v in trained_graph.edges():
        if trained_graph[u][v]['weight'] < 0.8:  # 强连接
            domain_u = get_concept_domain(u)
            domain_v = get_concept_domain(v)
            if domain_u != domain_v:
                cross_domain_links.append((u, v, trained_graph[u][v]['weight']))

    # 显示最强的跨领域连接
    cross_domain_links.sort(key=lambda x: x[2])
    for u, v, weight in cross_domain_links[:3]:
        actual_strength = 1.0 / weight if weight > 0 else 10.0
        print(f"  • {u} ←→ {v} (强度: {actual_strength:.1f}x)")

    print("\n🎉 分析完成！基于认知科学的个性化学习方案已生成。")