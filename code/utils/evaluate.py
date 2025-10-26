import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from core.data_loader import CognitiveGraphDataset
from typing import Dict,List

class CognitiveEvaluator:
    def __init__(self):
        self.dataset = CognitiveGraphDataset()

    def evaluate_performance(self, graph: nx.Graph, initial_energy: float) -> Dict:
        """评估模型性能"""
        current_energy = self._calculate_network_energy(graph)

        # 1. 能耗降低百分比
        energy_improvement = ((initial_energy - current_energy) / initial_energy * 100)

        # 2. 概念压缩统计
        compression_centers = self._find_compression_centers(graph)

        # 3. 网络结构指标
        clustering_coef = nx.average_clustering(graph)
        avg_shortest_path = self._compute_avg_shortest_path(graph)

        return {
            'energy_improvement': energy_improvement,
            'final_energy': current_energy,
            'compression_centers_count': len(compression_centers),
            'compression_centers': compression_centers,
            'clustering_coefficient': clustering_coef,
            'avg_shortest_path': avg_shortest_path,
            'network_density': nx.density(graph)
        }

    def _find_compression_centers(self, graph: nx.Graph) -> List[str]:
        """识别概念压缩中心"""
        centers = []
        for node in graph.nodes():
            neighbors = list(graph.neighbors(node))
            if len(neighbors) >= 3:
                cohesion = self._compute_cluster_cohesion(node, neighbors, graph)
                if cohesion > 0.5:
                    centers.append(node)
        return centers

    def _compute_cluster_cohesion(self, center: str, neighbors: List[str], graph: nx.Graph) -> float:
        """计算集群内聚性"""
        if len(neighbors) < 2:
            return 0.0

        total_possible = len(neighbors) * (len(neighbors) - 1) / 2
        actual_connections = 0

        for i, n1 in enumerate(neighbors):
            for n2 in neighbors[i + 1:]:
                if graph.has_edge(n1, n2):
                    actual_connections += 1

        return actual_connections / total_possible if total_possible > 0 else 0.0

    def _calculate_network_energy(self, graph: nx.Graph) -> float:
        """计算网络平均能耗"""
        if graph.number_of_edges() == 0:
            return 0.0
        energies = [graph[u][v]['weight'] for u, v in graph.edges()]
        return np.mean(energies)

    def _compute_avg_shortest_path(self, graph: nx.Graph) -> float:
        """计算平均最短路径长度"""
        if not nx.is_connected(graph):
            # 对于不连通图，使用最大连通分量
            largest_cc = max(nx.connected_components(graph), key=len)
            subgraph = graph.subgraph(largest_cc)
            return nx.average_shortest_path_length(subgraph)
        return nx.average_shortest_path_length(graph)

    def visualize_cognitive_graph(self, graph: nx.Graph, title: str = "认知图"):
        """可视化认知图"""
        plt.figure(figsize=(12, 8))

        # 使用spring布局
        pos = nx.spring_layout(graph, k=3, iterations=50)

        # 节点颜色和大小
        node_colors = []
        node_sizes = []
        compression_centers = self._find_compression_centers(graph)

        for node in graph.nodes():
            if node in compression_centers:
                node_colors.append('red')
                node_sizes.append(1200)
            else:
                node_colors.append('lightblue')
                node_sizes.append(800)

        # 边颜色和宽度
        edge_colors = []
        edge_widths = []
        for u, v in graph.edges():
            energy = graph[u][v]['weight']
            edge_widths.append(max(0.5, 3 - energy * 1.5))  # 能耗越低，线条越粗

            if energy < 0.5:
                edge_colors.append('green')  # 强连接
            elif energy < 1.0:
                edge_colors.append('blue')  # 中等连接
            else:
                edge_colors.append('gray')  # 弱连接

        # 绘制
        nx.draw_networkx_nodes(graph, pos, node_size=node_sizes,
                               node_color=node_colors, alpha=0.9)
        nx.draw_networkx_edges(graph, pos, width=edge_widths,
                               alpha=0.6, edge_color=edge_colors)
        nx.draw_networkx_labels(graph, pos, font_size=8,
                                font_family='SimHei')

        plt.title(title, fontsize=16, fontfamily='SimHei')
        plt.axis('off')

        # 添加图例
        plt.figtext(0.02, 0.02,
                    f"红色: 概念压缩中心\n绿色: 强认知连接\n蓝色: 中等连接\n灰色: 弱连接",
                    fontsize=10, bbox=dict(boxstyle="round", facecolor='wheat', alpha=0.5))

        plt.tight_layout()
        plt.show()

        # 打印统计信息
        stats = self.evaluate_performance(graph, 0)  # 初始能量不重要这里
        print(f"\n=== 网络统计 ===")
        print(f"节点数: {graph.number_of_nodes()}")
        print(f"边数: {graph.number_of_edges()}")
        print(f"平均能耗: {stats['final_energy']:.3f}")
        print(f"概念压缩中心: {stats['compression_centers_count']}个")
        print(f"聚类系数: {stats['clustering_coefficient']:.3f}")
        print(f"网络密度: {stats['network_density']:.3f}")


# 使用示例
def demo_education_ai():
    """演示教育AI功能"""
    from trainers.train import CognitiveTrainer

    # 数学和计算机科学概念
    math_cs_concepts = [
        "算法", "数据结构", "递归", "迭代", "优化",
        "微积分", "几何学", "概率论", "线性代数", "离散数学",
        "机器学习", "神经网络", "数据库", "操作系统", "编译原理"
    ]

    # 训练模型
    trainer = CognitiveTrainer()
    trained_graph, improvement = trainer.train(math_cs_concepts, iterations=1000)

    # 评估结果
    evaluator = CognitiveEvaluator()
    performance = evaluator.evaluate_performance(trained_graph, trainer.energy_history[0])

    print(f"\n=== 教育AI性能评估 ===")
    print(f"能耗降低: {performance['energy_improvement']:.1f}%")
    print(f"发现的概念压缩中心: {performance['compression_centers']}")

    # 可视化最终认知图
    evaluator.visualize_cognitive_graph(trained_graph, "教育认知图谱")


if __name__ == "__main__":
    demo_education_ai()