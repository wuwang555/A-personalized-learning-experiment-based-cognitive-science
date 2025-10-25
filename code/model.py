import torch
import torch.nn as nn
import networkx as nx
import numpy as np
from typing import Dict, List, Tuple
import random
import math


class EnergyMinimizationModel:
    def __init__(self, alpha=0.5, beta=0.3, gamma=0.2, T=1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.cognitive_temperature = T

        # 学习参数
        self.learning_rate = 0.10
        self.forgetting_rate = 0.002

        # 记录系统
        self.activation_history = {}
        self.traversal_history = []
        self.compression_detection_times = {}
        self.migration_history = []
        self.iteration_count = 0

        # 增强检测参数
        self.compression_thresholds = {
            'min_cluster_size': 2,
            'cohesion_threshold': 0.4,
            'energy_sync_threshold': 0.6,
            'domain_coherence_threshold': 0.7
        }

    def forward(self, graph: nx.Graph, learning_phase: bool = True) -> Tuple[float, List, List]:
        """
        增强前向传播 - 同时返回压缩和迁移事件
        """
        self.iteration_count += 1

        # 1. 选择认知操作
        operation = self._select_cognitive_operation()

        # 2. 执行操作
        if operation == "hard_traversal":
            self._hard_traversal(graph)
        elif operation == "soft_traversal":
            self._soft_traversal(graph)
        elif operation == "compression":
            self._conceptual_compression(graph)

        # 3. 应用遗忘机制
        if learning_phase:
            self._apply_forgetting(graph)

        # 4. 检测认知现象
        compression_events = self._detect_compression_enhanced(graph)
        migration_events = self._detect_principle_migration(graph)

        # 5. 计算当前能量
        current_energy = self._calculate_network_energy(graph)

        return current_energy, compression_events, migration_events

    def _detect_compression_enhanced(self, graph: nx.Graph) -> List[Dict]:
        """增强的概念压缩检测"""
        compression_events = []

        if self.iteration_count < 500 or random.random() > 0.4:
            return compression_events

        nodes = list(graph.nodes())
        random.shuffle(nodes)

        for node in nodes[:10]:  # 每次检测10个节点
            neighbors = list(graph.neighbors(node))
            if len(neighbors) < self.compression_thresholds['min_cluster_size']:
                continue

            # 计算多个指标
            cohesion = self._compute_cluster_cohesion(node, neighbors, graph)
            energy_sync = self._compute_energy_synchronization(node, neighbors, graph)
            domain_coherence = self._compute_domain_coherence(node, neighbors, graph)

            # 综合评估
            compression_score = (
                    0.4 * cohesion +
                    0.3 * energy_sync +
                    0.3 * domain_coherence
            )

            if (compression_score > 0.5 and
                    cohesion > self.compression_thresholds['cohesion_threshold'] and
                    not self._is_recent_compression(node)):

                # 选择最佳邻居组合
                best_neighbors = self._select_compression_neighbors(node, neighbors, graph)

                if len(best_neighbors) >= 2:
                    compression_events.append({
                        'center': node,
                        'related_nodes': best_neighbors,
                        'cohesion': cohesion,
                        'energy_sync': energy_sync,
                        'domain_coherence': domain_coherence,
                        'compression_score': compression_score,
                        'iteration': self.iteration_count,
                        'cluster_type': self._classify_cluster_type(node, best_neighbors, graph)
                    })

                    self._record_compression_detection(node)

        return compression_events

    def _select_compression_neighbors(self, center: str, neighbors: List[str], graph: nx.Graph) -> List[str]:
        """选择最适合压缩的邻居"""
        candidate_scores = []

        for neighbor in neighbors:
            if graph.has_edge(center, neighbor):
                # 计算连接强度（能耗越低越强）
                energy = graph[center][neighbor]['weight']
                strength = 1.0 / (1.0 + energy)

                # 计算语义相关性
                similarity = graph[center][neighbor].get('similarity', 0.5)

                # 计算领域一致性
                center_domain = graph.nodes[center].get('domain', 'other')
                neighbor_domain = graph.nodes[neighbor].get('domain', 'other')
                domain_match = 1.0 if center_domain == neighbor_domain else 0.3

                # 综合得分
                score = 0.5 * strength + 0.3 * similarity + 0.2 * domain_match
                candidate_scores.append((neighbor, score))

        # 按得分排序并选择前几个
        candidate_scores.sort(key=lambda x: x[1], reverse=True)
        return [neighbor for neighbor, score in candidate_scores[:4]]  # 最多4个邻居

    def _compute_energy_synchronization(self, center: str, neighbors: List[str], graph: nx.Graph) -> float:
        """计算能量同步性"""
        if not neighbors:
            return 0.0

        center_energy = self._compute_node_energy(center, graph)
        neighbor_energies = [self._compute_node_energy(n, graph) for n in neighbors]

        if not neighbor_energies:
            return 0.0

        avg_neighbor_energy = np.mean(neighbor_energies)
        energy_diff = abs(center_energy - avg_neighbor_energy)

        # 能量差异越小，同步性越高
        return max(0.0, 1.0 - energy_diff / 2.0)

    def _compute_node_energy(self, node: str, graph: nx.Graph) -> float:
        """计算节点局部能量"""
        neighbors = list(graph.neighbors(node))
        if not neighbors:
            return 0.0

        energies = [graph[node][n]['weight'] for n in neighbors if graph.has_edge(node, n)]
        return np.mean(energies) if energies else 0.0

    def _compute_domain_coherence(self, center: str, neighbors: List[str], graph: nx.Graph) -> float:
        """计算领域一致性"""
        if not neighbors:
            return 0.0

        center_domain = graph.nodes[center].get('domain', 'other')
        same_domain_count = 0

        for neighbor in neighbors:
            neighbor_domain = graph.nodes[neighbor].get('domain', 'other')
            if neighbor_domain == center_domain:
                same_domain_count += 1

        return same_domain_count / len(neighbors)

    def _classify_cluster_type(self, center: str, neighbors: List[str], graph: nx.Graph) -> str:
        """分类集群类型"""
        domains = set()
        domains.add(graph.nodes[center].get('domain', 'other'))

        for neighbor in neighbors:
            domains.add(graph.nodes[neighbor].get('domain', 'other'))

        if len(domains) == 1:
            return "intra_domain"
        elif "principles" in domains:
            return "principle_centered"
        else:
            return "cross_domain"

    def _detect_principle_migration(self, graph: nx.Graph) -> List[Dict]:
        """检测第一性原理迁移"""
        migration_events = []

        if len(self.traversal_history) < 10:
            return migration_events

        # 分析最近的遍历路径
        recent_paths = []
        for traversal in self.traversal_history[-20:]:
            path = self._extract_traversal_path(traversal)
            if path and len(path) >= 3:  # 至少3个节点的路径
                recent_paths.append(path)

        for path in recent_paths:
            # 检查是否包含原理节点和跨领域
            principle_nodes = [node for node in path if self._is_principle_node(node, graph)]
            if principle_nodes and self._is_cross_domain_path(path, graph):
                efficiency = self._calculate_path_efficiency(path, graph)
                domain_span = self._calculate_domain_span(path, graph)

                if efficiency > 0.3 and domain_span >= 2:
                    migration_events.append({
                        'type': 'principle_migration',
                        'principle_node': principle_nodes[0],
                        'path': path,
                        'efficiency': efficiency,
                        'domain_span': domain_span,
                        'iteration': self.iteration_count
                    })

        return migration_events

    def _is_principle_node(self, node: str, graph: nx.Graph) -> bool:
        """判断是否是原理性节点"""
        principle_domains = ['principles', 'math', 'physics']  # 原理性强的领域
        node_domain = graph.nodes[node].get('domain', 'other')

        # 检查节点名称中的原理关键词
        principle_keywords = ['优化', '变换', '抽象', '模式', '递归', '迭代', '对称', '归纳']
        name_principle = any(keyword in node for keyword in principle_keywords)

        # 检查元结构特征
        meta_features = graph.nodes[node].get('meta_features', {})
        principle_structures = ['方法', '系统', '抽象', '变换']
        meta_principle = any(meta_features.get(structure, 0) > 0.5 for structure in principle_structures)

        return (node_domain in principle_domains) or name_principle or meta_principle

    def _is_cross_domain_path(self, path: List[str], graph: nx.Graph) -> bool:
        """检查是否跨领域路径"""
        domains = set()
        for node in path:
            domain = graph.nodes[node].get('domain', 'other')
            domains.add(domain)
        return len(domains) > 1

    def _calculate_path_efficiency(self, path: List[str], graph: nx.Graph) -> float:
        """计算路径效率"""
        if len(path) < 2:
            return 0.0

        total_energy = 0.0
        valid_edges = 0

        for i in range(len(path) - 1):
            if graph.has_edge(path[i], path[i + 1]):
                total_energy += graph[path[i]][path[i + 1]]['weight']
                valid_edges += 1

        if valid_edges == 0:
            return 0.0

        avg_energy = total_energy / valid_edges
        # 效率 = 1 / (平均能耗 * 路径长度)
        return 1.0 / (avg_energy * len(path))

    def _calculate_domain_span(self, path: List[str], graph: nx.Graph) -> int:
        """计算领域跨度"""
        domains = set()
        for node in path:
            domain = graph.nodes[node].get('domain', 'other')
            domains.add(domain)
        return len(domains)

    def _extract_traversal_path(self, traversal) -> List[str]:
        """从遍历记录提取路径"""
        if isinstance(traversal, dict) and 'path' in traversal:
            return traversal['path']
        elif isinstance(traversal, (list, tuple)) and len(traversal) > 0:
            return traversal[0] if isinstance(traversal[0], list) else [traversal[0]]
        return None

    def _select_cognitive_operation(self) -> str:
        """调整操作选择概率 - 增加压缩操作机会"""
        # 根据迭代阶段调整策略
        if self.iteration_count < 2000:
            # 早期：更多探索
            probs = {"hard_traversal": 0.3, "soft_traversal": 0.5, "compression": 0.2}
        elif self.iteration_count < 6000:
            # 中期：平衡探索和利用
            probs = {"hard_traversal": 0.4, "soft_traversal": 0.4, "compression": 0.2}
        else:
            # 后期：更多利用和压缩
            probs = {"hard_traversal": 0.3, "soft_traversal": 0.3, "compression": 0.4}  # 增加压缩概率

        # 根据认知温度微调
        if self.cognitive_temperature > 1.5:
            probs["soft_traversal"] += 0.2
            probs["hard_traversal"] -= 0.2
        elif self.cognitive_temperature < 0.5:
            probs["hard_traversal"] += 0.2
            probs["soft_traversal"] -= 0.2

        # 归一化
        total = sum(probs.values())
        for key in probs:
            probs[key] /= total

        rand_val = random.random()
        cumulative = 0
        for op, prob in probs.items():
            cumulative += prob
            if rand_val <= cumulative:
                return op
        return "hard_traversal"

    def energy_function(self, sim: float, H: float, divergence: float) -> float:
        """认知能量函数 - 公式(6)的实现"""
        return (self.alpha * (1 - sim) +
                self.beta / (1 + H) +
                self.gamma * divergence)

    def forward(self, graph: nx.Graph, learning_phase: bool = True) -> Tuple[float, List]:
        """
        前向传播：执行一次认知演化

        Args:
            graph: 认知图
            learning_phase: 是否处于学习阶段

        Returns:
            updated_energy: 更新后的平均能量
            compression_events: 检测到的压缩事件
        """
        self.iteration_count += 1

        # 1. 选择认知操作
        operation = self._select_cognitive_operation()

        # 2. 执行操作并更新能量
        if operation == "hard_traversal":
            self._hard_traversal(graph)
        elif operation == "soft_traversal":
            self._soft_traversal(graph)
        elif operation == "compression":
            self._conceptual_compression(graph)

        # 3. 应用遗忘机制
        if learning_phase:
            self._apply_forgetting(graph)

        # 4. 检测概念压缩
        compression_events = self._detect_compression(graph)

        # 5. 计算当前能量
        current_energy = self._calculate_network_energy(graph)

        return current_energy, compression_events

    def _select_cognitive_operation(self) -> str:
        """基于认知温度选择操作类型"""
        rand_val = random.random()

        # 温度越高，探索性操作越多
        if self.cognitive_temperature > 1.5:
            probs = {"hard_traversal": 0.3, "soft_traversal": 0.5, "compression": 0.2}
        elif self.cognitive_temperature < 0.5:
            probs = {"hard_traversal": 0.6, "soft_traversal": 0.3, "compression": 0.1}
        else:
            probs = {"hard_traversal": 0.5, "soft_traversal": 0.4, "compression": 0.1}

        cumulative = 0
        for op, prob in probs.items():
            cumulative += prob
            if rand_val <= cumulative:
                return op
        return "hard_traversal"

    def _hard_traversal(self, graph: nx.Graph):
        """硬遍历 - 深度认知处理"""
        nodes = list(graph.nodes())
        if len(nodes) < 2:
            return

        start_node = random.choice(nodes)
        path = self._find_efficient_path(graph, start_node, max_length=3)

        if path and len(path) >= 2:
            self._record_traversal(graph, path, "hard")

    def _soft_traversal(self, graph: nx.Graph):
        """软遍历 - 广度认知探索"""
        nodes = list(graph.nodes())
        if len(nodes) < 2:
            return

        start_node = random.choice(nodes)
        path = self._find_exploratory_path(graph, start_node, max_length=2)

        if path and len(path) >= 2:
            self._record_traversal(graph, path, "soft")

    def _conceptual_compression(self, graph: nx.Graph):
        """概念压缩尝试"""
        if random.random() > 0.1:  # 10%概率尝试压缩
            return

        nodes = list(graph.nodes())
        if len(nodes) < 3:
            return

        center = random.choice(nodes)
        neighbors = list(graph.neighbors(center))

        if len(neighbors) >= 2:
            # 选择语义相似的邻居
            similar_neighbors = []
            for neighbor in neighbors:
                if graph.has_edge(center, neighbor):
                    sim = graph[center][neighbor].get('similarity', 0)
                    if sim > 0.3:
                        similar_neighbors.append(neighbor)

            if len(similar_neighbors) >= 2:
                self._apply_compression(graph, center, similar_neighbors)

    def _apply_compression(self, graph: nx.Graph, center: str, neighbors: List[str]):
        """应用概念压缩"""
        compression_strength = random.uniform(0.4, 0.7)

        for neighbor in neighbors:
            if graph.has_edge(center, neighbor):
                current_weight = graph[center][neighbor]['weight']
                new_weight = max(0.05, current_weight * compression_strength)
                graph[center][neighbor]['weight'] = new_weight

        print(f"概念压缩: {center} -> {neighbors}, 强度: {compression_strength:.2f}")

    def _apply_forgetting(self, graph: nx.Graph):
        """改进的遗忘机制 - 更真实的认知衰减"""
        import math  # 确保导入math

        current_time = self.iteration_count

        for u, v in graph.edges():
            last_activation = self.activation_history.get((u, v), 0)
            time_gap = current_time - last_activation

            if time_gap > 0:
                current_weight = graph[u][v]['weight']
                original_weight = graph[u][v].get('original_weight', 2.0)

                # 改进的遗忘函数：基于激活频率和时间的双重衰减
                base_forget_rate = self.forgetting_rate

                # 考虑激活频率：频繁激活的连接遗忘更慢
                activation_count = self.activation_history.get(f"{u}-{v}-count", 0)
                frequency_factor = 1.0 / (1.0 + activation_count * 0.1)

                # 时间衰减因子
                time_factor = 1 - math.exp(-time_gap / 300)  # 调整衰减速度

                # 综合遗忘因子
                forget_factor = base_forget_rate * time_factor * frequency_factor

                # 应用遗忘：向原始权重恢复，但有上限
                recovery_amount = (original_weight - current_weight) * forget_factor
                new_weight = current_weight + recovery_amount

                # 设置遗忘上限，避免无限增长
                max_recovery = original_weight * 0.8  # 最多恢复到原始值的80%
                new_weight = min(new_weight, max_recovery)

                graph[u][v]['weight'] = max(0.1, new_weight)

    def _record_traversal(self, graph: nx.Graph, path: List[str], traversal_type: str):
        """记录遍历并更新激活"""
        self.traversal_history.append({
            'path': path.copy(),
            'type': traversal_type,
            'iteration': self.iteration_count
        })

        # 更新激活时间并应用学习
        current_time = self.iteration_count
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            if graph.has_edge(u, v):
                # 更新激活时间
                self.activation_history[(u, v)] = current_time

                # 更新激活计数
                count_key = f"{u}-{v}-count"
                self.activation_history[count_key] = self.activation_history.get(count_key, 0) + 1

                # 学习效应：降低连接能耗
                current_weight = graph[u][v]['weight']
                learning_effect = self.learning_rate * (current_weight / 2.0)
                new_weight = max(0.05, current_weight * (1 - learning_effect))
                graph[u][v]['weight'] = new_weight

    def _find_efficient_path(self, graph: nx.Graph, start: str, max_length: int) -> List[str]:
        """寻找高效路径 - 硬遍历"""
        path = [start]
        current = start

        for _ in range(max_length - 1):
            neighbors = list(graph.neighbors(current))
            if not neighbors:
                break

            # 选择能耗最低的邻居
            neighbors.sort(key=lambda n: graph[current][n]['weight'])

            for neighbor in neighbors[:3]:  # 考虑前3个低能耗邻居
                if neighbor not in path:
                    path.append(neighbor)
                    current = neighbor
                    break
            else:
                break

        return path if len(path) >= 2 else []

    def _find_exploratory_path(self, graph: nx.Graph, start: str, max_length: int) -> List[str]:
        """寻找探索性路径 - 软遍历"""
        path = [start]
        current = start

        for _ in range(max_length - 1):
            neighbors = list(graph.neighbors(current))
            if not neighbors:
                break

            # 随机选择邻居进行探索
            random.shuffle(neighbors)

            for neighbor in neighbors:
                if neighbor not in path:
                    path.append(neighbor)
                    current = neighbor
                    break
            else:
                break

        return path if len(path) >= 2 else []

    def _detect_compression(self, graph: nx.Graph) -> List[Dict]:
        """调整压缩检测参数 - 增加检测频率"""
        compression_events = []

        # 降低检测门槛，增加检测频率
        if self.iteration_count < 500 or random.random() > 0.5:  # 降低概率门槛
            return compression_events

        nodes = list(graph.nodes())
        random.shuffle(nodes)

        detected_count = 0
        max_detections = 5  # 增加最大检测数量

        for node in nodes:
            if detected_count >= max_detections:
                break

            neighbors = list(graph.neighbors(node))
            if len(neighbors) < 2:  # 降低邻居数量要求
                continue

            # 计算内聚性
            cohesion = self._compute_cluster_cohesion(node, neighbors, graph)

            # 降低内聚性门槛
            if cohesion > 0.4 and not self._is_recent_compression(node):  # 降低内聚性要求
                # 选择最强的连接
                strong_neighbors = []
                for neighbor in neighbors:
                    if graph.has_edge(node, neighbor):
                        energy = graph[node][neighbor]['weight']
                        if energy < 1.5:  # 放宽强连接标准
                            strong_neighbors.append((neighbor, energy))

                # 按能耗排序
                strong_neighbors.sort(key=lambda x: x[1])
                top_neighbors = [n for n, e in strong_neighbors[:3]]  # 减少到3个

                if len(top_neighbors) >= 2:  # 只需要2个强连接
                    compression_events.append({
                        'center': node,
                        'related_nodes': top_neighbors,
                        'cohesion': cohesion,
                        'iteration': self.iteration_count
                    })

                    self._record_compression_detection(node)
                    detected_count += 1

        return compression_events


    def _is_recent_compression(self, node: str) -> bool:
        """减少压缩检测间隔"""
        current_time = self.iteration_count
        if node in self.compression_detection_times:
            last_detection = self.compression_detection_times[node]
            # 减少间隔到100-200次迭代
            min_interval = 100
            max_interval = 200
            interval = random.randint(min_interval, max_interval)
            return (current_time - last_detection) < interval
        return False
    def _record_compression_detection(self, node: str):
        """记录压缩检测时间"""
        self.compression_detection_times[node] = self.iteration_count

    def _get_strongest_connections(self, graph: nx.Graph, center: str, neighbors: List[str], count: int = 3) -> List[
        str]:
        """获取最强的连接（能耗最低的邻居）"""
        # 按连接强度排序（能耗越低越强）
        sorted_neighbors = sorted(neighbors, key=lambda n: graph[center][n]['weight'])
        return sorted_neighbors[:count]

    def _compute_cluster_cohesion(self, center: str, neighbors: List[str], graph: nx.Graph) -> float:
        """重新设计内聚性计算 - 基于实际连接强度"""
        if len(neighbors) < 2:
            return 0.0

        # 方法1：计算邻居间的实际连接比例
        possible_connections = len(neighbors) * (len(neighbors) - 1) / 2
        actual_connections = 0

        for i, n1 in enumerate(neighbors):
            for n2 in neighbors[i + 1:]:
                if graph.has_edge(n1, n2):
                    actual_connections += 1

        connection_ratio = actual_connections / possible_connections if possible_connections > 0 else 0

        # 方法2：计算平均连接强度（能耗越低强度越高）
        connection_strengths = []
        for n1 in neighbors:
            for n2 in neighbors:
                if n1 != n2 and graph.has_edge(n1, n2):
                    # 连接强度 = 1 / 能耗（能耗越低强度越高）
                    energy = graph[n1][n2]['weight']
                    strength = 1.0 / (1.0 + energy)  # 避免除零，归一化到0-1
                    connection_strengths.append(strength)

        avg_strength = np.mean(connection_strengths) if connection_strengths else 0

        # 综合内聚性 = 连接比例 × 平均强度
        cohesion = connection_ratio * avg_strength

        # 添加随机性避免所有值相同
        cohesion = min(1.0, cohesion + random.uniform(-0.1, 0.1))

        return cohesion

    def _calculate_network_energy(self, graph: nx.Graph) -> float:
        """计算网络平均认知能耗"""
        if graph.number_of_edges() == 0:
            return 0.0

        energies = [graph[u][v]['weight'] for u, v in graph.edges()]
        return np.mean(energies)