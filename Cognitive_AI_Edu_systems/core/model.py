import networkx as nx
import numpy as np
from typing import Dict, List, Tuple
import random
import math


class EnergyMinimizationModel:
    def __init__(self, alpha=0.5, beta=0.3, gamma=0.2, T=1.0 , concept_count=50):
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
        self.migration_detection_times = {}  # 新增：迁移检测时间记录
        self.iteration_count = 0
# 标注：阈值是自设调参后的结果，已经跳过很多遍了，可能有更好的，可以试试深度学习等AI，用控制变量法或是其他的。
        # 原有的压缩检测参数 - 降低阈值促进更多压缩
        self.compression_thresholds = {
            'min_cluster_size': 2,
            'cohesion_threshold': 0.25,  # 从0.3降低到0.25
            'energy_sync_threshold': 0.35,  # 从0.4降低到0.35
            'domain_coherence_threshold': 0.4,  # 从0.5降低到0.4
            'compression_score_threshold': 0.35,  # 从0.4降低到0.35
            'detection_frequency': 0.6  # 从0.5提高到0.6
        }

        # 迁移检测参数 - 大幅降低阈值促进迁移发现
        self.migration_thresholds = {
            'min_path_length': 2,
            'max_path_length': 10,
            'efficiency_threshold': 0.05,  # 从0.15大幅降低到0.08
            'min_domain_span': 0.8,  # 从1.2降低到1.0
            'principle_node_quality_threshold': 0.10,  # 从0.25降低到0.15
            'migration_cooldown': 15,  # 从50大幅降低到20
            'min_migration_count': 1,  # 从2降低到1
            'max_migrations_per_iteration': 20  # 从5大幅增加到15
        }

        # 新增：迁移类型统计字典
        self.migration_types = {}

    def forward(self, graph: nx.Graph, learning_phase: bool = True) -> Tuple[float, List, List]:
        """修改后的前向传播 - 迁移改为统计模式"""
        self.iteration_count += 1

        # 1. 选择认知操作
        operation = self._select_cognitive_operation()

        # 2. 执行操作并记录主动压缩
        active_compressions = []
        if operation == "hard_traversal":
            self._hard_traversal(graph)
        elif operation == "soft_traversal":
            self._soft_traversal(graph)
        elif operation == "compression":
            compression_result = self._conceptual_compression(graph)
            if compression_result:
                active_compressions.append(compression_result)

        # 3. 应用遗忘机制
        if learning_phase:
            self._apply_forgetting(graph)

        # 4. 检测认知现象
        detected_compressions = self._detect_compression_enhanced(graph)
        migration_events = self._detect_principle_migration_statistical(graph)

        # 5. 合并所有压缩事件
        all_compressions = active_compressions + detected_compressions

        # 6. 计算当前能量
        current_energy = self._calculate_network_energy(graph)

        return current_energy, all_compressions, migration_events

    def _detect_principle_migration_statistical(self, graph: nx.Graph) -> List[Dict]:
        """保守优化：只添加路径去重缓存"""
        if len(self.traversal_history) < 5:
            return []

        # 检查冷却时间（原有逻辑）
        if self._is_in_migration_cooldown():
            return []

        recent_paths = []
        seen_paths = set()

        # 唯一优化：缓存路径提取结果
        if not hasattr(self, '_path_extraction_cache'):
            self._path_extraction_cache = {}

        for traversal in self.traversal_history[-10:]:
            # 缓存路径提取
            cache_key = str(id(traversal))
            if cache_key not in self._path_extraction_cache:
                self._path_extraction_cache[cache_key] = self._extract_traversal_path(traversal)

            path = self._path_extraction_cache[cache_key]

            if (path and
                    self.migration_thresholds['min_path_length'] <= len(path) <= self.migration_thresholds[
                        'max_path_length']):
                path_signature = tuple(path)
                if path_signature not in seen_paths:
                    recent_paths.append(path)
                    seen_paths.add(path_signature)

        migration_updates = []
        for path in recent_paths:
            # 保持原有逻辑完全不变
            principle_nodes = [node for node in path if self._is_high_quality_principle_node(node, graph)]

            if not principle_nodes:
                continue

            principle_node = principle_nodes[0]
            from_node = path[0]
            to_node = path[-1]

            # 创建迁移类型签名
            migration_signature = (principle_node, from_node, to_node)

            if not self._is_meaningful_cross_domain_path(path, graph):
                continue

            # 计算质量指标（原有逻辑）
            efficiency = self._calculate_realistic_efficiency(path, graph)
            domain_span = self._calculate_domain_span_enhanced(path, graph)
            principle_quality = self._calculate_principle_node_quality(principle_node, graph)

            # 质量检查（原有逻辑）
            if (efficiency < self.migration_thresholds['efficiency_threshold'] or
                    domain_span < self.migration_thresholds['min_domain_span'] or
                    principle_quality < self.migration_thresholds['principle_node_quality_threshold']):
                continue

            # 更新迁移类型统计（原有逻辑）
            if migration_signature not in self.migration_types:
                self.migration_types[migration_signature] = {
                    'principle_node': principle_node,
                    'from_node': from_node,
                    'to_node': to_node,
                    'count': 0,
                    'total_efficiency': 0.0,
                    'total_domain_span': 0.0,
                    'total_principle_quality': 0.0,
                    'first_detection': self.iteration_count,
                    'last_detection': self.iteration_count,
                    'sample_path': path
                }

            # 更新统计信息（原有逻辑）
            migration_data = self.migration_types[migration_signature]
            migration_data['count'] += 1
            migration_data['total_efficiency'] += efficiency
            migration_data['total_domain_span'] += domain_span
            migration_data['total_principle_quality'] += principle_quality
            migration_data['last_detection'] = self.iteration_count

            # 如果达到最小次数阈值，生成迁移事件（原有逻辑）
            if migration_data['count'] >= self.migration_thresholds['min_migration_count']:
                avg_efficiency = migration_data['total_efficiency'] / migration_data['count']
                avg_domain_span = migration_data['total_domain_span'] / migration_data['count']
                avg_principle_quality = migration_data['total_principle_quality'] / migration_data['count']

                migration_event = {
                    'principle_node': principle_node,
                    'from_node': from_node,
                    'to_node': to_node,
                    'path': migration_data['sample_path'],
                    'efficiency': avg_efficiency,
                    'domain_span': avg_domain_span,
                    'principle_quality': avg_principle_quality,
                    'count': migration_data['count'],
                    'first_detection': migration_data['first_detection'],
                    'last_detection': migration_data['last_detection'],
                    'iteration': self.iteration_count
                }
                migration_updates.append(migration_event)

        # 限制返回数量并设置冷却时间（原有逻辑）
        if migration_updates:
            self._record_migration_detection_time()
            migration_updates.sort(key=lambda x: x['count'], reverse=True)
            return migration_updates[:self.migration_thresholds['max_migrations_per_iteration']]

        return []

    def _is_in_migration_cooldown(self) -> bool:
        """检查是否在迁移检测冷却期内"""
        current_time = self.iteration_count
        if 'last_migration_detection' not in self.migration_detection_times:
            return False
        last_detection = self.migration_detection_times['last_migration_detection']
        return (current_time - last_detection) < self.migration_thresholds['migration_cooldown']

    def _record_migration_detection_time(self):
        """记录迁移检测时间"""
        self.migration_detection_times['last_migration_detection'] = self.iteration_count

# 标注：下面内容可以扩展
    def _is_high_quality_principle_node(self, node: str, graph: nx.Graph) -> bool:
        """严格的高质量原理节点判断"""
        # 核心原理关键词（精确匹配）
        core_principle_keywords = {
            '优化', '递归', '迭代', '抽象', '归纳', '建模', '反馈', '系统',
            '对称', '变换', '模式识别', '分析', '综合', '概括', '推理',
            '前', '后', '上', '下', '变', '化', '流', '分', '合', '交', '并'
        }

        # 1. 名称必须明确匹配核心原理词
        name_match = node in core_principle_keywords

        # 2. 领域检查
        node_domain = graph.nodes[node].get('domain', 'other')
        is_principles_domain = node_domain == 'principles'

        # 3. 网络结构特征
        centrality = self._calculate_node_centrality(node, graph)
        cross_domain_ratio = self._calculate_cross_domain_ratio(node, graph)

        # 综合判断条件
        return (name_match or is_principles_domain) and centrality > 0.3 and cross_domain_ratio > 0.3

    def _calculate_cross_domain_ratio(self, node: str, graph: nx.Graph) -> float:
        """计算跨领域连接比例"""
        node_domain = graph.nodes[node].get('domain', 'other')
        neighbors = list(graph.neighbors(node))

        if not neighbors:
            return 0.0

        cross_domain_count = 0
        for neighbor in neighbors:
            neighbor_domain = graph.nodes[neighbor].get('domain', 'other')
            if neighbor_domain != node_domain:
                cross_domain_count += 1

        return cross_domain_count / len(neighbors)

    def _calculate_realistic_efficiency(self, path: List[str], graph: nx.Graph) -> float:
        """更现实的效率计算"""
        if len(path) < 3:
            return 0.0

        total_energy = 0.0
        valid_edges = 0

        for i in range(len(path) - 1):
            if graph.has_edge(path[i], path[i + 1]):
                energy = graph[path[i]][path[i + 1]]['weight']
                total_energy += energy
                valid_edges += 1

        if valid_edges == 0:
            return 0.0

        avg_energy = total_energy / valid_edges

        # 基于网络当前状态的基准能耗
        baseline_energy = self._calculate_network_energy(graph)

        if baseline_energy <= 0:
            return 0.0

        # 效率 = (基准能耗 - 路径能耗) / 基准能耗
        normalized_efficiency = max(0, (baseline_energy - avg_energy) / baseline_energy)

        # 路径长度惩罚（越长效率越低）
        length_penalty = (len(path) - 3) * 0.08

        # 最终效率
        final_efficiency = max(0, normalized_efficiency - length_penalty)

        return min(0.85, final_efficiency)  # 设置上限

    def _calculate_domain_span_enhanced(self, path: List[str], graph: nx.Graph) -> float:
        """增强的领域跨度计算"""
        domains = []
        for node in path:
            domain = graph.nodes[node].get('domain', 'other')
            domains.append(domain)

        unique_domains = set(domains)
        base_span = len(unique_domains)

        # 计算领域分布的均匀性
        domain_counts = {}
        for domain in domains:
            domain_counts[domain] = domain_counts.get(domain, 0) + 1

        # 如果某个领域占比过高，降低跨度评分
        max_ratio = max(domain_counts.values()) / len(domains)
        diversity_penalty = 0.3 if max_ratio > 0.6 else 0.0

        # 计算领域变化的频率
        changes = 0
        for i in range(1, len(domains)):
            if domains[i] != domains[i - 1]:
                changes += 1

        change_ratio = changes / (len(domains) - 1)

        # 综合跨度评分
        enhanced_span = base_span + change_ratio * 0.5 - diversity_penalty
        return max(1.0, min(3.0, enhanced_span))

    # 其他方法保持不变...
    def _select_cognitive_operation(self) -> str:
        """基于认知温度选择操作类型"""
        rand_val = random.random()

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
        if random.random() > 0.1:
            return

        nodes = list(graph.nodes())
        if len(nodes) < 3:
            return

        center = random.choice(nodes)
        neighbors = list(graph.neighbors(center))

        if len(neighbors) >= 2:
            similar_neighbors = []
            for neighbor in neighbors:
                if graph.has_edge(center, neighbor):
                    sim = graph[center][neighbor].get('similarity', 0)
                    if sim > 0.3:
                        similar_neighbors.append(neighbor)

            if len(similar_neighbors) >= 2:
                self._apply_compression(graph, center, similar_neighbors)
                return {
                    'center': center,
                    'related_nodes': similar_neighbors,
                    'compression_strength': random.uniform(0.4, 0.7),
                    'iteration': self.iteration_count
                }
        return None

    def _apply_compression(self, graph: nx.Graph, center: str, neighbors: List[str]):
        """应用概念压缩"""
        compression_strength = random.uniform(0.4, 0.7)

        for neighbor in neighbors:
            if graph.has_edge(center, neighbor):
                current_weight = graph[center][neighbor]['weight']
                new_weight = max(0.05, current_weight * compression_strength)
                graph[center][neighbor]['weight'] = new_weight

    def _apply_forgetting(self, graph: nx.Graph):
        """改进的遗忘机制"""
        current_time = self.iteration_count

        for u, v in graph.edges():
            last_activation = self.activation_history.get((u, v), 0)
            time_gap = current_time - last_activation

            if time_gap > 0:
                current_weight = graph[u][v]['weight']
                original_weight = graph[u][v].get('original_weight', 2.0)

                base_forget_rate = self.forgetting_rate
                activation_count = self.activation_history.get(f"{u}-{v}-count", 0)
                frequency_factor = 1.0 / (1.0 + activation_count * 0.1)
                time_factor = 1 - math.exp(-time_gap / 300)
                forget_factor = base_forget_rate * time_factor * frequency_factor

                recovery_amount = (original_weight - current_weight) * forget_factor
                new_weight = current_weight + recovery_amount
                max_recovery = original_weight * 0.8
                new_weight = min(new_weight, max_recovery)

                graph[u][v]['weight'] = max(0.1, new_weight)

    def _record_traversal(self, graph: nx.Graph, path: List[str], traversal_type: str):
        """记录遍历并更新激活"""
        self.traversal_history.append({
            'path': path.copy(),
            'type': traversal_type,
            'iteration': self.iteration_count
        })

        current_time = self.iteration_count
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            if graph.has_edge(u, v):
                self.activation_history[(u, v)] = current_time
                count_key = f"{u}-{v}-count"
                self.activation_history[count_key] = self.activation_history.get(count_key, 0) + 1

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

            neighbors.sort(key=lambda n: graph[current][n]['weight'])

            for neighbor in neighbors[:3]:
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

            random.shuffle(neighbors)

            for neighbor in neighbors:
                if neighbor not in path:
                    path.append(neighbor)
                    current = neighbor
                    break
            else:
                break

        return path if len(path) >= 2 else []

    def _detect_compression_enhanced(self, graph: nx.Graph) -> List[Dict]:
        """保守优化：只添加缓存，不改变检测逻辑"""
        compression_events = []

        if self.iteration_count < 1000 or random.random() > 0.3:
            return compression_events

        nodes = list(graph.nodes())
        random.shuffle(nodes)

        detected_count = 0
        max_detections = 3

        # 唯一优化：缓存邻居列表
        if not hasattr(self, '_neighbor_cache'):
            self._neighbor_cache = {}

        for node in nodes[:8]:
            if detected_count >= max_detections:
                break

            # 缓存邻居查询
            if node not in self._neighbor_cache:
                self._neighbor_cache[node] = list(graph.neighbors(node))
            neighbors = self._neighbor_cache[node]

            if len(neighbors) < self.compression_thresholds['min_cluster_size']:
                continue

            # 保持原有计算逻辑完全不变
            cohesion = self._compute_cluster_cohesion(node, neighbors, graph)
            energy_sync = self._compute_energy_synchronization(node, neighbors, graph)
            domain_coherence = self._compute_domain_coherence(node, neighbors, graph)

            compression_score = (
                    0.5 * cohesion +
                    0.3 * energy_sync +
                    0.2 * domain_coherence
            )

            if (compression_score > self.compression_thresholds['compression_score_threshold'] and
                    cohesion > self.compression_thresholds['cohesion_threshold'] and
                    not self._is_recent_compression(node)):

                best_neighbors = self._select_compression_neighbors(node, neighbors, graph)

                if len(best_neighbors) >= 2:
                    compression_strength = self._calculate_compression_strength(node, best_neighbors, graph)

                    compression_events.append({
                        'center': node,
                        'related_nodes': best_neighbors,
                        'cohesion': cohesion,
                        'energy_sync': energy_sync,
                        'domain_coherence': domain_coherence,
                        'compression_score': compression_score,
                        'compression_strength': compression_strength,
                        'iteration': self.iteration_count,
                        'cluster_type': self._classify_cluster_type(node, best_neighbors, graph)
                    })

                    self._record_compression_detection(node)
                    detected_count += 1

        # 定期清理缓存
        if len(self._neighbor_cache) > 100:
            self._neighbor_cache.clear()

        return compression_events

    def _calculate_compression_strength(self, center: str, neighbors: List[str], graph: nx.Graph) -> float:
        """计算压缩强度"""
        if not neighbors:
            return 0.0

        connection_strengths = []
        for neighbor in neighbors:
            if graph.has_edge(center, neighbor):
                energy = graph[center][neighbor]['weight']
                strength = 1.0 / (1.0 + energy)
                connection_strengths.append(strength)

        avg_strength = np.mean(connection_strengths) if connection_strengths else 0.0

        neighbor_connections = 0
        possible_connections = len(neighbors) * (len(neighbors) - 1) / 2
        for i, n1 in enumerate(neighbors):
            for n2 in neighbors[i + 1:]:
                if graph.has_edge(n1, n2):
                    energy = graph[n1][n2]['weight']
                    strength = 1.0 / (1.0 + energy)
                    neighbor_connections += strength

        neighbor_strength = neighbor_connections / possible_connections if possible_connections > 0 else 0.0

        compression_strength = avg_strength * 0.7 + neighbor_strength * 0.3
        return max(0.0, min(1.0, compression_strength))

    def _select_compression_neighbors(self, center: str, neighbors: List[str], graph: nx.Graph) -> List[str]:
        """选择最适合压缩的邻居"""
        candidate_scores = []

        for neighbor in neighbors:
            if graph.has_edge(center, neighbor):
                energy = graph[center][neighbor]['weight']
                strength = 1.0 / (1.0 + energy)
                similarity = graph[center][neighbor].get('similarity', 0.5)
                center_domain = graph.nodes[center].get('domain', 'other')
                neighbor_domain = graph.nodes[neighbor].get('domain', 'other')
                domain_match = 1.0 if center_domain == neighbor_domain else 0.3

                score = 0.5 * strength + 0.3 * similarity + 0.2 * domain_match
                candidate_scores.append((neighbor, score))

        candidate_scores.sort(key=lambda x: x[1], reverse=True)
        return [neighbor for neighbor, score in candidate_scores[:4]]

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

    def _is_meaningful_cross_domain_path(self, path: List[str], graph: nx.Graph) -> bool:
        """检查是否有意义的跨领域路径"""
        domains = []
        for node in path:
            domain = graph.nodes[node].get('domain', 'other')
            domains.append(domain)

        unique_domains = set(domains)

        if len(unique_domains) < 2:
            return False

        domain_changes = 0
        for i in range(1, len(domains)):
            if domains[i] != domains[i - 1]:
                domain_changes += 1

        return domain_changes >= 1  # 降低要求，至少1次领域变化

    def _calculate_node_centrality(self, node: str, graph: nx.Graph) -> float:
        """计算节点中心性"""
        try:
            degree_centrality = nx.degree_centrality(graph)
            return degree_centrality.get(node, 0)
        except:
            return 0.5

    def _calculate_connection_strength(self, node: str, graph: nx.Graph) -> float:
        """计算连接强度"""
        neighbors = list(graph.neighbors(node))
        if not neighbors:
            return 0.0

        strengths = []
        for neighbor in neighbors:
            if graph.has_edge(node, neighbor):
                energy = graph[node][neighbor]['weight']
                strength = 1.0 / (1.0 + energy)
                strengths.append(strength)

        return np.mean(strengths) if strengths else 0.0

    def _calculate_principle_node_quality(self, principle_node: str, graph: nx.Graph) -> float:
        """计算原理节点质量"""
        centrality = self._calculate_node_centrality(principle_node, graph)
        connection_strength = self._calculate_connection_strength(principle_node, graph)

        cross_domain_connections = 0
        total_connections = 0
        node_domain = graph.nodes[principle_node].get('domain', 'other')

        for neighbor in graph.neighbors(principle_node):
            neighbor_domain = graph.nodes[neighbor].get('domain', 'other')
            if neighbor_domain != node_domain:
                cross_domain_connections += 1
            total_connections += 1

        cross_domain_ratio = cross_domain_connections / total_connections if total_connections > 0 else 0

        quality = (centrality * 0.4 +
                   connection_strength * 0.3 +
                   cross_domain_ratio * 0.3)

        return max(0.0, min(1.0, quality))

    def _extract_traversal_path(self, traversal) -> List[str]:
        """从遍历记录提取路径"""
        if isinstance(traversal, dict) and 'path' in traversal:
            return traversal['path']
        elif isinstance(traversal, (list, tuple)) and len(traversal) > 0:
            if isinstance(traversal[0], list):
                return traversal[0]
            else:
                return [traversal[0]] if isinstance(traversal[0], str) else []
        return None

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

        connection_ratio = actual_connections / total_possible if total_possible > 0 else 0

        connection_strengths = []
        for n1 in neighbors:
            for n2 in neighbors:
                if n1 != n2 and graph.has_edge(n1, n2):
                    energy = graph[n1][n2]['weight']
                    strength = 1.0 / (1.0 + energy)
                    connection_strengths.append(strength)

        avg_strength = np.mean(connection_strengths) if connection_strengths else 0

        cohesion = connection_ratio * avg_strength
        cohesion = min(1.0, cohesion + random.uniform(-0.1, 0.1))

        return cohesion

    def _is_recent_compression(self, node: str) -> bool:
        """检查是否近期压缩"""
        current_time = self.iteration_count
        if node in self.compression_detection_times:
            last_detection = self.compression_detection_times[node]
            min_interval = 100
            max_interval = 200
            interval = random.randint(min_interval, max_interval)
            return (current_time - last_detection) < interval
        return False

    def _record_compression_detection(self, node: str):
        """记录压缩检测时间"""
        self.compression_detection_times[node] = self.iteration_count

    def _calculate_network_energy(self, graph: nx.Graph) -> float:
        """计算网络平均认知能耗"""
        if graph.number_of_edges() == 0:
            return 0.0

        energies = [graph[u][v]['weight'] for u, v in graph.edges()]
        return np.mean(energies)

    # def _calculate_enhanced_similarity(self, concept1_data: Dict, concept2_data: Dict) -> float:
    #     """增强的相似度计算 - 结合多种方法"""
    #     # 1. 基础相似度计算
    #     keyword_sim = self._calculate_keyword_similarity(concept1_data, concept2_data)
    #     meta_sim = self._calculate_meta_similarity(concept1_data, concept2_data)
    #     domain_sim = self._calculate_domain_similarity(concept1_data, concept2_data)
    #     semantic_depth_sim = self._calculate_semantic_depth_similarity(concept1_data, concept2_data)
    #
    #     # 使用配置的权重组合
    #     weights = self.similarity_config['enhanced_weights']
    #     combined_sim = (keyword_sim * weights['keyword_similarity'] +
    #                     meta_sim * weights['meta_structure_similarity'] +
    #                     domain_sim * weights['domain_similarity'] +
    #                     semantic_depth_sim * weights['semantic_depth_similarity'])
    #
    #     # 2. 应用迁移增强（新增）
    #     concept1_name = list(concept1_data.keys())[0] if concept1_data else ""
    #     concept2_name = list(concept2_data.keys())[0] if concept2_data else ""
    #
    #     migration_enhanced_sim = self._apply_migration_enhancement(concept1_name, concept2_name, combined_sim)
    #
    #     # 3. 中文元概念增强
    #     if self.similarity_config['chinese_meta_boost']['enabled']:
    #         chinese_boost = self._calculate_chinese_meta_boost(concept1_data, concept2_data)
    #         if chinese_boost > 0:
    #             migration_enhanced_sim = min(1.0, migration_enhanced_sim * chinese_boost)
    #
    #     return min(1.0, migration_enhanced_sim)

    def _apply_migration_enhancement(self, concept1: str, concept2: str, base_similarity: float) -> float:
        """应用迁移增强"""
        # 检查是否是跨领域的概念对
        domain1 = self._get_concept_domain(concept1)
        domain2 = self._get_concept_domain(concept2)

        if domain1 != domain2 and domain1 != "other" and domain2 != "other":
            # 跨领域概念对，给予迁移奖励
            migration_bonus = 0.15
            enhanced = min(1.0, base_similarity + migration_bonus)
            return enhanced

        return base_similarity

# 标注：下面内容可以扩展
    def _get_concept_domain(self, concept: str) -> str:
        """获取概念领域（简化版本）"""
        # 这里需要访问数据加载器的领域信息
        # 在实际实现中，应该通过数据加载器获取
        math_keywords = ['数学', '微积分', '代数', '几何', '概率', '统计']
        cs_keywords = ['程序', '算法', '数据', '网络', '系统', '软件']
        ai_keywords = ['学习', '智能', '神经', '识别', '处理']

        if any(keyword in concept for keyword in math_keywords):
            return "math"
        elif any(keyword in concept for keyword in cs_keywords):
            return "cs"
        elif any(keyword in concept for keyword in ai_keywords):
            return "ai"
        else:
            return "other"