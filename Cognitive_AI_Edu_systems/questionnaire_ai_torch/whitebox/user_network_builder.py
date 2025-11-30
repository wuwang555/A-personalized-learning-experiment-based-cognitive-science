"""
用户概念网络构建器
基于用户问卷回答构建个性化概念网络
"""

import jieba
import numpy as np
from typing import Dict, List, Set, Tuple
from collections import defaultdict
from Cognitive_AI_Edu_systems.core.semantic_network import EnhancedSemanticConceptNetwork
from config.core_config.concept_definitions import CORE_CONCEPT_DEFINITIONS


class UserNetworkBuilder:
    """用户概念网络构建器"""

    def __init__(self, base_semantic_network: EnhancedSemanticConceptNetwork):
        self.base_network = base_semantic_network
        self.user_network = defaultdict(dict)
        self.concept_understanding_levels = {}

    def build_user_network_from_responses(self, user_responses: Dict) -> Dict:
        """
        从用户问卷回答构建个性化概念网络

        Args:
            user_responses: 用户问卷回答

        Returns:
            用户网络分析结果
        """
        print("🔍 构建用户概念网络...")

        # 提取概念描述
        concept_descriptions = user_responses.get('concept_descriptions', {})

        # 分析每个概念的理解水平
        for concept, description in concept_descriptions.items():
            understanding_level = self._analyze_concept_understanding(concept, description)
            self.concept_understanding_levels[concept] = understanding_level

        # 构建用户概念网络
        self._construct_user_network(concept_descriptions)

        # 分析网络特征
        network_features = self._analyze_network_features()

        return {
            'user_network': dict(self.user_network),
            'understanding_levels': self.concept_understanding_levels,
            'network_features': network_features,
            'success': True
        }

    def _analyze_concept_understanding(self, concept: str, description: str) -> float:
        """分析概念理解水平 - 修复版本"""
        try:
            # 1. 关键词覆盖分析
            keyword_coverage = self._analyze_keyword_coverage(concept, description)

            # 2. 描述质量分析
            description_quality = self._analyze_description_quality(description)

            # 3. 语义深度分析
            semantic_depth = self._analyze_semantic_depth(concept, description)

            # 综合理解水平 - 修复计算逻辑
            understanding_level = (
                    keyword_coverage * 0.4 +
                    description_quality * 0.3 +
                    semantic_depth * 0.3
            )

            # 确保返回值是有效的浮点数
            final_level = float(min(1.0, max(0.1, understanding_level)))

            # 调试信息
            print(f"  概念 '{concept}' 理解分析:")
            print(f"    关键词覆盖: {keyword_coverage:.3f}")
            print(f"    描述质量: {description_quality:.3f}")
            print(f"    语义深度: {semantic_depth:.3f}")
            print(f"    最终理解: {final_level:.3f}")

            return final_level

        except Exception as e:
            print(f"⚠️ 概念理解分析错误: {e}")
            return 0.5  # 默认值

    def _analyze_keyword_coverage(self, concept: str, description: str) -> float:
        """分析关键词覆盖度"""
        if concept not in self.base_network.concept_keywords:
            return 0.5  # 默认值

        expected_keywords = set(self.base_network.concept_keywords[concept])
        user_keywords = set(jieba.cut(description))

        # 计算Jaccard相似度
        intersection = len(expected_keywords.intersection(user_keywords))
        union = len(expected_keywords.union(user_keywords))

        if union == 0:
            return 0.0

        coverage = intersection / union

        # 考虑部分匹配
        partial_matches = 0
        for expected in expected_keywords:
            for user_word in user_keywords:
                if expected in user_word or user_word in expected:
                    partial_matches += 0.5
                    break

        adjusted_coverage = min(1.0, coverage + (partial_matches / len(expected_keywords)) * 0.3)

        return adjusted_coverage

    def _analyze_description_quality(self, description: str) -> float:
        """分析描述质量"""
        words = list(jieba.cut(description))

        # 1. 长度分析
        length_score = min(1.0, len(words) / 50)  # 假设50词为高质量描述

        # 2. 词汇多样性
        unique_words = len(set(words))
        diversity_score = min(1.0, unique_words / len(words)) if words else 0.0

        # 3. 句子结构（简单分析）
        sentence_complexity = self._analyze_sentence_complexity(description)

        quality_score = (
                length_score * 0.4 +
                diversity_score * 0.3 +
                sentence_complexity * 0.3
        )

        return quality_score

    def _analyze_sentence_complexity(self, text: str) -> float:
        """分析句子复杂度"""
        # 简单实现：基于标点符号和连接词
        complexity_indicators = ['因为', '所以', '然而', '而且', '不仅', '还', '如果', '那么']

        indicator_count = sum(1 for indicator in complexity_indicators if indicator in text)
        complexity = min(1.0, indicator_count * 0.3)

        return complexity

    def _analyze_semantic_depth(self, concept: str, description: str) -> float:
        """分析语义深度"""
        # 基于元结构映射分析深度
        meta_similarity = self.base_network.meta_similarity

        # 计算描述与概念的元结构相似度
        description_meta_vector = np.zeros(len(meta_similarity.meta_structure_map))
        meta_list = list(meta_similarity.meta_structure_map.keys())

        for i, meta in enumerate(meta_list):
            related_concepts = meta_similarity.meta_structure_map[meta]
            for related in related_concepts:
                if related in description:
                    description_meta_vector[i] = 1.0
                    break

        concept_meta_vector = meta_similarity.map_to_meta_structure(concept)

        # 计算余弦相似度
        dot_product = np.dot(description_meta_vector, concept_meta_vector)
        norm1 = np.linalg.norm(description_meta_vector)
        norm2 = np.linalg.norm(concept_meta_vector)

        if norm1 == 0 or norm2 == 0:
            return 0.3

        semantic_depth = dot_product / (norm1 * norm2)

        return semantic_depth

    def _construct_user_network(self, concept_descriptions: Dict[str, str]):
        """构建用户概念网络"""
        described_concepts = list(concept_descriptions.keys())

        # 为每个描述的概念建立连接
        for i, concept1 in enumerate(described_concepts):
            for concept2 in described_concepts[i + 1:]:
                # 计算概念间的语义相似度
                similarity = self.base_network.calculate_enhanced_similarity(
                    concept1, concept2, method="combined"
                )

                if similarity > 0.1:  # 设置连接阈值
                    self.user_network[concept1][concept2] = {
                        'similarity': similarity,
                        'strength': similarity * 0.8  # 连接强度
                    }
                    self.user_network[concept2][concept1] = {
                        'similarity': similarity,
                        'strength': similarity * 0.8
                    }

            # 连接到基础网络中的相关概念
            self._connect_to_base_network(concept1)

    def _connect_to_base_network(self, user_concept: str):
        """将用户概念连接到基础网络"""
        if user_concept not in self.base_network.semantic_network:
            return

        # 获取基础网络中的邻居
        base_neighbors = self.base_network.semantic_network[user_concept]

        for neighbor, base_similarity in base_neighbors.items():
            if neighbor in self.concept_understanding_levels:
                # 调整连接强度基于用户理解水平
                understanding_factor = self.concept_understanding_levels.get(neighbor, 0.5)
                adjusted_strength = base_similarity * understanding_factor

                if adjusted_strength > 0.08:
                    self.user_network[user_concept][neighbor] = {
                        'similarity': base_similarity,
                        'strength': adjusted_strength
                    }

    def _analyze_network_features(self) -> Dict:
        """分析网络结构特征"""
        if not self.user_network:
            return self._get_default_features()

        nodes = list(self.user_network.keys())

        # 1. 网络密度
        density = self._calculate_network_density()

        # 2. 平均连接强度
        avg_strength = self._calculate_average_connection_strength()

        # 3. 模块性分析
        modularity = self._estimate_modularity()

        # 4. 中心性分析
        centrality_metrics = self._calculate_centrality_metrics()

        # 5. 跨领域连接
        cross_domain_ratio = self._calculate_cross_domain_ratio()

        return {
            'node_count': len(nodes),
            'edge_count': sum(len(neighbors) for neighbors in self.user_network.values()) // 2,
            'density': density,
            'average_strength': avg_strength,
            'modularity': modularity,
            'centrality': centrality_metrics,
            'cross_domain_ratio': cross_domain_ratio,
            'understanding_variance': np.var(list(self.concept_understanding_levels.values()))
            if self.concept_understanding_levels else 0.5
        }

    def _calculate_network_density(self) -> float:
        """计算网络密度"""
        n = len(self.user_network)
        if n <= 1:
            return 0.0

        possible_edges = n * (n - 1) / 2
        actual_edges = sum(len(neighbors) for neighbors in self.user_network.values()) // 2

        return actual_edges / possible_edges if possible_edges > 0 else 0.0

    def _calculate_average_connection_strength(self) -> float:
        """计算平均连接强度"""
        total_strength = 0
        total_connections = 0

        for concept, neighbors in self.user_network.items():
            for neighbor_data in neighbors.values():
                total_strength += neighbor_data.get('strength', 0)
                total_connections += 1

        return total_strength / total_connections if total_connections > 0 else 0.0

    def _estimate_modularity(self) -> float:
        """估计网络模块性（简化版本）"""
        # 基于理解水平的聚类程度
        if not self.concept_understanding_levels:
            return 0.5

        understanding_levels = list(self.concept_understanding_levels.values())

        # 计算理解水平的分布方差
        variance = np.var(understanding_levels)

        # 高方差可能表示模块化结构
        modularity = min(1.0, variance * 3)

        return modularity

    def _calculate_centrality_metrics(self) -> Dict:
        """计算中心性指标"""
        if not self.user_network:
            return {'degree_centrality': 0.5, 'strength_centrality': 0.5}

        # 度中心性
        degree_centralities = {}
        for concept, neighbors in self.user_network.items():
            degree_centralities[concept] = len(neighbors)

        max_degree = max(degree_centralities.values()) if degree_centralities else 1
        normalized_degree_centrality = {
            concept: deg / max_degree
            for concept, deg in degree_centralities.items()
        }

        # 强度中心性
        strength_centralities = {}
        for concept, neighbors in self.user_network.items():
            total_strength = sum(
                data.get('strength', 0) for data in neighbors.values()
            )
            strength_centralities[concept] = total_strength

        max_strength = max(strength_centralities.values()) if strength_centralities else 1
        normalized_strength_centrality = {
            concept: strength / max_strength
            for concept, strength in strength_centralities.items()
        }

        # 返回平均中心性
        avg_degree_centrality = np.mean(list(normalized_degree_centrality.values()))
        avg_strength_centrality = np.mean(list(normalized_strength_centrality.values()))

        return {
            'degree_centrality': avg_degree_centrality,
            'strength_centrality': avg_strength_centrality
        }

    def _calculate_cross_domain_ratio(self) -> float:
        """计算跨领域连接比例"""
        if not self.user_network:
            return 0.3

        cross_domain_connections = 0
        total_connections = 0

        for concept1, neighbors in self.user_network.items():
            domain1 = self.base_network.get_domain(concept1)

            for concept2 in neighbors:
                domain2 = self.base_network.get_domain(concept2)

                if domain1 != domain2 and domain1 != "other" and domain2 != "other":
                    cross_domain_connections += 1
                total_connections += 1

        return cross_domain_connections / total_connections if total_connections > 0 else 0.0

    def _get_default_features(self) -> Dict:
        """获取默认网络特征"""
        return {
            'node_count': 0,
            'edge_count': 0,
            'density': 0.3,
            'average_strength': 0.4,
            'modularity': 0.5,
            'centrality': {'degree_centrality': 0.5, 'strength_centrality': 0.5},
            'cross_domain_ratio': 0.3,
            'understanding_variance': 0.2
        }


def create_user_network_builder() -> UserNetworkBuilder:
    """创建用户网络构建器实例"""
    base_network = EnhancedSemanticConceptNetwork()
    base_network.build_comprehensive_network()

    return UserNetworkBuilder(base_network)