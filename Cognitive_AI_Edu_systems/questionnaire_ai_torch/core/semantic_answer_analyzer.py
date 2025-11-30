"""基于语义网络的回答深度分析器"""
import jieba
import networkx as nx
from typing import Dict, List, Set
from collections import defaultdict


class SemanticAnswerAnalyzer:
    def __init__(self, semantic_network):
        self.semantic_network = semantic_network

    def analyze_answer_depth(self, target_concept: str, answer: str) -> Dict:
        """分析回答的语义深度"""
        # 提取回答中提到的概念
        mentioned_concepts = self._extract_concepts_from_answer(answer)

        # 分析概念连接模式
        connection_analysis = self._analyze_connections(target_concept, mentioned_concepts)

        # 计算认知复杂度
        cognitive_complexity = self._calculate_cognitive_complexity(
            target_concept, mentioned_concepts, connection_analysis
        )

        return {
            'mentioned_concepts': mentioned_concepts,
            'connection_analysis': connection_analysis,
            'cognitive_complexity': cognitive_complexity,
            'depth_level': self._classify_depth_level(cognitive_complexity)
        }

    def _extract_concepts_from_answer(self, answer: str) -> Set[str]:
        """从回答中提取相关概念"""
        # 使用现有语义网络中的概念进行匹配
        words = jieba.cut(answer)
        mentioned = set()

        for word in words:
            if len(word) > 1 and word in self.semantic_network.concept_definitions:
                mentioned.add(word)

        return mentioned

    def _analyze_connections(self, target_concept: str, mentioned_concepts: Set[str]) -> Dict:
        """分析概念连接模式"""
        analysis = {
            'direct_connections': [],
            'indirect_connections': [],
            'cross_domain_connections': [],
            'connection_strengths': []
        }

        for concept in mentioned_concepts:
            if concept == target_concept:
                continue

            # 检查直接连接
            if (hasattr(self.semantic_network, 'semantic_network') and
                    self.semantic_network.semantic_network.has_edge(target_concept, concept)):

                strength = self.semantic_network.semantic_network[target_concept][concept]
                analysis['direct_connections'].append((concept, strength))
                analysis['connection_strengths'].append(strength)

                # 检查跨领域连接
                if self._is_cross_domain(target_concept, concept):
                    analysis['cross_domain_connections'].append(concept)

        return analysis

    def _calculate_cognitive_complexity(self, target_concept: str,
                                        mentioned_concepts: Set[str],
                                        connection_analysis: Dict) -> float:
        """计算认知复杂度"""
        if not mentioned_concepts:
            return 0.3

        # 基于连接数量和强度计算复杂度
        connection_count = len(connection_analysis['direct_connections'])
        avg_strength = (sum(connection_analysis['connection_strengths']) /
                        len(connection_analysis['connection_strengths']) if
                        connection_analysis['connection_strengths'] else 0)

        # 概念多样性
        concept_diversity = min(1.0, len(mentioned_concepts) / 8)

        # 跨领域连接奖励
        cross_domain_bonus = min(0.3, len(connection_analysis['cross_domain_connections']) * 0.1)

        complexity = (0.4 * min(1.0, connection_count / 5) +
                      0.3 * (1 - avg_strength) +  # 低能耗连接表示深刻理解
                      0.2 * concept_diversity +
                      0.1 * cross_domain_bonus)

        return min(1.0, complexity)

    def _classify_depth_level(self, complexity: float) -> str:
        """分类深度等级"""
        if complexity > 0.7:
            return 'deep'
        elif complexity > 0.4:
            return 'medium'
        else:
            return 'shallow'

    def _is_cross_domain(self, concept1: str, concept2: str) -> bool:
        """检查是否为跨领域连接"""
        domain1 = self.semantic_network.get_domain(concept1)
        domain2 = self.semantic_network.get_domain(concept2)
        return domain1 != domain2