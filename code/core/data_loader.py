import jieba
import numpy as np
import networkx as nx
from typing import List, Dict
from utils.config import CORE_CONCEPT_DEFINITIONS, CONCEPT_DOMAINS, META_STRUCTURE_MAP


class CognitiveGraphDataset:
    def __init__(self):
        self.concept_definitions = CORE_CONCEPT_DEFINITIONS
        self.concept_keywords = {}
        self.meta_structure_map = META_STRUCTURE_MAP

    def load_concepts(self, concept_list: List[str]) -> Dict:
        """加载概念列表 - 增强版本"""
        loaded_concepts = {}
        for concept in concept_list:
            if concept in self.concept_definitions:
                # 提取关键词和元结构特征
                keywords = self.extract_keywords(self.concept_definitions[concept])
                meta_features = self.extract_meta_features(concept)

                loaded_concepts[concept] = {
                    'definition': self.concept_definitions[concept],
                    'keywords': keywords,
                    'meta_features': meta_features,
                    'domain': self.get_concept_domain(concept)
                }
        print(f"已加载 {len(loaded_concepts)} 个概念，包含元结构特征")
        return loaded_concepts

    def extract_meta_features(self, concept: str) -> Dict:
        """提取概念的元结构特征"""
        meta_vector = {}
        for meta_structure, related_concepts in self.meta_structure_map.items():
            # 检查概念是否属于该元结构
            score = 0.0
            for related in related_concepts:
                if related in concept:
                    score = max(score, 1.0)  # 直接匹配
                elif concept in self.concept_definitions:
                    # 检查定义中是否包含相关词
                    definition = self.concept_definitions[concept]
                    if related in definition:
                        score = max(score, 0.5)
            meta_vector[meta_structure] = score
        return meta_vector

    def calculate_concept_similarity(self, concept1_data: Dict, concept2_data: Dict) -> float:
        """增强的相似度计算 - 结合语义和元结构"""
        # 1. 语义相似度 (Jaccard)
        keywords1 = set(concept1_data['keywords'])
        keywords2 = set(concept2_data['keywords'])

        semantic_sim = 0.0
        if keywords1 and keywords2:
            intersection = len(keywords1.intersection(keywords2))
            union = len(keywords1.union(keywords2))
            semantic_sim = intersection / union if union > 0 else 0.0

        # 2. 元结构相似度
        meta1 = concept1_data['meta_features']
        meta2 = concept2_data['meta_features']

        meta_sim = 0.0
        if meta1 and meta2:
            common_structures = set(meta1.keys()) & set(meta2.keys())
            if common_structures:
                meta_scores = [max(meta1[m], meta2[m]) for m in common_structures]
                meta_sim = np.mean(meta_scores) if meta_scores else 0.0

        # 3. 领域相似度
        domain_sim = 1.0 if concept1_data['domain'] == concept2_data['domain'] else 0.3

        # 综合相似度 - 动态权重
        if concept1_data['domain'] == 'principles' or concept2_data['domain'] == 'principles':
            # 原理性概念更依赖元结构
            combined_sim = 0.3 * semantic_sim + 0.5 * meta_sim + 0.2 * domain_sim
        else:
            # 具体概念更依赖语义
            combined_sim = 0.6 * semantic_sim + 0.2 * meta_sim + 0.2 * domain_sim

        return min(1.0, combined_sim)

    def build_initial_graph(self, concepts: Dict) -> nx.Graph:
        """构建初始完全图 - 使用增强相似度"""
        G = nx.Graph()
        concept_names = list(concepts.keys())

        # 添加节点
        for concept in concept_names:
            G.add_node(concept,
                       definition=concepts[concept]['definition'],
                       domain=concepts[concept]['domain'],
                       meta_features=concepts[concept]['meta_features'])

        # 添加边（完全图）
        edge_count = 0
        for i, concept1 in enumerate(concept_names):
            for concept2 in concept_names[i + 1:]:
                similarity = self.calculate_concept_similarity(
                    concepts[concept1], concepts[concept2]
                )

                if similarity > 0.05:  # 降低阈值，建立更多连接
                    # 相似度越高，认知能耗越低（权重越小）
                    energy = 2.0 - similarity * 1.5
                    energy = max(0.3, min(2.0, energy))

                    G.add_edge(concept1, concept2,
                               weight=energy,
                               original_weight=energy,
                               similarity=similarity,
                               connection_type=self._determine_connection_type(
                                   concepts[concept1]['domain'],
                                   concepts[concept2]['domain']
                               ))
                    edge_count += 1

        print(f"构建增强完全图: {G.number_of_nodes()}节点, {edge_count}条边")
        return G

    def _determine_connection_type(self, domain1: str, domain2: str) -> str:
        """确定连接类型"""
        if domain1 == domain2:
            return "intra_domain"
        elif domain1 == "principles" or domain2 == "principles":
            return "principle_bridge"
        else:
            return "cross_domain"

    def extract_keywords(self, text: str, top_k: int = 8) -> List[str]:
        """从文本中提取关键词 - 增强版本"""
        words = jieba.cut(text)
        stop_words = {'的', '是', '在', '和', '与', '或', '等', '这个', '那个', '一种',
                      '研究', '包括', '通过', '给定', '任何', '两个', '某种', '一个',
                      '各种', '不同', '重要', '主要', '基本', '具有', '进行',',',';','.'}

        filtered_words = [
            word for word in words
            if len(word) > 1 and word not in stop_words
        ]

        # 统计词频
        word_freq = {}
        for word in filtered_words:
            word_freq[word] = word_freq.get(word, 0) + 1

        # 领域特定词权重提升
        domain_boost_words = {'认知', '记忆', '学习', '神经', '智能', '网络'}
        for word in domain_boost_words:
            if word in word_freq:
                word_freq[word] = word_freq[word] * 1.5

        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return [word for word, freq in sorted_words[:top_k]]

    def get_concept_domain(self, concept: str) -> str:
        """获取概念领域"""
        for domain, concepts in CONCEPT_DOMAINS.items():
            if concept in concepts:
                return domain
        return "other"