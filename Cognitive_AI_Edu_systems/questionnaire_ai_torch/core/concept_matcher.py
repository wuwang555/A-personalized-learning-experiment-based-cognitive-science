# concept_matcher.py - 新增文件
"""
概念匹配系统
从用户自由文本中提取和匹配已有概念
"""

import jieba
import re
from typing import List, Dict, Tuple
from collections import defaultdict
from config.core_config.concept_definitions import CORE_CONCEPT_DEFINITIONS, CONCEPT_DOMAINS


class ConceptMatcher:
    """概念匹配器"""

    def __init__(self):
        self.all_concepts = list(CORE_CONCEPT_DEFINITIONS.keys())
        self.concept_keywords = self._build_concept_keywords()
        self.domain_keywords = self._build_domain_keywords()

    def _build_concept_keywords(self) -> Dict[str, List[str]]:
        """构建概念关键词映射"""
        keyword_map = {}
        for concept in self.all_concepts:
            # 使用概念名称本身作为关键词
            keywords = [concept]

            # 从定义中提取关键词
            definition = CORE_CONCEPT_DEFINITIONS.get(concept, "")
            words = jieba.cut(definition)
            important_words = [
                word for word in words
                if len(word) > 1 and word not in ['研究', '学习', '方法', '技术']
            ]
            keywords.extend(important_words[:5])  # 取前5个重要词

            keyword_map[concept] = list(set(keywords))

        return keyword_map

    def _build_domain_keywords(self) -> Dict[str, List[str]]:
        """构建领域关键词映射"""
        domain_keywords = {
            'math': ['数学', '计算', '公式', '定理', '证明', '代数', '几何', '概率', '统计', '微积分'],
            'cs': ['编程', '代码', '算法', '数据结构', '计算机', '软件', '程序', '开发', '系统'],
            'ai': ['智能', '学习', '神经网络', '深度学习', '机器', '人工智能', '模型', '训练', '预测'],
            'engineering': ['工程', '设计', '制造', '控制', '系统', '嵌入式', '物联网', '自动化'],
            'principles': ['原理', '理论', '方法', '思维', '系统', '抽象', '优化', '模式']
        }
        return domain_keywords

    def extract_concepts_from_text(self, text: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        从文本中提取相关概念

        Args:
            text: 用户输入的文本
            top_k: 返回最相关的k个概念

        Returns:
            概念和相关性得分的列表
        """
        # 分词
        words = list(jieba.cut(text))

        # 计算每个概念的相关性得分
        concept_scores = []

        for concept, keywords in self.concept_keywords.items():
            score = self._calculate_concept_relevance(words, keywords, concept)
            if score > 0.1:  # 只保留相关性较高的概念
                concept_scores.append((concept, score))

        # 按得分排序
        concept_scores.sort(key=lambda x: x[1], reverse=True)

        return concept_scores[:top_k]

    def _calculate_concept_relevance(self, words: List[str], keywords: List[str], concept: str) -> float:
        """计算概念相关性得分"""
        score = 0.0

        # 1. 精确匹配概念名称
        if concept in words:
            score += 2.0

        # 2. 关键词匹配
        for keyword in keywords:
            for word in words:
                if keyword in word or word in keyword:
                    score += 1.0
                elif self._similar(keyword, word) > 0.8:
                    score += 0.8

        # 3. 考虑概念长度惩罚（避免短词过度匹配）
        normalized_score = score / (1 + len(keywords) * 0.1)

        return min(5.0, normalized_score)

    def _similar(self, word1: str, word2: str) -> float:
        """计算词语相似度（简化版）"""
        if word1 == word2:
            return 1.0

        # 简单的字符重叠度
        set1, set2 = set(word1), set(word2)
        intersection = len(set1 & set2)
        union = len(set1 | set2)

        return intersection / union if union > 0 else 0.0

    def suggest_learning_path(self, extracted_concepts: List[Tuple[str, float]],
                              user_domain_preference: str = None) -> Dict:
        """基于提取的概念建议学习路径"""
        if not extracted_concepts:
            return self._get_default_learning_path()

        # 分析概念领域分布
        domain_distribution = defaultdict(list)
        for concept, score in extracted_concepts:
            domain = self._get_concept_domain(concept)
            domain_distribution[domain].append((concept, score))

        # 确定主要学习领域
        main_domain = user_domain_preference or self._identify_main_domain(domain_distribution)

        # 构建学习路径
        learning_path = {
            'main_domain': main_domain,
            'recommended_concepts': self._select_recommended_concepts(domain_distribution, main_domain),
            'prerequisite_concepts': self._identify_prerequisites(domain_distribution[main_domain]),
            'cross_domain_links': self._find_cross_domain_links(domain_distribution, main_domain)
        }

        return learning_path

    def _get_concept_domain(self, concept: str) -> str:
        """获取概念所属领域"""
        for domain, concepts in CONCEPT_DOMAINS.items():
            if concept in concepts:
                return domain
        return 'other'

    def _identify_main_domain(self, domain_distribution: Dict) -> str:
        """识别主要学习领域"""
        if not domain_distribution:
            return 'cs'  # 默认计算机科学

        # 选择概念数量最多且平均得分最高的领域
        best_domain = max(domain_distribution.keys(),
                          key=lambda d: len(domain_distribution[d]) *
                                        (sum(score for _, score in domain_distribution[d]) / len(
                                            domain_distribution[d])))
        return best_domain

    def _select_recommended_concepts(self, domain_distribution: Dict, main_domain: str,
                                     max_concepts: int = 15) -> List[str]:
        """选择推荐学习的概念"""
        # 优先选择主要领域的高分概念
        main_domain_concepts = domain_distribution.get(main_domain, [])
        main_domain_concepts.sort(key=lambda x: x[1], reverse=True)

        selected = [concept for concept, _ in main_domain_concepts[:max_concepts // 2]]

        # 添加相关领域的概念
        related_domains = self._get_related_domains(main_domain)
        for domain in related_domains:
            if domain in domain_distribution and len(selected) < max_concepts:
                domain_concepts = domain_distribution[domain]
                domain_concepts.sort(key=lambda x: x[1], reverse=True)
                additional = [concept for concept, _ in domain_concepts[:2]]
                selected.extend(additional)

        return selected[:max_concepts]

    def _get_related_domains(self, domain: str) -> List[str]:
        """获取相关领域"""
        relations = {
            'math': ['cs', 'ai'],
            'cs': ['math', 'ai', 'engineering'],
            'ai': ['math', 'cs'],
            'engineering': ['cs', 'principles'],
            'principles': ['math', 'cs', 'ai']
        }
        return relations.get(domain, [])

    def _identify_prerequisites(self, main_concepts: List[Tuple[str, float]]) -> List[str]:
        """识别先修概念"""
        # 简化的先修关系（实际应该基于知识图谱）
        prerequisites = {
            '深度学习': ['机器学习', 'Python程序设计', '线性代数'],
            '机器学习': ['Python程序设计', '线性代数', '概率论与数理统计'],
            '神经网络': ['Python程序设计', '线性代数'],
            '计算机视觉': ['Python程序设计', '线性代数', '机器学习'],
            '自然语言处理': ['Python程序设计', '机器学习', '数据结构']
        }

        prereq_set = set()
        for concept, _ in main_concepts:
            if concept in prerequisites:
                prereq_set.update(prerequisites[concept])

        return list(prereq_set)

    def _find_cross_domain_links(self, domain_distribution: Dict, main_domain: str) -> List[Dict]:
        """发现跨领域连接"""
        cross_links = []

        for domain, concepts in domain_distribution.items():
            if domain != main_domain and concepts:
                # 找到连接两个领域的关键概念
                bridge_concepts = [
                    concept for concept, score in concepts
                    if self._is_bridge_concept(concept, main_domain, domain)
                ]
                if bridge_concepts:
                    cross_links.append({
                        'from_domain': main_domain,
                        'to_domain': domain,
                        'bridge_concepts': bridge_concepts[:3]  # 最多3个桥接概念
                    })

        return cross_links

    def _is_bridge_concept(self, concept: str, domain1: str, domain2: str) -> bool:
        """判断是否是桥接概念"""
        # 简化的判断：概念在多个领域都有应用
        bridge_indicators = ['系统', '模型', '算法', '方法', '理论', '原理']
        return any(indicator in concept for indicator in bridge_indicators)

    def _get_default_learning_path(self) -> Dict:
        """获取默认学习路径"""
        return {
            'main_domain': 'cs',
            'recommended_concepts': [
                'Python程序设计', '数据结构', '算法分析和设计',
                '机器学习', '深度学习', '计算机网络'
            ],
            'prerequisite_concepts': ['Python程序设计', '数据结构'],
            'cross_domain_links': []
        }


def create_concept_matcher() -> ConceptMatcher:
    """创建概念匹配器实例"""
    return ConceptMatcher()