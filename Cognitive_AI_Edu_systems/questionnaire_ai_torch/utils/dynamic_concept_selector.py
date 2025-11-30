"""
动态概念选择器 - 基于语义网络和用户目标智能选择评估概念
"""

import random
from typing import List, Dict, Tuple
import networkx as nx
from collections import defaultdict

from config.core_config.concept_definitions import CONCEPT_DOMAINS, CORE_CONCEPT_DEFINITIONS
from core.semantic_network import EnhancedSemanticConceptNetwork


class DynamicConceptSelector:
    """基于语义网络的动态概念选择器"""

    def __init__(self, semantic_network: EnhancedSemanticConceptNetwork = None):
        self.semantic_network = semantic_network or EnhancedSemanticConceptNetwork()
        self.concept_difficulty_cache = {}

        # 概念难度分级
        self.difficulty_levels = {
            'basic': ['算法', '数据结构', 'Python程序设计', '高等数学'],
            'intermediate': ['机器学习', '神经网络', '线性代数', '概率论'],
            'advanced': ['深度学习', '强化学习', '生成对抗网络', '拓扑学'],
            'expert': ['量子场论', '范畴论', '神经可塑性', '认识论']
        }

        # 领域权重映射
        self.domain_weights = {
            'math': 1.0,
            'cs': 1.2,
            'ai': 1.3,
            'engineering': 0.9,
            'cognitive_science': 0.8,
            'principles': 1.1
        }

    def select_concepts_based_on_goals(self, user_goals: Dict) -> List[str]:
        """基于用户目标选择评估概念"""
        if not user_goals:
            return self._get_fallback_concepts()

        # 解析用户目标
        target_domains = self._extract_target_domains(user_goals)
        experience_level = user_goals.get('experience_level', 'beginner')
        interest_focus = user_goals.get('interest_focus', [])

        # 构建候选概念池
        candidate_pool = self._build_candidate_pool(target_domains, experience_level)

        # 应用兴趣焦点过滤
        if interest_focus:
            candidate_pool = self._filter_by_interest_focus(candidate_pool, interest_focus)

        # 选择最终概念集 (8-12个概念)
        selected_concepts = self._select_final_concepts(candidate_pool, experience_level)

        return selected_concepts

    def _extract_target_domains(self, user_goals: Dict) -> List[str]:
        """从用户目标中提取目标领域"""
        domain_mapping = {
            'math': ['数学基础', '理论数学', '代数', '几何'],
            'cs': ['计算机科学', '编程', '算法', '系统'],
            'ai': ['人工智能', '机器学习', '深度学习', '神经网络'],
            'engineering': ['工程', '嵌入式', '控制', '物联网']
        }

        # 从学习目标文本中提取领域关键词
        goal_text = user_goals.get('goal_description', '')
        selected_domains = []

        for domain, keywords in domain_mapping.items():
            if any(keyword in goal_text for keyword in keywords):
                selected_domains.append(domain)

        # 如果没有明确领域，使用默认领域
        if not selected_domains:
            selected_domains = ['cs', 'ai', 'math']

        return selected_domains

    def _build_candidate_pool(self, target_domains: List[str], experience_level: str) -> List[str]:
        """构建候选概念池"""
        candidate_pool = []

        for domain in target_domains:
            domain_concepts = CONCEPT_DOMAINS.get(domain, [])

            # 根据经验水平筛选概念
            filtered_concepts = self._filter_by_experience_level(domain_concepts, experience_level)
            candidate_pool.extend(filtered_concepts)

            # 添加跨领域连接概念
            cross_domain_concepts = self._get_cross_domain_concepts(domain, target_domains)
            candidate_pool.extend(cross_domain_concepts)

        # 去重并限制数量
        candidate_pool = list(set(candidate_pool))
        return candidate_pool[:50]  # 限制候选池大小

    def _filter_by_experience_level(self, concepts: List[str], experience_level: str) -> List[str]:
        """根据经验水平过滤概念"""
        level_mapping = {
            'beginner': ['basic'],
            'intermediate': ['basic', 'intermediate'],
            'advanced': ['basic', 'intermediate', 'advanced'],
            'expert': ['basic', 'intermediate', 'advanced', 'expert']
        }

        allowed_levels = level_mapping.get(experience_level, ['basic', 'intermediate'])
        filtered_concepts = []

        for concept in concepts:
            concept_level = self._assess_concept_difficulty(concept)
            if concept_level in allowed_levels:
                filtered_concepts.append(concept)

        return filtered_concepts

    def _assess_concept_difficulty(self, concept: str) -> str:
        """评估概念难度"""
        if concept in self.concept_difficulty_cache:
            return self.concept_difficulty_cache[concept]

        # 基于定义长度和复杂性评估难度
        definition = CORE_CONCEPT_DEFINITIONS.get(concept, "")
        definition_length = len(definition) if definition else 0

        # 简单启发式规则
        if definition_length < 100:
            level = 'basic'
        elif definition_length < 300:
            level = 'intermediate'
        elif definition_length < 500:
            level = 'advanced'
        else:
            level = 'expert'

        self.concept_difficulty_cache[concept] = level
        return level

    def _get_cross_domain_concepts(self, source_domain: str, target_domains: List[str]) -> List[str]:
        """获取跨领域连接概念"""
        cross_concepts = []

        # 原理性概念通常具有跨领域连接
        principle_concepts = CONCEPT_DOMAINS.get('principles', [])

        # 选择2-3个原理概念作为桥梁
        selected_principles = random.sample(
            principle_concepts,
            min(3, len(principle_concepts))
        )

        cross_concepts.extend(selected_principles)
        return cross_concepts

    def _filter_by_interest_focus(self, concepts: List[str], interest_focus: List[str]) -> List[str]:
        """根据兴趣焦点过滤概念"""
        if not interest_focus:
            return concepts

        focused_concepts = []
        for concept in concepts:
            definition = CORE_CONCEPT_DEFINITIONS.get(concept, "").lower()
            if any(focus.lower() in definition for focus in interest_focus):
                focused_concepts.append(concept)

        return focused_concepts if focused_concepts else concepts

    def _select_final_concepts(self, candidate_pool: List[str], experience_level: str) -> List[str]:
        """选择最终概念集"""
        if len(candidate_pool) <= 10:
            return candidate_pool

        # 分层抽样确保多样性
        basic_concepts = [c for c in candidate_pool if self._assess_concept_difficulty(c) == 'basic']
        intermediate_concepts = [c for c in candidate_pool if self._assess_concept_difficulty(c) == 'intermediate']
        advanced_concepts = [c for c in candidate_pool if self._assess_concept_difficulty(c) in ['advanced', 'expert']]

        # 根据经验水平调整比例
        if experience_level == 'beginner':
            ratios = [0.6, 0.3, 0.1]  # 60%基础, 30%中级, 10%高级
        elif experience_level == 'intermediate':
            ratios = [0.3, 0.5, 0.2]
        else:  # advanced/expert
            ratios = [0.2, 0.4, 0.4]

        total_count = min(12, len(candidate_pool))
        basic_count = int(total_count * ratios[0])
        intermediate_count = int(total_count * ratios[1])
        advanced_count = total_count - basic_count - intermediate_count

        selected_concepts = []
        selected_concepts.extend(random.sample(basic_concepts, min(basic_count, len(basic_concepts))))
        selected_concepts.extend(
            random.sample(intermediate_concepts, min(intermediate_count, len(intermediate_concepts))))
        selected_concepts.extend(random.sample(advanced_concepts, min(advanced_count, len(advanced_concepts))))

        # 如果数量不足，从候选池中随机补充
        if len(selected_concepts) < total_count:
            remaining = [c for c in candidate_pool if c not in selected_concepts]
            additional = random.sample(remaining, min(total_count - len(selected_concepts), len(remaining)))
            selected_concepts.extend(additional)

        return selected_concepts

    def _get_fallback_concepts(self) -> List[str]:
        """获取回退概念集"""
        return [
            '机器学习', '算法', '数据结构', 'Python程序设计',
            '神经网络', '深度学习', '线性代数', '概率论'
        ]

    def adjust_concept_difficulty(self, previous_answers: Dict) -> str:
        """基于历史回答调整概念难度"""
        if not previous_answers:
            return 'intermediate'

        # 计算平均回答质量
        total_quality = 0
        answer_count = 0

        for concept, answer in previous_answers.items():
            quality = self._calculate_answer_quality(answer)
            total_quality += quality
            answer_count += 1

        if answer_count == 0:
            return 'intermediate'

        avg_quality = total_quality / answer_count

        # 根据平均质量调整难度
        if avg_quality > 0.8:
            return 'advanced'
        elif avg_quality > 0.6:
            return 'intermediate'
        else:
            return 'basic'

    def _calculate_answer_quality(self, answer: str) -> float:
        """计算回答质量（简化版）"""
        if not answer:
            return 0.0

        # 基于回答长度和多样性
        length_score = min(1.0, len(answer) / 200)  # 200字为满分
        word_count = len(answer.split())
        diversity_score = min(1.0, word_count / 50)  # 50个词为满分

        return 0.6 * length_score + 0.4 * diversity_score