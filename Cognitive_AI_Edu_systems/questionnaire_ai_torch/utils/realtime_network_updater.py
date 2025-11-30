"""
实时网络更新器 - 基于用户回答动态更新语义网络
"""

import networkx as nx
from typing import Dict, List, Tuple
from collections import defaultdict


class RealtimeNetworkUpdater:
    """实时网络更新器"""

    def __init__(self, semantic_network):
        self.semantic_network = semantic_network
        self.answer_quality_cache = {}
        self.concept_understanding_scores = defaultdict(float)

        # 网络更新参数
        self.update_parameters = {
            'quality_weight': 0.8,
            'connection_strength_decay': 0.95,
            'min_connection_strength': 0.05,
            'max_connection_strength': 1.0
        }

    def update_network_based_on_answer(self, concept: str, answer: str,
                                     follow_up_answers: Dict = None):
        """基于用户回答更新语义网络"""
        if not self.semantic_network:
            return

        # 计算回答质量
        answer_quality = self.calculate_answer_quality(concept, answer)
        self.answer_quality_cache[concept] = answer_quality

        # 更新概念理解分数
        self._update_concept_understanding(concept, answer_quality)

        # 更新语义网络连接
        self._update_semantic_connections(concept, answer_quality)

        # 处理追问回答
        if follow_up_answers:
            self._process_follow_up_answers(concept, follow_up_answers)

    def calculate_answer_quality(self, concept: str, answer: str) -> float:
        """计算回答质量"""
        if not answer:
            return 0.0

        # 多维度质量评估
        quality_metrics = {
            'completeness': self._assess_completeness(concept, answer),
            'accuracy': self._assess_accuracy(concept, answer),
            'depth': self._assess_depth(answer),
            'clarity': self._assess_clarity(answer)
        }

        # 加权计算最终质量
        weights = {'completeness': 0.3, 'accuracy': 0.3, 'depth': 0.2, 'clarity': 0.2}
        total_quality = sum(quality_metrics[metric] * weights[metric] for metric in quality_metrics)

        return min(1.0, total_quality)

    def _assess_completeness(self, concept: str, answer: str) -> float:
        """评估回答完整性"""
        # 基于概念定义的关键方面
        expected_aspects = self._get_expected_aspects(concept)
        if not expected_aspects:
            return 0.5

        # 检查每个方面是否被覆盖
        covered_aspects = 0
        for aspect in expected_aspects:
            if aspect in answer:
                covered_aspects += 1

        return covered_aspects / len(expected_aspects)

    def _get_expected_aspects(self, concept: str) -> List[str]:
        """获取概念的期望方面"""
        # 简化版本，实际应该从概念定义中提取
        aspect_map = {
            '机器学习': ['学习', '数据', '模型', '预测', '训练'],
            '算法': ['步骤', '解决问题', '输入', '输出', '效率'],
            '神经网络': ['神经元', '层', '连接', '学习', '权重']
        }
        return aspect_map.get(concept, ['定义', '应用', '原理'])

    def _assess_accuracy(self, concept: str, answer: str) -> float:
        """评估回答准确性"""
        # 检测明显的错误陈述
        common_errors = {
            '机器学习': ['魔法', '万能', '不需要数据'],
            '人工智能': ['有意识', '完全自主', '超越人类']
        }

        errors = common_errors.get(concept, [])
        error_count = sum(1 for error in errors if error in answer)

        if error_count > 0:
            return max(0.1, 1.0 - error_count * 0.3)
        else:
            return 0.8  # 默认假设基本准确

    def _assess_depth(self, answer: str) -> float:
        """评估回答深度"""
        # 基于回答长度和复杂性指标
        word_count = len(answer.split())
        depth_indicators = ['因为', '所以', '原理', '机制', '本质', '基础']

        indicator_count = sum(1 for indicator in depth_indicators if indicator in answer)

        length_score = min(1.0, word_count / 150)
        depth_score = min(1.0, indicator_count / 3)

        return 0.6 * length_score + 0.4 * depth_score

    def _assess_clarity(self, answer: str) -> float:
        """评估回答清晰度"""
        # 基于句子结构和逻辑连接词
        clarity_indicators = ['首先', '其次', '例如', '具体来说', '换句话说']
        confusion_indicators = ['大概', '可能', '不确定', '不太清楚']

        clarity_count = sum(1 for indicator in clarity_indicators if indicator in answer)
        confusion_count = sum(1 for indicator in confusion_indicators if indicator in answer)

        clarity_score = min(1.0, clarity_count / 3)
        confusion_penalty = min(0.5, confusion_count * 0.2)

        return max(0.1, clarity_score - confusion_penalty)

    def _update_concept_understanding(self, concept: str, quality: float):
        """更新概念理解分数"""
        # 使用指数移动平均更新理解分数
        alpha = 0.7  # 新测量的权重
        old_score = self.concept_understanding_scores[concept]
        new_score = alpha * quality + (1 - alpha) * old_score
        self.concept_understanding_scores[concept] = new_score

    def _update_semantic_connections(self, concept: str, quality: float):
        """更新语义网络连接"""
        if not hasattr(self.semantic_network, 'semantic_network'):
            return

        network = self.semantic_network.semantic_network

        # 更新与当前概念的连接
        if concept in network:
            for neighbor in network[concept]:
                current_strength = network[concept][neighbor]
                new_strength = self._calculate_updated_strength(current_strength, quality)
                network[concept][neighbor] = new_strength
                if neighbor in network and concept in network[neighbor]:
                    network[neighbor][concept] = new_strength

    def _calculate_updated_strength(self, current_strength: float, quality: float) -> float:
        """计算更新后的连接强度"""
        # 高质量回答增强连接，低质量回答减弱连接
        strength_change = (quality - 0.5) * 0.3  # 基于质量调整

        new_strength = current_strength + strength_change
        new_strength = max(self.update_parameters['min_connection_strength'],
                          min(self.update_parameters['max_connection_strength'], new_strength))

        return new_strength

    def _process_follow_up_answers(self, concept: str, follow_up_answers: Dict):
        """处理追问回答"""
        for follow_up_type, answer in follow_up_answers.items():
            if answer:
                # 追问回答提供额外信息，可以增强理解
                follow_up_quality = self.calculate_answer_quality(concept, answer)
                bonus_quality = min(0.2, follow_up_quality * 0.3)  # 最多0.2的加成

                current_quality = self.answer_quality_cache.get(concept, 0)
                enhanced_quality = min(1.0, current_quality + bonus_quality)
                self.answer_quality_cache[concept] = enhanced_quality

                # 更新理解分数
                self._update_concept_understanding(concept, enhanced_quality)

    def get_concept_understanding_report(self) -> Dict:
        """获取概念理解报告"""
        return {
            'concept_scores': dict(self.concept_understanding_scores),
            'overall_understanding': self._calculate_overall_understanding(),
            'strong_areas': self._identify_strong_areas(),
            'weak_areas': self._identify_weak_areas()
        }

    def _calculate_overall_understanding(self) -> float:
        """计算总体理解水平"""
        if not self.concept_understanding_scores:
            return 0.0
        return sum(self.concept_understanding_scores.values()) / len(self.concept_understanding_scores)

    def _identify_strong_areas(self) -> List[str]:
        """识别强势领域"""
        strong_threshold = 0.7
        return [concept for concept, score in self.concept_understanding_scores.items()
                if score >= strong_threshold]

    def _identify_weak_areas(self) -> List[str]:
        """识别弱势领域"""
        weak_threshold = 0.4
        return [concept for concept, score in self.concept_understanding_scores.items()
                if score <= weak_threshold]