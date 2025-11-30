# 新建文件: residual_calibrator.py
"""
残差式参数校准器 - 基于用户回答质量动态调整学习参数
"""

import numpy as np
from typing import Dict, List, Tuple
from collections import defaultdict


class ResidualCalibrator:
    """残差式参数校准器"""

    def __init__(self):
        self.baseline_parameters = None
        self.current_residuals = defaultdict(float)
        self.concept_quality_scores = {}
        self.follow_up_insights = {}

        # 残差权重配置 - 基于概念类型
        self.residual_weights = {
            'principle': {
                'focus_strength': 0.3,
                'abstraction_ability': 0.7,
                'cross_domain_facility': 0.5,
                'exploration_tendency': 0.2,
                'memory_persistence': 0.3
            },
            'technical': {
                'focus_strength': 0.6,
                'memory_persistence': 0.4,
                'exploration_tendency': 0.3,
                'abstraction_ability': 0.4,
                'cross_domain_facility': 0.3
            },
            'application': {
                'exploration_tendency': 0.6,
                'cross_domain_facility': 0.5,
                'focus_strength': 0.4,
                'memory_persistence': 0.5,
                'abstraction_ability': 0.4
            }
        }

        # 质量到残差的映射函数
        self.quality_to_residual = {
            'high': 0.15,  # 高质量：正向修正
            'medium': 0.05,  # 中等质量：轻微修正
            'low': -0.1,  # 低质量：负向修正
            'very_low': -0.2  # 很低质量：较大负向修正
        }

    def set_baseline(self, baseline_params: Dict):
        """设置基准参数"""
        self.baseline_parameters = baseline_params.copy()
        self.current_residuals.clear()

    def analyze_concept_description(self, concept: str, description: str,
                                    concept_type: str = 'technical') -> Dict:
        """分析概念描述并计算残差"""

        # 计算描述质量
        quality_score = self._calculate_description_quality(description)
        quality_level = self._map_quality_level(quality_score)

        # 基于概念类型和质量计算残差
        residual = self._calculate_residual(quality_level, concept_type)

        # 记录分析结果
        self.concept_quality_scores[concept] = {
            'quality_score': quality_score,
            'quality_level': quality_level,
            'residual': residual,
            'concept_type': concept_type
        }

        # 更新累计残差
        for param, value in residual.items():
            self.current_residuals[param] += value

        return residual

    def analyze_follow_up_answer(self, concept: str, question_type: str,
                                 answer: str) -> Dict:
        """分析追问回答并计算额外残差"""

        follow_up_quality = self._calculate_follow_up_quality(answer, question_type)
        bonus_residual = self._calculate_follow_up_bonus(follow_up_quality, question_type)

        # 记录追问洞察
        self.follow_up_insights[f"{concept}_{question_type}"] = {
            'quality': follow_up_quality,
            'bonus_residual': bonus_residual
        }

        # 更新残差
        for param, value in bonus_residual.items():
            self.current_residuals[param] += value

        return bonus_residual

    def get_calibrated_parameters(self) -> Dict:
        """获取校准后的参数"""
        if self.baseline_parameters is None:
            raise ValueError("基准参数未设置")

        calibrated = {}
        for param, baseline_value in self.baseline_parameters.items():
            residual = self.current_residuals.get(param, 0)
            # 应用残差修正，限制在合理范围内
            calibrated_value = baseline_value + residual
            calibrated[param] = max(0.1, min(0.9, calibrated_value))

        return calibrated

    def _calculate_description_quality(self, description: str) -> float:
        """计算描述质量分数"""
        if len(description) < 15:
            return 0.2

        # 多维度质量评估
        length_score = min(1.0, len(description) / 200)

        # 检测关键词覆盖（简化版）
        keyword_indicators = ['因为', '所以', '例如', '应用', '原理', '定义']
        keyword_score = sum(1 for indicator in keyword_indicators
                            if indicator in description) / len(keyword_indicators)

        # 结构复杂度
        sentence_count = description.count('。') + description.count('，')
        structure_score = min(1.0, sentence_count / 5)

        # 综合质量分数
        quality = 0.4 * length_score + 0.4 * keyword_score + 0.2 * structure_score
        return min(1.0, quality)

    def _map_quality_level(self, quality_score: float) -> str:
        """映射质量等级"""
        if quality_score >= 0.7:
            return 'high'
        elif quality_score >= 0.5:
            return 'medium'
        elif quality_score >= 0.3:
            return 'low'
        else:
            return 'very_low'

    def _calculate_residual(self, quality_level: str, concept_type: str) -> Dict:
        """基于质量和概念类型计算残差"""
        base_residual = self.quality_to_residual.get(quality_level, 0)
        type_weights = self.residual_weights.get(concept_type,
                                                 self.residual_weights['technical'])

        residual = {}
        for param, weight in type_weights.items():
            residual[param] = base_residual * weight

        return residual

    def _calculate_follow_up_quality(self, answer: str, question_type: str) -> float:
        """计算追问回答质量"""
        if not answer or len(answer) < 10:
            return 0.2

        # 基于追问类型的质量评估
        if question_type == 'definition_clarification':
            clarity_indicators = ['明确', '准确', '具体来说', '定义为']
            score = sum(1 for indicator in clarity_indicators
                        if indicator in answer) / len(clarity_indicators)
        elif question_type == 'application_example':
            example_indicators = ['例如', '比如', '实际中', '场景']
            score = sum(1 for indicator in example_indicators
                        if indicator in answer) / len(example_indicators)
        else:
            score = min(1.0, len(answer) / 100)

        return score

    def _calculate_follow_up_bonus(self, quality: float, question_type: str) -> Dict:
        """计算追问奖励残差"""
        base_bonus = quality * 0.1  # 最大0.1的奖励

        # 基于追问类型分配奖励
        if question_type == 'definition_clarification':
            return {'focus_strength': base_bonus * 0.7, 'abstraction_ability': base_bonus * 0.3}
        elif question_type == 'application_example':
            return {'exploration_tendency': base_bonus * 0.6, 'cross_domain_facility': base_bonus * 0.4}
        elif question_type == 'principle_understanding':
            return {'abstraction_ability': base_bonus * 0.8, 'focus_strength': base_bonus * 0.2}
        else:
            return {'exploration_tendency': base_bonus * 0.5, 'cross_domain_facility': base_bonus * 0.5}

    def get_calibration_report(self) -> Dict:
        """获取校准报告"""
        return {
            'baseline_parameters': self.baseline_parameters,
            'current_residuals': dict(self.current_residuals),
            'calibrated_parameters': self.get_calibrated_parameters(),
            'concept_analyses': self.concept_quality_scores,
            'follow_up_insights': self.follow_up_insights,
            'total_concepts': len(self.concept_quality_scores),
            'calibration_strength': self._calculate_calibration_strength()
        }

    def _calculate_calibration_strength(self) -> float:
        """计算校准强度"""
        if not self.baseline_parameters:
            return 0.0

        total_change = 0
        for param, baseline in self.baseline_parameters.items():
            calibrated = self.get_calibrated_parameters()[param]
            total_change += abs(calibrated - baseline)

        avg_change = total_change / len(self.baseline_parameters)
        return min(1.0, avg_change * 3)  # 归一化到0-1