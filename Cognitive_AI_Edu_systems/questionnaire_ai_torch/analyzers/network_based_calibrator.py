"""基于语义网络的参数校准器"""
from typing import Dict
from collections import defaultdict
from questionnaire_ai_torch.core.semantic_answer_analyzer import SemanticAnswerAnalyzer

class NetworkBasedCalibrator:
    def __init__(self, semantic_network):
        self.semantic_network = semantic_network
        self.answer_analyzer = SemanticAnswerAnalyzer(semantic_network)
        self.baseline_parameters = None

        # 深度等级到参数调整的映射
        self.depth_adjustments = {
            'deep': {
                'focus_strength': +0.06,
                'abstraction_ability': +0.08,
                'cross_domain_facility': +0.05,
                'exploration_tendency': +0.04,
                'memory_persistence': +0.03
            },
            'medium': {
                'focus_strength': +0.02,
                'abstraction_ability': +0.03,
                'cross_domain_facility': +0.02,
                'exploration_tendency': +0.01,
                'memory_persistence': +0.01
            },
            'shallow': {
                'focus_strength': -0.03,
                'abstraction_ability': -0.04,
                'cross_domain_facility': -0.02,
                'exploration_tendency': -0.01,
                'memory_persistence': -0.02
            }
        }

    def set_baseline(self, baseline_params: Dict):
        """设置基准参数"""
        self.baseline_parameters = baseline_params.copy()
        self.current_adjustments = defaultdict(float)

    def analyze_concept_response(self, concept: str, answer: str) -> Dict:
        """分析概念回答并计算参数调整"""
        if not self.baseline_parameters:
            raise ValueError("请先设置基准参数")

        # 分析回答深度
        analysis = self.answer_analyzer.analyze_answer_depth(concept, answer)
        depth_level = analysis['depth_level']

        # 获取对应的参数调整
        adjustments = self.depth_adjustments[depth_level]

        # 应用调整
        for param, adjustment in adjustments.items():
            self.current_adjustments[param] += adjustment

        return {
            'analysis': analysis,
            'adjustments': adjustments,
            'depth_level': depth_level
        }

    def get_calibrated_parameters(self) -> Dict:
        """获取校准后的参数"""
        if not self.baseline_parameters:
            raise ValueError("基准参数未设置")

        calibrated = {}
        for param, baseline_value in self.baseline_parameters.items():
            adjustment = self.current_adjustments.get(param, 0)
            calibrated_value = baseline_value + adjustment
            # 确保在有效范围内
            calibrated[param] = max(0.1, min(0.9, calibrated_value))

        return calibrated

    def get_calibration_report(self) -> Dict:
        """获取校准报告"""
        return {
            'baseline_parameters': self.baseline_parameters,
            'current_adjustments': dict(self.current_adjustments),
            'calibrated_parameters': self.get_calibrated_parameters(),
            'calibration_strength': self._calculate_calibration_strength()
        }

    def _calculate_calibration_strength(self) -> float:
        """计算校准强度"""
        if not self.baseline_parameters:
            return 0.0

        total_change = 0
        calibrated = self.get_calibrated_parameters()
        for param, baseline in self.baseline_parameters.items():
            total_change += abs(calibrated[param] - baseline)

        return min(1.0, total_change / len(self.baseline_parameters) * 2)