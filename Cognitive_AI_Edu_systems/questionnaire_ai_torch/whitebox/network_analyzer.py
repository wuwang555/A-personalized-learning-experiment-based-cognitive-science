"""
网络结构特征分析器
分析用户概念网络的结构特征并提取认知指标
"""

import numpy as np
from typing import Dict, List, Any
from collections import defaultdict


class NetworkAnalyzer:
    """网络结构特征分析器"""

    def __init__(self):
        self.feature_weights = {
            'focus_strength': {
                'density': 0.3,
                'average_strength': 0.4,
                'understanding_variance': -0.3  # 负权重：理解方差小表示专注
            },
            'exploration_tendency': {
                'cross_domain_ratio': 0.5,
                'node_count': 0.3,
                'density': 0.2
            },
            'memory_persistence': {
                'average_strength': 0.6,
                'centrality_strength': 0.4
            },
            'abstraction_ability': {
                'modularity': 0.4,
                'cross_domain_ratio': 0.3,
                'centrality_degree': 0.3
            },
            'cross_domain_facility': {
                'cross_domain_ratio': 0.7,
                'modularity': 0.3
            }
        }

    def analyze_cognitive_style(self, network_features: Dict, learning_style_answers: Dict = None) -> Dict:
        """
        基于网络特征分析认知风格

        Args:
            network_features: 网络结构特征
            learning_style_answers: 学习风格选择题答案

        Returns:
            认知风格分析结果
        """
        print("🔍 分析认知风格...")

        # 提取基础特征
        base_features = self._extract_base_features(network_features)

        # 计算认知参数
        cognitive_params = self._calculate_cognitive_parameters(base_features)

        # 如果提供学习风格答案，进行融合
        if learning_style_answers:
            cognitive_params = self._fuse_with_learning_style(cognitive_params, learning_style_answers)

        # 分类学习风格
        style_classification = self._classify_learning_style(cognitive_params)

        # 识别优势
        strengths = self._identify_strengths(cognitive_params)

        # 生成学习建议
        recommendations = self._generate_learning_recommendations(cognitive_params, style_classification)

        return {
            'parameters': cognitive_params,
            'style_classification': style_classification,
            'identified_strengths': strengths,
            'learning_recommendations': recommendations,
            'analysis_method': 'whitebox_network_analysis'
        }

    def _extract_base_features(self, network_features: Dict) -> Dict:
        """提取基础特征值"""
        return {
            'density': network_features.get('density', 0.3),
            'average_strength': network_features.get('average_strength', 0.4),
            'understanding_variance': network_features.get('understanding_variance', 0.2),
            'cross_domain_ratio': network_features.get('cross_domain_ratio', 0.3),
            'node_count': min(1.0, network_features.get('node_count', 0) / 20),  # 归一化
            'modularity': network_features.get('modularity', 0.5),
            'centrality_degree': network_features.get('centrality', {}).get('degree_centrality', 0.5),
            'centrality_strength': network_features.get('centrality', {}).get('strength_centrality', 0.5)
        }

    def _calculate_cognitive_parameters(self, features: Dict) -> Dict:
        """计算认知参数 - 修复版本"""
        params = {}

        for param, weights in self.feature_weights.items():
            param_value = 0.0
            total_weight = 0.0

            for feature, weight in weights.items():
                if feature in features:
                    param_value += features[feature] * weight
                    total_weight += abs(weight)  # 使用绝对值计算总权重

            if total_weight > 0:
                normalized_value = param_value / total_weight
            else:
                normalized_value = 0.5  # 默认值

            # 🆕 修复：确保参数在合理范围内
            final_value = max(0.1, min(0.9, normalized_value))

            # 🆕 添加更多随机变异，避免过于均匀
            random_variation = np.random.normal(0, 0.08)  # 增加变异
            final_value = max(0.1, min(0.9, final_value + random_variation))

            params[param] = final_value

        # 🆕 调试信息
        print("认知参数计算:")
        for param, value in params.items():
            print(f"  {param}: {value:.3f}")

        return params

    def _fuse_with_learning_style(self, cognitive_params: Dict, learning_style_answers: Dict) -> Dict:
        """与学习风格答案融合"""
        # 简单的答案映射规则
        answer_insights = self._analyze_learning_style_answers(learning_style_answers)

        # 加权融合
        fused_params = {}
        for param, cognitive_value in cognitive_params.items():
            style_value = answer_insights.get(param, cognitive_value)

            # 网络分析权重0.7，问卷权重0.3
            fused_value = cognitive_value * 0.7 + style_value * 0.3
            fused_params[param] = max(0.1, min(0.9, fused_value))

        return fused_params

    def _analyze_learning_style_answers(self, answers: Dict) -> Dict:
        """分析学习风格选择题答案"""
        insights = {
            'focus_strength': 0.5,
            'exploration_tendency': 0.5,
            'memory_persistence': 0.5,
            'abstraction_ability': 0.5,
            'cross_domain_facility': 0.5
        }

        # 简单的答案解析逻辑
        for question_id, answer in answers.items():
            if question_id == 'focus_1':
                if answer == 'A':
                    insights['focus_strength'] = 0.8
                    insights['exploration_tendency'] = 0.2
                elif answer == 'B':
                    insights['focus_strength'] = 0.3
                    insights['exploration_tendency'] = 0.7
                elif answer == 'C':
                    insights['focus_strength'] = 0.6
                    insights['exploration_tendency'] = 0.5

            elif question_id == 'focus_2':
                if answer == 'A':
                    insights['focus_strength'] = 0.9
                    insights['memory_persistence'] = 0.8
                elif answer == 'B':
                    insights['focus_strength'] = 0.6
                    insights['memory_persistence'] = 0.6

            elif question_id == 'explore_1':
                if answer == 'A':
                    insights['exploration_tendency'] = 0.3
                    insights['abstraction_ability'] = 0.7
                elif answer == 'B':
                    insights['exploration_tendency'] = 0.7
                    insights['abstraction_ability'] = 0.6
                elif answer == 'D':
                    insights['exploration_tendency'] = 0.8
                    insights['cross_domain_facility'] = 0.8

        return insights

    def _classify_learning_style(self, params: Dict) -> str:
        """分类学习风格"""
        focus = params['focus_strength']
        exploration = params['exploration_tendency']
        abstraction = params['abstraction_ability']

        if focus > 0.7 and exploration < 0.4:
            return "深度专注型"
        elif exploration > 0.7 and focus < 0.4:
            return "广泛探索型"
        elif abstraction > 0.7:
            return "抽象思维型"
        elif params['cross_domain_facility'] > 0.7:
            return "跨领域整合型"
        elif focus > 0.6 and exploration > 0.6:
            return "平衡适应型"
        else:
            return "综合发展型"

    def _identify_strengths(self, params: Dict) -> List[str]:
        """识别认知优势"""
        strengths = []
        threshold = 0.65

        if params['focus_strength'] > threshold:
            strengths.append("深度专注")
        if params['exploration_tendency'] > threshold:
            strengths.append("广泛探索")
        if params['memory_persistence'] > threshold:
            strengths.append("持久记忆")
        if params['abstraction_ability'] > threshold:
            strengths.append("抽象思维")
        if params['cross_domain_facility'] > threshold:
            strengths.append("跨领域思考")

        if not strengths:
            strengths.append("均衡发展")

        return strengths

    def _generate_learning_recommendations(self, params: Dict, style: str) -> List[str]:
        """生成学习建议"""
        recommendations = []

        # 基于风格的建议
        style_recommendations = {
            "深度专注型": [
                "建议采用深度学习方法，逐个攻克核心概念",
                "建立详细的知识图谱，注重概念间的深层联系",
                "定期进行知识巩固和深度反思"
            ],
            "广泛探索型": [
                "采用广度优先的学习策略，建立广泛的知识联系",
                "多参与跨领域的学习活动",
                "使用思维导图工具整理知识结构"
            ],
            "抽象思维型": [
                "注重原理和模式的学习",
                "多进行抽象问题的思考和解决",
                "尝试将具体问题抽象化处理"
            ],
            "跨领域整合型": [
                "发挥跨领域联想优势，建立知识迁移",
                "参与多学科交叉项目",
                "注重通用原理和方法论的学习"
            ],
            "平衡适应型": [
                "结合深度和广度的平衡学习策略",
                "根据具体学习内容调整学习方法",
                "建立灵活的学习计划"
            ],
            "综合发展型": [
                "全面发展各项认知能力",
                "尝试不同的学习方法和策略",
                "注重学习过程的反思和调整"
            ]
        }

        recommendations.extend(style_recommendations.get(style, ["采用个性化学习策略"]))

        # 基于具体参数的建议
        if params['focus_strength'] < 0.4:
            recommendations.append("建议进行专注力训练，如番茄工作法")
        if params['memory_persistence'] < 0.4:
            recommendations.append("推荐使用间隔重复记忆方法")
        if params['cross_domain_facility'] < 0.4:
            recommendations.append("尝试在不同领域间建立联系")

        return recommendations


def create_network_analyzer() -> NetworkAnalyzer:
    """创建网络分析器实例"""
    return NetworkAnalyzer()