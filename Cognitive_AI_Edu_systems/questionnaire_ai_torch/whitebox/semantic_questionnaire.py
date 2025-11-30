"""
语义网络问卷分析器
整合白箱分析流程
"""
import numpy as np
from typing import Dict
from questionnaire_ai_torch.whitebox.user_network_builder import create_user_network_builder
from questionnaire_ai_torch.whitebox.network_analyzer import create_network_analyzer
from questionnaire_ai_torch.whitebox.whitebox_mapper import create_whitebox_mapper

class SemanticQuestionnaireAnalyzer:
    """语义网络问卷分析器"""

    def __init__(self):
        self.user_network_builder = create_user_network_builder()
        self.network_analyzer = create_network_analyzer()
        self.whitebox_mapper = create_whitebox_mapper()

    def analyze_questionnaire_whitebox(self, user_responses: Dict) -> Dict:
        """
        白箱问卷分析

        Args:
            user_responses: 用户问卷回答

        Returns:
            完整的分析结果
        """
        print("🎯 开始白箱问卷分析...")

        # 1. 构建用户概念网络
        user_network_result = self.user_network_builder.build_user_network_from_responses(user_responses)

        if not user_network_result.get('success', False):
            return self._get_fallback_analysis(user_responses)

        # 2. 分析认知风格
        learning_style_answers = user_responses.get('learning_style', {})
        cognitive_style = self.network_analyzer.analyze_cognitive_style(
            user_network_result['network_features'],
            learning_style_answers
        )

        # 3. 生成个性化配置
        user_info = user_responses.get('user_info', {})
        personalized_config = self.whitebox_mapper.generate_personalized_config(
            cognitive_style,
            user_network_result,
            user_info
        )

        # 4. 计算总体置信度
        overall_confidence = self._calculate_overall_confidence(
            user_network_result,
            cognitive_style,
            personalized_config
        )

        return {
            'success': True,
            'components': {
                'user_network': user_network_result,
                'learning_style': cognitive_style,
                'concept_understanding': {
                    'overall_understanding': np.mean(list(user_network_result['understanding_levels'].values())),
                    'concept_analysis': user_network_result['understanding_levels'],
                    'knowledge_structure': self._analyze_knowledge_structure(user_network_result)
                }
            },
            'personalized_config': personalized_config,
            'overall_confidence': overall_confidence,
            'analysis_method': 'whitebox_semantic_network'
        }

    def _analyze_knowledge_structure(self, user_network_result: Dict) -> Dict:
        """分析知识结构"""
        network_features = user_network_result.get('network_features', {})
        understanding_levels = user_network_result.get('understanding_levels', {})

        # 基于网络特征分类知识结构
        density = network_features.get('density', 0.3)
        modularity = network_features.get('modularity', 0.5)
        cross_domain = network_features.get('cross_domain_ratio', 0.3)

        if density > 0.6 and modularity < 0.4:
            structure_type = "密集整合型"
        elif modularity > 0.6 and density < 0.4:
            structure_type = "模块分化型"
        elif cross_domain > 0.5:
            structure_type = "跨领域连接型"
        elif density > 0.5 and modularity > 0.5:
            structure_type = "平衡网络型"
        else:
            structure_type = "发展中的知识结构"

        return {
            'structure_type': structure_type,
            'connectivity_strength': network_features.get('average_strength', 0.4),
            'structural_complexity': min(1.0, network_features.get('node_count', 0) / 15)
        }

    def _calculate_overall_confidence(self, user_network: Dict, cognitive_style: Dict,
                                      personalized_config: Dict) -> float:
        """计算总体置信度"""
        confidence_factors = []

        # 1. 网络质量置信度
        network_features = user_network.get('network_features', {})
        node_count = network_features.get('node_count', 0)
        if node_count >= 8:
            confidence_factors.append(0.8)
        elif node_count >= 5:
            confidence_factors.append(0.6)
        else:
            confidence_factors.append(0.4)

        # 2. 理解水平方差置信度
        understanding_levels = user_network.get('understanding_levels', {})
        if understanding_levels:
            variance = np.var(list(understanding_levels.values()))
            # 适中的方差表示有区分度，过高或过低都不好
            variance_confidence = 1.0 - abs(variance - 0.1) * 5  # 0.1附近最优
            confidence_factors.append(max(0.3, variance_confidence))
        else:
            confidence_factors.append(0.3)

        # 3. 配置合理性置信度
        concept_priorities = personalized_config.get('concept_priorities', [])
        if len(concept_priorities) >= 5:
            priority_scores = [p['priority_score'] for p in concept_priorities]
            score_variance = np.var(priority_scores)
            # 优先级应该有合理分布
            distribution_confidence = 1.0 - min(1.0, score_variance * 10)
            confidence_factors.append(max(0.4, distribution_confidence))
        else:
            confidence_factors.append(0.3)

        # 计算平均置信度
        overall_confidence = np.mean(confidence_factors) if confidence_factors else 0.5

        return min(0.95, max(0.3, overall_confidence))

    def _get_fallback_analysis(self, user_responses: Dict) -> Dict:
        """获取回退分析结果"""
        print("⚠️ 使用回退分析方案")

        # 简单的基于选择题的分析
        learning_style_answers = user_responses.get('learning_style', {})

        return {
            'success': True,
            'components': {
                'learning_style': {
                    'parameters': {
                        'focus_strength': 0.6,
                        'exploration_tendency': 0.5,
                        'memory_persistence': 0.5,
                        'abstraction_ability': 0.5,
                        'cross_domain_facility': 0.4
                    },
                    'style_classification': '标准学习型',
                    'identified_strengths': ['均衡发展'],
                    'learning_recommendations': ['采用标准学习方法', '注重基础概念掌握']
                },
                'concept_understanding': {
                    'overall_understanding': 0.5,
                    'knowledge_structure': {
                        'structure_type': '标准知识结构',
                        'connectivity_strength': 0.5,
                        'structural_complexity': 0.5
                    }
                }
            },
            'personalized_config': {
                'concept_priorities': [],
                'recommended_strategies': ['均衡学习法', '渐进式学习'],
                'difficulty_adjustment': 1.0,
                'focus_areas': [],
                'learning_pace': '标准节奏'
            },
            'overall_confidence': 0.4,
            'analysis_method': 'fallback_analysis'
        }


def create_semantic_analyzer() -> SemanticQuestionnaireAnalyzer:
    """创建语义分析器实例"""
    return SemanticQuestionnaireAnalyzer()