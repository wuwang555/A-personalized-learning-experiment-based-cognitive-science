"""
问卷分析核心 - 完全修复版本
"""

from typing import Dict, Any
import numpy as np

# 🆕 直接导入参数映射器类
try:
    from questionnaire_ai_torch.core.parameter_mapper import ParameterMapper
    PARAMETER_MAPPER_AVAILABLE = True
except ImportError:
    print("⚠️ 参数映射器不可用，使用默认分析")
    PARAMETER_MAPPER_AVAILABLE = False


class QuestionnaireAnalyzer:
    """问卷分析器 - 完全修复版本"""

    def __init__(self):
        self.analysis_method = "direct_mapping"  # 使用直接映射方法
        # 🆕 初始化参数映射器实例
        if PARAMETER_MAPPER_AVAILABLE:
            self.parameter_mapper = ParameterMapper()
        else:
            self.parameter_mapper = None

    def analyze_complete_questionnaire(self, user_responses: Dict) -> Dict:
        """
        分析完整问卷 - 完全修复版本

        Args:
            user_responses: 用户问卷回答

        Returns:
            分析结果
        """
        print("🎯 开始问卷分析 (直接映射方法)...")

        try:
            # 🆕 使用参数映射器 - 修正方法名
            if PARAMETER_MAPPER_AVAILABLE and self.parameter_mapper:
                learning_style_answers = user_responses.get('learning_style', {})
                # 🎯 修正：使用正确的方法名 map_learning_style_responses
                cognitive_params = self.parameter_mapper.map_learning_style_responses(learning_style_answers)
                print("✅ 使用参数映射器分析学习风格")
            else:
                # 回退到简单映射
                cognitive_params = self._simple_parameter_mapping(user_responses.get('learning_style', {}))
                print("⚠️ 使用简单参数映射")

            # 🆕 修复概念理解分析
            concept_understanding = self._analyze_concept_understanding_fixed(user_responses)

            # 🆕 生成个性化配置
            personalized_config = self._generate_personalized_config_fixed(cognitive_params, concept_understanding)

            # 分类学习风格
            style_classification = self._classify_learning_style_fixed(cognitive_params)

            return {
                'success': True,
                'components': {
                    'learning_style': {
                        'parameters': cognitive_params,
                        'style_classification': style_classification,
                        'identified_strengths': self._identify_strengths_fixed(cognitive_params),
                        'learning_recommendations': self._generate_recommendations_fixed(cognitive_params, style_classification)
                    },
                    'concept_understanding': concept_understanding
                },
                'personalized_config': personalized_config,
                'overall_confidence': 0.7,  # 🆕 固定置信度
                'analysis_method': self.analysis_method
            }

        except Exception as e:
            print(f"❌ 问卷分析错误: {e}")
            return self._get_fallback_result()

    def _simple_parameter_mapping(self, learning_style_answers: Dict) -> Dict:
        """简单参数映射 - 修复版本"""
        print("🔧 使用简单参数映射...")

        # 基于用户选择的A选项数量来设置参数
        a_count = sum(1 for answer in learning_style_answers.values()
                     if answer == 'A' or (isinstance(answer, list) and 'A' in answer))
        total_questions = len(learning_style_answers)

        if total_questions == 0:
            return self._get_default_parameters()

        a_ratio = a_count / total_questions

        # 🆕 修复：如果用户主要选择A，应该显示高专注力
        if a_ratio > 0.7:
            # 深度专注型
            return {
                'focus_strength': 0.8 + np.random.normal(0, 0.05),
                'exploration_tendency': 0.2 + np.random.normal(0, 0.05),
                'memory_persistence': 0.7 + np.random.normal(0, 0.05),
                'abstraction_ability': 0.6 + np.random.normal(0, 0.05),
                'cross_domain_facility': 0.3 + np.random.normal(0, 0.05)
            }
        else:
            # 使用基于比例的计算
            return {
                'focus_strength': 0.3 + a_ratio * 0.5,
                'exploration_tendency': 0.7 - a_ratio * 0.3,
                'memory_persistence': 0.5 + a_ratio * 0.2,
                'abstraction_ability': 0.4 + a_ratio * 0.3,
                'cross_domain_facility': 0.6 - a_ratio * 0.2
            }

    def _analyze_concept_understanding_fixed(self, user_responses: Dict) -> Dict:
        """修复的概念理解分析"""
        concept_descriptions = user_responses.get('concept_descriptions', {})

        if not concept_descriptions:
            return {
                'overall_understanding': 0.5,
                'concept_analysis': {},
                'knowledge_structure': {'structure_type': '基础型', 'connectivity_strength': 0.5, 'structural_complexity': 0.5}
            }

        # 🆕 简化分析：基于描述长度和质量
        understanding_levels = {}
        total_understanding = 0

        for concept, description in concept_descriptions.items():
            # 简单评分：描述长度和质量
            length_score = min(1.0, len(description) / 200)  # 200字为满分
            quality_indicators = ['原理', '应用', '理解', '学习', '技术', '方法', '核心']
            quality_score = sum(1 for indicator in quality_indicators if indicator in description) / len(quality_indicators)

            understanding = (length_score * 0.6 + quality_score * 0.4)
            understanding_levels[concept] = min(0.9, max(0.3, understanding))
            total_understanding += understanding_levels[concept]

        overall_understanding = total_understanding / len(concept_descriptions) if concept_descriptions else 0.5

        return {
            'overall_understanding': overall_understanding,
            'concept_analysis': understanding_levels,
            'knowledge_structure': {
                'structure_type': '技术应用型' if overall_understanding > 0.6 else '发展中的知识结构',
                'connectivity_strength': overall_understanding,
                'structural_complexity': min(1.0, len(concept_descriptions) / 10)
            }
        }

    def _generate_personalized_config_fixed(self, cognitive_params: Dict, concept_understanding: Dict) -> Dict:
        """修复的个性化配置生成"""
        # 🆕 简单的概念优先级计算
        concept_analysis = concept_understanding.get('concept_analysis', {})
        priorities = []

        for concept, understanding in concept_analysis.items():
            # 理解度越低，优先级越高
            priority_score = 1.0 - understanding
            priorities.append({
                'concept': concept,
                'priority_score': priority_score,
                'current_understanding': understanding,
                'suggested_focus': '基础概念理解' if understanding < 0.4 else '应用场景学习'
            })

        # 按优先级排序
        priorities.sort(key=lambda x: x['priority_score'], reverse=True)

        return {
            'concept_priorities': priorities[:10],  # 只返回前10个
            'recommended_strategies': self._get_strategies_fixed(cognitive_params),
            'difficulty_adjustment': self._get_difficulty_fixed(cognitive_params),
            'focus_areas': self._get_focus_areas_fixed(priorities)
        }

    def _classify_learning_style_fixed(self, params: Dict) -> str:
        """修复的学习风格分类"""
        focus = params['focus_strength']
        exploration = params['exploration_tendency']

        if focus > 0.7 and exploration < 0.4:
            return "深度专注型"
        elif exploration > 0.7 and focus < 0.4:
            return "广泛探索型"
        elif params['abstraction_ability'] > 0.7:
            return "抽象思维型"
        elif params['cross_domain_facility'] > 0.7:
            return "跨领域整合型"
        elif focus > 0.6 and exploration > 0.6:
            return "平衡适应型"
        else:
            return "综合发展型"

    def _identify_strengths_fixed(self, params: Dict) -> list:
        """修复的优势识别"""
        strengths = []
        if params['focus_strength'] > 0.6:
            strengths.append("深度专注")
        if params['exploration_tendency'] > 0.6:
            strengths.append("广泛探索")
        if params['memory_persistence'] > 0.6:
            strengths.append("持久记忆")
        if params['abstraction_ability'] > 0.6:
            strengths.append("抽象思维")
        if params['cross_domain_facility'] > 0.6:
            strengths.append("跨领域思考")

        return strengths if strengths else ["均衡发展"]

    def _generate_recommendations_fixed(self, params: Dict, style: str) -> list:
        """修复的学习建议生成"""
        recommendations = []

        # 基于风格的建议
        style_recommendations = {
            "深度专注型": ["采用深度学习方法，逐个攻克核心概念", "建立详细的知识图谱"],
            "广泛探索型": ["采用广度优先的学习策略", "多参与跨领域的学习活动"],
            "抽象思维型": ["注重原理和模式的学习", "多进行抽象问题的思考"],
            "跨领域整合型": ["发挥跨领域联想优势", "参与多学科交叉项目"],
            "平衡适应型": ["结合深度和广度的平衡学习策略", "根据内容调整学习方法"],
            "综合发展型": ["全面发展各项认知能力", "尝试不同的学习策略"]
        }

        recommendations.extend(style_recommendations.get(style, ["采用个性化学习策略"]))

        # 基于具体参数的建议
        if params['focus_strength'] < 0.4:
            recommendations.append("建议进行专注力训练，如番茄工作法")
        if params['cross_domain_facility'] < 0.4:
            recommendations.append("尝试在不同领域间建立联系")

        return recommendations

    def _get_strategies_fixed(self, params: Dict) -> list:
        """修复的策略选择"""
        strategies = []
        if params['focus_strength'] > 0.6:
            strategies.append("深度学习方法")
        if params['exploration_tendency'] > 0.6:
            strategies.append("广度探索法")
        if params['abstraction_ability'] > 0.6:
            strategies.append("原理归纳法")

        return strategies if strategies else ["均衡学习法", "渐进式学习"]

    def _get_difficulty_fixed(self, params: Dict) -> float:
        """修复的难度调整"""
        avg_ability = (params['focus_strength'] + params['abstraction_ability'] + params['memory_persistence']) / 3
        if avg_ability > 0.7:
            return 1.2
        elif avg_ability > 0.5:
            return 1.0
        else:
            return 0.8

    def _get_focus_areas_fixed(self, priorities: list) -> list:
        """修复的重点区域"""
        return [{'concept': p['concept'], 'priority': p['priority_score']} for p in priorities[:3]]

    def _get_default_parameters(self) -> Dict:
        """获取默认参数"""
        return {
            'focus_strength': 0.5,
            'exploration_tendency': 0.5,
            'memory_persistence': 0.5,
            'abstraction_ability': 0.5,
            'cross_domain_facility': 0.5
        }

    def _get_fallback_result(self) -> Dict:
        """获取回退结果"""
        return {
            'success': False,
            'components': {
                'learning_style': {
                    'parameters': self._get_default_parameters(),
                    'style_classification': '标准型',
                    'identified_strengths': ['适应性'],
                    'learning_recommendations': ['采用标准学习策略']
                },
                'concept_understanding': {
                    'overall_understanding': 0.5,
                    'knowledge_structure': {
                        'structure_type': '基础型',
                        'connectivity_strength': 0.5,
                        'structural_complexity': 0.5
                    }
                }
            },
            'personalized_config': {
                'concept_priorities': [],
                'recommended_strategies': ['标准学习法'],
                'difficulty_adjustment': 1.0,
                'focus_areas': []
            },
            'overall_confidence': 0.3,
            'fallback_used': True
        }


def create_questionnaire_analyzer() -> QuestionnaireAnalyzer:
    """创建问卷分析器实例"""
    return QuestionnaireAnalyzer()