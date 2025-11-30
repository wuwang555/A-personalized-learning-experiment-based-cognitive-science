"""
data_transformers/questionnaire_transformer.py
问卷数据转换器 - 处理增强问卷到标准格式的转换
"""
from typing import Dict, Any, List
import numpy as np
import sys
import traceback
from .parameter_validator import ParameterValidator

class QuestionnaireTransformer:
    """问卷数据转换器 - 统一处理数据格式转换"""

    def __init__(self):
        self.validator = ParameterValidator()
        self._install_transformer_error_handler()

    def _install_transformer_error_handler(self):
        """安装转换器错误处理器"""
        # 这个处理器专门处理转换过程中的 _ensure_numeric_parameters 错误
        pass  # 现在由 ParameterValidator 统一处理

    def transform_enhanced_to_standard(self, enhanced_report: Dict) -> Dict:
        """将增强问卷报告转换为标准格式 - 带全局错误处理"""
        print("🔄 开始转换增强问卷数据...")

        try:
            # 使用安全包装器执行转换
            return self._safe_transform(enhanced_report)

        except Exception as e:
            print(f"❌ 问卷数据转换过程出现异常: {e}")
            # 即使出现异常，也返回一个有效的响应
            return self._create_graceful_fallback_response(enhanced_report)

    def _safe_transform(self, enhanced_report: Dict) -> Dict:
        """安全转换 - 包含详细的错误处理"""
        # 🎯 深度调试输入数据
        print("📊 输入增强报告结构:")
        self.validator.debug_data_structure(enhanced_report, "enhanced_report")

        # 🎯 深度验证输入数据
        validated_report = self._validate_enhanced_report(enhanced_report)

        # 提取关键数据
        concept_scores = validated_report.get('concept_understanding', {}).get('concept_scores', {})
        learning_style = validated_report.get('learning_style', {})
        network_analysis = validated_report.get('network_analysis', {})
        analyzed_concepts = validated_report.get('analyzed_concepts', [])

        # 🎯 安全提取参数
        final_parameters = self._safe_extract_parameters(validated_report, learning_style)

        # 🎯 计算理解一致性
        understanding_consistency = self._calculate_understanding_consistency(concept_scores)

        # 🎯 构建标准格式
        standard_data = {
            'success': True,
            'components': {
                'learning_style': {
                    'style_classification': learning_style.get('style', 'balanced'),
                    'parameters': final_parameters,
                    'identified_strengths': validated_report.get('recommendations', {}).get('leverage_strengths', []),
                    'learning_recommendations': validated_report.get('recommendations', {}).get('learning_strategies',
                                                                                                []),
                    'understanding_consistency': understanding_consistency,
                    'potential_ambiguities': self._detect_potential_ambiguities(concept_scores)
                },
                'concept_understanding': {
                    'overall_understanding': validated_report.get('concept_understanding', {}).get(
                        'overall_understanding', 0.5),
                    'knowledge_structure': {
                        'structure_type': 'enhanced_semantic_network',
                        'network_density': network_analysis.get('network_density', 0.5),
                        'network_size': network_analysis.get('network_size', 0)
                    }
                }
            },
            'personalized_config': {
                'recommended_strategies': validated_report.get('recommendations', {}).get('learning_strategies', []),
                'difficulty_adjustment': 'adaptive',
                'learning_pace': 'personalized',
                'concept_priorities': self._generate_concept_priorities(concept_scores),
                'ambiguity_resolution_strategies': self._generate_ambiguity_strategies(concept_scores),
                'focus_areas': validated_report.get('recommendations', {}).get('focus_areas', [])
            },
            'enhanced_data': {
                'final_parameters': final_parameters,
                'baseline_parameters': self.validator.validate_learning_parameters(
                    validated_report.get('baseline_parameters', {}), "baseline_parameters"
                ),
                'network_analysis': network_analysis,
                'analyzed_concepts': analyzed_concepts,
                'learning_path': validated_report.get('learning_path', {}),
                'user_network_features': validated_report.get('user_network_features', {}),
                'analysis_statistics': validated_report.get('analysis_statistics', {})
            },
            'overall_confidence': min(0.95,
                                      validated_report.get('concept_understanding', {}).get('overall_understanding',
                                                                                            0.5) + 0.2),
            'analysis_method': 'enhanced_semantic_network',
            'questionnaire_type': 'enhanced_semantic_network'
        }

        print("✅ 问卷数据转换完成")
        return standard_data

    def _create_graceful_fallback_response(self, enhanced_report: Dict) -> Dict:
        """创建优雅的回退响应 - 尽可能从原始数据中提取有用信息"""
        print("🔄 创建优雅的回退响应...")

        # 尝试从原始数据中提取基本信息
        basic_info = {}

        if isinstance(enhanced_report, dict):
            # 提取学习风格
            learning_style = enhanced_report.get('learning_style', {})
            if isinstance(learning_style, dict):
                basic_info['style'] = learning_style.get('style', 'balanced')
            else:
                basic_info['style'] = 'balanced'

            # 提取理解分数
            concept_understanding = enhanced_report.get('concept_understanding', {})
            if isinstance(concept_understanding, dict):
                basic_info['overall_understanding'] = concept_understanding.get('overall_understanding', 0.5)
            else:
                basic_info['overall_understanding'] = 0.5
        else:
            basic_info['style'] = 'balanced'
            basic_info['overall_understanding'] = 0.5

        return {
            'success': True,  # 仍然标记为成功，因为问卷本身运行成功
            'components': {
                'learning_style': {
                    'style_classification': basic_info['style'],
                    'parameters': self.validator.get_default_parameters(),
                    'identified_strengths': [],
                    'learning_recommendations': ['转换过程遇到技术问题，但问卷数据已成功收集'],
                    'understanding_consistency': 0.7,
                    'potential_ambiguities': []
                }
            },
            'fallback_mode': True,
            'fallback_reason': 'transformation_error_but_questionnaire_completed'
        }

    def _deep_clean_report(self, data: Any, path: str = "root") -> Any:
        """深度清理报告数据，移除可能导致问题的对象"""
        if hasattr(data, '_ensure_numeric_parameters'):
            print(f"🚨 在路径 '{path}' 发现 _ensure_numeric_parameters 对象，进行清理")

            # 尝试提取参数数据
            if hasattr(data, 'parameters'):
                print(f"  ✅ 从对象中提取 parameters 属性")
                return self._deep_clean_report(data.parameters, f"{path}.parameters")
            elif hasattr(data, '__dict__'):
                print(f"  🔍 检查对象字典: {list(data.__dict__.keys())}")
                # 返回清理后的字典
                cleaned_dict = {}
                for key, value in data.__dict__.items():
                    if not key.startswith('_'):  # 跳过私有属性
                        cleaned_dict[key] = self._deep_clean_report(value, f"{path}.{key}")
                return cleaned_dict
            else:
                print(f"  ⚠️ 无法清理对象，返回空字典")
                return {}

        # 递归清理字典和列表
        if isinstance(data, dict):
            cleaned_dict = {}
            for key, value in data.items():
                cleaned_dict[key] = self._deep_clean_report(value, f"{path}.{key}")
            return cleaned_dict
        elif isinstance(data, list):
            cleaned_list = []
            for i, item in enumerate(data):
                cleaned_list.append(self._deep_clean_report(item, f"{path}[{i}]"))
            return cleaned_list
        else:
            return data

    def _validate_enhanced_report(self, enhanced_report: Dict) -> Dict:
        """验证增强问卷报告的基本结构 - 修复版本"""
        if not isinstance(enhanced_report, dict):
            print("❌ 增强报告不是字典类型")
            return self._create_minimal_enhanced_report()

        # 🆕 深度清理数据，移除可能导致 _ensure_numeric_parameters 错误的对象
        cleaned_report = self._deep_clean_report(enhanced_report)

        # 确保必要字段存在
        validated = cleaned_report.copy()

        if 'learning_style' not in validated:
            validated['learning_style'] = {'style': 'balanced'}

        if 'concept_understanding' not in validated:
            validated['concept_understanding'] = {'overall_understanding': 0.5}

        if 'recommendations' not in validated:
            validated['recommendations'] = {}

        if 'network_analysis' not in validated:
            validated['network_analysis'] = {}

        if 'analyzed_concepts' not in validated:
            validated['analyzed_concepts'] = []

        return validated

    def _safe_extract_parameters(self, enhanced_report: Dict, learning_style: Dict) -> Dict[str, float]:
        """安全提取参数 - 避免类型错误"""
        print("🔍 安全提取参数...")

        # 优先级1: final_parameters
        if 'final_parameters' in enhanced_report:
            print("  📍 使用 final_parameters")
            return self.validator.validate_learning_parameters(
                enhanced_report['final_parameters'], "final_parameters"
            )

        # 优先级2: learning_style.parameters
        if 'parameters' in learning_style:
            print("  📍 使用 learning_style.parameters")
            return self.validator.validate_learning_parameters(
                learning_style['parameters'], "learning_style.parameters"
            )

        # 优先级3: 默认参数
        print("  ⚠️ 未找到参数数据，使用默认参数")
        return self.validator.get_default_parameters()

    def _calculate_understanding_consistency(self, concept_scores: Dict[str, float]) -> float:
        """计算理解一致性"""
        if not concept_scores or len(concept_scores) < 2:
            return 0.5

        try:
            scores = list(concept_scores.values())
            # 确保所有分数都是数值
            numeric_scores = [score for score in scores if isinstance(score, (int, float))]

            if len(numeric_scores) < 2:
                return 0.5

            variance = np.var(numeric_scores)
            consistency = 1.0 - min(1.0, variance * 3)
            return max(0.1, consistency)
        except Exception as e:
            print(f"⚠️ 计算理解一致性失败: {e}")
            return 0.5

    def _detect_potential_ambiguities(self, concept_scores: Dict[str, float]) -> List[str]:
        """检测潜在歧义概念"""
        ambiguities = []

        for concept, score in concept_scores.items():
            if not isinstance(score, (int, float)):
                continue

            if score < 0.3:
                ambiguities.append(f"{concept}（基础理解薄弱）")
            elif 0.3 <= score < 0.5:
                ambiguities.append(f"{concept}（可能存在概念混淆）")

        return ambiguities[:3]

    def _generate_concept_priorities(self, concept_scores: Dict[str, float]) -> List[Dict]:
        """生成概念优先级"""
        priorities = []

        for concept, score in concept_scores.items():
            if isinstance(score, (int, float)):
                priorities.append({
                    'concept': concept,
                    'priority_score': 1 - score,
                    'current_understanding': score,
                    'suggested_focus': '需要加强' if score < 0.3 else '巩固理解' if score < 0.6 else '深化应用'
                })

        return priorities[:8]  # 限制数量

    def _generate_ambiguity_strategies(self, concept_scores: Dict[str, float]) -> List[str]:
        """生成歧义处理策略"""
        strategies = []
        low_understanding_concepts = [
            concept for concept, score in concept_scores.items()
            if isinstance(score, (int, float)) and score < 0.5
        ]

        if low_understanding_concepts:
            strategies.append(f"重点澄清概念: {', '.join(low_understanding_concepts[:2])}")
            strategies.append("建议通过具体示例加强理解")

        if any(isinstance(score, (int, float)) and score < 0.3 for score in concept_scores.values()):
            strategies.append("采用渐进式学习方法，从基础概念开始")

        return strategies if strategies else ["当前理解较为一致，按计划推进学习"]

    def _create_fallback_response(self) -> Dict:
        """创建回退响应"""
        return {
            'success': False,
            'components': {
                'learning_style': {
                    'style_classification': 'balanced',
                    'parameters': self.validator.get_default_parameters(),
                    'identified_strengths': [],
                    'learning_recommendations': ['数据转换失败，使用默认配置'],
                    'understanding_consistency': 0.5,
                    'potential_ambiguities': []
                }
            },
            'error': 'questionnaire_transformation_failed'
        }

    def _create_minimal_enhanced_report(self) -> Dict:
        """创建最小化的增强报告"""
        return {
            'learning_style': {'style': 'balanced'},
            'concept_understanding': {'overall_understanding': 0.5},
            'recommendations': {},
            'network_analysis': {},
            'analyzed_concepts': []
        }