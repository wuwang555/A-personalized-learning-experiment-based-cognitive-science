"""
交互式问卷收集器
在PyCharm控制台中直接收集用户问卷回答
集成深层语义分析功能
"""

import sys
import os
from typing import Dict, List, Any
import numpy as np
import jieba
from config.core_config.concept_definitions import CORE_CONCEPT_DEFINITIONS
from questionnaire_ai_torch.data.question_bank import ANSWER_MAPPING_RULES
from questionnaire_ai_torch.data.question_bank import QUESTION_BANK, get_concept_prompt
from questionnaire_ai_torch.core.questionnaire_core import QuestionnaireAnalyzer
from questionnaire_ai_torch.utils.training_utils_ext import EnhancedTrainingUtils

# 🆕 导入语义概念映射器
try:
    from questionnaire_ai_torch.core.semantic_concept_mapper import SemanticConceptMapper
    SEMANTIC_MAPPER_AVAILABLE = True
except ImportError:
    print("⚠️  语义概念映射器不可用，将使用传统方法")
    SEMANTIC_MAPPER_AVAILABLE = False

# 🆕 导入增强的用户网络分析器
try:
    from questionnaire_ai_torch.analyzers.user_network_analyzer import UserNetworkAnalyzer
    USER_NETWORK_ANALYZER_AVAILABLE = True
except ImportError:
    print("⚠️  用户网络分析器不可用，将使用传统方法")
    USER_NETWORK_ANALYZER_AVAILABLE = False

# 原有导入保持不变
try:
    from questionnaire_ai_torch.utils.dynamic_concept_selector import DynamicConceptSelector
    from questionnaire_ai_torch.utils.follow_up_engine import FollowUpEngine
    from questionnaire_ai_torch.utils.realtime_network_updater import RealtimeNetworkUpdater
    from questionnaire_ai_torch.interfaces.enhanced_questionnaire import EnhancedQuestionnaire
    ENHANCED_QUESTIONNAIRE_AVAILABLE = True
except ImportError:
    ENHANCED_QUESTIONNAIRE_AVAILABLE = False
    print("⚠️  增强问卷组件不可用")
    from questionnaire_ai_torch.utils.dynamic_concept_selector import DynamicConceptSelector
    from questionnaire_ai_torch.utils.follow_up_engine import FollowUpEngine
    from questionnaire_ai_torch.utils.realtime_network_updater import RealtimeNetworkUpdater
    from questionnaire_ai_torch.interfaces.enhanced_questionnaire import EnhancedQuestionnaire
from questionnaire_ai_torch.utils.residual_calibrator import ResidualCalibrator

try:
    from data_transformers import SafeDataTransformer, DataFlowDiagnoser
    SAFE_TRANSFORMER_AVAILABLE = True
except ImportError:
    SAFE_TRANSFORMER_AVAILABLE = False
    print("⚠️ 安全转换器不可用，使用传统转换")



class InteractiveQuestionnaire:
    """交互式问卷收集器 - 集成深层语义分析版本"""

    def __init__(self):
        self.analyzer = QuestionnaireAnalyzer()

        # 🎯 预先构建完整的语义网络（包含所有预定义概念）
        self.semantic_network = self._build_complete_semantic_network()

        # 🎯 基于完整网络初始化所有组件
        if self.semantic_network and len(self.semantic_network.concept_definitions) > 0:
            try:
                from questionnaire_ai_torch.core.semantic_concept_mapper import SemanticConceptMapper
                from questionnaire_ai_torch.analyzers.user_network_analyzer import UserNetworkAnalyzer

                self.concept_mapper = SemanticConceptMapper(self.semantic_network)
                self.user_network_analyzer = UserNetworkAnalyzer(self.semantic_network, self.concept_mapper)
                print(f"✅ 语义分析组件初始化完成 - {len(self.semantic_network.concept_definitions)}个概念")
            except Exception as e:
                print(f"⚠️ 组件初始化失败: {e}")
                self._initialize_fallback_components()
        else:
            print("❌ 语义网络构建失败，使用回退方案")
            self._initialize_fallback_components()

        # 其他组件保持不变
        self.enhanced_questionnaire = None
        if ENHANCED_QUESTIONNAIRE_AVAILABLE:
            try:
                self.enhanced_questionnaire = EnhancedQuestionnaire()
            except Exception as e:
                print(f"⚠️ 增强问卷初始化失败: {e}")

        self.residual_calibrator = ResidualCalibrator()
        self.current_baseline = None

        # 用户状态跟踪
        self.user_responses = {
            'learning_goals': {},
            'learning_style': {},
            'concept_descriptions': {},
            'user_info': {},
            'semantic_analysis': {}
        }

    def _build_complete_semantic_network(self):
        """🎯 预先构建包含所有预定义概念的完整语义网络"""
        try:
            from core.semantic_network import EnhancedSemanticConceptNetwork

            print("🌐 构建完整语义网络...")
            network = EnhancedSemanticConceptNetwork()

            # 添加所有预定义概念
            concept_count = self._add_all_predefined_concepts(network)

            # 构建网络连接
            network.build_comprehensive_network()

            # 统计网络规模
            node_count = len(network.concept_definitions)
            edge_count = 0
            if hasattr(network, 'semantic_network'):
                edge_count = sum(len(neighbors) for neighbors in network.semantic_network.values()) // 2

            print(f"✅ 完整语义网络构建完成: {node_count}个概念, {edge_count}个连接")
            return network

        except Exception as e:
            print(f"❌ 完整网络构建失败: {e}")
            return self._build_fallback_network()

    def _add_all_predefined_concepts(self, network):
        """🎯 添加所有预定义概念到网络"""
        concept_count = 0
        try:
            # 尝试从配置文件导入
            from config.core_config.concept_definitions import CORE_CONCEPT_DEFINITIONS

            for concept, definition in CORE_CONCEPT_DEFINITIONS.items():
                network.add_concept_definition(concept, definition, "predefined")
                concept_count += 1

            print(f"   📚 从配置添加 {concept_count} 个概念")

        except ImportError:
            # 如果配置文件不可用，使用硬编码概念
            print("   ⚠️ 无法导入配置，使用内置概念库")
            concept_count = self._add_hardcoded_concepts(network)

        return concept_count

    def _add_hardcoded_concepts(self, network):
        """🎯 添加硬编码的核心概念"""
        hardcoded_concepts = CORE_CONCEPT_DEFINITIONS

        for concept, definition in hardcoded_concepts.items():
            network.add_concept_definition(concept, definition, "hardcoded")

        print(f"   📚 添加 {len(hardcoded_concepts)} 个内置概念")
        return len(hardcoded_concepts)

    def _build_fallback_network(self):
        """🎯 构建回退网络（确保总有可用的网络）"""
        try:
            from core.semantic_network import EnhancedSemanticConceptNetwork

            network = EnhancedSemanticConceptNetwork()

            # 最小化的核心概念集
            minimal_concepts = {
                '机器学习': '通过算法让计算机从数据中学习模式的技术',
                '算法': '解决问题的明确步骤和规则序列',
                '神经网络': '模仿人脑神经元结构的计算模型',
                '数据结构': '计算机中组织和存储数据的方式',
                '编程': '编写计算机程序的过程',
                '人工智能': '让机器模拟人类智能行为的技术'
            }

            for concept, definition in minimal_concepts.items():
                network.add_concept_definition(concept, definition, "minimal")

            network.build_comprehensive_network()
            print(f"✅ 最小化网络构建完成: {len(minimal_concepts)}个概念")
            return network

        except Exception as e:
            print(f"❌ 最小化网络构建失败: {e}")
            return None

    def _initialize_fallback_components(self):
        """🎯 初始化回退组件（确保系统总能工作）"""
        # 创建最简化的回退组件
        self.concept_mapper = None
        self.user_network_analyzer = None
        print("⚠️ 使用回退模式，语义分析功能受限")

    def run_enhanced_questionnaire(self):
        """运行增强版智能问卷 - 终极修复版本"""
        if not self.enhanced_questionnaire:
            print("❌ 增强问卷不可用，使用标准问卷")
            return self.run_complete_questionnaire()

        print("\n" + "=" * 60)
        print("           🧠 智能增强问卷模式")
        print("=" * 60)

        try:
            # 🆕 直接运行增强问卷，不进行复杂的组件检查
            report = self.enhanced_questionnaire.run_enhanced_questionnaire()

            if report:
                print("✅ 增强问卷分析完成")

                # 🆕 简化语义分析结果保存
                if isinstance(report, dict):
                    self._save_semantic_analysis_results(report)

                # 🆕 直接转换，如果失败就返回最小有效响应
                try:
                    standard_results = self._convert_enhanced_to_standard(report)
                    print("✅ 增强问卷结果转换成功")
                    return standard_results
                except Exception as conversion_error:
                    print(f"❌ 增强问卷结果转换失败: {conversion_error}")
                    # 🆕 返回一个有效的最小响应，而不是None
                    return self._create_minimal_valid_response()
            else:
                print("❌ 增强问卷运行失败，使用标准问卷")
                return self.run_complete_questionnaire()

        except Exception as e:
            print(f"❌ 增强问卷运行出错: {e}")
            import traceback
            traceback.print_exc()
            return self.run_complete_questionnaire()

    def _create_fallback_result(self, enhanced_report: Dict) -> Dict:
        """🆕 创建回退结果，当转换失败时使用"""
        # 🆕 创建一个基本的结果结构，避免完全失败
        return {
            'learning_goals': {
                'extracted_concepts': enhanced_report.get('analyzed_concepts', []),
                'learning_path': enhanced_report.get('recommendations', {})
            },
            'learning_style': {
                'style_classification': 'balanced',
                'parameters': {
                    'focus_strength': 0.5,
                    'exploration_tendency': 0.5,
                    'memory_persistence': 0.55,
                    'abstraction_ability': 0.55,
                    'cross_domain_facility': 0.5
                },
                'identified_strengths': [],
                'learning_recommendations': ['建议提供更多描述以获得更准确分析'],
                'semantic_enhanced': False
            },
            'concept_descriptions': enhanced_report.get('user_responses', {}).get('concept_descriptions', {}),
            'user_info': enhanced_report.get('user_info', {}),
            'semantic_analysis': self.user_responses.get('semantic_analysis', {})
        }

    def _save_semantic_analysis_results(self, report: Dict):
        """🆕 保存语义分析结果 - 添加类型检查"""
        try:
            # 🆕 确保我们只保存字典类型的数据
            if 'network_analysis' in report and isinstance(report['network_analysis'], dict):
                self.user_responses['semantic_analysis']['network_analysis'] = report['network_analysis']

            if 'analysis_statistics' in report and isinstance(report['analysis_statistics'], dict):
                self.user_responses['semantic_analysis']['statistics'] = report['analysis_statistics']

        except Exception as e:
            print(f"⚠️ 保存语义分析结果时出错: {e}")
            # 🆕 不抛出异常，避免影响主流程

    def _convert_enhanced_to_standard(self, enhanced_report: Dict) -> Dict:
        """将增强问卷结果转换为标准格式 - 使用安全转换器"""
        print("🔄 转换增强问卷结果到标准格式...")

        if not SAFE_TRANSFORMER_AVAILABLE:
            print("⚠️ 安全转换器不可用，使用传统转换")
            return self._legacy_convert_enhanced_to_standard(enhanced_report)

        try:
            # 🆕 使用安全转换器
            transformer = SafeDataTransformer()
            result = transformer.transform_enhanced_to_training_safe(enhanced_report)

            if result.get('fallback_mode'):
                print("⚠️ 安全转换器使用回退模式，数据可能不完整")
                # 在回退模式下，使用传统转换作为补充
                legacy_result = self._legacy_convert_enhanced_to_standard(enhanced_report)
                if legacy_result:
                    result.update({
                        'components': legacy_result.get('components', {}),
                        'personalized_config': legacy_result.get('personalized_config', {})
                    })
            else:
                print("✅ 安全转换器转换成功")

            return result

        except Exception as e:
            print(f"❌ 安全转换器失败: {e}")
            print("🔄 回退到传统转换")
            return self._legacy_convert_enhanced_to_standard(enhanced_report)

    def _legacy_convert_enhanced_to_standard(self, enhanced_report: Dict) -> Dict:
        """传统转换方法 - 作为回退"""
        print("🔄 使用传统转换方法...")

        try:
            # 🎯 安全地提取参数
            final_parameters = self._safe_extract_parameters(enhanced_report)

            # 🎯 构建标准响应
            standard_responses = {
                'learning_goals': {
                    'extracted_concepts': enhanced_report.get('analyzed_concepts', []),
                    'learning_path': enhanced_report.get('learning_path', {})
                },
                'learning_style': {
                    'style_classification': enhanced_report.get('learning_style', {}).get('style', 'balanced'),
                    'parameters': final_parameters,
                    'identified_strengths': enhanced_report.get('recommendations', {}).get('leverage_strengths', []),
                    'learning_recommendations': enhanced_report.get('recommendations', {}).get('learning_strategies',
                                                                                               []),
                    'understanding_consistency': self._analyze_understanding_consistency(
                        enhanced_report.get('concept_understanding', {}).get('concept_scores', {})
                    ),
                    'semantic_enhanced': True
                },
                'concept_descriptions': enhanced_report.get('user_responses', {}).get('concept_descriptions', {}),
                'user_info': enhanced_report.get('user_info', {}),
                'semantic_analysis': self.user_responses.get('semantic_analysis', {})
            }

            return standard_responses

        except Exception as e:
            print(f"❌ 传统转换方法失败: {e}")
            return self._create_minimal_valid_response()

    def _safe_extract_parameters(self, enhanced_report: Dict) -> Dict:
        """安全地提取参数"""
        # 🎯 尝试从多个来源获取参数
        sources = [
            enhanced_report.get('final_parameters'),
            enhanced_report.get('learning_style', {}).get('parameters'),
            enhanced_report.get('baseline_parameters')
        ]

        for params in sources:
            if self._is_valid_parameter_dict(params):
                return self._ensure_numeric_parameters(params)

        return self._get_default_parameters()

    def _ensure_numeric_parameters(parameters: Dict) -> Dict:
        """确保所有参数都是数值类型"""
        safe_parameters = {}

        param_defaults = {
            'focus_strength': 0.5,
            'exploration_tendency': 0.5,
            'memory_persistence': 0.55,
            'abstraction_ability': 0.55,
            'cross_domain_facility': 0.5
        }

        for param, default in param_defaults.items():
            value = parameters.get(param, default)
            if isinstance(value, (int, float)):
                safe_parameters[param] = max(0.1, min(0.9, value))
            else:
                print(f"⚠️ 参数 {param} 类型错误: {type(value)}，使用默认值 {default}")
                safe_parameters[param] = default

        return safe_parameters

    def _get_default_parameters(slef) -> Dict:
        """获取默认参数"""
        return {
            'focus_strength': 0.5,
            'exploration_tendency': 0.5,
            'memory_persistence': 0.55,
            'abstraction_ability': 0.55,
            'cross_domain_facility': 0.5
        }

    def _is_valid_parameter_dict(self, params) -> bool:
        """检查参数字典是否有效"""
        if not isinstance(params, dict):
            return False

        required = ['focus_strength', 'exploration_tendency', 'memory_persistence',
                    'abstraction_ability', 'cross_domain_facility']

        return (all(param in params for param in required) and
                all(isinstance(params[param], (int, float)) for param in required))

    def _get_default_learning_style(self) -> Dict:
        """🆕 获取默认学习风格"""
        return {
            'style_classification': 'balanced',
            'parameters': {
                'focus_strength': 0.5,
                'exploration_tendency': 0.5,
                'memory_persistence': 0.55,
                'abstraction_ability': 0.55,
                'cross_domain_facility': 0.5
            },
            'identified_strengths': [],
            'learning_recommendations': ['建议提供更多描述以获得更准确分析'],
            'semantic_enhanced': False
        }

    def _create_minimal_valid_response(self) -> Dict:
        """🆕 创建最小有效响应"""
        return {
            'learning_goals': {
                'extracted_concepts': [],
                'learning_path': {}
            },
            'learning_style': self._get_default_learning_style(),
            'concept_descriptions': {},
            'user_info': {},
            'semantic_analysis': {}
        }

    def _extract_learning_style(self, enhanced_report: Dict) -> Dict:
        """从增强报告中提取学习风格 - 彻底修复字典运算问题"""
        learning_style = enhanced_report.get('learning_style', {})
        concept_scores = enhanced_report.get('concept_understanding', {}).get('concept_scores', {})

        # 🆕 修复：直接获取参数，避免复杂的调整逻辑
        parameters = {}

        # 🆕 方法1：直接从学习风格获取参数
        if 'parameters' in learning_style and isinstance(learning_style['parameters'], dict):
            parameters = learning_style['parameters'].copy()
        # 🆕 方法2：从最终参数获取
        elif 'final_parameters' in enhanced_report and isinstance(enhanced_report['final_parameters'], dict):
            parameters = enhanced_report['final_parameters'].copy()
        # 🆕 方法3：使用默认参数
        else:
            parameters = {
                'focus_strength': 0.5,
                'exploration_tendency': 0.5,
                'memory_persistence': 0.55,
                'abstraction_ability': 0.55,
                'cross_domain_facility': 0.5
            }

        # 🆕 修复：确保所有参数都是数值类型
        for param in list(parameters.keys()):
            if not isinstance(parameters[param], (int, float)):
                print(f"⚠️ 参数 {param} 类型错误: {type(parameters[param])}，使用默认值")
                parameters[param] = 0.5

        # 🆕 修复：直接返回，避免调用有问题的调整方法
        return {
            'style_classification': learning_style.get('style', 'balanced'),
            'parameters': parameters,  # 🆕 直接使用获取到的参数
            'identified_strengths': enhanced_report.get('recommendations', {}).get('leverage_strengths', []),
            'learning_recommendations': enhanced_report.get('recommendations', {}).get('learning_strategies', []),
            'understanding_consistency': self._analyze_understanding_consistency(concept_scores),
            'semantic_enhanced': True,
            'network_density': enhanced_report.get('network_analysis', {}).get('network_density', 0)
        }

    def _analyze_understanding_consistency(self, concept_scores: Dict[str, float]) -> float:
        """分析概念理解的一致性"""
        if not concept_scores:
            return 0.5

        scores = list(concept_scores.values())
        if len(scores) < 2:
            return 0.5

        # 计算理解水平的方差（越低表示越一致）
        variance = np.var(scores) if len(scores) > 1 else 0
        consistency = 1.0 - min(1.0, variance * 4)

        return max(0.1, consistency)

    # 具体的问题映射方法（保持不变）
    def _map_focus_question_1(self, adjusted_style: Dict) -> str:
        """映射专注问题1"""
        focus_strength = adjusted_style.get('focus_strength', 0.5)
        if focus_strength > 0.7:
            return 'A'
        elif focus_strength > 0.5:
            return 'C'
        elif focus_strength > 0.3:
            return 'B'
        else:
            return 'D'

    def _map_focus_question_2(self, adjusted_style: Dict) -> str:
        """映射专注问题2"""
        focus_strength = adjusted_style.get('focus_strength', 0.5)
        if focus_strength > 0.7:
            return 'A'
        elif focus_strength > 0.5:
            return 'B'
        else:
            return 'C'

    def _map_exploration_question_1(self, adjusted_style: Dict) -> str:
        """映射探索问题1"""
        exploration = adjusted_style.get('exploration_tendency', 0.5)
        if exploration > 0.7:
            return 'D'
        elif exploration > 0.5:
            return 'B'
        elif exploration > 0.3:
            return 'C'
        else:
            return 'A'

    def _map_exploration_question_2(self, adjusted_style: Dict) -> List[str]:
        """映射探索问题2（多选题）"""
        exploration = adjusted_style.get('exploration_tendency', 0.5)
        abstraction = adjusted_style.get('abstraction_ability', 0.5)

        choices = []
        if exploration < 0.6:
            choices.append('A')
        if exploration > 0.4:
            choices.append('B')
        if abstraction > 0.5:
            choices.append('C')
        if exploration > 0.6:
            choices.append('D')

        return choices if choices else ['A']

    def _map_memory_question(self, adjusted_style: Dict) -> str:
        """映射记忆问题"""
        consistency = adjusted_style.get('understanding_consistency', 0.5)
        abstraction = adjusted_style.get('abstraction_ability', 0.5)

        if consistency > 0.7 and abstraction > 0.6:
            return 'B'
        elif consistency > 0.6:
            return 'D'
        elif abstraction > 0.5:
            return 'C'
        else:
            return 'A'

    def _map_abstraction_question(self, adjusted_style: Dict) -> str:
        """映射抽象问题"""
        abstraction = adjusted_style.get('abstraction_ability', 0.5)
        cross_domain = adjusted_style.get('cross_domain_facility', 0.5)

        if abstraction > 0.7:
            return 'B'
        elif cross_domain > 0.6:
            return 'C'
        elif abstraction > 0.5:
            return 'A'
        else:
            return 'D'

    def _map_cross_domain_question(self, adjusted_style: Dict) -> str:
        """映射跨领域问题"""
        cross_domain = adjusted_style.get('cross_domain_facility', 0.5)
        exploration = adjusted_style.get('exploration_tendency', 0.5)

        if cross_domain > 0.7 and exploration > 0.7:
            return 'D'
        elif cross_domain > 0.6:
            return 'C'
        elif cross_domain > 0.4:
            return 'B'
        else:
            return 'A'

    def quick_enhanced_assessment(self, target_concepts: List[str] = None):
        """快速增强评估"""
        if not self.enhanced_questionnaire:
            return self.quick_learning_style_only()

        print("\n🚀 快速智能评估")
        report = self.enhanced_questionnaire.quick_assessment(target_concepts)
        return self._convert_enhanced_to_standard(report) if report else None

    def _ask_single_question(self, question: Dict, category: str):
        """询问单个问题 - 修复多选题处理"""
        print(f"\n{question['question']}")

        # 显示选项
        for key, option in question['options'].items():
            print(f"  {key}) {option}")

        # 获取回答
        while True:
            try:
                if question['type'] == 'single_choice':
                    answer = input("请选择答案 (输入选项字母): ").strip().upper()
                    if answer in question['options']:
                        self.user_responses[category][question['id']] = answer
                        break
                    else:
                        print("无效选项，请重新选择")

                elif question['type'] == 'multiple_choice':
                    answer = input("请选择答案 (可多选，用逗号分隔，如 A,C): ").strip().upper()
                    answers = [a.strip() for a in answer.split(',')]
                    valid_answers = [a for a in answers if a in question['options']]

                    if valid_answers:
                        self.user_responses[category][question['id']] = valid_answers
                        break
                    else:
                        print("无效选项，请重新选择")

            except KeyboardInterrupt:
                print("\n\n问卷收集中断")
                raise
            except Exception as e:
                print(f"输入错误: {e}")

    def collect_learning_goals(self):
        """🎯 收集学习目标 - 使用预构建网络"""
        print("\n" + "=" * 60)
        print("           学习目标评估")
        print("=" * 60)
        print("首先，让我们了解您的学习兴趣和目标\n")

        # 1. 收集选择题
        goal_questions = QUESTION_BANK['learning_goals']['domain_selection']
        for question in goal_questions:
            self._ask_single_question(question, 'learning_goals')

        # 2. 收集自由回答
        free_response_questions = QUESTION_BANK['learning_goals']['free_response']
        for question in free_response_questions:
            success = self._collect_free_response(question, 'learning_goals')
            if not success:
                return

        # 🎯 3. 基于用户输入生成个性化学习路径（使用预构建的网络）
        goal_text = self.user_responses['learning_goals'].get('goal_1', '')
        if goal_text and len(goal_text) > 5:
            self._generate_personalized_learning_path(goal_text)
        else:
            print("⚠️ 学习目标描述太短，使用默认学习路径")
            self._generate_default_learning_path()

    def _generate_personalized_learning_path(self, goal_text: str):
        """🎯 基于用户输入生成个性化学习路径"""
        print("\n🎯 生成个性化学习路径...")

        # 🎯 使用预构建的网络进行概念提取
        if self.concept_mapper and self.semantic_network:
            try:
                # 提取相关概念
                extracted_concepts = self.concept_mapper.extract_concepts_from_text(goal_text, top_k=12)

                # 生成学习路径
                learning_path = self.concept_mapper.suggest_learning_path(extracted_concepts)

                # 保存结果
                self.user_responses['learning_goals']['extracted_concepts'] = [
                    concept for concept, score in extracted_concepts
                ]
                self.user_responses['learning_goals']['learning_path'] = learning_path
                self.user_responses['learning_goals']['extraction_method'] = 'prebuilt_network'

                # 显示结果
                self._display_learning_path_summary(learning_path, len(extracted_concepts))

            except Exception as e:
                print(f"⚠️ 语义分析失败: {e}")
                self._generate_fallback_learning_path(goal_text)
        else:
            print("⚠️ 语义分析组件不可用，使用回退方法")
            self._generate_fallback_learning_path(goal_text)

    def _display_learning_path_summary(self, learning_path: Dict, concept_count: int):
        """🎯 显示学习路径摘要"""
        print(f"\n📊 学习路径分析完成:")
        print(f"   识别相关概念: {concept_count}个")
        print(f"   主要学习领域: {self._get_domain_name(learning_path['main_domain'])}")
        print(f"   推荐学习概念: {len(learning_path['recommended_concepts'])}个")

        if learning_path['prerequisite_concepts']:
            print(f"   建议先修概念: {', '.join(learning_path['prerequisite_concepts'][:3])}")

        # 显示前几个推荐概念
        print(f"   核心概念: {', '.join(learning_path['recommended_concepts'][:5])}")

    def _generate_fallback_learning_path(self, goal_text: str):
        """🎯 回退学习路径生成"""
        # 简单的关键词匹配
        import jieba
        words = list(jieba.cut(goal_text))
        keywords = [word for word in words if len(word) > 1]

        # 生成简单的学习路径
        learning_path = {
            'main_domain': 'cs',
            'recommended_concepts': keywords[:8] + ['机器学习', '算法', '编程'],
            'prerequisite_concepts': ['数学基础', '编程基础'],
            'cross_domain_links': [],
            'domain_analysis': {'cs': 1}
        }

        self.user_responses['learning_goals']['extracted_concepts'] = keywords[:8]
        self.user_responses['learning_goals']['learning_path'] = learning_path
        self.user_responses['learning_goals']['extraction_method'] = 'keyword_fallback'

        print("📝 使用关键词匹配生成学习路径")

    def _generate_default_learning_path(self):
        """🎯 生成默认学习路径"""
        learning_path = {
            'main_domain': 'cs',
            'recommended_concepts': ['机器学习', '算法', '数据结构', '编程', '人工智能', '深度学习'],
            'prerequisite_concepts': ['数学基础', '编程基础'],
            'cross_domain_links': [],
            'domain_analysis': {'cs': 1}
        }

        self.user_responses['learning_goals']['extracted_concepts'] = ['机器学习', '算法', '编程']
        self.user_responses['learning_goals']['learning_path'] = learning_path
        self.user_responses['learning_goals']['extraction_method'] = 'default'

        print("📝 使用默认学习路径")

    def _build_semantic_network_after_input(self, goal_text: str):
        """🆕 用户输入完成后才构建语义网络"""
        print("\n🌐 基于您的输入构建个性化语义网络...")

        # 1. 提取概念名称（不依赖语义网络）
        extracted_concepts = self._extract_concepts_simple(goal_text)
        print(f"📚 识别到概念: {extracted_concepts}")

        if not extracted_concepts:
            print("⚠️ 未识别到具体概念，使用默认网络")
            self._initialize_default_network()
            return

        # 2. 构建语义网络
        try:
            from core.semantic_network import EnhancedSemanticConceptNetwork
            self.semantic_network = EnhancedSemanticConceptNetwork()

            # 3. 添加识别到的概念
            concepts_added = self._add_concepts_to_network(extracted_concepts)

            if concepts_added == 0:
                print("⚠️ 未能添加任何概念，使用默认网络")
                self._initialize_default_network()
                return

            # 4. 构建网络连接
            self.semantic_network.build_comprehensive_network()

            # 5. 初始化相关组件
            self._initialize_components_after_network()

            print(f"✅ 个性化语义网络构建完成: {len(self.semantic_network.concept_definitions)}个概念")

            # 🆕 保存提取的概念到响应中
            self.user_responses['learning_goals']['extracted_concepts'] = extracted_concepts
            self.user_responses['learning_goals']['network_built'] = True

        except Exception as e:
            print(f"❌ 网络构建失败: {e}")
            self._initialize_default_network()

    def _initialize_default_network(self):
        """🆕 初始化默认语义网络（当用户输入无法识别概念时）"""
        try:
            from core.semantic_network import EnhancedSemanticConceptNetwork

            self.semantic_network = EnhancedSemanticConceptNetwork()

            # 添加一些默认的基础概念
            default_concepts = {
                '机器学习': '通过算法让计算机从数据中学习模式的技术',
                '算法': '解决问题的明确步骤和规则序列',
                '神经网络': '模仿人脑神经元结构的计算模型',
                '数据结构': '计算机中组织和存储数据的方式',
                '编程': '编写计算机程序的过程',
                '人工智能': '让机器模拟人类智能行为的技术'
            }

            for concept, definition in default_concepts.items():
                self.semantic_network.add_concept_definition(concept, definition, "default")

            # 构建网络
            self.semantic_network.build_comprehensive_network()

            # 初始化组件
            self._initialize_components_after_network()

            print(f"✅ 默认语义网络构建完成: {len(self.semantic_network.concept_definitions)}个概念")

        except Exception as e:
            print(f"❌ 默认网络构建失败: {e}")
            self.semantic_network = None

    def _extract_concepts_simple(self, text: str) -> List[str]:
        """🆕 简单的概念提取 - 不依赖任何网络"""
        # 硬编码的常见概念列表
        common_concepts = [
            '深度学习', '机器学习', '人工智能原理', '人因工程', '神经网络',
            '监督学习', '无监督学习', '强化学习', '数学建模', '优化',
            '抽象', '反馈', '算法', '数据结构', '编程', '软件工程',
            '系统论', '卷积神经网络', '循环神经网络', '自然语言处理'
        ]

        found = []
        for concept in common_concepts:
            if concept in text:
                found.append(concept)

        # 如果找到的概念太少，尝试分词匹配
        if len(found) < 3:
            import jieba
            words = jieba.cut(text)
            for word in words:
                word = word.strip()
                if len(word) > 2 and word in common_concepts and word not in found:
                    found.append(word)

        return found[:8]  # 最多返回8个概念

    def _add_concepts_to_network(self, concepts: List[str]) -> int:
        """🆕 添加概念到网络 - 返回成功添加的概念数量"""
        concept_definitions = {
            '深度学习': '基于多层神经网络的机器学习方法；能够自动学习数据的层次化特征表示；在图像识别、自然语言处理等领域取得突破性进展',
            '机器学习': '通过算法让计算机从数据中学习模式的技术；不需要显式编程就能自动改进性能；基于统计学习理论的计算方法',
            '人工智能原理': '研究人工智能基本理论、方法和技术原理的学科；包括知识表示、推理、学习、规划等方面的基础理论；探索机器智能的本质和实现途径',
            '人因工程': '研究人机交互和人机系统优化的工程学科；关注人类能力、限制和特征在产品设计中的应用；以提高系统效能、安全性和用户体验为目标',
            '神经网络': '模仿生物神经网络结构的计算模型；由相互连接的神经元节点组成；能够学习复杂的非线性关系；是深度学习的核心基础',
            '监督学习': '从标注数据中学习输入输出映射的机器学习方法；需要带有标签的训练数据；包括分类和回归等任务',
            '无监督学习': '从无标注数据中发现内在结构和模式的机器学习方法；不需要预先标注的训练数据；包括聚类、降维等任务',
            '强化学习': '通过试错学习最优决策策略的机器学习方法；智能体通过与环境交互获得奖励信号；适用于序列决策问题',
            '数学建模': '用数学语言描述现实世界问题的方法；通过建立数学模型来分析和解决实际问题；是科学研究和技术开发的重要工具',
            '优化': '在给定约束下找到最佳解决方案的过程；改进系统性能的数学方法；从工程设计到商业决策的广泛应用',
            '抽象': '提取主要特征忽略次要细节的思维过程；从具体实例中提炼一般原理；是计算机科学和数学中的核心思维方式',
            '反馈': '系统输出对系统输入产生影响的过程；正反馈放大变化，负反馈维持稳定；控制理论和系统科学的基本概念',
            '算法': '解决问题的一系列明确的计算步骤；有限步骤内完成特定任务的指令序列；计算机程序的核心逻辑基础',
            '数据结构': '计算机中组织和存储数据的方式；数据元素之间的逻辑关系和物理存储结构；影响算法效率的关键因素',
            '编程': '编写计算机程序的过程；将算法和数据结构转化为可执行代码；软件开发的核心活动',
            '软件工程': '系统化、规范化、可量化的软件开发方法学；涵盖需求分析、设计、实现、测试和维护全过程；提高软件质量和开发效率',
            '系统论': '研究系统的整体性、关联性和动态性的理论；强调整体大于部分之和；适用于分析复杂系统和跨学科问题',
            '卷积神经网络': '专用于处理网格状数据的神经网络；通过卷积核提取局部特征；在图像识别和计算机视觉中广泛应用',
            '循环神经网络': '适合处理序列数据的神经网络；具有内部状态记忆之前的信息；在自然语言处理和时间序列分析中应用广泛',
            '自然语言处理': '让计算机理解、解释和生成人类语言的技术；涉及语言学、计算机科学和人工智能的交叉领域；包括机器翻译、情感分析等应用'
        }

        added_count = 0
        for concept in concepts:
            if concept in concept_definitions:
                self.semantic_network.add_concept_definition(
                    concept, concept_definitions[concept], "user_input"
                )
                added_count += 1
                print(f"   ✅ 添加概念: {concept}")
            else:
                print(f"   ⚠️ 概念未定义: {concept}")

        return added_count

    def _initialize_components_after_network(self):
        """🆕 网络构建完成后才初始化相关组件"""
        if self.semantic_network and len(self.semantic_network.concept_definitions) > 0:
            try:
                from questionnaire_ai_torch.core.semantic_concept_mapper import SemanticConceptMapper
                from questionnaire_ai_torch.analyzers.user_network_analyzer import UserNetworkAnalyzer

                self.concept_mapper = SemanticConceptMapper(self.semantic_network)
                self.user_network_analyzer = UserNetworkAnalyzer(
                    self.semantic_network, self.concept_mapper
                )
                print("✅ 语义分析组件初始化完成")
            except Exception as e:
                print(f"⚠️ 组件初始化失败: {e}")

    def _collect_free_response(self, question: Dict, category: str):
        """🎯 收集自由回答 - 移除过时的语义处理调用"""
        print(f"\n{question['question']}")
        print(f"提示: {question['hint']}")

        while True:
            try:
                answer = input("您的回答: ").strip()
                if len(answer) < 5:
                    print("回答太短，请至少写5个字以上")
                    continue

                self.user_responses[category][question['id']] = answer

                # 🎯 移除过时的语义处理调用
                # 原来的代码：if question['id'] == 'goal_1' and self.concept_mapper:
                #           self._process_learning_goals_semantic(answer)
                # 现在改为：只在保存回答，语义处理会在 collect_learning_goals 的最后统一进行

                break
            except KeyboardInterrupt:
                print("\n输入中断")
                return False
            except Exception as e:
                print(f"输入错误: {e}")

        return True

    def _get_default_learning_path(self) -> Dict:
        """🆕 获取默认学习路径（当没有提取到概念或网络构建失败时）"""
        return {
            'main_domain': 'cs',  # 默认计算机科学
            'recommended_concepts': ['机器学习', '算法', '数据结构', '编程', '人工智能', '深度学习'],
            'prerequisite_concepts': ['编程基础', '数学基础'],
            'cross_domain_links': [],
            'domain_analysis': {'cs': 1}
        }



    def _generate_concept_definition(self, concept: str) -> str:
        """🆕 为未定义的概念生成合理的定义"""
        definition_templates = {
            '深度学习': '基于多层神经网络的机器学习方法',
            '神经网络': '模仿生物神经网络结构的计算模型',
            '机器学习': '通过算法让计算机从数据中学习模式的技术',
            '监督学习': '从标注数据中学习输入输出映射的机器学习方法',
            '数学建模': '用数学语言描述现实世界问题的方法',
            '抽象': '提取主要特征忽略次要细节的思维过程',
            '反馈': '系统输出对系统输入产生影响的过程'
        }

        return definition_templates.get(concept, f"{concept}的相关知识和技术应用")

    def _extract_keywords_simple(self, text: str) -> List[str]:
        """简单的关键词提取"""
        import jieba
        words = jieba.cut(text)
        return [word for word in words if len(word) > 1]

    def _analyze_learning_goals_enhanced(self):
        """🆕 分析学习目标并显示摘要 - 增强版"""
        learning_path = self.user_responses['learning_goals'].get('learning_path')
        extraction_method = self.user_responses['learning_goals'].get('extraction_method', 'traditional')

        if not learning_path:
            return

        print("\n" + "=" * 50)
        print("           学习目标语义分析摘要")
        print("=" * 50)

        print(f"🎯 主要学习领域: {self._get_domain_name(learning_path['main_domain'])}")

        # 🆕 显示分析方法
        method_names = {
            'concept_name_matching': '概念名称匹配',
            'semantic_similarity': '语义相似度分析',
            'traditional': '传统关键词匹配'
        }
        print(f"🔍 分析方法: {method_names.get(extraction_method, extraction_method)}")

        extracted_concepts = self.user_responses['learning_goals'].get('extracted_concepts', [])
        print(f"📊 识别概念: {len(extracted_concepts)}个")

        print(f"📚 推荐学习概念 ({len(learning_path['recommended_concepts'])}个):")
        for i, concept in enumerate(learning_path['recommended_concepts'][:8], 1):
            print(f"   {i}. {concept}")

        if learning_path['prerequisite_concepts']:
            print(f"\n🔰 建议先修概念:")
            for concept in learning_path['prerequisite_concepts']:
                print(f"   - {concept}")

    def _get_domain_name(self, domain: str) -> str:
        """🆕 获取领域名称 - 使用配置中的领域映射"""
        try:
            from config.core_config.concept_definitions import CONCEPT_DOMAINS

            domain_names = {
                'math': '数学基础',
                'cs': '计算机科学',
                'ai': '人工智能',
                'engineering': '工程应用',
                'principles': '核心原理',
                'cognitive_science': '认知科学',
                'professional_practice': '专业实践',
                'general_education': '通识教育',
                'other': '综合学习'
            }

            # 🆕 检查领域是否在配置中
            if domain in CONCEPT_DOMAINS:
                return domain_names.get(domain, domain)
            else:
                return domain_names.get(domain, '综合学习')

        except Exception as e:
            # 回退映射
            fallback_names = {
                'math': '数学', 'cs': '计算机', 'ai': '人工智能',
                'engineering': '工程', 'principles': '原理'
            }
            return fallback_names.get(domain, '综合学习')

    def run_complete_questionnaire(self):
        """运行完整问卷 - 动态语义网络构建"""
        print("欢迎使用个性化学习评估问卷！")
        print("本问卷采用动态语义网络技术：")
        print("1. 🎯 学习目标评估 → 构建初始个性化网络")
        print("2. 📚 概念理解评估 → 动态扩展网络节点")
        print("3. 🧠 学习风格评估 → 分析认知模式")
        print("4. 👤 基本信息收集 → 完善个人画像")
        print("\n💡 系统会根据您的输入实时构建和优化语义网络")

        input("\n按回车键开始问卷...")

        try:
            # 第一部分：学习目标（集成语义分析）
            self.collect_learning_goals()

            # 第二部分：学习风格
            self.collect_learning_style()

            # 第三部分：概念理解
            if not self.collect_concept_descriptions():
                return None

            # 第四部分：用户信息
            if not self.collect_user_info():
                return None

            print("\n" + "=" * 60)
            print("           问卷完成！")
            print("=" * 60)

            # 🆕 显示语义增强的学习路径
            self._display_enhanced_learning_path()

            print("正在分析您的回答...")
            return self.user_responses

        except KeyboardInterrupt:
            print("\n\n问卷已取消")
            return None

    def _display_enhanced_learning_path(self):
        """🆕 显示增强的学习路径"""
        learning_path = self.user_responses['learning_goals'].get('learning_path')
        semantic_analysis = self.user_responses['learning_goals'].get('semantic_analysis', {})

        if not learning_path:
            return

        print("\n🎓 您的个性化学习路径（语义分析增强）:")
        print("=" * 50)

        print(f"📍 核心领域: {self._get_domain_name(learning_path['main_domain'])}")

        # 🆕 显示语义分析标识
        if semantic_analysis.get('extraction_method') == 'semantic_mapper':
            print("🔍 [语义分析增强]")

        print(f"\n📖 推荐学习序列:")
        concepts = learning_path['recommended_concepts']
        for i, concept in enumerate(concepts[:10], 1):
            print(f"  {i:2d}. {concept}")

        if learning_path['prerequisite_concepts']:
            print(f"\n🔰 基础准备:")
            for concept in learning_path['prerequisite_concepts']:
                print(f"   - {concept}")

        if learning_path['cross_domain_links']:
            print(f"\n🔗 跨领域连接:")
            for link in learning_path['cross_domain_links']:
                print(f"   {self._get_domain_name(link['from_domain'])} → {self._get_domain_name(link['to_domain'])}")

    def collect_learning_style(self):
        """收集学习风格问卷 - 集成基准计算"""
        print("\n" + "=" * 60)
        print("           学习风格评估问卷")
        print("=" * 60)
        print("请根据您的实际情况选择最符合的选项\n")

        learning_style_questions = QUESTION_BANK['learning_style']

        for category, questions in learning_style_questions.items():
            print(f"\n--- {self._get_category_name(category)} ---")
            for question in questions:
                self._ask_single_question(question, 'learning_style')

        # 计算基准参数
        self.current_baseline = self._calculate_baseline_from_choices(
            self.user_responses['learning_style']
        )
        self.residual_calibrator.set_baseline(self.current_baseline)

        print(f"\n✅ 基准学习参数已建立")
        for param, value in self.current_baseline.items():
            print(f"   {param}: {value:.3f}")

    def collect_concept_descriptions(self):
        """🎯 概念理解评估 - 使用预构建网络"""
        print("\n" + "=" * 60)
        print("           概念理解评估")
        print("=" * 60)
        print("请用您自己的话描述以下概念：\n")

        # 🎯 确保总有可用的概念列表
        concepts = self._get_concepts_for_assessment()

        for i, concept in enumerate(concepts):
            print(f"\n[{i + 1}/{len(concepts)}] 概念: {concept}")

            # 收集描述
            description = self._collect_concept_description(concept)
            if not description:
                continue

            self.user_responses['concept_descriptions'][concept] = description

            # 🎯 尝试语义分析，失败也无妨
            self._try_semantic_analysis(concept, description)

    def _get_concepts_for_assessment(self) -> List[str]:
        """🎯 获取评估概念 - 确保总有返回"""
        # 优先级1：用户学习目标中提到的概念
        user_concepts = self.user_responses['learning_goals'].get('extracted_concepts', [])
        if user_concepts:
            return user_concepts[:6]

        # 优先级2：预构建网络中的概念
        if self.semantic_network and hasattr(self.semantic_network, 'concept_definitions'):
            all_concepts = list(self.semantic_network.concept_definitions.keys())
            if all_concepts:
                return all_concepts[:6]

        # 优先级3：硬编码的默认概念
        return ['机器学习', '算法', '神经网络', '数据结构', '编程', '人工智能']

    def _collect_concept_description(self, concept: str) -> str:
        """🎯 收集概念描述"""
        while True:
            try:
                description = input("您的描述: ").strip()
                if len(description) < 8:
                    print("描述太短，请至少写8个字以上")
                    continue
                return description
            except KeyboardInterrupt:
                print("\n输入中断")
                return ""
            except Exception as e:
                print(f"输入错误: {e}")
                return ""

    def _try_semantic_analysis(self, concept: str, description: str):
        """🎯 尝试语义分析，失败时静默处理"""
        if self.user_network_analyzer and self.semantic_network:
            try:
                print("🧠 正在进行语义分析...")
                analysis_result = self.user_network_analyzer.analyze_concept_response(concept, description)
                self._display_simple_analysis(concept, analysis_result)
            except Exception as e:
                # 静默失败，不干扰用户
                pass
        # 如果没有分析组件，就什么都不做

    def _display_simple_analysis(self, concept: str, analysis_result: Dict):
        """🎯 显示简化的分析结果"""
        if not analysis_result:
            print("   📊 分析结果: 无数据")
            return

        # 理解质量
        quality = analysis_result.get('understanding_quality', {})
        overall_quality = quality.get('overall_quality', 0)
        quality_level = quality.get('quality_level', 'unknown')

        print(f"   📊 理解质量: {overall_quality:.2f}/1.0 ({quality_level})")

        # 相关概念数量
        mentioned_count = len(analysis_result.get('mentioned_concepts', []))
        print(f"   🔗 相关概念: {mentioned_count}个")

        # 参数调整（只显示显著变化）
        adjustments = analysis_result.get('parameter_adjustments', {})
        significant = {k: v for k, v in adjustments.items() if abs(v) > 0.02}
        if significant:
            print(f"   ⚙️  参数调整: {significant}")

    def _display_semantic_analysis(self, concept: str, analysis_result: Dict):
        """🆕 显示语义分析结果"""
        if not analysis_result:
            return

        print(f"   🔍 语义分析结果:")

        # 理解质量
        quality = analysis_result.get('understanding_quality', {})
        if quality:
            overall_quality = quality.get('overall_quality', 0)
            print(f"      - 理解质量: {overall_quality:.2f}/1.0")

        # 关联概念
        mentioned_count = len(analysis_result.get('mentioned_concepts', []))
        print(f"      - 关联概念: {mentioned_count}个")

        # 语义丰富度
        richness = analysis_result.get('semantic_richness', {})
        if richness.get('extracted_count', 0) > 0:
            print(f"      - 语义丰富度: {richness['extracted_count']}个相关概念")

        # 认知模式
        patterns = analysis_result.get('cognitive_patterns', {})
        active_patterns = [p for p, active in patterns.items() if active]
        if active_patterns:
            print(f"      - 认知模式: {', '.join(active_patterns)}")

    def _classify_concept_type(self, concept: str) -> str:
        """分类概念类型"""
        principle_indicators = ['原理', '理论', '基础', '方法', '思维']
        technical_indicators = ['算法', '编程', '代码', '实现', '技术']
        application_indicators = ['应用', '实践', '案例', '场景', '项目']

        if any(indicator in concept for indicator in principle_indicators):
            return 'principle'
        elif any(indicator in concept for indicator in technical_indicators):
            return 'technical'
        elif any(indicator in concept for indicator in application_indicators):
            return 'application'
        else:
            return 'technical'

    def _format_parameter_changes(self, current_params: Dict) -> str:
        """格式化参数变化显示"""
        changes = []
        for param, value in current_params.items():
            baseline = self.current_baseline.get(param, 0.5)
            change = value - baseline
            if abs(change) > 0.05:
                direction = "↑" if change > 0 else "↓"
                changes.append(f"{param}{direction}")
        return ", ".join(changes) if changes else "稳定"

    def _select_concepts_for_assessment(self) -> List[str]:
        """选择评估概念 - 基于学习目标"""
        # 优先使用学习目标中提取的概念
        extracted_concepts = self.user_responses['learning_goals'].get('extracted_concepts', [])
        if extracted_concepts:
            return extracted_concepts[:6]  # 使用前6个概念

        # 回退到默认概念集
        return ['机器学习', '算法', '神经网络', '数据结构', '编程', '人工智能']

    def collect_user_info(self):
        """收集用户基本信息"""
        print("\n" + "=" * 60)
        print("           基本信息收集")
        print("=" * 60)

        info_questions = [
            ("background", "您的专业背景是？", "例如：计算机科学、数学、工程等"),
            ("experience_level", "您的编程经验水平？", "1) 初学者 2) 中级 3) 高级"),
            ("learning_goal", "您的学习目标是什么？", "例如：掌握基础知识、准备考试、项目应用等")
        ]

        for key, question, hint in info_questions:
            print(f"\n{question}")
            print(f"提示: {hint}")

            try:
                answer = input("回答: ").strip()
                if answer:
                    self.user_responses['user_info'][key] = answer
            except KeyboardInterrupt:
                print("\n\n问卷收集中断")
                return False

        return True

    def _get_category_name(self, category: str) -> str:
        """获取分类名称"""
        category_names = {
            'focus_questions': '专注力评估',
            'exploration_questions': '探索倾向评估',
            'memory_questions': '记忆方式评估',
            'abstraction_questions': '抽象思维评估',
            'cross_domain_questions': '跨领域能力评估'
        }
        return category_names.get(category, category)

    def _calculate_baseline_from_choices(self, choice_answers):
        """基于选择题答案计算基准参数"""
        baseline = {
            'focus_strength': 0.5,
            'exploration_tendency': 0.5,
            'memory_persistence': 0.5,
            'abstraction_ability': 0.5,
            'cross_domain_facility': 0.5
        }

        for question_id, answer in choice_answers.items():
            if question_id in ANSWER_MAPPING_RULES:
                if isinstance(answer, list):
                    for option in answer:
                        mapping = ANSWER_MAPPING_RULES[question_id].get(option, {})
                        for param, value in mapping.items():
                            baseline[param] = baseline.get(param, 0.5) + value * 0.1
                else:
                    mapping = ANSWER_MAPPING_RULES[question_id].get(answer, {})
                    for param, value in mapping.items():
                        baseline[param] = baseline.get(param, 0.5) + value * 0.1

        for param in baseline:
            baseline[param] = max(0.1, min(0.9, baseline[param]))

        return baseline

    def quick_learning_style_only(self):
        """快速模式：只收集学习风格"""
        print("\n快速模式：学习风格评估")
        print("只收集学习风格相关的问题\n")

        try:
            self.collect_learning_style()
            return self.user_responses
        except KeyboardInterrupt:
            print("\n\n问卷已取消")
            return None


def analyze_and_display_results(user_responses: Dict):
    """分析并显示结果 - 增强语义分析显示"""
    if not user_responses:
        return

    analyzer = QuestionnaireAnalyzer()

    print("\n正在分析您的学习风格和知识结构...")
    results = analyzer.analyze_complete_questionnaire(user_responses)

    if results.get('success', False):
        display_enhanced_analysis_results(results, user_responses)
        return results
    else:
        print("分析失败，请重新填写问卷")
        return None


def display_enhanced_analysis_results(results: Dict, user_responses: Dict):
    """🆕 显示增强的分析结果 - 添加类型保护"""
    print("\n" + "=" * 60)
    print("           个性化分析报告（语义分析增强）")
    print("=" * 60)

    # 🆕 添加类型检查，防止字典运算错误
    try:
        # 🆕 显示语义分析摘要
        semantic_analysis = user_responses.get('semantic_analysis', {})
        if semantic_analysis and isinstance(semantic_analysis, dict):
            print(f"\n🔍 语义分析摘要:")
            network_analysis = semantic_analysis.get('network_analysis', {})
            if network_analysis and isinstance(network_analysis, dict):
                print(f"   网络规模: {network_analysis.get('network_size', 0)}个概念")
                print(f"   网络密度: {network_analysis.get('network_density', 0):.2f}")

        # 🆕 学习风格分析 - 添加类型检查
        if 'components' in results and isinstance(results['components'], dict):
            learning_style = results['components'].get('learning_style', {})
            if learning_style and isinstance(learning_style, dict):
                print(f"\n🎯 学习风格: {learning_style.get('style_classification', '未知')}")

                # 🆕 显示语义增强标记
                if learning_style.get('semantic_enhanced'):
                    print("   [语义分析增强]")

                # 🆕 显示学习参数 - 添加类型检查
                parameters = learning_style.get('parameters', {})
                if parameters and isinstance(parameters, dict):
                    print(f"📊 学习参数:")
                    for param, value in parameters.items():
                        if isinstance(value, (int, float)):
                            print(f"   - {param}: {value:.3f}")

        # 🆕 其他显示逻辑保持不变...

    except Exception as e:
        print(f"⚠️ 显示分析结果时出错: {e}")
        # 🆕 显示基本结果，避免完全失败
        print("\n⚠️ 显示完整分析结果时遇到问题，以下是基本信息:")
        if results and isinstance(results, dict):
            print(f"分析完成状态: {results.get('success', '未知')}")
            print(f"分析置信度: {results.get('overall_confidence', 0):.3f}")

def generate_training_configuration(results: Dict):
    """生成训练配置"""
    if not results:
        return

    print("\n" + "=" * 60)
    print("           训练配置生成")
    print("=" * 60)

    training_config = EnhancedTrainingUtils.generate_training_summary(results)

    print("✅ 个性化训练配置已生成:")
    print(f"   个性化级别: {training_config['personalization_level']}")
    print(f"   使用问卷数据: {training_config['questionnaire_used']}")

    # 获取个性化概念集
    concept_set = EnhancedTrainingUtils.get_personalized_concept_set(results, 'enhanced')
    print(f"\n📚 个性化概念集 ({len(concept_set)}个概念):")
    print("   " + ", ".join(concept_set[:8]))
    if len(concept_set) > 8:
        print(f"   ... 还有 {len(concept_set) - 8} 个概念")

    return training_config


def main():
    """主函数 - 集成深层语义分析选项"""
    print("认知教育系统 - 个性化学习评估（语义分析增强版）")
    print("=" * 50)

    while True:
        print("\n请选择问卷模式:")
        print("1. 标准问卷模式")
        print("2. 快速学习风格评估")
        if ENHANCED_QUESTIONNAIRE_AVAILABLE:
            print("3. 🧠 智能增强问卷 (语义分析)")
            print("4. 🚀 快速智能评估")
        print("5. 退出")

        choice = input("\n请输入选择 (1-5): ").strip()

        questionnaire = InteractiveQuestionnaire()

        if choice == '1':
            # 标准问卷模式（集成语义分析）
            user_responses = questionnaire.run_complete_questionnaire()
            if user_responses:
                results = analyze_and_display_results(user_responses)
                if results:
                    generate_training_configuration(results)

        elif choice == '2':
            # 快速模式
            user_responses = questionnaire.quick_learning_style_only()
            if user_responses:
                learning_profile = EnhancedTrainingUtils.generate_personalized_learning_profile()
                print(f"\n快速分析结果 - 学习参数:")
                for param, value in learning_profile.items():
                    print(f"  {param}: {value:.3f}")

        elif choice == '3' and ENHANCED_QUESTIONNAIRE_AVAILABLE:
            # 🆕 增强问卷模式（语义分析）
            user_responses = questionnaire.run_enhanced_questionnaire()
            if user_responses:
                results = analyze_and_display_results(user_responses)
                if results:
                    training_config = generate_training_configuration(results)
                    print("🎯 基于深层语义分析生成个性化学习路径")

        elif choice == '4' and ENHANCED_QUESTIONNAIRE_AVAILABLE:
            # 🆕 快速智能评估
            target_concepts = input("输入评估概念 (用逗号分隔，留空使用默认): ").strip()
            if target_concepts:
                concepts = [c.strip() for c in target_concepts.split(',')]
                user_responses = questionnaire.quick_enhanced_assessment(concepts)
            else:
                user_responses = questionnaire.quick_enhanced_assessment()

            if user_responses:
                print("✅ 快速语义评估完成")

        elif choice == '5':
            print("感谢使用！再见！")
            break

        else:
            print("无效选择，请重新输入")

        # 询问是否继续
        continue_choice = input("\n是否继续使用其他模式？(y/n): ").strip().lower()
        if continue_choice not in ['y', 'yes']:
            print("感谢使用！再见！")
            break


if __name__ == "__main__":
    main()