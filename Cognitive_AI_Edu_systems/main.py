# main.py - 集成增强问卷系统的完整版本
import argparse
import sys
from typing import Dict, List
import numpy as np
import os
# 原有导入
from unitary.config_unitary.config_manager import ConfigManager
from unitary.trainer_unitary.trainer_interface import TrainingResult
from unitary.trainer_unitary.training_dispatcher import TrainingDispatcher
from unitary.interaction_handler import InteractionHandler
from unitary.trainer_unitary.training_utils import TrainingUtils
from utils.data_saver import CognitiveDataSaver
from utils.report_generator import ReportGenerator
from unitary.multi_person_orchestrator import MultiPersonOrchestrator

# 🆕 增强问卷系统导入
try:
    from questionnaire_ai_torch import (
        InteractiveQuestionnaire,
        QuestionnaireAnalyzer,
        EnhancedTrainingUtils,
        analyze_and_display_results,
        generate_training_configuration
    )
    # 🆕 新增增强问卷导入
    from questionnaire_ai_torch.interfaces.enhanced_questionnaire import EnhancedQuestionnaire

    QUESTIONNAIRE_AVAILABLE = True
    ENHANCED_QUESTIONNAIRE_AVAILABLE = True
except ImportError as e:
    print(f"⚠️  问卷系统导入失败: {e}")
    QUESTIONNAIRE_AVAILABLE = False
    ENHANCED_QUESTIONNAIRE_AVAILABLE = False

# 🆕 添加转换器导入
try:
    # 添加转换器路径到系统路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    transformers_dir = os.path.join(current_dir, 'data_transformers')
    if transformers_dir not in sys.path:
        sys.path.insert(0, transformers_dir)

    from data_transformers import QuestionnaireTransformer, TrainingAdapter, ParameterValidator

    DATA_TRANSFORMERS_AVAILABLE = True
    print("✅ 数据转换器加载成功")
except ImportError as e:
    print(f"⚠️ 数据转换器导入失败: {e}")
    DATA_TRANSFORMERS_AVAILABLE = False

from data_transformers import QuestionnaireTransformer, TrainingAdapter, ParameterValidator ,SafeDataTransformer,DataFlowDiagnoser


try:
    from data_transformers.data_diagnosis_tool import DataFlowDiagnoser
    from data_transformers.safe_data_transformer import SafeDataTransformer
    SAFE_TRANSFORMER_AVAILABLE = True
    print("✅ 安全数据转换器加载成功")
except ImportError as e:
    print(f"⚠️ 安全数据转换器导入失败: {e}")
    SAFE_TRANSFORMER_AVAILABLE = False

try:
    from data_transformers.test.emergency_fix_v2 import install_global_ensure_numeric_fix, safe_ensure_numeric_parameters_wrapper
    install_global_ensure_numeric_fix()
    print("✅ 全局错误修复已安装")
except Exception as e:
    print(f"⚠️ 全局错误修复安装失败: {e}")

# 创建全局配置管理器实例
config_manager = ConfigManager()

class TrainingOrchestrator:
    """训练流程协调器 - 集成增强问卷系统版本"""

    def __init__(self, config_manager: ConfigManager):
        self.config = config_manager
        self.dispatcher = TrainingDispatcher(config_manager)
        self.report_generator = ReportGenerator(
            saving_config=config_manager.saving_config,
            learning_advisor=config_manager.learning_advisor,
            efficiency_advisor=config_manager.efficiency_advisor
        )

    def run_training(self, mode: str, concepts: List[str], learning_profile: Dict = None,
                     save_results: bool = False, custom_config: Dict = None,
                     questionnaire_results: Dict = None) -> TrainingResult:
        """运行指定模式的训练 - 集成增强问卷结果"""
        # 🆕 验证和修复学习参数
        if learning_profile:
            learning_profile = validate_learning_profile(learning_profile)

        # 🆕 使用增强问卷结果优化训练配置
        if questionnaire_results and questionnaire_results.get('success', False):
            print("🎯 使用问卷分析结果优化训练...")
            enhanced_config = self._enhance_config_with_enhanced_questionnaire(
                custom_config, questionnaire_results, mode
            )
            custom_config = enhanced_config

        # 使用分发器执行训练
        raw_results = self.dispatcher.dispatch_training(mode, concepts, learning_profile, custom_config)

        # 格式化结果
        result = self.dispatcher.format_training_result(raw_results, mode, learning_profile)

        # 🆕 添加增强问卷信息到结果
        if questionnaire_results:
            result.questionnaire_used = True
            result.analysis_confidence = questionnaire_results.get('overall_confidence', 0.5)
            result.learning_style = questionnaire_results['components']['learning_style']
            # 🆕 新增：添加歧义检测信息
            if 'understanding_consistency' in questionnaire_results.get('components', {}).get('learning_style', {}):
                result.understanding_consistency = questionnaire_results['components']['learning_style'][
                    'understanding_consistency']

        # 保存结果
        if save_results:
            self._save_training_results(result, mode, concepts, questionnaire_results)

        return result

    def _enhance_config_with_enhanced_questionnaire(self, custom_config: Dict,
                                                    questionnaire_results: Dict, mode: str) -> Dict:
        """使用增强问卷结果增强训练配置 - 完整修复"""
        if custom_config is None:
            custom_config = {}

        # 🆕 添加参数验证
        try:
            if DATA_TRANSFORMERS_AVAILABLE:
                validator = ParameterValidator()
                # 验证关键参数
                if 'components' in questionnaire_results and 'learning_style' in questionnaire_results['components']:
                    learning_style = questionnaire_results['components']['learning_style']
                    if 'parameters' in learning_style:
                        validated_params = validator.validate_learning_parameters(
                            learning_style['parameters'], "enhance_config.parameters"
                        )
                        # 使用验证后的参数
                        custom_config['learning_parameters'] = validated_params
        except Exception as e:
            print(f"⚠️ 配置增强参数验证失败: {e}")

        # 🆕 获取增强数据
        enhanced_data = questionnaire_results.get('enhanced_data', {})
        final_parameters = enhanced_data.get('final_parameters', {})
        network_analysis = enhanced_data.get('network_analysis', {})
        analyzed_concepts = enhanced_data.get('analyzed_concepts', [])

        # 🆕 获取个性化配置
        personalized_config = questionnaire_results.get('personalized_config', {})

        # 🆕 基于理解一致性调整训练策略
        understanding_consistency = questionnaire_results.get('components', {}).get('learning_style', {}).get(
            'understanding_consistency', 0.7)
        potential_ambiguities = questionnaire_results.get('components', {}).get('learning_style', {}).get(
            'potential_ambiguities', [])

        # 根据训练模式应用不同的增强
        if mode == 'ai':
            # AI模式：使用增强问卷的学习参数
            custom_config['learning_parameters'] = final_parameters  # 🆕 使用最终参数
            custom_config['personalized_strategies'] = personalized_config.get('recommended_strategies', [])

            # 🆕 基于网络特征调整AI训练
            network_density = network_analysis.get('network_density', 0.5)
            if network_density > 0.6:
                custom_config['structured_learning'] = True
                custom_config['hierarchical_progression'] = True
            elif network_density < 0.4:
                custom_config['exploratory_learning'] = True
                custom_config['broad_exploration'] = True

            # 🆕 基于理解一致性调整AI训练
            if understanding_consistency < 0.6:
                custom_config['focus_reinforcement'] = True  # 理解不一致时加强聚焦
                custom_config['ambiguity_resolution'] = potential_ambiguities
                custom_config['step_by_step_learning'] = True

        elif mode == 'branch':
            # 分支模式：使用问卷的学习重点
            focus_areas = personalized_config.get('focus_areas', [])
            if focus_areas:
                custom_config['learning_focus'] = focus_areas[:3]  # 🆕 使用具体领域

            # 🆕 基于歧义检测和网络特征调整分支策略
            if potential_ambiguities:
                custom_config['clarification_branches'] = True
                custom_config['ambiguity_focused_branches'] = potential_ambiguities[:2]

            # 🆕 基于网络连接性调整分支复杂度
            network_connections = network_analysis.get('total_connections', 0)
            if network_connections > 20:
                custom_config['complex_branching'] = True
            else:
                custom_config['simple_branching'] = True

        elif mode == 'hybrid':
            # 混合模式：综合应用问卷信息
            custom_config['difficulty_adjustment'] = personalized_config.get('difficulty_adjustment', 1.0)
            custom_config['learning_pace'] = personalized_config.get('learning_pace', 'standard')

            # 🆕 基于网络特征和理解一致性调整混合策略
            network_size = network_analysis.get('network_size', 0)
            custom_config['adaptive_focus'] = understanding_consistency < 0.7

            if network_size > 30:
                custom_config['comprehensive_integration'] = True
            else:
                custom_config['focused_integration'] = True

        # 🆕 添加增强问卷元数据
        custom_config['enhanced_questionnaire_analysis'] = {
            'method': questionnaire_results.get('analysis_method', 'enhanced_semantic_network'),
            'confidence': questionnaire_results.get('overall_confidence', 0.5),
            'style_classification': questionnaire_results['components']['learning_style']['style_classification'],
            'understanding_consistency': understanding_consistency,
            'potential_ambiguities': potential_ambiguities,
            # 🆕 新增网络数据
            'network_density': network_analysis.get('network_density', 0.5),
            'network_size': network_analysis.get('network_size', 0),
            'total_connections': network_analysis.get('total_connections', 0),
            'predominant_patterns': network_analysis.get('predominant_cognitive_patterns', []),
            'analyzed_concepts_count': len(analyzed_concepts),
            'user_network_maturity': network_analysis.get('network_maturity', 'developing')
        }

        # 🆕 添加学习路径配置
        learning_path = enhanced_data.get('learning_path', {})
        if learning_path:
            custom_config['learning_path'] = {
                'main_domain': learning_path.get('main_domain', 'cs'),
                'recommended_concepts': learning_path.get('recommended_concepts', []),
                'prerequisite_concepts': learning_path.get('prerequisite_concepts', []),
                'cross_domain_links': learning_path.get('cross_domain_links', [])
            }

        return custom_config


    def run_comparison(self, concepts: List[str], learning_profile: Dict = None,
                       save_results: bool = False, custom_config: Dict = None,
                       questionnaire_results: Dict = None) -> Dict:
        """运行完整对比测试 - 集成增强问卷结果"""
        all_results = {}

        # 运行所有模式
        for mode in ['basic', 'ai', 'branch', 'hybrid']:
            print(f"\n" + "=" * 50)
            print(f"模式: {mode}认知训练")
            if questionnaire_results:
                style = questionnaire_results['components']['learning_style']['style_classification']
                consistency = questionnaire_results.get('components', {}).get('learning_style', {}).get(
                    'understanding_consistency', 0)
                print(f"个性化配置: {style}学习风格 (理解一致性: {consistency:.2f})")
            print("=" * 50)

            if mode == 'basic':
                all_results[mode] = self.run_training(mode, concepts, None, save_results, custom_config)
            else:
                all_results[mode] = self.run_training(
                    mode, concepts, learning_profile, save_results, custom_config, questionnaire_results
                )

        # 生成对比报告
        comparison_df = self.report_generator.generate_comparison_report(
            all_results, self.config.semantic_mode, save_results
        )

        return {
            'all_results': all_results,
            'comparison_df': comparison_df,
            'best_mode': comparison_df.loc[
                comparison_df['学习效率评分'].idxmax(), '训练模式'] if not comparison_df.empty else 'basic',
            'questionnaire_used': questionnaire_results is not None,
            'enhanced_questionnaire': questionnaire_results and
                                      questionnaire_results.get('analysis_method') == 'enhanced_semantic_network'
        }

    def _save_training_results(self, result: TrainingResult, mode: str, concepts: List[str],
                               questionnaire_results: Dict = None):
        """保存训练结果 - 简化版本，避免未定义方法"""
        saver = CognitiveDataSaver()
        saver.set_mode_info(mode, self.config.semantic_mode)
        saver.set_saving_config(self.config.saving_config)
        saver.set_learning_templates(self.config.learning_templates)
        saver.set_advisors(
            learning_advisor=self.config.learning_advisor,
            efficiency_advisor=self.config.efficiency_advisor
        )

        # 🆕 简化：只保存基本的问卷数据
        if questionnaire_results:
            saver.set_questionnaire_data(questionnaire_results)

        # 确保历史数据附加到图上
        result.attach_to_graph()

        # 使用专门的保存方法
        saver.save_from_training_result(result, concepts, self.config)

        # 🆕 简化：移除增强训练摘要显示，避免依赖网络分析数据
        print(f"✅ 训练结果已保存 - 模式: {mode}, 概念数: {len(concepts)}")

    def _display_enhanced_training_summary(self, result: TrainingResult, questionnaire_results: Dict = None):
        """显示增强的训练摘要"""
        if not questionnaire_results:
            return

        print("\n" + "=" * 60)
        print("           🧠 个性化训练分析摘要")
        print("=" * 60)

        # 🆕 显示问卷相关信息
        enhanced_data = questionnaire_results.get('enhanced_data', {})
        network_analysis = enhanced_data.get('network_analysis', {})

        print(f"📊 个性化特征:")
        print(f"   学习风格: {questionnaire_results['components']['learning_style']['style_classification']}")
        print(
            f"   理解一致性: {questionnaire_results['components']['learning_style']['understanding_consistency']:.2f}")
        print(f"   网络密度: {network_analysis.get('network_density', 0):.2f}")
        print(f"   网络规模: {network_analysis.get('network_size', 0)}个节点")

        # 🆕 显示训练效果分析
        if hasattr(result, 'analysis_confidence'):
            print(f"🎯 训练效果:")
            print(f"   分析置信度: {result.analysis_confidence:.2f}")

        if hasattr(result, 'understanding_consistency'):
            print(f"   理解一致性改善: {result.understanding_consistency:.2f}")

        # 🆕 显示个性化策略应用
        predominant_patterns = network_analysis.get('predominant_cognitive_patterns', [])
        if predominant_patterns:
            print(f"💡 应用的认知模式: {', '.join(predominant_patterns)}")


# 🆕 增强问卷相关功能
def run_enhanced_questionnaire():
    """运行增强版智能问卷"""
    if not ENHANCED_QUESTIONNAIRE_AVAILABLE:
        print("❌ 增强问卷系统不可用")
        return None

    try:
        print("🧠 初始化增强语义网络...")

        # 🎯 先确保网络构建完成
        questionnaire = EnhancedQuestionnaire()

        # 🎯 检查组件状态
        if not hasattr(questionnaire, 'concept_mapper') or questionnaire.concept_mapper is None:
            print("❌ 语义分析组件初始化失败，使用标准问卷")
            return run_standard_questionnaire()

        # 运行增强问卷
        enhanced_report = questionnaire.run_enhanced_questionnaire()

        if enhanced_report:
            # 转换增强问卷结果为标准格式
            standard_results = convert_enhanced_report(enhanced_report)

            print("✅ 增强问卷分析完成!")
            display_enhanced_insights(enhanced_report)

            # 询问是否使用配置
            use_config = input("\n是否使用这些个性化配置进行训练? (y/n, 默认y): ").strip().lower()
            if use_config in ['y', 'yes', '']:
                return standard_results
            else:
                print("⏭️ 使用标准配置")
                return None

        return None
    except Exception as e:
        print(f"❌ 增强问卷运行失败: {e}")
        return run_standard_questionnaire()

def run_standard_questionnaire():
    """运行标准问卷"""
    if not QUESTIONNAIRE_AVAILABLE:
        print("❌ 标准问卷系统不可用")
        return None

    questionnaire = InteractiveQuestionnaire()
    user_responses = questionnaire.run_complete_questionnaire()

    if not user_responses:
        return None

    analyzer = QuestionnaireAnalyzer()
    questionnaire_results = analyzer.analyze_complete_questionnaire(user_responses)

    if questionnaire_results and questionnaire_results.get('success', False):
        analyze_and_display_results(questionnaire_results)
        generate_training_configuration(questionnaire_results)

        use_config = input("\n是否使用这些个性化配置进行训练? (y/n, 默认y): ").strip().lower()
        if use_config in ['y', 'yes', '']:
            return questionnaire_results

    return None


def run_questionnaire_system(use_enhanced: bool = True):
    """运行问卷系统收集用户数据 - 修复重复调用问题"""
    if not QUESTIONNAIRE_AVAILABLE:
        print("❌ 问卷系统不可用，使用随机参数")
        return None

    print("\n📝 个性化学习评估问卷")
    print("=" * 50)

    # 🆕 直接返回，避免在增强问卷模式中重复调用
    if use_enhanced and ENHANCED_QUESTIONNAIRE_AVAILABLE:
        print("🧠 使用智能增强问卷模式")
        print("💡 此模式能检测概念理解歧义并提供更精准的分析")
        # 🆕 注意：这里不实际运行问卷，只是返回标识
        return "enhanced_mode"
    else:
        print("📋 使用标准问卷模式")
        # 🆕 这里也不实际运行，避免重复
        return "standard_mode"


def convert_enhanced_report(enhanced_report: Dict) -> Dict:
    """将增强问卷报告转换为标准格式 - 使用安全转换器"""
    print("🔄 转换增强问卷数据到训练格式...")

    if not SAFE_TRANSFORMER_AVAILABLE:
        print("⚠️ 安全转换器不可用，使用旧版转换")
        return _legacy_convert_enhanced_report(enhanced_report)

    try:
        print("🛡️ 使用安全数据转换器...")
        transformer = SafeDataTransformer()
        result = transformer.transform_enhanced_to_training_safe(enhanced_report)

        if result.get('fallback_mode'):
            print("⚠️ 安全转换器使用回退模式，数据可能不完整")
            # 在回退模式下，尝试使用旧版转换作为补充
            legacy_result = _legacy_convert_enhanced_report(enhanced_report)
            if legacy_result and legacy_result.get('success'):
                print("💡 结合旧版转换结果优化回退数据")
                result.update({
                    'enhanced_data': legacy_result.get('enhanced_data', {}),
                    'personalized_config': legacy_result.get('personalized_config', {})
                })
        else:
            print("🎉 安全转换器转换成功")

        return result

    except Exception as e:
        print(f"❌ 安全转换器失败: {e}")
        print("🔄 回退到旧版转换")
        return _legacy_convert_enhanced_report(enhanced_report)

def diagnose_enhanced_questionnaire_output():
    """诊断增强问卷输出"""
    if not ENHANCED_QUESTIONNAIRE_AVAILABLE:
        print("❌ 增强问卷系统不可用")
        return

    try:
        print("🧪 运行增强问卷进行诊断...")
        questionnaire = EnhancedQuestionnaire()
        enhanced_report = questionnaire.run_enhanced_questionnaire()

        if enhanced_report:
            diagnoser = DataFlowDiagnoser()
            report = diagnoser.generate_diagnosis_report(enhanced_report)
            print(report)

            # 保存诊断报告
            with open("enhanced_questionnaire_diagnosis.txt", "w", encoding="utf-8") as f:
                f.write(report)
            print("📄 诊断报告已保存到: enhanced_questionnaire_diagnosis.txt")
        else:
            print("❌ 增强问卷运行失败")

    except Exception as e:
        print(f"❌ 诊断失败: {e}")
        import traceback
        traceback.print_exc()


def _build_standard_result(enhanced_report: Dict, final_parameters: Dict, baseline_parameters: Dict) -> Dict:
    """构建标准结果 - 修复版本"""
    concept_scores = enhanced_report.get('concept_understanding', {}).get('concept_scores', {})
    learning_style = enhanced_report.get('learning_style', {})
    network_analysis = enhanced_report.get('network_analysis', {})
    analyzed_concepts = enhanced_report.get('analyzed_concepts', [])

    # 🎯 计算理解一致性
    understanding_consistency = calculate_understanding_consistency(concept_scores)

    return {
        'success': True,
        'components': {
            'learning_style': {
                'style_classification': learning_style.get('style', 'balanced'),
                'parameters': final_parameters,  # 🎯 使用修复后的参数
                'identified_strengths': enhanced_report.get('recommendations', {}).get('leverage_strengths', []),
                'learning_recommendations': enhanced_report.get('recommendations', {}).get('learning_strategies', []),
                'understanding_consistency': understanding_consistency,
                'potential_ambiguities': detect_potential_ambiguities(concept_scores)
            },
            'concept_understanding': {
                'overall_understanding': enhanced_report.get('concept_understanding', {}).get('overall_understanding',
                                                                                              0.5),
                'knowledge_structure': {
                    'structure_type': 'enhanced_semantic_network',
                    'network_density': network_analysis.get('network_density', 0.5),
                    'network_size': network_analysis.get('network_size', 0)
                }
            }
        },
        'personalized_config': {
            'recommended_strategies': enhanced_report.get('recommendations', {}).get('learning_strategies', []),
            'difficulty_adjustment': 'adaptive',
            'learning_pace': 'personalized',
            'concept_priorities': [
                {
                    'concept': concept,
                    'priority_score': 1 - score if isinstance(score, (int, float)) else 0.5,
                    'current_understanding': score if isinstance(score, (int, float)) else 0.5,
                    'suggested_focus': '需要加强' if (isinstance(score, (int, float)) and score < 0.3)
                    else '巩固理解' if (isinstance(score, (int, float)) and score < 0.6)
                    else '深化应用'
                }
                for concept, score in concept_scores.items()
            ],
            'ambiguity_resolution_strategies': generate_ambiguity_strategies(concept_scores),
            'focus_areas': enhanced_report.get('recommendations', {}).get('focus_areas', [])
        },
        # 🎯 增强数据：使用修复后的参数
        'enhanced_data': {
            'final_parameters': final_parameters,
            'baseline_parameters': baseline_parameters,
            'network_analysis': network_analysis,
            'analyzed_concepts': analyzed_concepts,
            'learning_path': enhanced_report.get('learning_path', {}),
            'user_network_features': enhanced_report.get('user_network_features', {}),
            'analysis_statistics': enhanced_report.get('analysis_statistics', {})
        },
        'overall_confidence': min(0.95, enhanced_report.get('concept_understanding', {}).get('overall_understanding',
                                                                                             0.5) + 0.2),
        'analysis_method': 'enhanced_semantic_network',
        'questionnaire_type': 'enhanced_semantic_network'
    }

def _extract_and_validate_parameters(enhanced_report: Dict) -> Dict:
    """安全地提取最终参数 - 修复版本"""
    # 🎯 优先级1：直接从 final_parameters 获取
    if 'final_parameters' in enhanced_report:
        params = enhanced_report['final_parameters']
        if _is_valid_parameter_dict(params):
            return params.copy()

    # 🎯 优先级2：从 learning_style.parameters 获取
    learning_style = enhanced_report.get('learning_style', {})
    if 'parameters' in learning_style:
        params = learning_style['parameters']
        if _is_valid_parameter_dict(params):
            return params.copy()

    # 🎯 优先级3：使用默认参数
    return _get_default_parameters()


def _is_valid_parameter_dict(params) -> bool:
    """检查参数字典是否有效"""
    if not isinstance(params, dict):
        return False

    required_params = ['focus_strength', 'exploration_tendency', 'memory_persistence',
                       'abstraction_ability', 'cross_domain_facility']

    # 检查是否包含所有必要参数
    if not all(param in params for param in required_params):
        return False

    # 检查所有参数值都是数值类型
    return all(isinstance(params[param], (int, float)) for param in required_params)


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

def calculate_understanding_consistency(concept_scores: Dict[str, float]) -> float:
    """计算理解一致性"""
    if not concept_scores or len(concept_scores) < 2:
        return 0.5

    scores = list(concept_scores.values())
    variance = np.var(scores)
    consistency = 1.0 - min(1.0, variance * 3)  # 调整缩放因子

    return max(0.1, consistency)


def detect_potential_ambiguities(concept_scores: Dict[str, float]) -> List[str]:
    """检测潜在歧义概念"""
    ambiguities = []

    for concept, score in concept_scores.items():
        if score < 0.3:
            ambiguities.append(f"{concept}（基础理解薄弱）")
        elif 0.3 <= score < 0.5:
            ambiguities.append(f"{concept}（可能存在概念混淆）")

    return ambiguities[:3]


def generate_ambiguity_strategies(concept_scores: Dict[str, float]) -> List[str]:
    """生成歧义处理策略"""
    strategies = []
    low_understanding_concepts = [concept for concept, score in concept_scores.items() if score < 0.5]

    if low_understanding_concepts:
        strategies.append(f"重点澄清概念: {', '.join(low_understanding_concepts[:2])}")
        strategies.append("建议通过具体示例加强理解")

    if any(score < 0.3 for score in concept_scores.values()):
        strategies.append("采用渐进式学习方法，从基础概念开始")

    return strategies if strategies else ["当前理解较为一致，按计划推进学习"]


def display_enhanced_insights(enhanced_report: Dict):
    """显示增强问卷的深度洞察"""
    print("\n" + "=" * 50)
    print("           🧠 深度学习洞察")
    print("=" * 50)

    understanding = enhanced_report.get('concept_understanding', {})
    recommendations = enhanced_report.get('recommendations', {})
    learning_style = enhanced_report.get('learning_style', {})

    # 🆕 计算理解一致性
    concept_scores = understanding.get('concept_scores', {})
    consistency = calculate_understanding_consistency(concept_scores)

    print(f"📊 总体理解水平: {understanding.get('overall_understanding', 0):.2f}/1.0")
    print(f"🎯 学习风格: {learning_style.get('style', '未知')}")
    print(f"🔍 理解一致性: {consistency:.2f}/1.0")

    if consistency < 0.6:
        print("💡 检测到理解不一致，建议加强概念聚焦")

    if understanding.get('strong_areas'):
        print(f"✨ 优势领域: {', '.join(understanding['strong_areas'][:3])}")
    if understanding.get('weak_areas'):
        print(f"🔧 需要加强: {', '.join(understanding['weak_areas'][:3])}")

    # 🆕 显示潜在歧义
    ambiguities = detect_potential_ambiguities(concept_scores)
    if ambiguities:
        print(f"⚠️  潜在歧义概念: {', '.join(ambiguities)}")

    print(f"\n💡 智能推荐:")
    for strategy in recommendations.get('learning_strategies', [])[:3]:
        print(f"   • {strategy}")


# 🆕 替换原有的 get_personalized_learning_config 函数
def get_personalized_learning_config(questionnaire_results: Dict):
    """基于问卷结果生成个性化学习配置 - 使用适配器"""
    if not questionnaire_results:
        print("⚠️ 问卷结果为空，使用回退配置")
        return _get_fallback_learning_config()

    if not DATA_TRANSFORMERS_AVAILABLE:
        print("⚠️ 数据转换器不可用，使用旧版配置")
        return _legacy_get_personalized_learning_config(questionnaire_results)

    try:
        adapter = TrainingAdapter()
        result = adapter.adapt_questionnaire_for_training(questionnaire_results)

        if result.get('personalized', False):
            print("🎉 训练适配器适配成功")
        else:
            print("⚠️ 训练适配器适配失败，使用旧版配置")
            return _legacy_get_personalized_learning_config(questionnaire_results)

        return result
    except Exception as e:
        print(f"❌ 训练适配器失败: {e}")
        return _legacy_get_personalized_learning_config(questionnaire_results)

def _extract_learning_profile_safely(questionnaire_results: Dict) -> Dict:
    """安全地提取学习参数"""
    # 🎯 尝试从多个位置获取参数
    potential_sources = [
        questionnaire_results.get('components', {}).get('learning_style', {}).get('parameters'),
        questionnaire_results.get('enhanced_data', {}).get('final_parameters'),
        questionnaire_results.get('enhanced_data', {}).get('baseline_parameters')
    ]

    for params in potential_sources:
        if _is_valid_parameter_dict(params):
            return _ensure_numeric_parameters(params)

    # 🎯 如果都失败，使用默认参数
    return _get_default_parameters()


# 🆕 保留旧版函数作为回退
def _legacy_convert_enhanced_report(enhanced_report: Dict) -> Dict:
    """旧版转换函数 - 作为回退"""
    print("🔄 使用旧版转换函数...")
    try:
        # 这里是原有的 convert_enhanced_report 函数内容
        concept_scores = enhanced_report.get('concept_understanding', {}).get('concept_scores', {})
        learning_style = enhanced_report.get('learning_style', {})

        # 🆕 修复：获取最终参数（优先使用 final_parameters）
        final_parameters = enhanced_report.get('final_parameters', {})
        if not final_parameters and 'parameters' in learning_style:
            final_parameters = learning_style['parameters']

        # 🆕 修复：确保参数完整
        if not final_parameters:
            final_parameters = {
                'focus_strength': 0.5,
                'exploration_tendency': 0.5,
                'memory_persistence': 0.55,
                'abstraction_ability': 0.55,
                'cross_domain_facility': 0.5
            }

        # 🆕 修复：获取网络分析数据
        network_analysis = enhanced_report.get('network_analysis', {})
        analyzed_concepts = enhanced_report.get('analyzed_concepts', [])

        # 🆕 计算理解一致性
        understanding_consistency = calculate_understanding_consistency(concept_scores)

        return {
            'success': True,
            'components': {
                'learning_style': {
                    'style_classification': learning_style.get('style', 'balanced'),
                    'parameters': final_parameters,  # 🆕 使用最终参数
                    'identified_strengths': enhanced_report.get('recommendations', {}).get('leverage_strengths', []),
                    'learning_recommendations': enhanced_report.get('recommendations', {}).get('learning_strategies',
                                                                                               []),
                    'understanding_consistency': understanding_consistency,
                    'potential_ambiguities': detect_potential_ambiguities(concept_scores)
                },
                'concept_understanding': {
                    'overall_understanding': enhanced_report.get('concept_understanding', {}).get(
                        'overall_understanding', 0.5),
                    'knowledge_structure': {
                        'structure_type': 'enhanced_semantic_network',
                        'network_density': network_analysis.get('network_density', 0.5),
                        'network_size': network_analysis.get('network_size', 0)
                    }
                }
            },
            'personalized_config': {
                'recommended_strategies': enhanced_report.get('recommendations', {}).get('learning_strategies', []),
                'difficulty_adjustment': 'adaptive',
                'learning_pace': 'personalized',
                'concept_priorities': [
                    {
                        'concept': concept,
                        'priority_score': 1 - score,
                        'current_understanding': score,
                        'suggested_focus': '需要加强' if score < 0.3 else '巩固理解' if score < 0.6 else '深化应用'
                    }
                    for concept, score in concept_scores.items()
                ],
                'ambiguity_resolution_strategies': generate_ambiguity_strategies(concept_scores),
                'focus_areas': enhanced_report.get('recommendations', {}).get('focus_areas', [])
            },
            # 🆕 新增：传递增强数据
            'enhanced_data': {
                'final_parameters': final_parameters,
                'baseline_parameters': enhanced_report.get('baseline_parameters', {}),
                'network_analysis': network_analysis,
                'analyzed_concepts': analyzed_concepts,
                'learning_path': enhanced_report.get('learning_path', {}),
                'user_network_features': enhanced_report.get('user_network_features', {}),
                'analysis_statistics': enhanced_report.get('analysis_statistics', {})
            },
            'overall_confidence': min(0.95,
                                      enhanced_report.get('concept_understanding', {}).get('overall_understanding',
                                                                                           0.5) + 0.2),
            'analysis_method': 'enhanced_semantic_network',
            'questionnaire_type': 'enhanced_semantic_network'
        }
    except Exception as e:
        print(f"❌ 旧版转换函数失败: {e}")
        return {
            'success': False,
            'error': 'legacy_conversion_failed',
            'components': {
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
                    'learning_recommendations': ['转换失败，使用默认配置'],
                    'understanding_consistency': 0.5,
                    'potential_ambiguities': []
                }
            }
        }

def _get_fallback_learning_config():
    """获取回退学习配置"""
    print("🔄 使用回退学习配置")
    return {
        'learning_profile': {
            'focus_strength': 0.5,
            'exploration_tendency': 0.5,
            'memory_persistence': 0.55,
            'abstraction_ability': 0.55,
            'cross_domain_facility': 0.5
        },
        'concepts': ['机器学习', '算法', '神经网络', '数据结构'],
        'personalized': False,
        'fallback_reason': 'configuration_failed'
    }

def _legacy_get_personalized_learning_config(questionnaire_results: Dict):
    """旧版学习配置函数 - 作为回退"""
    print("🔄 使用旧版学习配置函数...")
    try:
        # 这里是原有的 get_personalized_learning_config 函数内容
        if 'components' in questionnaire_results and 'learning_style' in questionnaire_results['components']:
            enhanced_style = questionnaire_results['components']['learning_style']
            enhanced_data = questionnaire_results.get('enhanced_data', {})

            # 🆕 转换参数格式
            converted_profile = convert_enhanced_learning_style(enhanced_style)

            # 🆕 基于网络特征进一步优化参数
            network_analysis = enhanced_data.get('network_analysis', {})
            if network_analysis.get('network_density', 0) > 0.6:
                # 高密度网络：增强聚焦能力
                converted_profile['focus_strength'] = min(0.9, converted_profile.get('focus_strength', 0.5) + 0.1)
            elif network_analysis.get('network_density', 0) < 0.4:
                # 低密度网络：增强探索倾向
                converted_profile['exploration_tendency'] = min(0.9, converted_profile.get('exploration_tendency',
                                                                                           0.5) + 0.1)

            # 🆕 获取个性化概念集
            concepts = EnhancedTrainingUtils.get_personalized_concept_set(questionnaire_results, 'enhanced')

            # 🆕 基于学习路径优化概念选择
            learning_path = enhanced_data.get('learning_path', {})
            if learning_path and learning_path.get('recommended_concepts'):
                # 合并推荐概念
                recommended_concepts = learning_path['recommended_concepts']
                concepts = list(set(concepts + recommended_concepts))[:15]

            return {
                'learning_profile': converted_profile,
                'concepts': concepts,
                'personalized': True,
                'questionnaire_results': questionnaire_results,
                'understanding_consistency': enhanced_style.get('understanding_consistency', 0.7),
                'network_features': network_analysis,
                'learning_path': learning_path
            }
        else:
            # 🆕 如果格式不正确，使用标准方法
            learning_profile = EnhancedTrainingUtils.generate_personalized_learning_profile(questionnaire_results)
            concepts = EnhancedTrainingUtils.get_personalized_concept_set(questionnaire_results, 'enhanced')

            return {
                'learning_profile': learning_profile,
                'concepts': concepts,
                'personalized': True,
                'questionnaire_results': questionnaire_results
            }
    except Exception as e:
        print(f"❌ 旧版学习配置函数失败: {e}")
        return _get_fallback_learning_config()

def _extract_concepts_safely(questionnaire_results: Dict) -> List[str]:
    """安全地提取概念列表"""
    try:
        # 🎯 从增强数据获取概念
        enhanced_data = questionnaire_results.get('enhanced_data', {})
        analyzed_concepts = enhanced_data.get('analyzed_concepts', [])

        if analyzed_concepts:
            return analyzed_concepts

        # 🎯 从学习路径获取概念
        learning_path = enhanced_data.get('learning_path', {})
        recommended_concepts = learning_path.get('recommended_concepts', [])

        if recommended_concepts:
            return recommended_concepts

    except Exception as e:
        print(f"⚠️ 提取概念列表失败: {e}")

    # 🎯 回退到默认概念集
    return TrainingUtils.get_concept_set('enhanced')

def _extract_baseline_parameters(enhanced_report: Dict) -> Dict:
    """安全地提取基准参数"""
    baseline_params = enhanced_report.get('baseline_parameters', {})
    if _is_valid_parameter_dict(baseline_params):
        return baseline_params.copy()
    return _get_default_parameters()

def _get_default_parameters() -> Dict:
    """获取默认参数"""
    return {
        'focus_strength': 0.5,
        'exploration_tendency': 0.5,
        'memory_persistence': 0.55,
        'abstraction_ability': 0.55,
        'cross_domain_facility': 0.5
    }

def convert_enhanced_learning_style(enhanced_style: Dict) -> Dict:
    """将增强问卷的学习风格转换为系统期望的格式"""
    # 🆕 直接使用校准后的参数
    parameters = enhanced_style.get('parameters', {})

    # 确保所有必要参数都存在
    required_params = {
        'focus_strength': 0.5,
        'exploration_tendency': 0.5,
        'memory_persistence': 0.55,
        'abstraction_ability': 0.55,
        'cross_domain_facility': 0.5
    }

    converted = {}
    for param, default in required_params.items():
        converted[param] = parameters.get(param, default)
        # 确保参数在有效范围内
        converted[param] = max(0.1, min(0.9, converted[param]))

    return converted

def validate_learning_profile(learning_profile: Dict) -> Dict:
    """验证学习参数格式并修复缺失参数"""
    required_params = {
        'focus_strength': 0.5,
        'exploration_tendency': 0.5,
        'memory_persistence': 0.55,
        'abstraction_ability': 0.55,
        'cross_domain_facility': 0.5
    }

    validated_profile = learning_profile.copy() if learning_profile else {}

    # 🆕 确保所有必要参数都存在
    for param, default_value in required_params.items():
        if param not in validated_profile:
            validated_profile[param] = default_value
            print(f"⚠️  缺失参数 {param}，使用默认值 {default_value}")

    # 🆕 确保参数在有效范围内
    for param in required_params.keys():
        if param in validated_profile:
            validated_profile[param] = max(0.1, min(0.9, validated_profile[param]))

    return validated_profile

def run_multi_person_test():
    """运行多人测试模式 - 更新版本"""
    print("👥 启动多人测试模式")
    print("=" * 50)

    # 获取配置
    interaction = InteractionHandler()
    multi_config = interaction.get_multi_person_config()
    semantic_mode = interaction.get_semantic_mode_input()

    # 配置管理器
    config_manager.set_semantic_mode(semantic_mode)
    config_manager.set_training_mode(multi_config['training_mode'])
    config_manager.set_concept_type(multi_config['concept_type'])
    config_manager.set_iterations(multi_config['iterations'])

    # 创建协调器
    orchestrator = MultiPersonOrchestrator(config_manager)

    # 显示配置摘要
    print(f"\n📋 多人测试配置:")
    print(f"  测试人数: {multi_config['num_people']}")
    print(f"  训练模式: {multi_config['training_mode']}")
    print(f"  概念集: {multi_config['concept_type']}")
    print(f"  迭代次数: {multi_config['iterations']}")
    print(f"  语义模式: {semantic_mode}")
    print("=" * 50)

    # 确认开始
    confirm = input("\n确认开始多人测试? (按Enter开始，输入q退出): ").strip()
    if confirm.lower() in ['q', 'quit', 'exit']:
        print("多人测试已取消")
        return None

    # 执行测试
    population_results = orchestrator.run_multi_person_test(multi_config)

    # 分析结果
    if population_results:
        results = orchestrator.analyze_and_save_results(
            population_results, multi_config['training_mode'], semantic_mode, multi_config
        )
        return results
    else:
        print("❌ 多人测试没有产生有效结果")
        return {}


def run_interactive_mode():
    """交互式模式 - 彻底修复重复调用"""
    print("🧠 认知教育系统 - 交互式模式")
    print("=" * 50)

    print("\n请选择运行模式:")
    print("1. 单人训练模式")
    print("2. 多人测试模式")
    if QUESTIONNAIRE_AVAILABLE:
        print("3. 个性化问卷模式")
        if ENHANCED_QUESTIONNAIRE_AVAILABLE:
            print("4. 🧠 智能增强问卷模式 (推荐)")

    mode_choice = input("请输入选择 (1-4, 默认1): ").strip()

    # 🆕 确保每个分支都有明确的训练启动
    if mode_choice == '2':
        return run_multi_person_test()
    elif mode_choice == '3' and QUESTIONNAIRE_AVAILABLE:
        return run_questionnaire_priority_mode()
    elif mode_choice == '4' and ENHANCED_QUESTIONNAIRE_AVAILABLE:
        # 🆕 直接运行增强问卷并启动训练
        return run_enhanced_questionnaire_priority_mode()
    else:
        # 🆕 默认运行基础训练
        return run_basic_interactive_mode()

def quick_test(semantic_mode='chinese'):
    """快速测试函数"""
    config_manager.set_training_mode('basic')
    config_manager.set_semantic_mode(semantic_mode)
    config_manager.set_concept_type('small')
    config_manager.set_iterations(3000)

    orchestrator = TrainingOrchestrator(config_manager)
    concepts = TrainingUtils.get_concept_set('small')
    return orchestrator.run_training('basic', concepts, save_results=False)


def full_ai_training(semantic_mode='chinese'):
    """完整的AI优化训练"""
    config_manager.set_training_mode('ai')
    config_manager.set_semantic_mode(semantic_mode)
    config_manager.set_concept_type('enhanced')
    config_manager.set_iterations(15000)

    orchestrator = TrainingOrchestrator(config_manager)
    concepts = TrainingUtils.get_concept_set('enhanced')
    learning_profile = TrainingUtils.generate_random_learning_profile()
    return orchestrator.run_training('ai', concepts, learning_profile, save_results=True)


def run_questionnaire_priority_mode():
    """问卷优先模式 - 先问卷后训练"""
    print("\n🎯 个性化问卷优先模式")
    print("=" * 50)

    # 运行问卷系统（标准模式）
    questionnaire_results = run_questionnaire_system(use_enhanced=False)

    if not questionnaire_results:
        print("❌ 问卷模式失败，退回标准交互模式")
        return run_basic_interactive_mode()

    # 基于问卷结果自动配置训练
    return _run_personalized_training(questionnaire_results)

def run_enhanced_questionnaire_priority_mode():
    """🆕 增强问卷优先模式 - 终极修复版本"""
    print("\n🎯 智能增强问卷优先模式")
    print("=" * 50)
    print("💡 此模式能检测概念理解歧义，提供更精准的个性化学习路径")

    # 🆕 直接运行增强问卷，避免循环调用
    if not ENHANCED_QUESTIONNAIRE_AVAILABLE:
        print("❌ 增强问卷系统不可用")
        return None

    try:
        print("🧠 初始化增强语义网络...")
        questionnaire = EnhancedQuestionnaire()

        # 🎯 简化的组件状态检查
        if not hasattr(questionnaire, 'concept_mapper'):
            print("❌ 语义分析组件初始化失败")
            return None

        # 直接运行增强问卷
        enhanced_report = questionnaire.run_enhanced_questionnaire()

        if enhanced_report:
            print("✅ 增强问卷分析完成!")

            # 🆕 直接显示洞察，不进行复杂的转换
            if hasattr(questionnaire, 'display_enhanced_insights'):
                questionnaire.display_enhanced_insights(enhanced_report)
            else:
                # 🆕 简化的结果显示
                print("\n📊 增强问卷分析摘要:")
                if 'learning_style' in enhanced_report:
                    style = enhanced_report['learning_style'].get('style', '未知')
                    print(f"   学习风格: {style}")
                if 'concept_understanding' in enhanced_report:
                    understanding = enhanced_report['concept_understanding'].get('overall_understanding', 0)
                    print(f"   总体理解: {understanding:.2f}/1.0")

            # 询问是否使用配置
            use_config = input("\n是否使用这些个性化配置进行训练? (y/n, 默认y): ").strip().lower()
            if use_config in ['y', 'yes', '']:
                # 🆕 使用修复后的转换方法
                from questionnaire_ai_torch import InteractiveQuestionnaire
                converter = InteractiveQuestionnaire()
                standard_results = converter._convert_enhanced_to_standard(enhanced_report)
                return standard_results
            else:
                print("⏭️ 使用标准配置")
                return None

        return None
    except Exception as e:
        print(f"❌ 增强问卷运行失败: {e}")
        return None


def _run_personalized_training(questionnaire_results: Dict):
    """运行个性化训练（共用逻辑）"""
    personalized_config = get_personalized_learning_config(questionnaire_results)

    # 获取必要的训练参数
    interaction = InteractionHandler()
    semantic_mode = interaction.get_semantic_mode_input()
    training_mode = interaction.get_training_mode_input()
    iterations = interaction.get_iterations_input()
    save_config = interaction.get_save_config_input()

    # 根据个性化概念集的大小选择合适的类型
    concept_count = len(personalized_config['concepts'])
    if concept_count <= 8:
        concept_type = 'small'
    elif concept_count <= 18:
        concept_type = 'basic'
    else:
        concept_type = 'enhanced'

    # 配置管理器
    config_manager.set_semantic_mode(semantic_mode)
    config_manager.set_training_mode(training_mode)
    config_manager.set_concept_type(concept_type)
    config_manager.set_iterations(iterations)

    # 创建协调器
    orchestrator = TrainingOrchestrator(config_manager)

    # 🆕 显示增强的个性化配置摘要
    print(f"\n📋 个性化训练配置:")
    print(f"  语义模式: {semantic_mode}")
    print(f"  训练模式: {training_mode}")
    print(f"  概念集: {len(personalized_config['concepts'])}个个性化概念")
    print(f"  学习风格: {questionnaire_results['components']['learning_style']['style_classification']}")

    # 🆕 显示理解一致性信息
    consistency = personalized_config.get('understanding_consistency', 0.7)
    print(f"  理解一致性: {consistency:.2f}/1.0")
    if consistency < 0.6:
        print("  💡 检测到理解不一致，训练将加强概念聚焦")

    print(f"  迭代次数: {iterations}")
    print("=" * 50)

    # 运行训练
    if training_mode == 'all':
        results = orchestrator.run_comparison(
            personalized_config['concepts'],
            personalized_config['learning_profile'],
            save_config['save_results'],
            save_config['custom_config'],
            questionnaire_results
        )
    else:
        results = orchestrator.run_training(
            training_mode,
            personalized_config['concepts'],
            personalized_config['learning_profile'],
            save_config['save_results'],
            save_config['custom_config'],
            questionnaire_results
        )

    return results


def run_basic_interactive_mode():
    """基础交互模式 - 避免循环调用"""
    print("\n🎯 启动基础训练模式")

    # 使用交互处理器获取输入
    interaction = InteractionHandler()
    semantic_mode = interaction.get_semantic_mode_input()
    training_mode = interaction.get_training_mode_input()
    concept_type = interaction.get_concept_type_input()
    iterations = interaction.get_iterations_input()
    save_config = interaction.get_save_config_input()

    # 配置管理器
    config_manager.set_semantic_mode(semantic_mode)
    config_manager.set_training_mode(training_mode)
    config_manager.set_concept_type(concept_type)
    config_manager.set_iterations(iterations)

    # 创建协调器
    orchestrator = TrainingOrchestrator(config_manager)
    concepts = TrainingUtils.get_concept_set(concept_type)
    learning_profile = TrainingUtils.generate_random_learning_profile()

    # 显示配置摘要
    print(f"\n📋 训练配置摘要:")
    print(f"  语义模式: {semantic_mode}")
    print(f"  训练模式: {training_mode}")
    print(f"  概念集: {concept_type} ({len(concepts)}个概念)")
    print(f"  迭代次数: {iterations}")
    print(f"  保存详细程度: {save_config['custom_config'].get('learning_suggestions_level', 'detailed')}")
    print(f"  保存结果: {'是' if save_config['save_results'] else '否'}")
    print("=" * 50)

    # 确认开始
    confirm = input("\n确认开始训练? (按Enter开始，输入q退出): ").strip()
    if confirm.lower() in ['q', 'quit', 'exit']:
        print("训练已取消")
        return

    # 运行训练
    if training_mode == 'all':
        results = orchestrator.run_comparison(
            concepts, learning_profile, save_config['save_results'], save_config['custom_config']
        )
    else:
        if training_mode == 'basic':
            results = orchestrator.run_training(
                training_mode, concepts, None, save_config['save_results'], save_config['custom_config']
            )
        else:
            results = orchestrator.run_training(
                training_mode, concepts, learning_profile, save_config['save_results'], save_config['custom_config']
            )

    print("\n🎉 所有训练完成！")
    return results


def run_command_line():
    """命令行模式 - 集成增强问卷选项"""
    parser = argparse.ArgumentParser(description='认知教育系统')
    parser.add_argument('--mode', type=str, choices=['basic', 'ai', 'branch', 'hybrid', 'all'],
                        default='basic', help='训练模式')
    parser.add_argument('--iterations', type=int, default=10000, help='迭代次数')
    parser.add_argument('--save', type=int, default=0, help='是否保存结果')
    parser.add_argument('--concepts', type=str, default='enhanced',
                        choices=['small', 'basic', 'enhanced', 'full'], help='概念集类型')
    parser.add_argument('--semantic', type=str, default='chinese',
                        choices=['english', 'chinese', 'hybrid', 'adaptive'], help='语义模式')
    # 🆕 增强问卷选项
    parser.add_argument('--questionnaire', action='store_true', help='使用标准问卷系统')
    parser.add_argument('--enhanced-questionnaire', action='store_true', help='使用增强问卷系统')
    parser.add_argument('--quick-questionnaire', action='store_true', help='使用快速问卷')

    args = parser.parse_args()

    # 🆕 处理增强问卷选项
    questionnaire_results = None
    if args.enhanced_questionnaire:
        if ENHANCED_QUESTIONNAIRE_AVAILABLE:
            questionnaire_results = run_questionnaire_system(use_enhanced=True)
        else:
            print("⚠️ 增强问卷系统不可用，使用标准问卷")
            questionnaire_results = run_questionnaire_system(use_enhanced=False)
    elif args.questionnaire or args.quick_questionnaire:
        questionnaire_results = run_questionnaire_system(use_enhanced=False)

    # 配置管理器设置
    config_manager.set_training_mode(args.mode)
    config_manager.set_semantic_mode(args.semantic)
    config_manager.set_concept_type(args.concepts)
    config_manager.set_iterations(args.iterations)

    # 创建协调器
    orchestrator = TrainingOrchestrator(config_manager)

    # 使用个性化配置
    if questionnaire_results:
        personalized_config = get_personalized_learning_config(questionnaire_results)
        concepts = personalized_config['concepts']
        learning_profile = personalized_config['learning_profile']
    else:
        concepts = TrainingUtils.get_concept_set(args.concepts)
        learning_profile = TrainingUtils.generate_random_learning_profile()

    # 运行训练
    if args.mode == 'all':
        results = orchestrator.run_comparison(concepts, learning_profile, bool(args.save), None, questionnaire_results)
    else:
        results = orchestrator.run_training(args.mode, concepts, learning_profile, bool(args.save), None,
                                            questionnaire_results)

    return results


def personalized_ai_training(semantic_mode='chinese'):
    """🆕 个性化AI训练"""
    if not QUESTIONNAIRE_AVAILABLE:
        print("问卷系统不可用，使用标准AI训练")
        return full_ai_training(semantic_mode)

    # 运行增强问卷
    questionnaire_results = run_questionnaire_system(use_enhanced=True)
    if not questionnaire_results:
        return full_ai_training(semantic_mode)

    config_manager.set_training_mode('ai')
    config_manager.set_semantic_mode(semantic_mode)
    config_manager.set_concept_type('enhanced')
    config_manager.set_iterations(15000)

    orchestrator = TrainingOrchestrator(config_manager)
    concepts = EnhancedTrainingUtils.get_personalized_concept_set(questionnaire_results, 'enhanced')
    learning_profile = EnhancedTrainingUtils.generate_personalized_learning_profile(questionnaire_results)

    return orchestrator.run_training('ai', concepts, learning_profile, True, None, questionnaire_results)


def main():
    """统一的主函数 - 彻底解决循环调用"""
    if len(sys.argv) > 1:
        if sys.argv[1] == '--diagnose':
            diagnose_enhanced_questionnaire_output()
            return
        else:
            run_command_line()
    else:
        try:
            # 🆕 简化流程，只运行一次
            results = run_interactive_mode()
            if results:
                print("\n🎉 训练完成！")
            else:
                print("\n👋 程序结束")

            # 🆕 明确退出，避免任何可能的循环
            return
        except KeyboardInterrupt:
            print("\n\n👋 程序被用户中断")
            return
        except Exception as e:
            print(f"\n❌ 程序运行出错: {e}")
            import traceback
            traceback.print_exc()
            return


if __name__ == "__main__":
    main()