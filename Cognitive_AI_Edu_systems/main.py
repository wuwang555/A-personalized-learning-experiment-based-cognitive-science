# main.py
# 基础包导入
import argparse
import sys
from typing import Dict, List
import numpy as np
# 导入自建 unitary 包（统一）
from unitary.config_unitary.config_manager import ConfigManager
from unitary.trainer_unitary.trainer_interface import TrainingResult
from unitary.trainer_unitary.training_dispatcher import TrainingDispatcher
from unitary.interaction_handler import InteractionHandler
from unitary.trainer_unitary.training_utils import TrainingUtils
from unitary.multi_person_orchestrator import MultiPersonOrchestrator

# 导入 utils 工具包
from utils.data_saver import CognitiveDataSaver
from utils.report_generator import ReportGenerator

# 问卷系统 questionnaire_ai 导入
try:
    from questionnaire_ai import (
        InteractiveQuestionnaire, # 问卷系统的互动模式（py先行版）
        QuestionnaireAnalyzer, # 问卷系统的分析器
        EnhancedTrainingUtils, # 问卷系统的训练器（增强版本）
        analyze_and_display_results, # 问卷系统的集成系统的分析、显示函数
        generate_training_configuration # 问卷系统的集成系统的配置生成器
    )
    # 🆕 新增增强问卷导入
    from questionnaire_ai.interfaces.enhanced_questionnaire import EnhancedQuestionnaire

    QUESTIONNAIRE_AVAILABLE = True
    ENHANCED_QUESTIONNAIRE_AVAILABLE = True
except ImportError as e:
    print(f"⚠️  问卷系统导入失败: {e}")
    QUESTIONNAIRE_AVAILABLE = False
    ENHANCED_QUESTIONNAIRE_AVAILABLE = False

try:
    from questionnaire_ai.analyzers.chinese_semantic_analyzer import ChineseSemanticService
    CHINESE_SEMANTIC_AVAILABLE = True
except ImportError:
    CHINESE_SEMANTIC_AVAILABLE = False
    print("⚠️ 中文语义分析组件不可用")

# 创建全局配置管理器实例
config_manager = ConfigManager()

# 🆕 全局概念收集器 - 在文件顶部添加
GLOBAL_CONCEPT_COLLECTOR = {
    'learning_goal_concepts': set(),      # 学习目标阶段提取的概念
    'concept_description_concepts': set(), # 概念描述阶段提取的概念
    'follow_up_concepts': set(),          # 追问阶段提取的概念
    'all_concepts': set()                 # 所有概念的并集
}


def collect_concepts(concepts, stage):
    """🆕 收集概念到全局收集器"""
    if not concepts:
        return

    if isinstance(concepts, list):
        for concept in concepts:
            if isinstance(concept, tuple):
                # 如果是(概念, 分数)格式，只取概念名
                concept_name = concept[0]
                GLOBAL_CONCEPT_COLLECTOR[stage].add(concept_name)
                GLOBAL_CONCEPT_COLLECTOR['all_concepts'].add(concept_name)
            elif isinstance(concept, str):
                # 如果是纯概念名
                GLOBAL_CONCEPT_COLLECTOR[stage].add(concept)
                GLOBAL_CONCEPT_COLLECTOR['all_concepts'].add(concept)
    elif isinstance(concepts, str):
        GLOBAL_CONCEPT_COLLECTOR[stage].add(concepts)
        GLOBAL_CONCEPT_COLLECTOR['all_concepts'].add(concepts)

    print(f"📥 概念收集 [{stage}]: 新增 {len(concepts) if isinstance(concepts, list) else 1} 个概念")


def get_all_collected_concepts():
    """🆕 获取所有收集的概念"""
    all_concepts = list(GLOBAL_CONCEPT_COLLECTOR['all_concepts'])
    print(f"📊 概念收集统计:")
    print(f"   学习目标阶段: {len(GLOBAL_CONCEPT_COLLECTOR['learning_goal_concepts'])} 个概念")
    print(f"   概念描述阶段: {len(GLOBAL_CONCEPT_COLLECTOR['concept_description_concepts'])} 个概念")
    print(f"   追问阶段: {len(GLOBAL_CONCEPT_COLLECTOR['follow_up_concepts'])} 个概念")
    print(f"   总计: {len(all_concepts)} 个概念")

    if all_concepts:
        print(f"   前10个概念: {', '.join(all_concepts[:10])}")

    return all_concepts


def reset_concept_collector():
    """🆕 重置概念收集器"""
    global GLOBAL_CONCEPT_COLLECTOR
    GLOBAL_CONCEPT_COLLECTOR = {
        'learning_goal_concepts': set(),
        'concept_description_concepts': set(),
        'follow_up_concepts': set(),
        'all_concepts': set()
    }
    print("🔄 概念收集器已重置")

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
        """运行指定模式的训练 - 简化参数处理"""

        # 🆕 简化的参数确定逻辑
        final_learning_profile = self._get_final_learning_profile(learning_profile, questionnaire_results)
        final_custom_config = self._get_final_custom_config(custom_config, questionnaire_results, mode)

        print(f"🎯 训练配置 - 模式: {mode}, 概念数: {len(concepts)}")
        if questionnaire_results:
            print(f"  个性化: 使用问卷分析结果")
            # 显示简要的学习参数
            for param, value in final_learning_profile.items():
                print(f"  {param}: {value:.3f}")
        else:
            print(f"  个性化: 使用默认参数")

        # 使用分发器执行训练
        raw_results = self.dispatcher.dispatch_training(mode, concepts, final_learning_profile, final_custom_config)

        # 格式化结果
        result = self.dispatcher.format_training_result(raw_results, mode, final_learning_profile)

        # 🆕 简化的问卷信息添加（兼容新旧格式）
        if questionnaire_results:
            result.questionnaire_used = True
            # 直接从问卷数据中提取置信度
            result.analysis_confidence = questionnaire_results.get('overall_confidence', 0.5)
            # 学习风格信息 - 兼容新旧格式
            if 'learning_style' in questionnaire_results:
                result.learning_style = questionnaire_results['learning_style']
            elif 'components' in questionnaire_results:
                result.learning_style = questionnaire_results['components'].get('learning_style', {})
            else:
                # 新格式增强问卷：从 raw_questionnaire_data 中提取
                raw_data = questionnaire_results.get('raw_questionnaire_data', {})
                result.learning_style = raw_data.get('learning_style', {})

        # 保存结果
        if save_results:
            self._save_training_results(result, mode, concepts, questionnaire_results)

        return result

    def _get_final_learning_profile(self, learning_profile: Dict, questionnaire_results: Dict) -> Dict:
        """🆕 获取最终学习参数 - 简化版本"""
        # 🆕 优先级1：问卷数据中的学习参数
        if questionnaire_results and 'learning_parameters' in questionnaire_results:
            return questionnaire_results['learning_parameters']

        # 🆕 优先级2：传统问卷数据格式
        if questionnaire_results:
            traditional_params = self._extract_from_traditional_questionnaire(questionnaire_results)
            if traditional_params:
                return traditional_params

        # 🆕 优先级3：传入的学习参数
        if learning_profile:
            return validate_learning_profile(learning_profile)

        # 🆕 优先级4：默认参数
        return self._get_default_parameters()

    def _extract_from_traditional_questionnaire(self, questionnaire_results: Dict) -> Dict:
        """🆕 从传统问卷数据中提取参数"""
        try:
            # 尝试从多个位置提取参数
            sources = [
                questionnaire_results.get('final_parameters'),
                questionnaire_results.get('learning_style', {}).get('parameters'),
                questionnaire_results.get('enhanced_data', {}).get('final_parameters'),
                questionnaire_results.get('enhanced_data', {}).get('baseline_parameters'),
                questionnaire_results.get('components', {}).get('learning_style', {}).get('parameters')
            ]

            for params in sources:
                if params and self._is_valid_parameter_dict(params):
                    return validate_learning_profile(params)
        except Exception as e:
            print(f"  ⚠️ 传统问卷参数提取失败: {e}")

        return None

    def _get_final_custom_config(self, custom_config: Dict, questionnaire_results: Dict, mode: str) -> Dict:
        """🆕 获取最终自定义配置 - 简化版本"""
        final_config = custom_config.copy() if custom_config else {}

        # 🆕 如果存在问卷结果，添加网络特征
        if questionnaire_results:
            network_features = questionnaire_results.get('network_features', {})
            if network_features:
                final_config['network_features'] = network_features

            # 🆕 添加学习路径信息
            learning_path = questionnaire_results.get('learning_path', {})
            if learning_path:
                final_config['learning_path'] = learning_path

        return final_config

    def _is_valid_parameter_dict(self, params) -> bool:
        """检查参数字典是否有效"""
        if not isinstance(params, dict):
            return False

        required_params = ['focus_strength', 'exploration_tendency', 'memory_persistence',
                           'abstraction_ability', 'cross_domain_facility']

        return (all(param in params for param in required_params) and
                all(isinstance(params[param], (int, float)) for param in required_params))

    def _get_default_parameters(self) -> Dict:
        """获取默认参数"""
        return {
            'focus_strength': 0.5,
            'exploration_tendency': 0.5,
            'memory_persistence': 0.55,
            'abstraction_ability': 0.55,
            'cross_domain_facility': 0.5
        }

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
                # 🆕 兼容新旧问卷数据结构
                if 'components' in questionnaire_results:
                    # 旧格式：标准问卷
                    style = questionnaire_results['components']['learning_style']['style_classification']
                    consistency = questionnaire_results.get('components', {}).get('learning_style', {}).get(
                        'understanding_consistency', 0)
                else:
                    # 新格式：增强问卷
                    raw_data = questionnaire_results.get('raw_questionnaire_data', {})
                    style = raw_data.get('learning_style', {}).get('style', '未知')
                    consistency = raw_data.get('concept_understanding', {}).get('overall_understanding', 0.5)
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
    """运行增强版智能问卷 - 简化版本"""
    if not ENHANCED_QUESTIONNAIRE_AVAILABLE:
        print("❌ 增强问卷系统不可用")
        return None

    try:
        print("🧠 初始化增强语义网络...")

        # 🎯 先确保网络构建完成
        questionnaire = EnhancedQuestionnaire()

        # 🎯 简化的组件状态检查
        if not hasattr(questionnaire, 'concept_mapper') or questionnaire.concept_mapper is None:
            print("❌ 语义分析组件初始化失败，使用标准问卷")
            return run_standard_questionnaire()

        # 运行增强问卷
        enhanced_report = questionnaire.run_enhanced_questionnaire()

        if enhanced_report:
            # 🆕 使用简单参数提取器替换复杂转换
            training_data = extract_training_parameters(enhanced_report)

            print("✅ 增强问卷分析完成!")
            # 🆕 简化的结果显示
            display_simple_enhanced_insights(enhanced_report)

            # 询问是否使用配置
            use_config = input("\n是否使用这些个性化配置进行训练? (y/n, 默认y): ").strip().lower()
            if use_config in ['y', 'yes', '']:
                return training_data
            else:
                print("⏭️ 使用标准配置")
                return None

        return None
    except Exception as e:
        print(f"❌ 增强问卷运行失败: {e}")
        return run_standard_questionnaire()

def display_simple_enhanced_insights(enhanced_report: Dict):
    """🆕 显示简化的增强问卷洞察"""
    print("\n" + "=" * 50)
    print("           🧠 深度学习洞察")
    print("=" * 50)

    understanding = enhanced_report.get('concept_understanding', {})
    learning_style = enhanced_report.get('learning_style', {})

    # 🆕 简化的信息显示
    print(f"📊 总体理解水平: {understanding.get('overall_understanding', 0):.2f}/1.0")
    print(f"🎯 学习风格: {learning_style.get('style', '未知')}")

    # 🆕 显示参数摘要
    params = enhanced_report.get('final_parameters') or learning_style.get('parameters', {})
    if params:
        print(f"📈 学习参数:")
        for param, value in params.items():
            if isinstance(value, (int, float)):
                print(f"   - {param}: {value:.3f}")

    # 🆕 显示概念数量
    concepts = enhanced_report.get('analyzed_concepts', [])
    print(f"📚 分析概念: {len(concepts)}个")

    # 🆕 简化的推荐显示
    recommendations = enhanced_report.get('recommendations', {})
    if recommendations.get('learning_strategies'):
        print(f"\n💡 推荐策略: {recommendations['learning_strategies'][0]}")


def run_standard_questionnaire():
    """运行标准问卷 - 添加概念收集支持"""
    if not QUESTIONNAIRE_AVAILABLE:
        print("❌ 标准问卷系统不可用")
        return None

    # 🆕 重置概念收集器
    reset_concept_collector()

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
            # 🆕 使用简单参数提取器
            training_data = extract_training_parameters(questionnaire_results)
            return training_data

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
    """交互式模式 - 修复训练调用"""
    print("🧠 认知教育系统 - 交互式模式")
    print("=" * 50)

    print("\n请选择运行模式:")
    print("1. 单人训练模式")
    print("2. 多人测试模式")
    if QUESTIONNAIRE_AVAILABLE:
        print("3. 个性化问卷模式")
        if ENHANCED_QUESTIONNAIRE_AVAILABLE:
            print("4. 🧠 智能增强问卷模式 (推荐)")
            # 🀄 新增中文语义增强问卷选项
            if CHINESE_SEMANTIC_AVAILABLE:
                print("5. 🀄 智能增强问卷模式 (中文语义分析)")

    mode_choice = input("请输入选择 (1-5, 默认1): ").strip()

    # 🆕 全局存储问卷结果，确保训练模式可以访问
    global CURRENT_QUESTIONNAIRE_RESULTS

    if mode_choice == '2':
        return run_multi_person_test()

    elif mode_choice == '3' and QUESTIONNAIRE_AVAILABLE:
        CURRENT_QUESTIONNAIRE_RESULTS = run_standard_questionnaire()
        if CURRENT_QUESTIONNAIRE_RESULTS:
            print("🔄 启动个性化训练...")
            return _run_personalized_training(CURRENT_QUESTIONNAIRE_RESULTS)
        else:
            print("❌ 问卷模式失败，退回标准交互模式")
            return run_basic_interactive_mode()

    elif mode_choice == '4' and ENHANCED_QUESTIONNAIRE_AVAILABLE:
        # 🆕 增强问卷模式（标准语义）
        CURRENT_QUESTIONNAIRE_RESULTS = run_enhanced_questionnaire_priority_mode()
        if CURRENT_QUESTIONNAIRE_RESULTS:
            print("🔄 启动个性化训练...")
            return _run_personalized_training(CURRENT_QUESTIONNAIRE_RESULTS)
        else:
            print("❌ 增强问卷失败，退回标准交互模式")
            return run_basic_interactive_mode()

    elif mode_choice == '5' and CHINESE_SEMANTIC_AVAILABLE:
        # 🀄 中文语义增强问卷模式
        CURRENT_QUESTIONNAIRE_RESULTS = run_chinese_enhanced_questionnaire()
        if CURRENT_QUESTIONNAIRE_RESULTS:
            print("🔄 启动个性化训练...")
            return _run_personalized_training(CURRENT_QUESTIONNAIRE_RESULTS)
        else:
            print("❌ 中文语义增强问卷失败，退回标准交互模式")
            return run_basic_interactive_mode()

    else:
        # 🆕 默认运行基础训练，但检查是否有缓存的问卷数据
        if CURRENT_QUESTIONNAIRE_RESULTS:
            use_cached = input("发现之前的问卷结果，是否使用? (y/n, 默认y): ").strip().lower()
            if use_cached in ['y', 'yes', '']:
                print("🔄 使用缓存问卷数据启动训练...")
                return _run_personalized_training(CURRENT_QUESTIONNAIRE_RESULTS)

        print("🔄 启动基础训练模式...")
        return run_basic_interactive_mode()


def run_chinese_enhanced_questionnaire():
    """🀄 运行中文语义增强问卷"""
    print("\n🎯 中文语义增强问卷模式")
    print("=" * 50)
    print("💡 此模式分析中文表达的深层语义结构，特别适合中文母语用户")
    print("   将识别中文元概念，分析思维模式，提供个性化学习建议\n")

    if not CHINESE_SEMANTIC_AVAILABLE:
        print("❌ 中文语义分析组件不可用，使用标准增强问卷")
        return run_enhanced_questionnaire_priority_mode()

    try:
        # 🆕 重置概念收集器
        reset_concept_collector()

        print("🀄 初始化中文语义分析...")

        # 创建中文语义增强的问卷实例
        from questionnaire_ai.interfaces.questionnaire_cli import InteractiveQuestionnaire
        questionnaire = InteractiveQuestionnaire(semantic_mode='chinese')

        # 检查组件状态
        if not hasattr(questionnaire, 'chinese_semantic'):
            print("❌ 中文语义分析组件初始化失败")
            return None

        # 运行问卷
        print("🀄 开始中文语义增强问卷...")
        enhanced_report = questionnaire.run_complete_questionnaire()

        if enhanced_report:
            print("✅ 中文语义增强问卷分析完成!")

            # 显示简化的中文语义分析结果
            print("\n🀄 中文语义分析摘要:")

            # 显示学习风格
            learning_style = enhanced_report.get('learning_style', {})
            if learning_style:
                print(f"   学习风格: {learning_style.get('style', '未知')}")

            # 显示概念理解质量
            concept_descriptions = enhanced_report.get('concept_descriptions', {})
            if concept_descriptions:
                print(f"   评估概念: {len(concept_descriptions)}个")

            # 显示学习路径
            learning_path = enhanced_report.get('learning_path', {})
            if learning_path:
                concepts = learning_path.get('recommended_concepts', [])
                if concepts:
                    print(f"   推荐学习概念: {len(concepts)}个")
                    print(f"   前5个概念: {', '.join(concepts[:5])}")

            # 询问是否使用配置
            use_config = input("\n是否使用这些个性化配置进行训练? (y/n, 默认y): ").strip().lower()
            if use_config in ['y', 'yes', '']:
                # 使用简单参数提取器
                training_data = extract_training_parameters(enhanced_report, questionnaire)
                print("✅ 中文语义参数提取完成，准备训练")
                return training_data
            else:
                print("⏭️ 用户选择不使用问卷配置")
                return None

        return None

    except Exception as e:
        print(f"❌ 中文语义增强问卷运行失败: {e}")
        import traceback
        traceback.print_exc()
        return None

def quick_test(semantic_mode='chinese'):
    """快速测试函数"""
    config_manager.set_training_mode('basic')
    config_manager.set_semantic_mode(semantic_mode)
    config_manager.set_concept_type('small')
    config_manager.set_iterations(3000)

    orchestrator = TrainingOrchestrator(config_manager)
    concepts = TrainingUtils.get_concept_set('small')
    return orchestrator.run_training('basic', concepts, save_results=False)


def extract_training_parameters(enhanced_report, questionnaire_instance=None):
    """🆕 直接从增强问卷结果中提取训练所需参数 - 使用所有收集的概念"""
    print("🔍 提取训练参数...")

    # 1. 提取学习参数
    params = _extract_learning_params(enhanced_report)

    # 2. 🆕 优先使用所有收集的概念，而不是只使用分析的概念
    concepts = []

    # 首先尝试使用问卷实例收集的所有概念
    if questionnaire_instance and hasattr(questionnaire_instance, 'get_all_collected_concepts'):
        questionnaire_concepts = questionnaire_instance.get_all_collected_concepts()
        if questionnaire_concepts:
            concepts = questionnaire_concepts
            print(f"✅ 使用问卷收集的所有概念: {len(concepts)}个")

    # 如果没有问卷实例的概念，尝试使用全局收集器
    if not concepts:
        global_concepts = get_all_collected_concepts()
        if global_concepts:
            concepts = global_concepts
            print(f"✅ 使用全局收集的所有概念: {len(concepts)}个")

    # 如果还是没有概念，使用传统提取方法
    if not concepts:
        concepts = _extract_concepts(enhanced_report)
        print(f"ℹ️ 使用传统概念提取方法: {len(concepts)}个")

    # 3. 提取网络特征
    network_features = enhanced_report.get('network_analysis', {})

    print(f"✅ 参数提取完成: {len(concepts)}个概念, {len(params)}个参数")

    return {
        'learning_parameters': params,
        'concepts': concepts,
        'network_features': network_features,
        'raw_questionnaire_data': enhanced_report
    }

def _extract_learning_params(enhanced_report):
    """提取5个核心学习参数"""
    # 优先级：final_parameters > learning_style.parameters > baseline_parameters > 默认参数
    params = (
            enhanced_report.get('final_parameters') or
            enhanced_report.get('learning_style', {}).get('parameters') or
            enhanced_report.get('baseline_parameters') or
            _get_default_parameters()
    )

    return _ensure_numeric_params(params)


def _extract_concepts(enhanced_report):
    """🆕 提取概念列表 - 使用所有可用概念源"""
    # 🆕 尝试从多个来源获取概念，优先使用更多的概念

    all_concepts = set()

    # 1. 分析过的概念
    analyzed_concepts = enhanced_report.get('analyzed_concepts', [])
    all_concepts.update(analyzed_concepts)

    # 2. 概念描述中的概念
    concept_descriptions = enhanced_report.get('concept_descriptions', {})
    description_concepts = list(concept_descriptions.keys())
    all_concepts.update(description_concepts)

    # 3. 学习路径推荐的概念
    learning_path = enhanced_report.get('learning_path', {})
    recommended_concepts = learning_path.get('recommended_concepts', [])
    all_concepts.update(recommended_concepts)

    # 4. 用户回答中可能包含的概念
    user_responses = enhanced_report.get('user_responses', {})
    if isinstance(user_responses, dict):
        # 从学习目标中提取
        learning_goals = user_responses.get('learning_goals', {})
        extracted_concepts = learning_goals.get('extracted_concepts', [])
        for concept in extracted_concepts:
            if isinstance(concept, tuple):
                all_concepts.add(concept[0])  # 取概念名
            else:
                all_concepts.add(concept)

    # 🆕 如果概念太少，使用默认概念集补充
    if len(all_concepts) < 10:
        default_concepts = [
            '机器学习', '算法', '神经网络', '数据结构', '编程',
            '人工智能', '深度学习', '数学建模', '反馈', '系统思维'
        ]
        all_concepts.update(default_concepts)
        print(f"🔄 使用默认概念补充，现在共有 {len(all_concepts)} 个概念")

    concepts_list = list(all_concepts)

    print(f"📚 最终概念集: {len(concepts_list)}个概念")
    if concepts_list:
        print(f"   前10个概念: {', '.join(concepts_list[:10])}")

    return concepts_list

def _ensure_numeric_params(params):
    """确保参数是数值类型"""
    required_params = {
        'focus_strength': 0.5,
        'exploration_tendency': 0.5,
        'memory_persistence': 0.55,
        'abstraction_ability': 0.55,
        'cross_domain_facility': 0.5
    }

    result = {}
    for param, default_value in required_params.items():
        value = params.get(param, default_value)
        if not isinstance(value, (int, float)):
            print(f"⚠️ 参数 {param} 类型错误: {type(value)}，使用默认值 {default_value}")
            value = default_value
        result[param] = max(0.1, min(0.9, float(value)))

    return result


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
    """🆕 增强问卷优先模式 - 传递问卷实例用于概念收集"""
    print("\n🎯 智能增强问卷优先模式")
    print("=" * 50)
    print("💡 此模式能检测概念理解歧义，提供更精准的个性化学习路径")

    if not ENHANCED_QUESTIONNAIRE_AVAILABLE:
        print("❌ 增强问卷系统不可用")
        return None

    try:
        # 🆕 重置概念收集器
        reset_concept_collector()

        print("🧠 初始化增强语义网络...")
        questionnaire = EnhancedQuestionnaire()

        # 简化的组件状态检查
        if not hasattr(questionnaire, 'concept_mapper'):
            print("❌ 语义分析组件初始化失败")
            return None

        # 直接运行增强问卷
        enhanced_report = questionnaire.run_enhanced_questionnaire()

        if enhanced_report:
            print("✅ 增强问卷分析完成!")

            # 显示简化的分析结果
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
                # 🆕 使用简单参数提取器，并传递问卷实例
                training_data = extract_training_parameters(enhanced_report, questionnaire)
                print("✅ 参数提取完成，准备训练")
                return training_data
            else:
                print("⏭️ 用户选择不使用问卷配置")
                return None

        return None
    except Exception as e:
        print(f"❌ 增强问卷运行失败: {e}")
        import traceback
        traceback.print_exc()
        return None

def _run_personalized_training(questionnaire_data):
    """运行个性化训练 - 添加调试信息"""
    print("🔍 调试: 进入 _run_personalized_training")
    print(f"🔍 调试: 问卷数据类型: {type(questionnaire_data)}")

    if questionnaire_data is not None:
        print(f"🔍 调试: 问卷数据包含的键: {list(questionnaire_data.keys())}")

    # 🆕 直接使用提取的数据，不再调用复杂的转换函数
    if questionnaire_data and 'learning_parameters' in questionnaire_data and 'concepts' in questionnaire_data:
        # 新格式：简单提取器的输出
        learning_profile = questionnaire_data['learning_parameters']
        concepts = questionnaire_data['concepts']
        network_features = questionnaire_data.get('network_features', {})
        print("✅ 使用简单提取器数据")
        print(f"🔍 调试: 概念数量: {len(concepts)}, 参数: {list(learning_profile.keys())}")
    else:
        # 🆕 传统格式：使用简化转换
        learning_profile = _extract_learning_params_simple(questionnaire_data)
        concepts = _extract_concepts_simple(questionnaire_data)
        network_features = {}
        print("✅ 使用传统问卷数据")
        print(f"🔍 调试: 概念数量: {len(concepts)}")

    # 获取必要的训练参数
    interaction = InteractionHandler()
    semantic_mode = interaction.get_semantic_mode_input()
    training_mode = interaction.get_training_mode_input()
    iterations = interaction.get_iterations_input()
    save_config = interaction.get_save_config_input()

    print(f"🔍 调试: 训练模式: {training_mode}, 语义模式: {semantic_mode}")

    # 根据个性化概念集的大小选择合适的类型
    concept_count = len(concepts)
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

    # 🆕 显示简化的个性化配置摘要
    print(f"\n📋 个性化训练配置:")
    print(f"  语义模式: {semantic_mode}")
    print(f"  训练模式: {training_mode}")
    print(f"  概念集: {len(concepts)}个个性化概念")

    # 显示学习参数
    if learning_profile:
        print(f"  学习参数:")
        for param, value in learning_profile.items():
            print(f"    - {param}: {value:.3f}")

    print(f"  迭代次数: {iterations}")
    print("=" * 50)

    # 🆕 构建自定义配置
    custom_config = save_config['custom_config'] or {}
    if network_features:
        custom_config['network_features'] = network_features
    if 'raw_questionnaire_data' in questionnaire_data:
        custom_config['questionnaire_data'] = questionnaire_data['raw_questionnaire_data']

    # 确认开始训练
    confirm = input("\n确认开始训练? (按Enter开始，输入q退出): ").strip()
    if confirm.lower() in ['q', 'quit', 'exit']:
        print("训练已取消")
        return None

    print("🚀 正在启动训练系统...")

    # 运行训练
    if training_mode == 'all':
        print("🔍 调试: 调用 run_comparison")
        results = orchestrator.run_comparison(
            concepts,
            learning_profile,
            save_config['save_results'],
            custom_config,
            questionnaire_data  # 🆕 传递完整问卷数据
        )
    else:
        print("🔍 调试: 调用 run_training")
        results = orchestrator.run_training(
            training_mode,
            concepts,
            learning_profile,
            save_config['save_results'],
            custom_config,
            questionnaire_data  # 🆕 传递完整问卷数据
        )

    print("🔍 调试: 训练完成")
    return results

def _extract_learning_params_simple(questionnaire_data):
    """从传统问卷数据中简单提取参数"""
    try:
        # 尝试从多个位置提取参数
        sources = [
            questionnaire_data.get('components', {}).get('learning_style', {}).get('parameters'),
            questionnaire_data.get('enhanced_data', {}).get('final_parameters'),
            questionnaire_data.get('enhanced_data', {}).get('baseline_parameters')
        ]

        for params in sources:
            if params and isinstance(params, dict):
                return _ensure_numeric_params(params)
    except Exception as e:
        print(f"⚠️ 传统数据参数提取失败: {e}")

    return _get_default_parameters()

def _extract_concepts_simple(questionnaire_data):
    """从传统问卷数据中简单提取概念"""
    try:
        concepts = (
                questionnaire_data.get('enhanced_data', {}).get('analyzed_concepts') or
                questionnaire_data.get('learning_path', {}).get('recommended_concepts') or
                ['机器学习', '算法', '神经网络', '数据结构']
        )
        return concepts if isinstance(concepts, list) else ['机器学习', '算法', '神经网络', '数据结构']
    except Exception as e:
        print(f"⚠️ 传统数据概念提取失败: {e}")
        return ['机器学习', '算法', '神经网络', '数据结构']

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
    """命令行模式 - 简化版本"""
    parser = argparse.ArgumentParser(description='认知教育系统')
    parser.add_argument('--mode', type=str, choices=['basic', 'ai', 'branch', 'hybrid', 'all'],
                        default='basic', help='训练模式')
    parser.add_argument('--iterations', type=int, default=10000, help='迭代次数')
    parser.add_argument('--save', type=int, default=0, help='是否保存结果')
    parser.add_argument('--concepts', type=str, default='enhanced',
                        choices=['small', 'basic', 'enhanced', 'full'], help='概念集类型')
    parser.add_argument('--semantic', type=str, default='chinese',
                        choices=['english', 'chinese', 'hybrid', 'adaptive'], help='语义模式')
    # 🆕 简化问卷选项
    parser.add_argument('--questionnaire', action='store_true', help='使用问卷系统')
    parser.add_argument('--enhanced-questionnaire', action='store_true', help='使用增强问卷系统')

    args = parser.parse_args()

    # 🆕 简化的问卷数据处理
    questionnaire_results = None
    if args.enhanced_questionnaire:
        if ENHANCED_QUESTIONNAIRE_AVAILABLE:
            questionnaire_results = run_enhanced_questionnaire()
        else:
            print("⚠️ 增强问卷系统不可用")
    elif args.questionnaire:
        questionnaire_results = run_standard_questionnaire()

    # 配置管理器设置
    config_manager.set_training_mode(args.mode)
    config_manager.set_semantic_mode(args.semantic)
    config_manager.set_concept_type(args.concepts)
    config_manager.set_iterations(args.iterations)

    # 创建协调器
    orchestrator = TrainingOrchestrator(config_manager)

    # 🆕 简化的个性化配置处理
    if questionnaire_results:
        # 直接使用问卷结果中的参数和概念
        concepts = questionnaire_results.get('concepts', TrainingUtils.get_concept_set(args.concepts))
        learning_profile = questionnaire_results.get('learning_parameters', TrainingUtils.generate_random_learning_profile())
        print(f"✅ 使用问卷个性化配置: {len(concepts)}个概念")
    else:
        concepts = TrainingUtils.get_concept_set(args.concepts)
        learning_profile = TrainingUtils.generate_random_learning_profile()
        print("ℹ️ 使用标准配置")

    # 运行训练
    if args.mode == 'all':
        results = orchestrator.run_comparison(
            concepts, learning_profile, bool(args.save), None, questionnaire_results
        )
    else:
        results = orchestrator.run_training(
            args.mode, concepts, learning_profile, bool(args.save), None, questionnaire_results
        )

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
    """统一的主函数 - 确保训练被调用"""
    if len(sys.argv) > 1:
        run_command_line()
    else:
        try:
            # 🆕 简化流程，确保训练被调用
            results = run_interactive_mode()
            if results:
                print("\n🎉 训练完成！")
                # 🆕 显示训练结果摘要
                if hasattr(results, 'questionnaire_used') and results.questionnaire_used:
                    print("💡 本次训练使用了个性化问卷分析")
                if hasattr(results, 'learning_style'):
                    print(f"🎯 应用的学习风格: {results.learning_style.get('style_classification', '未知')}")
            else:
                print("\n👋 程序结束，未进行训练")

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