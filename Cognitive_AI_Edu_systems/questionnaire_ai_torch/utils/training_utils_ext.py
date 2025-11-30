"""
扩展训练工具
集成问卷分析结果到现有训练系统
"""

import random
from typing import Dict, List, Any, Optional
from questionnaire_ai_torch.core.questionnaire_core import QuestionnaireAnalyzer
from unitary.trainer_unitary.training_utils import TrainingUtils

class EnhancedTrainingUtils(TrainingUtils):
    """增强的训练工具，集成问卷分析功能"""

    @staticmethod
    def generate_personalized_learning_profile(questionnaire_results: Optional[Dict] = None) -> Dict[str, float]:
        """
        基于白箱问卷结果生成个性化学习档案 - 支持残差校准
        """
        # 🆕 优先使用残差校准参数
        if questionnaire_results and 'residual_analysis' in questionnaire_results:
            calibration_report = questionnaire_results['residual_analysis']['calibration_report']
            calibrated_params = calibration_report['calibrated_parameters']
            print(f"✅ 使用残差校准参数 (强度: {calibration_report['calibration_strength']:.3f})")
            return calibrated_params

        # 回退到原有逻辑
        if questionnaire_results and questionnaire_results.get('success', False):
            if 'components' in questionnaire_results:
                learning_params = questionnaire_results['components']['learning_style']['parameters']
                print(f"✅ 使用白箱分析的学习参数")
                return learning_params

        # 最终回退
        print("⚠️ 使用随机生成的学习参数")
        return TrainingUtils.generate_random_learning_profile()

    @staticmethod
    def get_calibration_analysis(questionnaire_results: Dict) -> Optional[Dict]:
        """获取残差校准分析报告"""
        if 'residual_analysis' in questionnaire_results:
            return questionnaire_results['residual_analysis']['calibration_report']
        return None

    @staticmethod
    def get_personalized_concept_set(questionnaire_results: Optional[Dict] = None,
                                     concept_type: str = 'enhanced') -> List[str]:
        """
        获取基于白箱分析的个性化概念集
        """
        base_concepts = TrainingUtils.get_concept_set(concept_type)

        if questionnaire_results and questionnaire_results.get('success', False):
            try:
                # 从白箱分析获取概念优先级
                personalized_config = questionnaire_results.get('personalized_config', {})
                concept_priorities = personalized_config.get('concept_priorities', [])

                if concept_priorities:
                    # 按优先级选择概念
                    prioritized_concepts = [item['concept'] for item in concept_priorities]

                    # 确保概念在基础概念集中
                    available_prioritized = [c for c in prioritized_concepts if c in base_concepts]

                    if available_prioritized:
                        # 优先选择高优先级概念
                        selected_count = min(len(base_concepts), len(available_prioritized))
                        personalized_set = available_prioritized[:selected_count]

                        # 如果数量不足，从基础概念补充
                        if len(personalized_set) < len(base_concepts):
                            remaining = [c for c in base_concepts if c not in personalized_set]
                            needed = len(base_concepts) - len(personalized_set)
                            personalized_set.extend(random.sample(remaining, min(needed, len(remaining))))

                        print(f"✅ 使用白箱个性化概念集，包含 {len(available_prioritized)} 个优先概念")
                        return personalized_set

            except Exception as e:
                print(f"⚠️ 白箱概念选择失败: {e}")

        # 回退到基础概念集
        print("⚠️ 使用标准概念集")
        return base_concepts

    @staticmethod
    def get_learning_focus_areas(questionnaire_results: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """
        获取学习重点区域建议

        Args:
            questionnaire_results: 问卷分析结果

        Returns:
            学习重点区域列表
        """
        if questionnaire_results and questionnaire_results.get('success', False):
            try:
                # 从问卷结果中获取概念优先级
                personalized_config = questionnaire_results['personalized_config']
                concept_priorities = personalized_config.get('concept_priorities', [])

                focus_areas = []
                for priority in concept_priorities[:5]:  # 取前5个优先级概念
                    focus_areas.append({
                        'concept': priority['concept'],
                        'priority': priority['priority_score'],
                        'current_level': priority['current_understanding'],
                        'suggestion': priority['suggested_focus']
                    })

                return focus_areas
            except Exception as e:
                print(f"⚠️ 获取学习重点失败: {e}")

        # 默认学习重点
        return [
            {
                'concept': '核心概念',
                'priority': 0.8,
                'current_level': 0.5,
                'suggestion': '建立扎实的基础理解'
            }
        ]

    @staticmethod
    def get_recommended_learning_strategies(questionnaire_results: Optional[Dict] = None) -> List[str]:
        """
        获取推荐学习策略

        Args:
            questionnaire_results: 问卷分析结果

        Returns:
            学习策略列表
        """
        if questionnaire_results and questionnaire_results.get('success', False):
            try:
                personalized_config = questionnaire_results['personalized_config']
                return personalized_config.get('recommended_strategies', [])
            except Exception as e:
                print(f"⚠️ 获取学习策略失败: {e}")

        # 默认学习策略
        return ["均衡学习法", "定期复习", "实践应用"]

    @staticmethod
    def get_difficulty_adjustment(questionnaire_results: Optional[Dict] = None) -> float:
        """
        获取难度调整因子

        Args:
            questionnaire_results: 问卷分析结果

        Returns:
            难度调整因子 (0.5-1.5)
        """
        if questionnaire_results and questionnaire_results.get('success', False):
            try:
                personalized_config = questionnaire_results['personalized_config']
                return personalized_config.get('difficulty_adjustment', 1.0)
            except Exception as e:
                print(f"⚠️ 获取难度调整失败: {e}")

        return 1.0  # 默认不调整

    @staticmethod
    def generate_training_summary(questionnaire_results: Optional[Dict] = None) -> Dict[str, Any]:
        """
        生成训练摘要报告

        Args:
            questionnaire_results: 问卷分析结果

        Returns:
            训练摘要字典
        """
        learning_profile = EnhancedTrainingUtils.generate_personalized_learning_profile(questionnaire_results)
        focus_areas = EnhancedTrainingUtils.get_learning_focus_areas(questionnaire_results)
        strategies = EnhancedTrainingUtils.get_recommended_learning_strategies(questionnaire_results)
        difficulty = EnhancedTrainingUtils.get_difficulty_adjustment(questionnaire_results)

        summary = {
            'learning_profile': learning_profile,
            'focus_areas': focus_areas,
            'recommended_strategies': strategies,
            'difficulty_adjustment': difficulty,
            'personalization_level': 'high' if questionnaire_results else 'default'
        }

        # 添加置信度信息
        if questionnaire_results:
            summary['analysis_confidence'] = questionnaire_results.get('overall_confidence', 0.5)
            summary['questionnaire_used'] = True
        else:
            summary['analysis_confidence'] = 0.3
            summary['questionnaire_used'] = False

        return summary


class QuestionnaireIntegration:
    """问卷系统集成类"""

    def __init__(self):
        self.analyzer = QuestionnaireAnalyzer()
        self.training_utils = EnhancedTrainingUtils()

    def process_user_questionnaire(self, user_responses: Dict[str, Any]) -> Dict[str, Any]:
        """
        处理用户问卷并生成训练配置

        Args:
            user_responses: 用户问卷回答

        Returns:
            集成配置结果
        """
        # 分析问卷
        print("🔍 分析用户问卷...")
        questionnaire_results = self.analyzer.analyze_complete_questionnaire(user_responses)

        # 生成训练配置
        print("⚙️ 生成个性化训练配置...")
        training_config = self.training_utils.generate_training_summary(questionnaire_results)

        # 组合结果
        integration_result = {
            'questionnaire_analysis': questionnaire_results,
            'training_configuration': training_config,
            'integration_success': questionnaire_results.get('success', False)
        }

        return integration_result

    def get_quick_start_config(self, user_responses: Dict[str, Any]) -> Dict[str, Any]:
        """
        获取快速启动配置（简化版）

        Args:
            user_responses: 用户问卷回答

        Returns:
            快速启动配置
        """
        questionnaire_results = self.analyzer.analyze_complete_questionnaire(user_responses)

        # 提取关键配置
        quick_config = {
            'learning_parameters': EnhancedTrainingUtils.generate_personalized_learning_profile(questionnaire_results),
            'concept_set': EnhancedTrainingUtils.get_personalized_concept_set(questionnaire_results, 'basic'),
            'primary_strategy': EnhancedTrainingUtils.get_recommended_learning_strategies(questionnaire_results)[
                0] if questionnaire_results else "标准学习法",
            'ready_to_start': questionnaire_results.get('success', False)
        }

        return quick_config


# 测试函数
def test_enhanced_training_utils():
    """测试增强训练工具"""
    # 创建测试问卷数据
    test_responses = {
        'learning_style': {
            'focus_1': 'A',
            'focus_2': 'A',
            'explore_1': 'B',
            'memory_1': 'B',
            'abstract_1': 'B',
            'cross_1': 'B'
        },
        'concept_descriptions': {
            '机器学习': '机器学习是人工智能的重要分支，通过算法从数据中学习模式。',
            '算法': '算法是解决问题的明确步骤序列。',
            'Python程序设计': 'Python是一种高级编程语言，以简洁易读著称。'
        }
    }

    # 测试集成
    integration = QuestionnaireIntegration()
    result = integration.process_user_questionnaire(test_responses)

    print("=== 问卷集成测试结果 ===")
    print(f"集成成功: {result['integration_success']}")

    if result['integration_success']:
        training_config = result['training_configuration']
        print(f"\n个性化级别: {training_config['personalization_level']}")
        print(f"学习参数: {training_config['learning_profile']}")
        print(f"推荐策略: {training_config['recommended_strategies']}")
        print(f"难度调整: {training_config['difficulty_adjustment']}")

        # 测试快速配置
        quick_config = integration.get_quick_start_config(test_responses)
        print(f"\n快速配置 - 就绪: {quick_config['ready_to_start']}")
        print(f"主要策略: {quick_config['primary_strategy']}")


if __name__ == "__main__":
    test_enhanced_training_utils()