"""
快速启动功能
提供简化的问卷和分析流程
"""

from typing import Dict, Any
from questionnaire_ai_torch.interfaces.questionnaire_cli import InteractiveQuestionnaire
from questionnaire_ai_torch.core.questionnaire_core import QuestionnaireAnalyzer


def quick_questionnaire() -> Dict:
    """
    快速问卷 - 简化的学习风格评估

    Returns:
        用户问卷回答
    """
    print("🚀 快速学习风格评估")
    print("=" * 30)

    questionnaire = InteractiveQuestionnaire()
    return questionnaire.quick_learning_style_only()


def quick_analysis(user_responses: Dict) -> Dict:
    """
    快速分析 - 简化的问卷分析

    Args:
        user_responses: 用户问卷回答

    Returns:
        分析结果
    """
    print("🔍 快速分析中...")

    analyzer = QuestionnaireAnalyzer()
    results = analyzer.analyze_complete_questionnaire(user_responses)

    if results and results.get('success', False):
        # 显示简化结果
        learning_style = results['components']['learning_style']
        print(f"\n🎯 您的学习风格: {learning_style['style_classification']}")
        print("📊 主要参数:")
        for param, value in learning_style['parameters'].items():
            print(f"   {param}: {value:.3f}")

        print("💡 建议策略:", ", ".join(learning_style['learning_recommendations'][:2]))

    return results


def quick_personalized_setup() -> Dict:
    """
    快速个性化设置 - 一站式获取个性化配置
    """
    print("🎯 快速个性化设置")
    print("=" * 30)

    # 1. 收集问卷
    user_responses = quick_questionnaire()
    if not user_responses:
        return None

    # 2. 分析结果
    results = quick_analysis(user_responses)

    return results


if __name__ == "__main__":
    # 测试快速功能
    results = quick_personalized_setup()
    if results:
        print("\n✅ 快速设置完成！")