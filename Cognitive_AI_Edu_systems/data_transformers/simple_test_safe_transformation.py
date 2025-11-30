# simple_test_safe_transformation.py
"""
简化版安全转换测试脚本 - 避免复杂依赖
"""

import sys
import os

# 添加当前目录到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)


def test_simple_safe_transformation():
    """简化版安全转换测试"""
    print("🧪 简化版安全数据转换测试...")

    try:
        # 创建模拟的问题数据 - 避免导入复杂依赖
        class ProblematicObject:
            def _ensure_numeric_parameters(self, parameters):
                return parameters

            def __init__(self):
                self.parameters = {
                    'focus_strength': 0.8,
                    'exploration_tendency': 0.7,
                    'memory_persistence': 0.6,
                    'abstraction_ability': 0.75,
                    'cross_domain_facility': 0.65
                }
                self.final_parameters = {
                    'focus_strength': 0.85,
                    'exploration_tendency': 0.72,
                    'memory_persistence': 0.63,
                    'abstraction_ability': 0.78,
                    'cross_domain_facility': 0.68
                }

        # 创建模拟的增强报告
        mock_enhanced_report = {
            'learning_style': ProblematicObject(),  # 问题对象
            'final_parameters': ProblematicObject(),  # 另一个问题对象
            'concept_understanding': {
                'overall_understanding': 0.75,
                'concept_scores': {
                    '机器学习': 0.8,
                    '算法': 0.7,
                    '神经网络': 0.65
                }
            },
            'recommendations': {
                'learning_strategies': ['深度聚焦', '跨领域连接'],
                'focus_areas': ['算法优化', '模型调参']
            },
            'analyzed_concepts': ['机器学习', '算法', '神经网络', '深度学习'],
            'network_analysis': {
                'network_density': 0.45,
                'network_size': 25
            }
        }

        print("📊 模拟数据创建完成，开始转换测试...")

        # 直接测试数据诊断器
        from data_diagnosis_tool import DataFlowDiagnoser
        diagnoser = DataFlowDiagnoser()
        report = diagnoser.generate_diagnosis_report(mock_enhanced_report)
        print(report)

        # 测试安全转换器
        from safe_data_transformer import SafeDataTransformer
        transformer = SafeDataTransformer()
        result = transformer.transform_enhanced_to_training_safe(mock_enhanced_report)

        print("\n🎉 转换测试完成!")
        print(f"✅ 学习参数: {result.get('learning_profile', {})}")
        print(f"✅ 概念列表: {result.get('concepts', [])}")
        print(f"✅ 个性化: {result.get('personalized', False)}")
        print(f"✅ 回退模式: {result.get('fallback_mode', False)}")

        return True

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    test_simple_safe_transformation()