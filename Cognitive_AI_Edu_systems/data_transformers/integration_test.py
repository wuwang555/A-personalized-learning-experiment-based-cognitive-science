# integration_test.py
"""
集成测试 - 验证增强问卷到训练系统的完整数据流
"""

import sys
import os

# 添加当前目录到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)


def test_complete_data_flow():
    """测试完整数据流"""
    print("🧪 集成测试：完整数据流")
    print("=" * 50)

    try:
        # 模拟增强问卷输出（基于真实场景）
        from Cognitive_AI_Edu_systems.data_transformers.data_diagnosis_tool import DataFlowDiagnoser
        from Cognitive_AI_Edu_systems.data_transformers.safe_data_transformer import SafeDataTransformer

        # 创建更真实的模拟数据
        class LearningStyleObject:
            def _ensure_numeric_parameters(self, parameters):
                return parameters

            def __init__(self):
                self.parameters = {
                    'focus_strength': 0.75,
                    'exploration_tendency': 0.62,
                    'memory_persistence': 0.68,
                    'abstraction_ability': 0.71,
                    'cross_domain_facility': 0.59
                }
                self.style = 'deep_focus'
                self.style_description = '深度聚焦型学习者'
                self.confidence = 0.87

        class FinalParametersObject:
            def _ensure_numeric_parameters(self, parameters):
                return parameters

            def __init__(self):
                self.focus_strength = 0.78
                self.exploration_tendency = 0.65
                self.memory_persistence = 0.70
                self.abstraction_ability = 0.73
                self.cross_domain_facility = 0.61

        # 模拟增强问卷报告
        enhanced_report = {
            'learning_style': LearningStyleObject(),
            'final_parameters': FinalParametersObject(),
            'concept_understanding': {
                'overall_understanding': 0.72,
                'concept_scores': {
                    '机器学习': 0.80,
                    '深度学习': 0.75,
                    '神经网络': 0.68,
                    '算法': 0.77,
                    '数据结构': 0.65,
                    '编程': 0.82
                },
                'strong_areas': ['编程', '机器学习'],
                'weak_areas': ['数据结构']
            },
            'recommendations': {
                'learning_strategies': [
                    '利用深度聚焦能力专攻复杂概念',
                    '通过实际项目加强数据结构理解',
                    '建立概念间的跨领域连接'
                ],
                'focus_areas': ['数据结构', '算法复杂度'],
                'leverage_strengths': ['编程实践', '机器学习应用']
            },
            'analyzed_concepts': ['机器学习', '深度学习', '神经网络', '算法', '数据结构', '编程'],
            'network_analysis': {
                'network_density': 0.52,
                'network_size': 28,
                'total_connections': 145,
                'predominant_cognitive_patterns': ['deep_focus', 'systematic_thinking']
            },
            'learning_path': {
                'main_domain': 'cs',
                'recommended_concepts': ['数据结构', '算法', '机器学习', '深度学习'],
                'prerequisite_concepts': ['编程基础', '数学基础'],
                'cross_domain_links': [
                    {'from_domain': 'cs', 'to_domain': 'math', 'concepts': ['算法', '数学基础']}
                ]
            },
            'analysis_method': 'enhanced_semantic_network',
            'overall_confidence': 0.79
        }

        print("📊 模拟增强问卷数据创建完成")

        # 1. 数据诊断
        print("\n1. 数据诊断阶段")
        diagnoser = DataFlowDiagnoser()
        diagnosis_report = diagnoser.generate_diagnosis_report(enhanced_report)
        print(diagnosis_report)

        # 2. 安全转换
        print("\n2. 安全转换阶段")
        transformer = SafeDataTransformer()
        training_data = transformer.transform_enhanced_to_training_safe(enhanced_report)

        # 3. 验证结果
        print("\n3. 结果验证")
        print(f"✅ 转换成功: {not training_data.get('fallback_mode', False)}")
        print(f"✅ 学习参数: {training_data.get('learning_profile', {})}")
        print(f"✅ 概念数量: {len(training_data.get('concepts', []))}")
        print(f"✅ 个性化: {training_data.get('personalized', False)}")
        print(f"✅ 理解一致性: {training_data.get('understanding_consistency', 0)}")

        # 4. 检查关键数据完整性
        required_fields = ['learning_profile', 'concepts', 'personalized']
        missing_fields = [field for field in required_fields if field not in training_data]

        if not missing_fields:
            print("🎉 所有必需字段都存在")
        else:
            print(f"⚠️ 缺失字段: {missing_fields}")

        return training_data

    except Exception as e:
        print(f"❌ 集成测试失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_real_questionnaire_integration():
    """测试与真实问卷系统的集成"""
    print("\n🧪 测试与真实问卷系统集成")
    print("=" * 50)

    try:
        # 检查增强问卷系统是否可用
        from main import ENHANCED_QUESTIONNAIRE_AVAILABLE, EnhancedQuestionnaire

        if not ENHANCED_QUESTIONNAIRE_AVAILABLE:
            print("❌ 增强问卷系统不可用")
            return None

        print("✅ 增强问卷系统可用")

        # 创建问卷实例（但不实际运行）
        questionnaire = EnhancedQuestionnaire()
        print("✅ 增强问卷实例创建成功")

        # 检查关键组件
        components = [
            ('semantic_network', '语义网络'),
            ('concept_mapper', '概念映射器'),
            ('user_network_analyzer', '用户网络分析器')
        ]

        for attr, name in components:
            if hasattr(questionnaire, attr) and getattr(questionnaire, attr) is not None:
                print(f"✅ {name}: 可用")
            else:
                print(f"⚠️ {name}: 不可用")

        print("🎉 问卷系统组件检查完成")
        return True

    except Exception as e:
        print(f"❌ 问卷系统集成测试失败: {e}")
        return False


if __name__ == "__main__":
    print("🚀 开始集成测试")
    print("=" * 50)

    # 测试1: 完整数据流
    result1 = test_complete_data_flow()

    # 测试2: 问卷系统集成
    result2 = test_real_questionnaire_integration()

    print("\n" + "=" * 50)
    print("📋 集成测试总结")
    print("=" * 50)
    print(f"✅ 数据流测试: {'成功' if result1 else '失败'}")
    print(f"✅ 问卷集成测试: {'成功' if result2 else '失败'}")

    if result1 and result2:
        print("🎉 所有集成测试通过！系统可以安全处理增强问卷数据。")
    else:
        print("⚠️ 部分测试失败，需要进一步调试。")