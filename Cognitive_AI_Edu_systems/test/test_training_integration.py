# test_training_integration.py
"""
训练集成测试 - 验证转换后的数据真正用于训练
"""

import sys
import os

# 添加当前目录到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)


def test_training_with_converted_data():
    """测试转换后的数据是否真正用于训练"""
    print("🧪 测试训练数据集成")
    print("=" * 50)

    try:
        # 创建模拟的增强问卷数据
        class MockEnhancedReport:
            def __init__(self):
                self.learning_style = {
                    'style': 'deep_focus',
                    'parameters': {
                        'focus_strength': 0.8,
                        'exploration_tendency': 0.6,
                        'memory_persistence': 0.7,
                        'abstraction_ability': 0.75,
                        'cross_domain_facility': 0.65
                    }
                }
                self.concept_understanding = {
                    'overall_understanding': 0.75,
                    'concept_scores': {
                        '机器学习': 0.8,
                        '算法': 0.7,
                        '神经网络': 0.65
                    }
                }
                self.analyzed_concepts = ['机器学习', '算法', '神经网络', '深度学习']
                self.network_analysis = {
                    'network_density': 0.45,
                    'network_size': 25
                }

        # 模拟增强问卷报告
        enhanced_report = MockEnhancedReport()

        print("📊 模拟增强问卷数据创建完成")

        # 测试安全转换器
        from data_transformers.safe_data_transformer import SafeDataTransformer
        transformer = SafeDataTransformer()
        training_data = transformer.transform_enhanced_to_training_safe(enhanced_report.__dict__)

        print(f"✅ 转换完成: {training_data.get('personalized', False)}")

        # 验证训练数据的关键字段
        required_fields = ['learning_profile', 'concepts', 'personalized']
        missing_fields = [field for field in required_fields if field not in training_data]

        if missing_fields:
            print(f"❌ 缺失训练字段: {missing_fields}")
            return False

        # 验证学习参数
        learning_profile = training_data['learning_profile']
        expected_params = ['focus_strength', 'exploration_tendency', 'memory_persistence',
                           'abstraction_ability', 'cross_domain_facility']

        missing_params = [param for param in expected_params if param not in learning_profile]
        if missing_params:
            print(f"❌ 缺失学习参数: {missing_params}")
            return False

        # 验证参数范围
        for param, value in learning_profile.items():
            if not (0.1 <= value <= 0.9):
                print(f"❌ 参数 {param} 超出范围: {value}")
                return False

        # 验证概念列表
        concepts = training_data['concepts']
        if not concepts or len(concepts) == 0:
            print("❌ 概念列表为空")
            return False

        print("🎉 训练数据验证通过!")
        print(f"  学习参数: {learning_profile}")
        print(f"  概念数量: {len(concepts)}")
        print(f"  个性化: {training_data['personalized']}")

        return True

    except Exception as e:
        print(f"❌ 训练集成测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_training_workflow():
    """测试完整训练工作流"""
    print("\n🧪 测试完整训练工作流")
    print("=" * 50)

    try:
        # 模拟从增强问卷到训练的完整流程
        from main import run_enhanced_questionnaire_priority_mode

        # 由于不能实际运行问卷，我们模拟一个成功的结果
        class MockTrainingOrchestrator:
            def run_training(self, mode, concepts, learning_profile, save_results, custom_config,
                             questionnaire_results):
                print(f"🎯 模拟训练启动:")
                print(f"  模式: {mode}")
                print(f"  概念: {len(concepts)}个")
                print(f"  学习参数: {learning_profile}")
                print(f"  使用问卷数据: {questionnaire_results is not None}")
                return {"success": True, "training_completed": True}

        # 替换真实的训练协调器
        import main
        original_orchestrator = main.TrainingOrchestrator
        main.TrainingOrchestrator = MockTrainingOrchestrator

        try:
            # 模拟增强问卷结果
            mock_questionnaire_results = {
                'success': True,
                'components': {
                    'learning_style': {
                        'style_classification': 'deep_focus',
                        'parameters': {
                            'focus_strength': 0.8,
                            'exploration_tendency': 0.6,
                            'memory_persistence': 0.7,
                            'abstraction_ability': 0.75,
                            'cross_domain_facility': 0.65
                        }
                    }
                },
                'analyzed_concepts': ['机器学习', '算法', '神经网络', '深度学习']
            }

            # 测试训练流程
            results = main._run_personalized_training_direct(mock_questionnaire_results)

            if results and results.get('success'):
                print("🎉 完整训练工作流测试通过!")
                return True
            else:
                print("❌ 训练工作流测试失败")
                return False

        finally:
            # 恢复原始协调器
            main.TrainingOrchestrator = original_orchestrator

    except Exception as e:
        print(f"❌ 训练工作流测试失败: {e}")
        return False


if __name__ == "__main__":
    print("🚀 开始训练集成测试")
    print("=" * 50)

    # 测试1: 训练数据验证
    result1 = test_training_with_converted_data()

    # 测试2: 完整工作流
    result2 = test_training_workflow()

    print("\n" + "=" * 50)
    print("📋 训练集成测试总结")
    print("=" * 50)
    print(f"✅ 训练数据验证: {'通过' if result1 else '失败'}")
    print(f"✅ 完整工作流测试: {'通过' if result2 else '失败'}")

    if result1 and result2:
        print("🎉 所有训练集成测试通过！转换后的数据将正确用于训练。")
    else:
        print("⚠️ 部分测试失败，需要进一步调试。")