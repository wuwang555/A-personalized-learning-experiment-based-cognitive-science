"""
emergency_fix.py
紧急修复脚本 - 诊断 _ensure_numeric_parameters 问题
"""
import sys
import os
import traceback

# 添加路径
current_dir = os.path.dirname(os.path.abspath(__file__))
transformers_dir = os.path.join(current_dir, 'data_transformers')
if transformers_dir not in sys.path:
    sys.path.insert(0, transformers_dir)

from data_transformers import ParameterValidator


def diagnose_ensure_numeric_parameters():
    """诊断 _ensure_numeric_parameters 问题"""
    print("🔧 开始诊断 _ensure_numeric_parameters 问题...")

    # 模拟可能的问题数据
    class ProblematicObject:
        def _ensure_numeric_parameters(self, parameters):
            """模拟有问题的对象方法"""
            return parameters

        def __init__(self):
            self.parameters = {
                'focus_strength': 0.8,
                'exploration_tendency': 0.7
            }

    # 测试问题对象
    problematic_obj = ProblematicObject()

    print("🧪 测试问题对象...")
    validator = ParameterValidator()

    try:
        result = validator.validate_learning_parameters(problematic_obj, "test_problematic")
        print(f"✅ 问题对象处理成功: {result}")
    except Exception as e:
        print(f"❌ 问题对象处理失败: {e}")
        traceback.print_exc()

    # 测试错误调用
    print("\n🧪 测试错误调用场景...")
    try:
        # 模拟错误的调用方式
        problematic_obj._ensure_numeric_parameters("param1", "param2")  # 错误调用
    except Exception as e:
        print(f"✅ 捕获到预期错误: {e}")


if __name__ == "__main__":
    diagnose_ensure_numeric_parameters()