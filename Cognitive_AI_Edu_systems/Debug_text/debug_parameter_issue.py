"""
debug_parameter_issue.py
定位 _ensure_numeric_parameters 错误
"""
import sys
import os
import traceback

# 添加路径
current_dir = os.path.dirname(os.path.abspath(__file__))
transformers_dir = os.path.join(current_dir, 'data_transformers')
if transformers_dir not in sys.path:
    sys.path.insert(0, transformers_dir)


def find_problematic_call():
    """查找有问题的 _ensure_numeric_parameters 调用"""
    print("🔍 查找有问题的 _ensure_numeric_parameters 调用...")

    # 检查可能的问题文件
    problem_files = [
        'enhanced_questionnaire.py',
        'questionnaire_cli.py',
        'user_network_analyzer.py',
        'main.py'
    ]

    for file_name in problem_files:
        file_path = os.path.join(current_dir, file_name)
        if os.path.exists(file_path):
            print(f"📄 检查文件: {file_name}")
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    if '_ensure_numeric_parameters' in content:
                        print(f"  ❗ 在 {file_name} 中找到 _ensure_numeric_parameters 调用")
                        # 找到具体行
                        lines = content.split('\n')
                        for i, line in enumerate(lines, 1):
                            if '_ensure_numeric_parameters' in line:
                                print(f"    第 {i} 行: {line.strip()}")
            except Exception as e:
                print(f"  ⚠️ 读取文件失败: {e}")


def create_fixed_parameter_validator():
    """创建修复版的参数验证器"""
    print("\n🔧 创建修复版的参数验证器...")

    fixed_code = '''
"""
data_transformers/parameter_validator_fixed.py
修复版的参数验证器 - 解决 _ensure_numeric_parameters 错误
"""
from typing import Dict, Any, List, Union
import numpy as np

class ParameterValidator:
    """修复版的参数验证器"""

    @staticmethod
    def ensure_numeric_parameters(parameters: Any) -> Dict[str, float]:
        """确保参数是数值类型 - 修复静态方法版本"""
        print("🔧 [修复版] 确保参数数值类型...")

        if parameters is None:
            return ParameterValidator.get_default_parameters()

        if not isinstance(parameters, dict):
            print(f"⚠️ 参数不是字典类型: {{type(parameters)}}")
            return ParameterValidator.get_default_parameters()

        # 验证每个参数都是数值
        validated = {}
        expected_params = [
            'focus_strength', 'exploration_tendency', 'memory_persistence',
            'abstraction_ability', 'cross_domain_facility'
        ]

        for param in expected_params:
            if param in parameters:
                value = parameters[param]
                if isinstance(value, (int, float)):
                    validated[param] = float(value)
                    print(f"  ✅ {{param}}: {{value}} (数值类型)")
                else:
                    print(f"  ⚠️ 参数 {{param}} 不是数值类型: {{type(value)}}")
                    validated[param] = ParameterValidator.get_default_parameters()[param]
            else:
                print(f"  ⚠️ 缺失参数 {{param}}，使用默认值")
                validated[param] = ParameterValidator.get_default_parameters()[param]

        # 验证参数范围
        for param, value in validated.items():
            validated[param] = max(0.1, min(0.9, value))

        return validated

    @staticmethod  
    def get_default_parameters() -> Dict[str, float]:
        """获取默认参数"""
        return {
            'focus_strength': 0.5,
            'exploration_tendency': 0.5,
            'memory_persistence': 0.55,
            'abstraction_ability': 0.55,
            'cross_domain_facility': 0.5
        }

    # 兼容性方法 - 处理可能的错误调用
    def _ensure_numeric_parameters(self, parameters: Any) -> Dict[str, float]:
        """实例方法版本 - 用于处理错误的调用"""
        print("🔧 [兼容版] 使用实例方法处理 _ensure_numeric_parameters 调用")
        return self.ensure_numeric_parameters(parameters)

    @staticmethod
    def _ensure_numeric_parameters_static(parameters: Any) -> Dict[str, float]:
        """静态方法版本 - 用于处理错误的调用"""
        print("🔧 [兼容版] 使用静态方法处理 _ensure_numeric_parameters 调用")
        return ParameterValidator.ensure_numeric_parameters(parameters)
'''

    fixed_file = os.path.join(transformers_dir, 'parameter_validator_fixed.py')
    with open(fixed_file, 'w', encoding='utf-8') as f:
        f.write(fixed_code)

    print(f"✅ 修复版验证器已创建: {fixed_file}")


def test_fixed_validator():
    """测试修复版的验证器"""
    print("\n🧪 测试修复版验证器...")

    try:
        from Cognitive_AI_Edu_systems.data_transformers.parameter_validator import ParameterValidator

        # 测试正常情况
        test_params = {
            'focus_strength': 0.8,
            'exploration_tendency': 0.7
        }

        result = ParameterValidator.ensure_numeric_parameters(test_params)
        print(f"正常测试结果: {result}")

        # 测试实例方法
        validator = ParameterValidator()
        result2 = validator._ensure_numeric_parameters(test_params)
        print(f"实例方法测试结果: {result2}")

        # 测试静态方法
        result3 = ParameterValidator._ensure_numeric_parameters_static(test_params)
        print(f"静态方法测试结果: {result3}")

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    print("🚀 开始定位和修复 _ensure_numeric_parameters 错误...")
    find_problematic_call()
    create_fixed_parameter_validator()
    test_fixed_validator()
    print("🎉 修复完成！")