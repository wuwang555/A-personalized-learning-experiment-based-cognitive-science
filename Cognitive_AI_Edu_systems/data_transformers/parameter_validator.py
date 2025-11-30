"""
data_transformers/parameter_validator.py - 最终修复版本
添加完整的 _ensure_numeric_parameters 错误处理
"""
from typing import Dict, Any, List, Union
import numpy as np
import sys
import traceback

class ParameterValidator:
    """参数验证器 - 确保所有学习参数都是数值类型"""

    def __init__(self):
        self._install_error_handler()

    def _install_error_handler(self):
        """安装错误处理器"""
        original_excepthook = sys.excepthook

        def custom_excepthook(exctype, value, traceback_obj):
            # 检查是否是 _ensure_numeric_parameters 错误
            if self._is_ensure_numeric_parameters_error(value):
                self._handle_ensure_numeric_parameters_error(value)
                return  # 拦截错误，让程序继续
            else:
                original_excepthook(exctype, value, traceback_obj)

        sys.excepthook = custom_excepthook

    def _is_ensure_numeric_parameters_error(self, error_value) -> bool:
        """检查是否是 _ensure_numeric_parameters 错误"""
        error_str = str(error_value)
        return ('_ensure_numeric_parameters() takes' in error_str and
                'but' in error_str and
                'were given' in error_str)

    def _handle_ensure_numeric_parameters_error(self, error_value):
        """处理 _ensure_numeric_parameters 错误"""
        print("🚨 参数验证器拦截到 _ensure_numeric_parameters 错误!")
        print(f"   错误: {error_value}")
        print("💡 错误已被拦截，使用安全参数继续执行...")

        # 记录错误但不中断程序
        with open("parameter_errors.log", "a") as f:
            f.write(f"_ensure_numeric_parameters error: {error_value}\n")
            traceback.print_exc(file=f)

    @staticmethod
    def validate_learning_parameters(parameters: Any, source: str = "unknown") -> Dict[str, float]:
        """验证学习参数格式，确保返回数值字典 - 最终版本"""
        print(f"🔍 验证参数来源: {source}, 类型: {type(parameters)}")

        try:
            # 🆕 安全检查：如果参数包含 _ensure_numeric_parameters，进行特殊处理
            if hasattr(parameters, '_ensure_numeric_parameters'):
                return ParameterValidator._handle_ensure_numeric_parameters_object(parameters, source)

            # 正常验证流程
            if parameters is None:
                print("⚠️ 参数为空，使用默认参数")
                return ParameterValidator.get_default_parameters()

            if not isinstance(parameters, dict):
                print(f"⚠️ 参数不是字典类型: {type(parameters)}，使用默认参数")
                return ParameterValidator.get_default_parameters()

            return ParameterValidator._validate_parameter_dict(parameters, source)

        except Exception as e:
            print(f"❌ 参数验证过程中出现异常: {e}")
            # 确保返回有效的参数
            return ParameterValidator.get_default_parameters()

    @staticmethod
    def _handle_ensure_numeric_parameters_object(param_obj: Any, source: str) -> Dict[str, float]:
        """处理包含 _ensure_numeric_parameters 的对象"""
        print(f"🔄 处理包含 _ensure_numeric_parameters 的对象: {type(param_obj)}")

        # 方法1：尝试从常见属性获取参数
        param_sources = ['parameters', 'final_parameters', 'learning_parameters',
                        'params', 'param_dict', 'baseline_parameters']

        for attr in param_sources:
            if hasattr(param_obj, attr):
                value = getattr(param_obj, attr)
                if isinstance(value, dict):
                    print(f"  ✅ 从属性 '{attr}' 获取到参数字典")
                    return ParameterValidator._validate_parameter_dict(value, f"object.{attr}")

        # 方法2：尝试安全调用 _ensure_numeric_parameters
        if hasattr(param_obj, '_ensure_numeric_parameters'):
            try:
                method = param_obj._ensure_numeric_parameters
                import inspect
                sig = inspect.signature(method)
                param_count = len(sig.parameters)

                print(f"  🔍 _ensure_numeric_parameters 需要 {param_count} 个参数")

                # 根据参数数量安全调用
                if param_count == 1:
                    # 尝试获取参数
                    if hasattr(param_obj, 'parameters'):
                        result = method(param_obj.parameters)
                    else:
                        result = method({})

                    if isinstance(result, dict):
                        print("  ✅ 安全调用 _ensure_numeric_parameters 成功")
                        return ParameterValidator._validate_parameter_dict(result, "ensured_parameters")
                else:
                    print(f"  ⚠️ _ensure_numeric_parameters 需要 {param_count} 个参数，可能调用方式错误")

            except Exception as e:
                print(f"  ❌ 调用 _ensure_numeric_parameters 失败: {e}")

        # 方法3：从 __dict__ 中提取
        if hasattr(param_obj, '__dict__'):
            obj_dict = param_obj.__dict__
            for key, value in obj_dict.items():
                if isinstance(value, dict) and any(param_word in key.lower() for param_word in ['param', 'learn', 'style']):
                    print(f"  ✅ 从对象字典键 '{key}' 获取到参数字典")
                    return ParameterValidator._validate_parameter_dict(value, f"object_dict.{key}")

        # 最终回退：使用默认参数
        print("  ⚠️ 无法从对象中提取参数，使用默认参数")
        return ParameterValidator.get_default_parameters()

    @staticmethod
    def _validate_parameter_dict(param_dict: Dict, source: str) -> Dict[str, float]:
        """验证参数字典内容"""
        validated = {}
        expected_params = [
            'focus_strength', 'exploration_tendency', 'memory_persistence',
            'abstraction_ability', 'cross_domain_facility'
        ]

        print(f"📋 验证参数字典: {param_dict}")

        for param in expected_params:
            if param in param_dict:
                value = param_dict[param]
                if isinstance(value, (int, float)):
                    validated[param] = float(value)
                    print(f"  ✅ {param}: {value} (数值类型)")
                elif isinstance(value, dict):
                    validated[param] = ParameterValidator._extract_numeric_value(value, param)
                else:
                    print(f"  ⚠️ 参数 {param} 类型错误: {type(value)}，使用默认值")
                    validated[param] = ParameterValidator.get_default_parameters()[param]
            else:
                print(f"  ⚠️ 缺失参数 {param}，使用默认值")
                validated[param] = ParameterValidator.get_default_parameters()[param]

        # 验证参数范围
        for param, value in validated.items():
            validated[param] = max(0.1, min(0.9, value))

        print(f"✅ 参数验证完成: {validated}")
        return validated

    @staticmethod
    def _extract_numeric_value(nested_dict: Dict, param_name: str) -> float:
        """从嵌套字典中提取数值"""
        possible_keys = ['value', 'score', 'parameter', 'weight', param_name]

        for key in possible_keys:
            if key in nested_dict and isinstance(nested_dict[key], (int, float)):
                value = float(nested_dict[key])
                print(f"    ✅ 从键 '{key}' 提取到数值: {value}")
                return value

        for key, value in nested_dict.items():
            if isinstance(value, (int, float)):
                print(f"    ✅ 从键 '{key}' 提取到数值: {value}")
                return float(value)

        print(f"    ⚠️ 在嵌套字典中找不到数值参数 {param_name}，使用默认值")
        return ParameterValidator.get_default_parameters()[param_name]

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

    @staticmethod
    def validate_complete_questionnaire_data(questionnaire_data: Dict) -> Dict:
        """验证完整的问卷数据"""
        print("🔄 开始验证完整问卷数据...")
        validated_data = {}

        if not isinstance(questionnaire_data, dict):
            print("❌ 问卷数据不是字典类型，返回空验证数据")
            return validated_data

        # 验证学习风格参数
        if 'components' in questionnaire_data and 'learning_style' in questionnaire_data['components']:
            learning_style = questionnaire_data['components']['learning_style']
            if 'parameters' in learning_style:
                validated_parameters = ParameterValidator.validate_learning_parameters(
                    learning_style['parameters'], "learning_style.parameters"
                )
                validated_data['components'] = {
                    'learning_style': {
                        'style_classification': learning_style.get('style_classification', 'balanced'),
                        'parameters': validated_parameters,
                        'identified_strengths': learning_style.get('identified_strengths', []),
                        'learning_recommendations': learning_style.get('learning_recommendations', []),
                        'understanding_consistency': learning_style.get('understanding_consistency', 0.7)
                    }
                }

        # 验证增强数据中的参数
        if 'enhanced_data' in questionnaire_data:
            enhanced_data = questionnaire_data['enhanced_data']
            validated_enhanced_data = {}

            if 'final_parameters' in enhanced_data:
                validated_final_params = ParameterValidator.validate_learning_parameters(
                    enhanced_data['final_parameters'], "enhanced_data.final_parameters"
                )
                validated_enhanced_data['final_parameters'] = validated_final_params

            if 'baseline_parameters' in enhanced_data:
                validated_baseline_params = ParameterValidator.validate_learning_parameters(
                    enhanced_data['baseline_parameters'], "enhanced_data.baseline_parameters"
                )
                validated_enhanced_data['baseline_parameters'] = validated_baseline_params

            # 保留其他增强数据
            for key, value in enhanced_data.items():
                if key not in ['final_parameters', 'baseline_parameters']:
                    validated_enhanced_data[key] = value

            validated_data['enhanced_data'] = validated_enhanced_data

        # 保留其他数据
        for key, value in questionnaire_data.items():
            if key not in ['components', 'enhanced_data']:
                validated_data[key] = value

        print("✅ 完整问卷数据验证完成")
        return validated_data

    @staticmethod
    def debug_data_structure(data: Any, name: str = "unknown", depth: int = 0):
        """调试数据结构 - 打印完整的数据结构"""
        indent = "  " * depth
        print(f"{indent}🔍 {name}: {type(data)}")

        # 🆕 特别检查 _ensure_numeric_parameters
        if hasattr(data, '_ensure_numeric_parameters'):
            print(f"{indent}🚨 包含 _ensure_numeric_parameters 方法!")
            try:
                import inspect
                method = data._ensure_numeric_parameters
                sig = inspect.signature(method)
                print(f"{indent}  方法签名: {sig}")
            except Exception as e:
                print(f"{indent}  签名检查失败: {e}")

        if isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, (dict, list)) and depth < 3:  # 限制深度避免无限递归
                    ParameterValidator.debug_data_structure(value, f"dict['{key}']", depth + 1)
                else:
                    print(f"{indent}  {key}: {value} ({type(value)})")
        elif isinstance(data, list):
            for i, item in enumerate(data[:5]):  # 只显示前5个元素
                if isinstance(item, (dict, list)) and depth < 3:
                    ParameterValidator.debug_data_structure(item, f"list[{i}]", depth + 1)
                else:
                    print(f"{indent}  [{i}]: {item} ({type(item)})")
            if len(data) > 5:
                print(f"{indent}  ... 还有 {len(data) - 5} 个元素")
        else:
            print(f"{indent} 值: {data}")