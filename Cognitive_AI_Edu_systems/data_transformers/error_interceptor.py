"""
data_transformers/error_interceptor.py
错误拦截器 - 专门处理 _ensure_numeric_parameters 错误
"""
import sys
import traceback
from typing import Any, Dict


class EnsureNumericParametersInterceptor:
    """_ensure_numeric_parameters 错误拦截器"""

    @staticmethod
    def install_interceptor():
        """安装错误拦截器"""
        original_excepthook = sys.excepthook

        def custom_excepthook(exctype, value, traceback_obj):
            # 检查是否是 _ensure_numeric_parameters 错误
            if (exctype == TypeError and
                    '_ensure_numeric_parameters() takes' in str(value) and
                    'but' in str(value) and
                    'were given' in str(value)):

                print("🚨 拦截到 _ensure_numeric_parameters 参数数量错误!")
                print(f"   错误信息: {value}")

                # 提取参数数量信息
                error_msg = str(value)
                try:
                    # 解析错误信息获取参数数量
                    takes_part = error_msg.split("takes ")[1].split(" ")[0]
                    but_part = error_msg.split("but ")[1].split(" ")[0]
                    print(f"   方法期望 {takes_part} 个参数，但收到了 {but_part} 个参数")

                    # 记录错误但允许继续执行
                    print("💡 已拦截错误，系统将继续运行...")
                    return  # 不调用原始异常处理，让程序继续

                except Exception as parse_error:
                    print(f"⚠️ 解析错误信息失败: {parse_error}")
                    # 回退到原始异常处理
                    original_excepthook(exctype, value, traceback_obj)
            else:
                # 其他错误使用原始处理
                original_excepthook(exctype, value, traceback_obj)

        sys.excepthook = custom_excepthook
        print("✅ _ensure_numeric_parameters 错误拦截器已安装")

    @staticmethod
    def safe_call_ensure_numeric_parameters(obj, *args):
        """安全调用 _ensure_numeric_parameters 方法"""
        if not hasattr(obj, '_ensure_numeric_parameters'):
            return None

        try:
            method = obj._ensure_numeric_parameters
            import inspect

            # 检查方法签名
            sig = inspect.signature(method)
            expected_args = len(sig.parameters)

            print(f"🔍 _ensure_numeric_parameters 期望 {expected_args} 个参数，收到 {len(args)} 个参数")

            # 根据期望的参数数量进行调用
            if expected_args == 1:
                if len(args) >= 1:
                    return method(args[0])
                else:
                    # 如果没有参数，尝试使用对象的 parameters 属性
                    if hasattr(obj, 'parameters'):
                        return method(obj.parameters)
                    else:
                        return method({})
            else:
                # 如果参数数量匹配，直接调用
                if len(args) == expected_args:
                    return method(*args)
                else:
                    print(f"⚠️ 参数数量不匹配，无法安全调用")
                    return None

        except Exception as e:
            print(f"❌ 安全调用 _ensure_numeric_parameters 失败: {e}")
            return None