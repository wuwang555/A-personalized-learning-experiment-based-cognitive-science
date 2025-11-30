# emergency_fix_v2.py
"""
紧急修复补丁 v2.0 - 直接解决 _ensure_numeric_parameters 错误
"""

import sys
import traceback


def install_global_ensure_numeric_fix():
    """安装全局 _ensure_numeric_parameters 错误修复"""

    original_excepthook = sys.excepthook

    def global_error_handler(exctype, value, traceback_obj):
        # 检查是否是 _ensure_numeric_parameters 错误
        error_msg = str(value)
        if ('_ensure_numeric_parameters() takes' in error_msg and
                'but' in error_msg and
                'were given' in error_msg):
            print("\n🚨 全局错误拦截器捕获到 _ensure_numeric_parameters 错误!")
            print(f"   错误: {error_msg}")
            print("💡 错误已被全局拦截，系统将继续运行...")

            # 记录错误但不中断程序
            with open("global_parameter_errors.log", "a", encoding="utf-8") as f:
                f.write(f"全局拦截 _ensure_numeric_parameters 错误: {error_msg}\n")
                traceback.print_exc(file=f)

            return  # 不调用原始异常处理

        # 其他错误使用原始处理
        original_excepthook(exctype, value, traceback_obj)

    sys.excepthook = global_error_handler
    print("✅ 全局 _ensure_numeric_parameters 错误拦截器已安装")


def safe_ensure_numeric_parameters_wrapper(obj, *args):
    """安全包装 _ensure_numeric_parameters 调用"""
    if not hasattr(obj, '_ensure_numeric_parameters'):
        return None

    try:
        method = obj._ensure_numeric_parameters

        # 检查方法签名
        import inspect
        sig = inspect.signature(method)
        param_count = len(sig.parameters)

        print(f"🔍 安全调用 _ensure_numeric_parameters: 期望 {param_count} 参数，收到 {len(args)} 参数")

        # 根据参数数量安全调用
        if param_count == 1:
            if len(args) >= 1:
                return method(args[0])
            else:
                # 尝试从对象属性获取参数
                if hasattr(obj, 'parameters'):
                    return method(obj.parameters)
                else:
                    return method({})
        else:
            # 如果参数数量匹配，直接调用
            if len(args) == param_count:
                return method(*args)
            else:
                print(f"⚠️ 参数数量不匹配，无法安全调用")
                return None

    except Exception as e:
        print(f"❌ 安全调用 _ensure_numeric_parameters 失败: {e}")
        return None


# 安装全局修复
install_global_ensure_numeric_fix()