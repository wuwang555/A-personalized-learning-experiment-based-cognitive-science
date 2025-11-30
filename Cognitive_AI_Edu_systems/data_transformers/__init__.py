"""
data_transformers/__init__.py - 添加安全转换器
"""
from .parameter_validator import ParameterValidator
from .questionnaire_transformer import QuestionnaireTransformer
from .training_adapter import TrainingAdapter

# 🆕 添加安全转换器
try:
    from .data_diagnosis_tool import DataFlowDiagnoser
    from .safe_data_transformer import SafeDataTransformer
    SAFE_TRANSFORMER_AVAILABLE = True
except ImportError as e:
    print(f"⚠️ 安全转换器导入失败: {e}")
    SAFE_TRANSFORMER_AVAILABLE = False

# 🆕 在导入时自动安装错误拦截器
try:
    # 创建验证器实例时会自动安装错误处理器
    _validator = ParameterValidator()
    print("✅ 数据转换器错误拦截器已初始化")
except Exception as e:
    print(f"⚠️ 错误拦截器初始化失败: {e}")

__all__ = [
    'ParameterValidator',
    'QuestionnaireTransformer',
    'TrainingAdapter',
    'DataFlowDiagnoser',
    'SafeDataTransformer'
]