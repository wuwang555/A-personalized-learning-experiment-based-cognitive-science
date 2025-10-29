"""
建议系统模块 - 包含各种学习建议和报告生成器
"""

from .efficiency_advisor import EfficiencyAdvisor
from .learning_advisor import LearningAdvisor
from .report_advisor import ReportAdvisor

__all__ = [
    'EfficiencyAdvisor',
    'LearningAdvisor',
    'ReportAdvisor'
]

# 版本信息
__version__ = '1.0.0'
__author__ = 'Cognitive Education System'

def get_advisors_info():
    """获取建议系统信息"""
    return {
        'module': 'advisors',
        'version': __version__,
        'components': [
            'EfficiencyAdvisor - 学习效率评估和建议',
            'LearningAdvisor - 学习策略和练习建议',
            'ReportAdvisor - 分析报告生成'
        ]
    }

print(f"💡 加载建议系统模块 v{__version__}")