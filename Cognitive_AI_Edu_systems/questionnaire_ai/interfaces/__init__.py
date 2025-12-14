"""
用户交互接口
提供命令行界面和快速启动功能
"""

from .questionnaire_cli import InteractiveQuestionnaire, analyze_and_display_results, generate_training_configuration

__all__ = [
    'InteractiveQuestionnaire',
    'analyze_and_display_results',
    'generate_training_configuration',
]