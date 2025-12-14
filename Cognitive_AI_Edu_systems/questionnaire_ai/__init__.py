"""
问卷AI模块
个性化学习参数映射系统 - 模块化版本
"""

# 核心分析模块
from .core.questionnaire_core import QuestionnaireAnalyzer
from .core.parameter_mapper import ParameterMapper

# 用户交互接口
from .interfaces.questionnaire_cli import InteractiveQuestionnaire, analyze_and_display_results, generate_training_configuration

# 数据定义
from .data.question_bank import QUESTION_BANK, get_questions_by_category, get_concept_prompt

# 工具类
from .utils.training_utils_ext import EnhancedTrainingUtils

__all__ = [
    # 核心分析
    'QuestionnaireAnalyzer',
    'EnhancedTrainingUtils',
    'ParameterMapper',

    # 交互接口
    'InteractiveQuestionnaire',
    'analyze_and_display_results',
    'generate_training_configuration',

    # 数据
    'QUESTION_BANK',
    'get_questions_by_category',
    'get_concept_prompt',

]