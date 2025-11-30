"""
问卷AI模块
个性化学习参数映射系统 - 模块化版本
"""

# 核心分析模块
from .core.questionnaire_core import QuestionnaireAnalyzer
from .core.parameter_mapper import ParameterMapper
from .core.concept_extractor import ConceptExtractor

# 白箱分析系统（可选）
from .whitebox.user_network_builder import UserNetworkBuilder, create_user_network_builder
from .whitebox.network_analyzer import NetworkAnalyzer, create_network_analyzer
from .whitebox.whitebox_mapper import WhiteboxMapper, create_whitebox_mapper
from .whitebox.semantic_questionnaire import SemanticQuestionnaireAnalyzer, create_semantic_analyzer

# 用户交互接口
from .interfaces.questionnaire_cli import InteractiveQuestionnaire, analyze_and_display_results, generate_training_configuration
from .interfaces.quick_start import quick_questionnaire, quick_analysis

# 数据定义
from .data.question_bank import QUESTION_BANK, get_questions_by_category, get_concept_prompt

# 工具类
from .utils.training_utils_ext import EnhancedTrainingUtils

__all__ = [
    # 核心分析
    'QuestionnaireAnalyzer',
    'EnhancedTrainingUtils',
    'ParameterMapper',
    'ConceptExtractor',

    # 白箱分析（可选）
    'UserNetworkBuilder',
    'create_user_network_builder',
    'NetworkAnalyzer',
    'create_network_analyzer',
    'WhiteboxMapper',
    'create_whitebox_mapper',
    'SemanticQuestionnaireAnalyzer',
    'create_semantic_analyzer',

    # 交互接口
    'InteractiveQuestionnaire',
    'analyze_and_display_results',
    'generate_training_configuration',
    'quick_questionnaire',
    'quick_analysis',

    # 数据
    'QUESTION_BANK',
    'get_questions_by_category',
    'get_concept_prompt',

]