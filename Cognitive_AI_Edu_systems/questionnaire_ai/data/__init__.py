"""
数据定义
问题库和概念定义
"""

from .question_bank import QUESTION_BANK, get_questions_by_category, get_concept_prompt

__all__ = [
    'QUESTION_BANK',
    'get_questions_by_category',
    'get_concept_prompt'
]