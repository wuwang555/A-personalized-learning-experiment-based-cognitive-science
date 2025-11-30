"""
智能追问引擎 - 基于用户回答质量生成针对性追问
"""

import re
from typing import List, Dict, Tuple, Optional
from enum import Enum


class QuestionType(Enum):
    """追问类型枚举"""
    DEFINITION_CLARIFICATION = "definition_clarification"
    APPLICATION_EXAMPLE = "application_example"
    PRINCIPLE_UNDERSTANDING = "principle_understanding"
    CONNECTION_EXPLORATION = "connection_exploration"
    MISCONCEPTION_CLARIFICATION = "misconception_clarification"


class FollowUpEngine:
    """智能追问引擎"""

    def __init__(self):
        self.question_templates = self._initialize_question_templates()
        self.quality_thresholds = {
            'high': 0.7,
            'medium': 0.4,
            'low': 0.2
        }

    def generate_follow_up_questions(self, concept: str, user_answer: str,
                                     semantic_network, previous_answers: Dict = None) -> List[Dict]:
        """生成追问问题"""
        answer_quality = self._analyze_answer_quality(concept, user_answer)

        # 决定是否需要追问
        if not self.should_ask_follow_up(answer_quality):
            return []

        # 识别回答中的问题类型
        issue_types = self._identify_answer_issues(concept, user_answer)

        # 生成针对性追问
        follow_up_questions = []
        for issue_type in issue_types[:2]:  # 最多2个追问
            question = self._create_follow_up_question(concept, issue_type, semantic_network)
            if question:
                follow_up_questions.append(question)

        return follow_up_questions

    def should_ask_follow_up(self, answer_quality: float) -> bool:
        """判断是否需要追问 - 降低阈值"""
        return answer_quality < 0.6  # 从 0.65 降低到 0.6

    def _analyze_answer_quality(self, concept: str, answer: str) -> float:
        """分析回答质量"""
        if not answer or len(answer.strip()) < 10:
            return 0.1

        quality_indicators = {
            'length_score': self._calculate_length_score(answer),
            'specificity_score': self._calculate_specificity_score(answer),
            'structure_score': self._calculate_structure_score(answer),
            'concept_coverage': self._calculate_concept_coverage(concept, answer)
        }

        # 加权平均
        weights = {'length_score': 0.2, 'specificity_score': 0.3,
                   'structure_score': 0.2, 'concept_coverage': 0.3}

        total_score = sum(quality_indicators[indicator] * weights[indicator]
                          for indicator in quality_indicators)

        return min(1.0, total_score)

    def _calculate_length_score(self, answer: str) -> float:
        """计算长度得分"""
        word_count = len(answer.split())
        return min(1.0, word_count / 100)  # 100词为满分

    def _calculate_specificity_score(self, answer: str) -> float:
        """计算具体性得分"""
        # 检测具体示例和细节
        example_indicators = ['例如', '比如', '举例', '实际', '应用', '场景']
        specific_terms = ['因为', '所以', '因此', '具体', '详细']

        example_count = sum(1 for indicator in example_indicators if indicator in answer)
        specific_count = sum(1 for term in specific_terms if term in answer)

        return min(1.0, (example_count * 0.3 + specific_count * 0.1))

    def _calculate_structure_score(self, answer: str) -> float:
        """计算结构得分"""
        # 检测段落结构和逻辑连接词
        structure_indicators = ['首先', '其次', '最后', '一方面', '另一方面']
        logic_indicators = ['因此', '所以', '然而', '但是', '而且']

        structure_count = sum(1 for indicator in structure_indicators if indicator in answer)
        logic_count = sum(1 for indicator in logic_indicators if indicator in answer)

        return min(1.0, (structure_count * 0.2 + logic_count * 0.15))

    def _calculate_concept_coverage(self, concept: str, answer: str) -> float:
        """计算概念覆盖度"""
        # 这里可以集成语义网络来评估概念覆盖
        # 简化版本：基于关键词匹配
        concept_keywords = self._extract_concept_keywords(concept)
        if not concept_keywords:
            return 0.5

        matched_keywords = sum(1 for keyword in concept_keywords if keyword in answer)
        return matched_keywords / len(concept_keywords)

    def _extract_concept_keywords(self, concept: str) -> List[str]:
        """提取概念关键词（简化版）"""
        # 在实际实现中，应该从语义网络获取
        keyword_map = {
            '机器学习': ['学习', '数据', '模型', '训练', '预测'],
            '算法': ['步骤', '解决问题', '效率', '复杂度'],
            '神经网络': ['神经元', '层', '权重', '激活函数', '学习'],
            '数据结构': ['组织', '存储', '访问', '数组', '链表', '树']
        }
        return keyword_map.get(concept, [concept])

    def _identify_answer_issues(self, concept: str, answer: str) -> List[QuestionType]:
        """识别回答中的问题类型"""
        issues = []

        if self._is_definition_vague(answer):
            issues.append(QuestionType.DEFINITION_CLARIFICATION)

        if self._lacks_application_examples(answer):
            issues.append(QuestionType.APPLICATION_EXAMPLE)

        if self._lacks_principle_understanding(concept, answer):
            issues.append(QuestionType.PRINCIPLE_UNDERSTANDING)

        if self._lacks_connections(answer):
            issues.append(QuestionType.CONNECTION_EXPLORATION)

        if self._has_potential_misconceptions(concept, answer):
            issues.append(QuestionType.MISCONCEPTION_CLARIFICATION)

        return issues

    def _is_definition_vague(self, answer: str) -> bool:
        """判断定义是否模糊"""
        vague_indicators = ['大概', '可能', '差不多', '类似', '某种']
        return any(indicator in answer for indicator in vague_indicators)

    def _lacks_application_examples(self, answer: str) -> bool:
        """判断是否缺乏应用示例"""
        example_indicators = ['例如', '比如', '举例', '实际应用']
        return not any(indicator in answer for indicator in example_indicators)

    def _lacks_principle_understanding(self, concept: str, answer: str) -> bool:
        """判断是否缺乏原理理解"""
        principle_indicators = ['原理', '机制', '为什么', '如何工作', '基础']
        return not any(indicator in answer for indicator in principle_indicators)

    def _lacks_connections(self, answer: str) -> bool:
        """判断是否缺乏概念联系"""
        connection_indicators = ['相关', '联系', '类似', '不同于', '对比']
        return not any(indicator in answer for indicator in connection_indicators)

    def _has_potential_misconceptions(self, concept: str, answer: str) -> bool:
        """判断是否有潜在误解"""
        # 简化版本，实际应该基于概念的正确定义
        common_misconceptions = {
            '机器学习': ['魔法', '万能', '自动'],
            '人工智能': ['代替人类', '有意识', '完全自主']
        }

        misconceptions = common_misconceptions.get(concept, [])
        return any(misconception in answer for misconception in misconceptions)

    def _create_follow_up_question(self, concept: str, issue_type: QuestionType,
                                   semantic_network) -> Dict:
        """创建追问问题"""
        template = self.question_templates.get(issue_type, {})
        question_text = template.get('template', '').format(concept=concept)

        # 获取相关概念用于追问
        related_concepts = self._get_related_concepts(concept, semantic_network)

        return {
            'type': issue_type.value,
            'question': question_text,
            'concept': concept,
            'related_concepts': related_concepts[:2],  # 最多2个相关概念
            'hint': template.get('hint', ''),
            'expected_aspects': template.get('expected_aspects', [])
        }

    def _get_related_concepts(self, concept: str, semantic_network) -> List[str]:
        """获取相关概念"""
        try:
            if hasattr(semantic_network, 'semantic_network') and concept in semantic_network.semantic_network:
                neighbors = list(semantic_network.semantic_network[concept].keys())
                return neighbors[:3]  # 返回前3个相关概念
        except:
            pass

        return []

    def _initialize_question_templates(self) -> Dict:
        """初始化问题模板"""
        return {
            QuestionType.DEFINITION_CLARIFICATION: {
                'template': "您对'{concept}'的定义似乎不够清晰，能否更准确地描述它的核心含义？",
                'hint': "请尝试从本质特征、关键属性和主要功能等方面描述",
                'expected_aspects': ['核心定义', '关键特征', '主要功能']
            },
            QuestionType.APPLICATION_EXAMPLE: {
                'template': "您能举一个'{concept}'在实际中的具体应用例子吗？",
                'hint': "可以思考在现实生活、工作或学习中的应用场景",
                'expected_aspects': ['应用场景', '实际案例', '使用效果']
            },
            QuestionType.PRINCIPLE_UNDERSTANDING: {
                'template': "您能解释一下'{concept}'背后的基本原理或工作机制吗？",
                'hint': "思考它是如何工作的，基于什么原理或规律",
                'expected_aspects': ['工作原理', '基础机制', '核心原理']
            },
            QuestionType.CONNECTION_EXPLORATION: {
                'template': "'{concept}'与您了解的其他概念有什么联系或区别？",
                'hint': "可以对比相似概念，或说明与其他概念的关系",
                'expected_aspects': ['概念联系', '区别对比', '关系描述']
            },
            QuestionType.MISCONCEPTION_CLARIFICATION: {
                'template': "关于'{concept}'，可能存在一些常见误解，您如何看待这个问题？",
                'hint': "请澄清可能存在的错误理解或过度简化",
                'expected_aspects': ['误解澄清', '正确理解', '注意事项']
            }
        }