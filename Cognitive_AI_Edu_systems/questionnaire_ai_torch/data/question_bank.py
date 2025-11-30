"""
问卷问题库设计
包含学习风格评估的标准化问题
"""

QUESTION_BANK = {
    'learning_style': {
        'focus_questions': [
            {
                'id': 'focus_1',
                'question': '当你学习新知识时，你更倾向于？',
                'type': 'single_choice',
                'options': {
                    'A': '深入钻研一个概念直到完全掌握',
                    'B': '广泛浏览多个相关概念',
                    'C': '结合深度学习和广泛涉猎',
                    'D': '根据具体情况选择不同策略'
                },
                'weight': 1.0
            },
            {
                'id': 'focus_2',
                'question': '在复杂任务中，你的注意力持续时间通常是？',
                'type': 'single_choice',
                'options': {
                    'A': '能够长时间保持高度集中',
                    'B': '需要定期休息来恢复注意力',
                    'C': '容易受到外界干扰',
                    'D': '视兴趣和任务难度而定'
                },
                'weight': 0.8
            }
        ],

        'exploration_questions': [
            {
                'id': 'explore_1',
                'question': '面对新领域时，你的第一反应是？',
                'type': 'single_choice',
                'options': {
                    'A': '系统性地学习基础知识',
                    'B': '快速浏览整体框架',
                    'C': '直接尝试实践应用',
                    'D': '寻找与其他领域的联系'
                },
                'weight': 1.0
            },
            {
                'id': 'explore_2',
                'question': '你更喜欢的学习材料类型是？',
                'type': 'multiple_choice',
                'options': {
                    'A': '结构清晰的教材',
                    'B': '丰富的案例分析',
                    'C': '互动式学习工具',
                    'D': '开放性的探索项目'
                },
                'weight': 0.7
            }
        ],

        'memory_questions': [
            {
                'id': 'memory_1',
                'question': '你记忆新信息的主要方式是？',
                'type': 'single_choice',
                'options': {
                    'A': '通过重复练习强化记忆',
                    'B': '理解背后的原理和逻辑',
                    'C': '与实际应用场景关联',
                    'D': '创建思维导图和图表'
                },
                'weight': 0.9
            }
        ],

        'abstraction_questions': [
            {
                'id': 'abstract_1',
                'question': '你处理复杂问题的典型方法是？',
                'type': 'single_choice',
                'options': {
                    'A': '分解为具体步骤逐步解决',
                    'B': '寻找通用的模式或原则',
                    'C': '类比其他相似问题',
                    'D': '直觉性地把握整体'
                },
                'weight': 1.0
            }
        ],

        'cross_domain_questions': [
            {
                'id': 'cross_1',
                'question': '你如何看待不同学科知识之间的关系？',
                'type': 'single_choice',
                'options': {
                    'A': '各学科相对独立，需要专门学习',
                    'B': '学科间存在深层次的联系',
                    'C': '喜欢在不同领域间寻找灵感',
                    'D': '经常用其他领域的方法解决本领域问题'
                },
                'weight': 0.9
            }
        ]
    },

    'learning_goals': {
        'domain_selection': [
            {
                'id': 'domain_1',
                'question': '您希望重点学习以下哪个领域？',
                'type': 'single_choice',
                'options': {
                    'A': '数学基础（高等数学、线性代数、概率统计等）',
                    'B': '计算机科学（编程、算法、数据结构、操作系统等）',
                    'C': '人工智能（机器学习、深度学习、神经网络等）',
                    'D': '工程应用（嵌入式、物联网、自动控制等）',
                    'E': '跨学科综合学习'
                },
                'weight': 1.0
            },
            {
                'id': 'domain_2',
                'question': '您对以下哪些具体概念最感兴趣？',
                'type': 'multiple_choice',
                'options': {
                    'A': '核心原理类（优化、抽象、系统思维等）',
                    'B': '技术应用类（编程、算法、数据处理等）',
                    'C': '理论数学类（微积分、代数、几何等）',
                    'D': '前沿AI类（深度学习、神经网络、计算机视觉等）',
                    'E': '工程实践类（嵌入式、物联网、自动控制等）'
                },
                'weight': 0.8
            }
        ],
        'free_response': [
            {
                'id': 'goal_1',
                'question': '请用您自己的话描述您最想学习的具体概念或领域：',
                'type': 'text_input',
                'hint': '例如：我想深入学习机器学习中的神经网络和深度学习算法',
                'weight': 1.0
            },
            {
                'id': 'goal_2',
                'question': '您学习这些概念的主要目标是什么？',
                'type': 'text_input',
                'hint': '例如：为了工作项目应用、学术研究、个人兴趣、考试准备等',
                'weight': 0.7
            }
        ]
    },

    'concept_understanding': {
        'sample_concepts': ['机器学习', '算法', '神经网络', '数据结构'],
        'prompt_template': '请用你自己的话描述"{}"这个概念，包括它的核心思想、应用场景以及你对该概念的理解程度。'
    }
}

# 答案到参数的映射规则
ANSWER_MAPPING_RULES = {
    'focus_1': {
        'A': {'focus_strength': 0.8, 'exploration_tendency': 0.2},
        'B': {'focus_strength': 0.3, 'exploration_tendency': 0.7},
        'C': {'focus_strength': 0.6, 'exploration_tendency': 0.5},
        'D': {'focus_strength': 0.5, 'exploration_tendency': 0.5}
    },
    'focus_2': {
        'A': {'focus_strength': 0.9, 'memory_persistence': 0.8},
        'B': {'focus_strength': 0.6, 'memory_persistence': 0.6},
        'C': {'focus_strength': 0.3, 'memory_persistence': 0.4},
        'D': {'focus_strength': 0.5, 'memory_persistence': 0.5}
    },
    'explore_1': {
        'A': {'exploration_tendency': 0.3, 'abstraction_ability': 0.7},
        'B': {'exploration_tendency': 0.7, 'abstraction_ability': 0.6},
        'C': {'exploration_tendency': 0.6, 'abstraction_ability': 0.4},
        'D': {'exploration_tendency': 0.8, 'cross_domain_facility': 0.8}
    },
    'explore_2': {
        'A': {'focus_strength': 0.7, 'exploration_tendency': 0.3},
        'B': {'exploration_tendency': 0.6, 'abstraction_ability': 0.5},
        'C': {'exploration_tendency': 0.5, 'memory_persistence': 0.4},
        'D': {'exploration_tendency': 0.8, 'cross_domain_facility': 0.6}
    },
    'memory_1': {
        'A': {'memory_persistence': 0.8, 'focus_strength': 0.6},
        'B': {'abstraction_ability': 0.7, 'memory_persistence': 0.5},
        'C': {'memory_persistence': 0.6, 'exploration_tendency': 0.4},
        'D': {'abstraction_ability': 0.6, 'memory_persistence': 0.5}
    },
    'abstract_1': {
        'A': {'abstraction_ability': 0.6, 'focus_strength': 0.7},
        'B': {'abstraction_ability': 0.9, 'cross_domain_facility': 0.5},
        'C': {'abstraction_ability': 0.7, 'cross_domain_facility': 0.6},
        'D': {'abstraction_ability': 0.4, 'exploration_tendency': 0.5}
    },
    'cross_1': {
        'A': {'cross_domain_facility': 0.3, 'focus_strength': 0.6},
        'B': {'cross_domain_facility': 0.7, 'abstraction_ability': 0.5},
        'C': {'cross_domain_facility': 0.8, 'exploration_tendency': 0.6},
        'D': {'cross_domain_facility': 0.9, 'abstraction_ability': 0.7}
    }
}

# 残差校准配置
RESIDUAL_CONFIG = {
    'quality_thresholds': {
        'high': 0.7,
        'medium': 0.5,
        'low': 0.3,
        'very_low': 0.0
    },
    'max_residual_per_param': 0.3,  # 单参数最大残差
    'min_concepts_for_calibration': 3,
    'follow_up_trigger_quality': 0.5
}

# 概念类型映射
CONCEPT_TYPE_MAPPING = {
    'principle': ['原理', '理论', '思维', '方法', '基础', '逻辑'],
    'technical': ['算法', '编程', '代码', '技术', '实现', '系统'],
    'application': ['应用', '实践', '案例', '项目', '场景', '解决']
}

def get_questions_by_category(category):
    """按类别获取问题"""
    return QUESTION_BANK.get(category, {})


def get_concept_prompt(concept):
    """获取概念描述提示"""
    template = QUESTION_BANK['concept_understanding']['prompt_template']
    return template.format(concept)