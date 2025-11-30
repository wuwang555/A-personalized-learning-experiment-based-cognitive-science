"""
追问配置 - 控制追问策略和参数
"""

# 追问质量阈值配置
QUALITY_THRESHOLDS = {
    'high_quality_min': 0.7,  # 高质量回答最低分数
    'medium_quality_min': 0.4,  # 中等质量回答最低分数
    'low_quality_max': 0.4,  # 低质量回答最高分数
    'follow_up_trigger': 0.65,  # 触发追问的阈值
}

# 追问类型权重配置
FOLLOW_UP_WEIGHTS = {
    'definition_clarification': 0.3,
    'application_example': 0.25,
    'principle_understanding': 0.2,
    'connection_exploration': 0.15,
    'misconception_clarification': 0.1
}

# 回答质量评估参数
ANSWER_QUALITY_PARAMS = {
    'min_answer_length': 10,  # 最小回答长度
    'ideal_answer_length': 150,  # 理想回答长度
    'max_answer_length': 500,  # 最大回答长度（超过不额外加分）

    'completeness_weight': 0.3,
    'accuracy_weight': 0.3,
    'depth_weight': 0.2,
    'clarity_weight': 0.2,

    'example_bonus': 0.1,  # 举例加分
    'principle_bonus': 0.1,  # 原理解释加分
    'connection_bonus': 0.1  # 概念联系加分
}

# 网络更新参数
NETWORK_UPDATE_PARAMS = {
    'quality_weight': 0.8,
    'connection_strength_decay': 0.95,
    'min_connection_strength': 0.05,
    'max_connection_strength': 1.0,
    'understanding_update_alpha': 0.7
}

# 概念选择参数
CONCEPT_SELECTION_PARAMS = {
    'max_concepts_per_session': 12,
    'min_concepts_per_session': 8,
    'basic_concept_ratio_beginner': 0.6,
    'intermediate_concept_ratio_beginner': 0.3,
    'advanced_concept_ratio_beginner': 0.1,
    'cross_domain_concept_count': 3
}