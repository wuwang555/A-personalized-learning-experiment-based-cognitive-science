# AI增强配置
AI_ENHANCEMENT_CONFIG = {
    'generative_ai': {
        'enabled': False,  # 是否启用生成式AI
        'provider': 'openai',  # 或 'anthropic', 'local' 等
        'model': 'gpt-4',
        'temperature': 0.7,
        'max_tokens': 1000,
        'use_mock': True  # 使用模拟模式
    },
    'personalization': {
        'enabled': True,
        'optimization_frequency': 500,  # 每500次迭代优化一次
        'adaptation_rate': 0.1,  # 参数调整速率
        'strategy_weights': {
            'compression_focus': 0.3,
            'migration_emphasis': 0.3,
            'energy_efficiency': 0.2,
            'exploration_balance': 0.2
        }
    },
    'questionnaire': {
        'enabled': False,  # 未来功能
        'question_count': 20,
        'adaptive_selection': True
    }
}

# 学习风格到参数的映射
LEARNING_STYLE_MAPPING = {
    'visual_learner': {
        'compression_threshold': 0.35,
        'exploration_ratio': 0.6,
        'learning_rate': 0.12
    },
    'logical_learner': {
        'compression_threshold': 0.4,
        'exploration_ratio': 0.4,
        'learning_rate': 0.1
    },
    'practical_learner': {
        'compression_threshold': 0.3,
        'exploration_ratio': 0.7,
        'learning_rate': 0.15
    }
}