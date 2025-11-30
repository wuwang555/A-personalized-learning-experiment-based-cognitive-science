# ========== 关键词提取配置 ==========
KEYWORD_CONFIG = {
    'top_k': 12,
    'stop_words': {
        '的', '是', '在', '和', '与', '或', '等', '这个', '那个', '一种',
        '研究', '包括', '通过', '给定', '任何', '两个', '某种', '一个',
        '各种', '不同', '重要', '主要', '基本', '具有', '进行'
    },
    'min_word_length': 1,
    'domain_specific_boost': {
        '认知': 1.5, '记忆': 1.3, '学习': 1.3,
        '神经': 1.4, '智能': 1.4, '网络': 1.2
    }
}

# ========== 实验参数 ==========
EXPERIMENT_CONFIG = {
    'default_iterations': 12000,           # 增加迭代次数
    'log_interval': 400,                   # 调整日志间隔
    'state_update_interval': 80,           # 增加状态更新频率
    'compression_activation_iteration': 3000,  # 新增：压缩激活迭代
    'migration_quality_threshold': 0.15    # 新增：迁移质量阈值
}

# ========== 跨领域连接偏好配置 ==========
CROSS_DOMAIN_PREFERENCES = {
    'physics_to_ai': 0.6,          # 物理到AI的连接偏好
    'math_to_cognitive': 0.7,      # 数学到认知科学的偏好
    'principles_to_all': 0.8,      # 原理到所有领域的偏好
    'ai_to_neuroscience': 0.65,    # AI到神经科学的偏好
    'philosophy_to_cognitive': 0.75, # 哲学到认知科学的偏好
    'math_to_cs': 0.8,  # 数学到计算机科学的连接偏好
    'cs_to_ai': 0.9,  # 计算机科学到AI的连接偏好
    'ai_to_engineering': 0.7,  # AI到工程应用的偏好
    'general_to_professional': 0.6  # 通识教育到专业课程的偏好
}

# ========== 认知状态配置 ==========
STATE_TRANSITION_MATRIX = {
    "FOCUSED": {
        "EXPLORATORY": 0.35,  # 略微提高探索概率
        "FATIGUED": 0.08,     # 降低疲劳概率
        "INSPIRED": 0.22,     # 保持灵感概率
        "FOCUSED": 0.35       # 调整专注概率
    },
    "EXPLORATORY": {
        "FOCUSED": 0.35,      # 提高转向专注概率
        "FATIGUED": 0.15,     # 降低疲劳概率
        "INSPIRED": 0.25,     # 提高灵感概率
        "EXPLORATORY": 0.25   # 调整探索概率
    },
    "FATIGUED": {
        "FOCUSED": 0.35,      # 提高恢复专注概率
        "EXPLORATORY": 0.35,  # 提高探索概率
        "INSPIRED": 0.15,     # 适度灵感概率
        "FATIGUED": 0.15      # 降低持续疲劳概率
    },
    "INSPIRED": {
        "FOCUSED": 0.45,      # 灵感后更易进入专注
        "EXPLORATORY": 0.25,  # 保持探索概率
        "FATIGUED": 0.05,     # 大幅降低疲劳概率
        "INSPIRED": 0.25      # 调整持续灵感概率
    }
}

STATE_ENERGY_RANGES = {
    "FOCUSED": (1.6, 2.4),    # 微调范围
    "EXPLORATORY": (1.1, 1.7),
    "FATIGUED": (0.9, 1.3),   # 提高最低能耗
    "INSPIRED": (2.2, 3.2)    # 扩展灵感能耗范围
}
# 新增：集成训练配置
INTEGRATION_CONFIG = {
    'questionnaire_enabled': True,
    'personalization_modes': {
        'full': {
            'use_questionnaire': True,
            'use_network_analysis': True,
            'use_whitebox_mapping': True
        },
        'standard': {
            'use_questionnaire': True,
            'use_network_analysis': False,
            'use_whitebox_mapping': False
        },
        'quick': {
            'use_questionnaire': False,
            'use_network_analysis': False,
            'use_whitebox_mapping': False
        }
    },
    'training_adapters': {
        'ai_enhanced': {
            'adapter_class': 'trainers.AI_enhanced_trainer.AITrainer',
            'supports_personalization': True
        },
        'branch_enhanced': {
            'adapter_class': 'trainers.branch_enhanced_trainer.BranchTrainer',
            'supports_personalization': True
        },
        'hybrid': {
            'adapter_class': 'trainers.hybrid_trainer.HybridTrainer',
            'supports_personalization': True
        }
    }
}