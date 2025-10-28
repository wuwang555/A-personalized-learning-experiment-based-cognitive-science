# config/saving_config.py

# ========== 保存内容配置 ==========
SAVING_CONFIG = {
    # 基础数据保存
    'save_compression_events': True,
    'save_energy_history': True,
    'save_network_state': True,

    # 模式特定保存
    'save_ai_optimization': True,
    'save_branch_exploration': True,
    'save_hybrid_analysis': True,

    # 学习建议详细程度
    'learning_suggestions_level': 'detailed',  # 'brief' | 'detailed' | 'comprehensive'
    'include_practice_exercises': True,
    'include_time_estimates': True,
    'include_study_schedule': True,

    # 学习时间映射配置
    'time_mapping': {
        'iterations_per_minute': 50,  # 每50次迭代对应1分钟学习时间
        'base_study_time': 120,  # 基础学习时间120分钟
        'max_study_time': 300,  # 最大学习时间300分钟
        'session_length': 25,  # 单次学习时长25分钟（番茄钟）
    },

    # 详细程度控制
    'compression_ranking_count': 20,  # 压缩排名显示数量
    'migration_ranking_count': 15,  # 迁移排名显示数量
    'strong_connections_count': 6,  # 强连接显示数量
    'learning_plan_weeks': 6,  # 学习计划周数
}

# ========== 学习建议模板 ==========
LEARNING_TEMPLATES = {
    'core_concept_intro': [
        "作为知识体系的基石，建议深度学习并建立多个应用场景",
        "核心概念，建议理论+实践结合学习，建立跨领域连接",
        "重要概念，建议在掌握前几个概念后学习，注重应用",
        "扩展概念，可作为知识体系的补充，按需学习"
    ],

    'migration_learning_tips': {
        'high_efficiency': "该原理迁移效率很高，可以快速应用到多个领域",
        'medium_efficiency': "该原理需要适当练习来掌握跨领域应用",
        'low_efficiency': "该原理需要更多实践来掌握，建议从基础开始",
        'wide_domain': "跨多个领域应用，具有广泛的适用性",
        'narrow_domain': "在特定领域深度应用，建议专注该领域"
    },

    'practice_suggestions': {
        '递归': "从简单问题开始，逐步增加复杂度：\n1. 斐波那契数列计算\n2. 汉诺塔问题\n3. 树的遍历算法\n4. 分治策略实现",
        '迭代': "设计渐进式练习：\n1. 基础循环结构\n2. 收敛性分析\n3. 优化迭代效率\n4. 实际项目应用",
        '优化': "结合实际案例练习：\n1. 简单函数优化\n2. 约束优化问题\n3. 多目标优化\n4. 实际工程优化",
        '抽象': "练习从具体到抽象的思维：\n1. 识别问题模式\n2. 提取共性特征\n3. 建立抽象模型\n4. 验证抽象正确性",
        '变换': "练习问题表示转换：\n1. 同一问题的不同表示\n2. 坐标系变换\n3. 数据格式转换\n4. 算法思路转换"
    },

    'study_strategies': {
        'visual_learner': [
            "使用思维导图整理概念关系",
            "绘制概念间的连接图",
            "创建知识网络可视化",
            "使用颜色编码不同领域概念"
        ],
        'logical_learner': [
            "建立概念的逻辑推导链",
            "分析概念间的因果关系",
            "构建知识体系的层次结构",
            "验证概念应用的逻辑一致性"
        ],
        'practical_learner': [
            "为每个概念找到实际应用案例",
            "通过项目实践巩固理解",
            "解决实际问题来应用概念",
            "创建个人项目展示概念应用"
        ]
    }
}

# ========== 文件命名配置 ==========
FILE_NAMING = {
    'include_timestamp': True,
    'include_mode': True,
    'include_semantic': True,
    'timestamp_format': "%Y%m%d_%H%M%S"
}