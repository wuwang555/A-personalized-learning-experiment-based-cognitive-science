# ========== 语义模式配置 ==========
SEMANTIC_CONFIG = {
    'semantic_mode': 'chinese',  # 可选: 'english', 'chinese', 'hybrid', 'adaptive'
    'meta_feature_weights': {
        'english': 0.4,
        'chinese': 0.6
    },
    'similarity_method': 'enhanced',  # 可选: 'semantic_only', 'meta_only', 'enhanced', 'adaptive'

    # 模式特定参数
    'mode_parameters': {
        'hybrid': {
            'english_weight': 0.4,
            'chinese_weight': 0.6,
            'dynamic_weight_adjustment': True
        },
        'adaptive': {
            'complexity_threshold': 0.6,
            'abstraction_threshold': 0.5,
            'fallback_mode': 'hybrid'
        }
    }
}

# ========== 语义相似度增强配置 ==========
SEMANTIC_SIMILARITY_CONFIG = {
    'base_similarity_methods': ['jaccard', 'cosine', 'domain'],
    'enhanced_weights': {
        'keyword_similarity': 0.3,
        'meta_structure_similarity': 0.4,
        'domain_similarity': 0.2,
        'semantic_depth_similarity': 0.1
    },
    'chinese_meta_boost': {
        'enabled': True,
        'boost_factor': 1.3,
        'min_similarity_for_boost': 0.1
    }
}

# ========== 元结构映射配置 ==========
META_STRUCTURE_MAP = {
    "信息": ["数据", "知识", "信号", "消息", "情报", "记忆"],
    "几何": ["结构", "形状", "关系", "形式", "布局", "拓扑", "对称"],
    "运动": ["遍历", "变化", "过程", "流动", "迁移", "转换", "迭代"],
    "方法": ["算法", "策略", "技术", "途径", "手段", "方法论", "优化"],
    "历史": ["迭代", "回归", "演化", "发展", "进程", "时间", "学习"],
    "能量": ["能耗", "功率", "动力", "资源", "消耗", "负荷"],
    "抽象": ["概念", "思想", "理论", "原理", "范式", "元认知"],
    "系统": ["网络", "集合", "整体", "组织", "架构", "神经网络"],
    "认知": ["注意力", "记忆", "理解", "推理", "决策", "心理理论"],
    "生命": ["神经元", "突触", "可塑性", "适应", "进化"]
}