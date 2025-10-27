# ========== 网络构建参数 ==========
NETWORK_CONFIG = {
    'similarity_threshold': 0.08,      # 降低阈值以建立更多连接
    'max_expansion_depth': 4,          # 增加扩展深度
    'max_path_length': 5,              # 增加路径长度
    'max_paths_to_find': 15,           # 增加路径数量
    'min_semantic_similarity': 0.05    # 新增：最小语义相似度
}

# ========== 能耗优化参数 ==========
ENERGY_CONFIG = {
    'hard_traversal_energy_ratio': 0.65,    # 提高硬遍历能耗比例
    'soft_traversal_energy_ratio': 0.35,    # 降低软遍历能耗比例
    'energy_optimization_threshold': 0.25,  # 降低优化阈值
    'min_energy_threshold': 0.08,           # 降低最小能耗阈值
    'max_energy_threshold': 2.2,            # 提高最大能耗阈值
    'migration_quality_weight': 0.7,        # 新增：迁移质量权重
    'compression_maturity_threshold': 2500  # 新增：压缩成熟度阈值
}

# ========== 涌现阈值配置 ==========
EMERGENCE_THRESHOLDS = {
    # 概念压缩 - 提高阈值减少噪声
    'compression_synergy': 0.65,  # 从0.55提高到0.65
    'min_cluster_size': 3,  # 从2提高到3
    'max_cluster_size': 'dynamic',  # 改为动态大小
    'cluster_cohesion': 0.6,  # 新增内聚性阈值

    # 原理迁移 - 降低阈值增加检测
    'migration_efficiency': 0.15,  # 从0.25降低到0.15
    'innovation_significance': 0.1,  # 降低创新显著性阈值
    'min_path_length': 3,  # 最小路径长度
    'max_path_length': 6,  # 最大路径长度

    # 置信度阈值
    'high_confidence_threshold': 0.7,
    'medium_confidence_threshold': 0.5,
    'low_confidence_threshold': 0.3
}