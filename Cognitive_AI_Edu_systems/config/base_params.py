# ========== 基础认知参数 ==========
BASE_PARAMETERS = {
    'forgetting_rate': 0.002,
    'base_learning_rate': 0.85,
    'hard_traversal_bias': 0.0,
    'soft_traversal_bias': 0.0,
    'compression_bias': 0.0,
    'migration_bias': 0.0,
    'learning_rate_variation': 0.1
}

VARIATION_RANGES = {
    'forgetting_rate': 0.3,
    'base_learning_rate': 0.1,
    'hard_traversal_bias': (-0.1, 0.1),
    'soft_traversal_bias': (-0.1, 0.1),
    'compression_bias': (-0.03, 0.03),
    'migration_bias': (-0.05, 0.05),
    'learning_rate_variation': (0.05, 0.15)
}

#########AAAIIIIAAIIAIAIAIAIIAIAIAI人工智能