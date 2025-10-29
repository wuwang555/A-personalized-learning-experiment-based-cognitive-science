"""
训练相关的工具函数
从 main.py 中提取的通用函数
"""

import random
from typing import Dict, List


class TrainingUtils:
    """训练相关的工具函数"""

    @staticmethod
    def get_concept_set(concept_type: str = 'enhanced') -> List[str]:
        """获取概念集"""
        basic_concepts = [
            "算法", "数据结构", "递归", "优化", "抽象",
            "微积分", "几何学", "概率论", "机器学习", "神经网络"
        ]

        enhanced_concepts = [
            # 数学核心
            "微积分", "几何学", "概率论", "线性代数", "离散数学", "统计学",
            # 计算机科学
            "算法", "数据结构", "递归", "迭代", "分治策略", "动态规划",
            # 人工智能
            "机器学习", "神经网络", "深度学习", "梯度下降", "注意力机制", "强化学习",
            # 物理学
            "牛顿定律", "能量守恒", "动量守恒", "相对论",
            # 认知科学
            "工作记忆", "长期记忆", "元认知", "知识迁移", "建构主义",
            # 跨学科原理
            "优化", "抽象", "系统思维", "变换", "建模", "对称", "归纳",
            "行为经济学", "数学分析", "组合数学", "时间复杂度", "空间复杂度",
        ]

        full_concepts = enhanced_concepts + [
            # 扩展概念
            "算术", "代数", "时间复杂度", "空间复杂度",
            "监督学习", "无监督学习", "过拟合", "正则化",
            "电磁感应", "量子力学", "认知负荷", "注意力"
        ]

        concept_sets = {
            'small': basic_concepts[:8],  # 小规模测试
            'basic': basic_concepts,
            'enhanced': enhanced_concepts,
            'full': full_concepts
        }

        return concept_sets.get(concept_type, enhanced_concepts)

    @staticmethod
    def generate_random_learning_profile() -> Dict:
        """生成随机学习风格档案"""
        return {
            'focus_strength': random.uniform(0.1,0.99),
            'exploration_tendency': random.uniform(0.1,0.99),
            'memory_persistence': random.uniform(0.1,0.99),
            'abstraction_ability': random.uniform(0.1,0.99),
            'cross_domain_facility': random.uniform(0.1,0.99)
        }

        # return {
        #     'focus_strength': 0.99,
        #     'exploration_tendency': 0.99,
        #     'memory_persistence': 0.99,
        #     'abstraction_ability': 0.99,
        #     'cross_domain_facility':0.99
        # }

    @staticmethod
    def validate_training_result(result) -> bool:
        """验证训练结果完整性"""
        required_fields = ['graph', 'improvement', 'energy_history']
        for field in required_fields:
            if not hasattr(result, field) or getattr(result, field) is None:
                return False
        return True

    @staticmethod
    def get_mode_strength_reason(mode: str, results: dict) -> str:
        """获取模式优势的原因"""
        improvement = results.get('improvement', 0)
        compression_count = len(results.get('compression_history', []))
        migration_count = len(results.get('migration_history', []))

        reasons = []

        if improvement > 25:
            reasons.append("认知效率提升显著")

        if compression_count > 50:
            reasons.append("概念整合能力强")

        if migration_count > 20:
            reasons.append("原理应用广泛")

        if mode == 'ai' and 'optimization_log' in results:
            reasons.append("个性化参数调优")

        if mode == 'branch' and 'branch_data' in results:
            reasons.append("多策略探索")

        if mode == 'hybrid' and 'hybrid_data' in results:
            reasons.append("平衡优化与探索")

        return "；".join(reasons) if reasons else "综合表现优秀"

    @staticmethod
    def get_expected_effect(mode: str) -> str:
        """获取预期效果"""
        effects = {
            'basic': "建立系统的知识框架",
            'ai': "获得个性化的学习体验",
            'branch': "发现适合自己的学习策略",
            'hybrid': "平衡学习深度和广度"
        }
        return effects.get(mode, "提升学习效果")