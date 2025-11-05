"""
训练相关的工具函数
从 main.py 中提取的通用函数
"""

import random
from typing import Dict, List
from config.core_config.concept_definitions import CONCEPT_DOMAINS  # 新增导入

class TrainingUtils:
    """训练相关的工具函数"""

    @staticmethod
    def get_concept_set(concept_type: str = 'enhanced') -> List[str]:
        """获取概念集 - 基于实际课程动态选择"""
        try:
            from config.core_config.concept_definitions import CONCEPT_DOMAINS

            # 获取所有课程概念
            all_concepts = []
            for domain_concepts in CONCEPT_DOMAINS.values():
                all_concepts.extend(domain_concepts)
            all_concepts = list(set(all_concepts))

            # 确保有足够的概念可选
            if not all_concepts:
                return TrainingUtils._get_fallback_concepts(concept_type)

            # 按不同模式选择概念
            if concept_type == 'small':
                return TrainingUtils._select_small_concepts(all_concepts)
            elif concept_type == 'basic':
                return TrainingUtils._select_basic_concepts(all_concepts, CONCEPT_DOMAINS)
            elif concept_type == 'enhanced':
                return TrainingUtils._select_enhanced_concepts(all_concepts, CONCEPT_DOMAINS)
            elif concept_type == 'full':
                return all_concepts
            elif concept_type == 'random':
                return random.sample(all_concepts, min(20, len(all_concepts)))
            else:
                return TrainingUtils._select_enhanced_concepts(all_concepts, CONCEPT_DOMAINS)

        except Exception as e:
            print(f"⚠️ 动态概念选择失败，使用回退方案: {e}")
            return TrainingUtils._get_fallback_concepts(concept_type)

    @staticmethod
    def _get_fallback_concepts(concept_type: str) -> List[str]:
        """回退概念集"""
        fallback_concepts = {
            'small': ["机器学习", "深度学习", "Python程序设计", "数据结构",
                      "高等数学", "线性代数", "计算机网络", "操作系统原理"],
            'basic': ["机器学习", "深度学习", "神经网络", "Python程序设计", "数据结构",
                      "算法分析和设计", "高等数学", "线性代数", "概率论与数理统计",
                      "计算机网络", "操作系统原理", "计算机组成原理", "编译原理"],
            'enhanced': ["机器学习", "深度学习", "神经网络", "人工智能原理", "Python程序设计",
                         "数据结构", "算法分析和设计", "高等数学", "线性代数", "概率论与数理统计",
                         "计算机网络", "操作系统原理", "计算机组成原理", "编译原理", "数字图像处理",
                         "计算机视觉", "数据挖掘", "自然语言处理", "区块链技术及应用", "最优化理论与算法"]
        }
        return fallback_concepts.get(concept_type, fallback_concepts['basic'])

    @staticmethod
    def _select_small_concepts(all_concepts: List[str]) -> List[str]:
        """选择小规模概念集"""
        if len(all_concepts) < 8:
            return all_concepts
        return random.sample(all_concepts, 8)

    @staticmethod
    def _select_basic_concepts(all_concepts: List[str], concept_domains: Dict) -> List[str]:
        """选择基础概念集 (15-18个概念)"""
        # 优先选择核心领域的概念
        core_domains = ['math', 'cs', 'ai']
        selected = []

        for domain in core_domains:
            domain_concepts = concept_domains.get(domain, [])
            if domain_concepts:
                # 每个核心领域选择4-6个概念
                count = random.randint(4, 6)
                selected.extend(random.sample(domain_concepts, min(count, len(domain_concepts))))

        # 如果数量不足，从所有概念中补充
        if len(selected) < 15:
            remaining = list(set(all_concepts) - set(selected))
            if remaining:
                needed = 15 - len(selected)
                selected.extend(random.sample(remaining, min(needed, len(remaining))))

        # 如果超过18个，随机删除一些
        if len(selected) > 18:
            selected = random.sample(selected, 18)

        return selected

    @staticmethod
    def _select_enhanced_concepts(all_concepts: List[str], concept_domains: Dict) -> List[str]:
        """选择增强概念集 (30-35个概念)"""
        selected = []
        domain_weights = {
            'math': 0.15, 'cs': 0.25, 'ai': 0.20, 'engineering': 0.15,
            'principles': 0.10, 'cognitive_science': 0.05,
            'professional_practice': 0.05, 'general_education': 0.05
        }

        for domain, weight in domain_weights.items():
            domain_concepts = concept_domains.get(domain, [])
            if domain_concepts:
                count = max(1, int(30 * weight))  # 基于30个概念计算
                selected.extend(random.sample(domain_concepts, min(count, len(domain_concepts))))

        # 确保总数在30-35之间
        if len(selected) < 30:
            remaining = list(set(all_concepts) - set(selected))
            if remaining:
                needed = 30 - len(selected)
                selected.extend(random.sample(remaining, min(needed, len(remaining))))

        if len(selected) > 35:
            selected = random.sample(selected, 35)

        return selected

    @staticmethod
    def _select_balanced_concepts(min_count: int, max_count: int) -> List[str]:
        """平衡选择各领域的概念"""
        from config.core_config.concept_definitions import CONCEPT_DOMAINS

        selected_concepts = []

        # 计算每个领域应该选择的概念数量
        domain_weights = {
            'math': 0.15, 'cs': 0.25, 'ai': 0.20, 'engineering': 0.15,
            'principles': 0.10, 'cognitive_science': 0.05,
            'professional_practice': 0.05, 'general_education': 0.05
        }

        for domain, weight in domain_weights.items():
            domain_concepts = CONCEPT_DOMAINS.get(domain, [])
            if domain_concepts:
                count = max(1, int(min_count * weight))
                selected = random.sample(domain_concepts, min(count, len(domain_concepts)))
                selected_concepts.extend(selected)

        # 如果选择的概念数量不足，从其他领域补充
        if len(selected_concepts) < min_count:
            all_concepts = []
            for domain_concepts in CONCEPT_DOMAINS.values():
                all_concepts.extend(domain_concepts)
            all_concepts = list(set(all_concepts) - set(selected_concepts))

            needed = min_count - len(selected_concepts)
            if all_concepts and needed > 0:
                additional = random.sample(all_concepts, min(needed, len(all_concepts)))
                selected_concepts.extend(additional)

        # 如果超过最大数量，随机删除一些
        if len(selected_concepts) > max_count:
            selected_concepts = random.sample(selected_concepts, max_count)

        return selected_concepts

    @staticmethod
    def get_domain_concepts(domain: str, count: int = None) -> List[str]:
        """获取特定领域的概念"""
        concepts = CONCEPT_DOMAINS.get(domain, [])
        if count and len(concepts) > count:
            return random.sample(concepts, count)
        return concepts

    @staticmethod
    def get_cross_domain_concepts(primary_domain: str, secondary_domain: str, count: int = 8) -> List[str]:
        """获取跨领域概念组合"""
        primary_concepts = CONCEPT_DOMAINS.get(primary_domain, [])
        secondary_concepts = CONCEPT_DOMAINS.get(secondary_domain, [])

        if not primary_concepts or not secondary_concepts:
            return TrainingUtils.get_concept_set('basic')

        # 确保有足够的概念可选
        primary_count = min(len(primary_concepts), max(2, count // 2))
        secondary_count = min(len(secondary_concepts), count - primary_count)

        selected = (random.sample(primary_concepts, primary_count) +
                    random.sample(secondary_concepts, secondary_count))
        return selected

    @staticmethod
    def generate_random_learning_profile() -> Dict:
        """生成随机学习风格档案"""

        def truncated_normal(mean=0.5, std=0.2, low=0.1, high=0.9):
            """生成截断正态分布的值"""
            while True:
                value = random.normalvariate(mean, std)
                if low <= value <= high:
                    return value

        return {
            'focus_strength': truncated_normal(0.6, 0.15),  # 专注力略高
            'exploration_tendency': truncated_normal(0.4, 0.15),  # 探索性中等
            'memory_persistence': truncated_normal(0.5, 0.15),  # 记忆中等
            'abstraction_ability': truncated_normal(0.55, 0.15),  # 抽象能力略高
            'cross_domain_facility': truncated_normal(0.45, 0.15)  # 跨领域中等
        }
        # return {
        #     'focus_strength': random.uniform(0.2,0.9),
        #     'exploration_tendency': random.uniform(0.2,0.9),
        #     'memory_persistence': random.uniform(0.2,0.9),
        #     'abstraction_ability': random.uniform(0.2,0.9),
        #     'cross_domain_facility': random.uniform(0.2,0.9)
        # }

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

    @staticmethod
    def get_migration_friendly_concept_set(size: int = 20) -> List[str]:
        """获取有利于迁移的概念集"""
        try:
            from config.core_config.concept_definitions import CONCEPT_DOMAINS

            # 确保包含足够的原理性概念
            principle_concepts = CONCEPT_DOMAINS.get('principles', [])
            if not principle_concepts:
                principle_concepts = ['优化', '抽象', '系统', '变换', '迭代', '递归', '建模']

            # 从不同领域选择概念，确保有跨领域迁移的可能性
            selected = []

            # 1. 包含核心原理概念 (30%)
            principle_count = max(2, int(size * 0.3))
            selected.extend(random.sample(principle_concepts, min(principle_count, len(principle_concepts))))

            # 2. 从相关领域选择概念
            related_domains = [('math', 'cs'), ('cs', 'ai'), ('ai', 'engineering')]
            for domain1, domain2 in related_domains:
                if len(selected) < size:
                    domain1_concepts = CONCEPT_DOMAINS.get(domain1, [])
                    domain2_concepts = CONCEPT_DOMAINS.get(domain2, [])

                    if domain1_concepts and domain2_concepts:
                        # 每个相关领域对选择2-3个概念
                        count_per_domain = random.randint(2, 3)
                        selected.extend(random.sample(domain1_concepts, min(count_per_domain, len(domain1_concepts))))
                        selected.extend(random.sample(domain2_concepts, min(count_per_domain, len(domain2_concepts))))

            # 3. 如果数量不足，从所有概念中随机补充
            if len(selected) < size:
                all_concepts = []
                for domain_concepts in CONCEPT_DOMAINS.values():
                    all_concepts.extend(domain_concepts)
                all_concepts = list(set(all_concepts) - set(selected))

                if all_concepts:
                    needed = size - len(selected)
                    selected.extend(random.sample(all_concepts, min(needed, len(all_concepts))))

            # 去重并确保数量准确
            selected = list(set(selected))
            if len(selected) > size:
                selected = random.sample(selected, size)

            return selected

        except Exception as e:
            print(f"⚠️ 迁移友好概念选择失败: {e}")
            return TrainingUtils.get_concept_set('basic')
