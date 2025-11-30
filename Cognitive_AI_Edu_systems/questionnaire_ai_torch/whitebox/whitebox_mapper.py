"""
白箱参数映射器
将网络特征映射到个性化学习配置
"""

from typing import Dict, List, Any
import numpy as np
from Cognitive_AI_Edu_systems.core.semantic_network import EnhancedSemanticConceptNetwork
from config.core_config.concept_definitions import CONCEPT_DOMAINS


class WhiteboxMapper:
    """白箱参数映射器"""

    def __init__(self, semantic_network: EnhancedSemanticConceptNetwork):
        self.semantic_network = semantic_network

    def generate_personalized_config(self,
                                     cognitive_style: Dict,
                                     user_network_data: Dict,
                                     user_info: Dict = None) -> Dict:
        """
        生成个性化学习配置

        Args:
            cognitive_style: 认知风格分析结果
            user_network_data: 用户网络数据
            user_info: 用户基本信息

        Returns:
            个性化配置
        """
        print("⚙️ 生成个性化学习配置...")

        # 获取概念优先级
        concept_priorities = self._calculate_concept_priorities(
            user_network_data.get('understanding_levels', {}),
            cognitive_style['parameters']
        )

        # 推荐学习策略
        recommended_strategies = self._select_learning_strategies(cognitive_style)

        # 难度调整
        difficulty_adjustment = self._calculate_difficulty_adjustment(
            cognitive_style['parameters'],
            user_network_data.get('network_features', {})
        )

        # 学习重点区域
        focus_areas = self._identify_focus_areas(concept_priorities)

        return {
            'concept_priorities': concept_priorities,
            'recommended_strategies': recommended_strategies,
            'difficulty_adjustment': difficulty_adjustment,
            'focus_areas': focus_areas,
            'learning_pace': self._determine_learning_pace(cognitive_style['parameters'])
        }

    def _calculate_concept_priorities(self, understanding_levels: Dict, cognitive_params: Dict) -> List[Dict]:
        """计算概念学习优先级"""
        all_concepts = list(self.semantic_network.concept_definitions.keys())

        priorities = []
        for concept in all_concepts[:50]:  # 限制数量避免过多
            # 基础优先级计算
            base_priority = self._calculate_base_priority(concept, understanding_levels, cognitive_params)

            # 调整基于认知风格
            style_adjusted_priority = self._adjust_for_cognitive_style(base_priority, concept, cognitive_params)

            # 当前理解水平
            current_understanding = understanding_levels.get(concept, 0.3)

            # 建议学习重点
            suggested_focus = self._suggest_learning_focus(concept, current_understanding, cognitive_params)

            priorities.append({
                'concept': concept,
                'priority_score': style_adjusted_priority,
                'current_understanding': current_understanding,
                'suggested_focus': suggested_focus,
                'learning_urgency': max(0, 0.7 - current_understanding)  # 理解度越低越紧急
            })

        # 按优先级排序
        priorities.sort(key=lambda x: x['priority_score'], reverse=True)

        return priorities[:15]  # 返回前15个优先级概念

    def _calculate_base_priority(self, concept: str, understanding_levels: Dict, cognitive_params: Dict) -> float:
        """计算基础优先级 - 修复版本"""
        try:
            base_score = 0.5

            # 1. 理解水平因素（理解度越低，优先级越高）
            current_understanding = understanding_levels.get(concept, 0.3)
            understanding_factor = 1.0 - current_understanding

            # 2. 概念重要性（基于网络中心性）
            importance_factor = self._estimate_concept_importance(concept)

            # 3. 与用户认知风格的匹配度
            style_match_factor = self._calculate_style_match(concept, cognitive_params)

            # 🆕 修复：确保权重总和为1.0
            base_score = (
                    understanding_factor * 0.4 +
                    importance_factor * 0.3 +
                    style_match_factor * 0.3
            )

            # 🆕 确保分数在合理范围内
            final_score = min(1.0, max(0.1, base_score))

            return final_score

        except Exception as e:
            print(f"⚠️ 优先级计算错误: {e}")
            return 0.5

    def _estimate_concept_importance(self, concept: str) -> float:
        """估计概念重要性"""
        # 基于网络中心性
        if concept in self.semantic_network.semantic_network:
            neighbors = self.semantic_network.semantic_network[concept]
            degree_centrality = len(neighbors)

            # 连接强度
            total_strength = sum(similarity for similarity in neighbors.values())
            avg_strength = total_strength / degree_centrality if degree_centrality > 0 else 0

            importance = min(1.0, (degree_centrality / 20) * 0.6 + avg_strength * 0.4)
            return importance

        return 0.5

    def _calculate_style_match(self, concept: str, cognitive_params: Dict) -> float:
        """计算概念与认知风格的匹配度"""
        concept_domain = self.semantic_network.get_domain(concept)

        # 不同认知风格偏好不同领域
        style_preferences = {
            'focus_strength': ['math', 'cs'],  # 专注型偏好数学和计算机
            'exploration_tendency': ['ai', 'engineering', 'cognitive_science'],  # 探索型偏好新兴领域
            'abstraction_ability': ['principles', 'math'],  # 抽象型偏好原理和数学
            'cross_domain_facility': ['ai', 'principles']  # 跨领域型偏好AI和原理
        }

        match_score = 0.0
        for param, preferred_domains in style_preferences.items():
            param_weight = cognitive_params[param]
            if concept_domain in preferred_domains:
                match_score += param_weight * 0.25  # 每个参数贡献25%

        return min(1.0, match_score)

    def _adjust_for_cognitive_style(self, base_priority: float, concept: str, cognitive_params: Dict) -> float:
        """基于认知风格调整优先级"""
        adjustment_factors = []

        # 专注型学习者：优先核心概念
        if cognitive_params['focus_strength'] > 0.7:
            if self._is_core_concept(concept):
                adjustment_factors.append(1.2)
            else:
                adjustment_factors.append(0.8)

        # 探索型学习者：优先新兴和跨领域概念
        if cognitive_params['exploration_tendency'] > 0.7:
            concept_domain = self.semantic_network.get_domain(concept)
            if concept_domain in ['ai', 'cognitive_science']:
                adjustment_factors.append(1.3)
            elif concept_domain == 'principles':
                adjustment_factors.append(1.1)

        # 抽象型学习者：优先原理性概念
        if cognitive_params['abstraction_ability'] > 0.7:
            if self._is_principle_concept(concept):
                adjustment_factors.append(1.4)

        # 计算调整后的优先级
        if adjustment_factors:
            adjustment = np.mean(adjustment_factors)
            adjusted_priority = base_priority * adjustment
        else:
            adjusted_priority = base_priority

        return min(1.0, max(0.1, adjusted_priority))

    def _is_core_concept(self, concept: str) -> bool:
        """判断是否为核心概念"""
        core_domains = ['math', 'cs']
        concept_domain = self.semantic_network.get_domain(concept)
        return concept_domain in core_domains

    def _is_principle_concept(self, concept: str) -> bool:
        """判断是否为原理性概念"""
        principle_keywords = ['原理', '理论', '方法', '模型', '系统', '结构']
        return any(keyword in concept for keyword in principle_keywords)

    def _suggest_learning_focus(self, concept: str, current_understanding: float, cognitive_params: Dict) -> str:
        """建议学习重点"""
        if current_understanding < 0.3:
            return "基础概念理解"
        elif current_understanding < 0.6:
            if cognitive_params['abstraction_ability'] > 0.6:
                return "原理深度挖掘"
            else:
                return "应用场景学习"
        else:
            if cognitive_params['cross_domain_facility'] > 0.6:
                return "跨领域迁移应用"
            else:
                return "高级应用拓展"

    def _select_learning_strategies(self, cognitive_style: Dict) -> List[str]:
        """选择学习策略"""
        strategies = []
        params = cognitive_style['parameters']

        # 基于认知参数选择策略
        if params['focus_strength'] > 0.7:
            strategies.extend(["深度学习方法", "专注训练法", "细节掌握策略"])
        if params['exploration_tendency'] > 0.7:
            strategies.extend(["广度探索法", "多角度学习", "知识网络构建"])
        if params['abstraction_ability'] > 0.7:
            strategies.extend(["原理归纳法", "模式识别训练", "抽象思维培养"])
        if params['cross_domain_facility'] > 0.7:
            strategies.extend(["跨领域迁移", "类比学习法", "系统思维训练"])
        if params['memory_persistence'] > 0.7:
            strategies.extend(["间隔重复", "记忆巩固", "知识应用练习"])

        # 确保至少有3个策略
        if len(strategies) < 3:
            strategies.extend(["均衡学习法", "渐进式学习", "实践应用导向"])

        return strategies[:5]  # 返回前5个策略

    def _calculate_difficulty_adjustment(self, cognitive_params: Dict, network_features: Dict) -> float:
        """计算难度调整因子"""
        base_difficulty = 1.0

        # 基于认知能力调整
        cognitive_capacity = (
                cognitive_params['focus_strength'] * 0.3 +
                cognitive_params['abstraction_ability'] * 0.3 +
                cognitive_params['memory_persistence'] * 0.2 +
                cognitive_params['cross_domain_facility'] * 0.2
        )

        # 基于网络特征调整
        network_readiness = (
                network_features.get('density', 0.3) * 0.4 +
                network_features.get('average_strength', 0.4) * 0.3 +
                network_features.get('cross_domain_ratio', 0.3) * 0.3
        )

        # 综合调整
        overall_capacity = cognitive_capacity * 0.6 + network_readiness * 0.4

        if overall_capacity > 0.7:
            adjustment = 1.3  # 提高难度
        elif overall_capacity > 0.5:
            adjustment = 1.1  # 适度提高
        elif overall_capacity < 0.3:
            adjustment = 0.7  # 降低难度
        else:
            adjustment = 0.9  # 适度降低

        return adjustment

    def _identify_focus_areas(self, concept_priorities: List[Dict]) -> List[Dict]:
        """识别学习重点区域"""
        # 按领域分组
        domain_groups = {}
        for priority in concept_priorities[:10]:  # 只看前10个优先级
            concept = priority['concept']
            domain = self.semantic_network.get_domain(concept)

            if domain not in domain_groups:
                domain_groups[domain] = []
            domain_groups[domain].append(priority)

        # 计算每个领域的平均优先级
        focus_areas = []
        for domain, concepts in domain_groups.items():
            avg_priority = np.mean([c['priority_score'] for c in concepts])
            avg_understanding = np.mean([c['current_understanding'] for c in concepts])

            focus_areas.append({
                'domain': domain,
                'average_priority': avg_priority,
                'average_understanding': avg_understanding,
                'concept_count': len(concepts),
                'suggested_approach': self._suggest_domain_approach(domain, avg_understanding)
            })

        # 按优先级排序
        focus_areas.sort(key=lambda x: x['average_priority'], reverse=True)
        return focus_areas[:3]  # 返回前3个重点区域

    def _suggest_domain_approach(self, domain: str, avg_understanding: float) -> str:
        """建议领域学习方法"""
        approach_map = {
            'math': "注重原理推导和公式理解",
            'cs': "结合编程实践和算法分析",
            'ai': "关注实际应用和模型理解",
            'engineering': "强调工程实践和系统思维",
            'principles': "深入理解核心原理和通用方法",
            'cognitive_science': "联系实际认知过程和应用"
        }

        base_approach = approach_map.get(domain, "采用系统学习方法")

        if avg_understanding < 0.4:
            return f"{base_approach}，从基础概念开始"
        elif avg_understanding > 0.7:
            return f"{base_approach}，注重高级应用"
        else:
            return base_approach

    def _determine_learning_pace(self, cognitive_params: Dict) -> str:
        """确定学习节奏"""
        focus = cognitive_params['focus_strength']
        exploration = cognitive_params['exploration_tendency']

        if focus > 0.7 and exploration < 0.4:
            return "深度慢速"
        elif exploration > 0.7 and focus < 0.4:
            return "广度快速"
        elif focus > 0.6 and exploration > 0.6:
            return "平衡适中"
        else:
            return "自适应调整"


def create_whitebox_mapper() -> WhiteboxMapper:
    """创建白箱映射器实例"""
    base_network = EnhancedSemanticConceptNetwork()
    base_network.build_comprehensive_network()

    return WhiteboxMapper(base_network)