import numpy as np
from typing import Dict, List, Any
import random


class CognitiveAIOptimizer:
    """认知AI优化器 - 具备自我调参能力"""

    def __init__(self, learning_profile: Dict[str, float] = None):
        # 学习风格档案（可来自问卷）
        self.learning_profile = learning_profile or {
            'focus_strength': 0.7,  # 专注力强度
            'exploration_tendency': 0.6,  # 探索倾向
            'memory_persistence': 0.8,  # 记忆持久性
            'abstraction_ability': 0.5,  # 抽象能力
            'cross_domain_facility': 0.4  # 跨领域迁移能力
        }

        # 动态参数空间
        self.adaptive_parameters = {
            'learning_rate': 0.10,
            'forgetting_rate': 0.002,
            'compression_threshold': 0.4,
            'migration_efficiency_threshold': 0.18,
            'cognitive_temperature': 1.0,
            'exploration_ratio': 0.4
        }

        # 优化目标
        self.optimization_targets = {
            'target_energy_reduction': 0.30,  # 目标能耗降低30%
            'target_compression_frequency': 0.12,  # 12%迭代产生压缩
            'target_migration_diversity': 8,  # 至少8种迁移类型
            'target_learning_efficiency': 0.75  # 75%学习效率
        }

        # 性能追踪
        self.performance_history = []
        self.parameter_evolution = []
        self.optimization_log = []

        if learning_profile:
            self._adapt_optimization_targets(learning_profile)

    def analyze_performance(self, current_iteration: int, metrics: Dict) -> Dict[str, Any]:
        """优化版本：一次性计算目标差距"""
        # 1. 一次性计算所有目标差距
        target_gaps = {
            'energy': self.optimization_targets['target_energy_reduction'] - metrics.get('energy_improvement', 0),
            'compression': self.optimization_targets['target_compression_frequency'] - metrics.get('compression_rate',
                                                                                                   0),
            'migration': self.optimization_targets['target_migration_diversity'] - metrics.get('migration_diversity',
                                                                                               0),
            'efficiency': self.optimization_targets['target_learning_efficiency'] - metrics.get('learning_efficiency',
                                                                                                0.5)
        }

        analysis = {
            'iteration': current_iteration,
            'current_metrics': metrics,
            'optimization_needed': False,
            'parameter_adjustments': {},
            'reasoning': [],
            'target_gaps': target_gaps  # 包含所有差距
        }

        # 2. 基于预计算的差距进行分析
        if target_gaps['energy'] > 0.05:
            analysis['optimization_needed'] = True
            adjustment = self._suggest_energy_optimization(target_gaps['energy'], metrics)
            analysis['parameter_adjustments'].update(adjustment)
            analysis['reasoning'].append(f"能耗改善不足目标{target_gaps['energy']:.1%}，建议调整学习策略")

        if target_gaps['compression'] > 0.03:
            analysis['optimization_needed'] = True
            adjustment = self._suggest_compression_optimization(target_gaps['compression'], metrics)
            analysis['parameter_adjustments'].update(adjustment)
            analysis['reasoning'].append(f"概念压缩频率偏低，建议降低检测阈值")

        if target_gaps['migration'] > 2:
            analysis['optimization_needed'] = True
            adjustment = self._suggest_migration_optimization(target_gaps['migration'], metrics)
            analysis['parameter_adjustments'].update(adjustment)
            analysis['reasoning'].append(f"原理迁移多样性不足，建议增加探索性")

        # 3. 基于学习风格的个性化调整（原有逻辑不变）
        personalized_adjustments = self._personalize_parameters(metrics)
        analysis['parameter_adjustments'].update(personalized_adjustments)

        # 4. 冲突解决（原有逻辑不变）
        if any(gap > 0 for gap in target_gaps.values()):
            conflict_resolutions = self._resolve_optimization_conflicts(target_gaps, metrics)
            analysis['parameter_adjustments'].update(conflict_resolutions)

            if conflict_resolutions:
                analysis['reasoning'].append("检测到个性化偏好与学习目标的冲突，已进行平衡调整")

        return analysis

    def _suggest_energy_optimization(self, gap: float, metrics: Dict) -> Dict[str, float]:
        """建议能耗优化参数调整"""
        adjustments = {}

        if gap > 0.1:
            # 大幅调整学习率
            adjustments['learning_rate'] = min(0.15, self.adaptive_parameters['learning_rate'] * 1.3)
            adjustments['cognitive_temperature'] = max(0.8, self.adaptive_parameters['cognitive_temperature'] * 0.9)
            adjustments['forgetting_rate'] = max(0.001, self.adaptive_parameters['forgetting_rate'] * 0.8)
        else:
            # 微调
            adjustments['learning_rate'] = min(0.12, self.adaptive_parameters['learning_rate'] * 1.1)
            adjustments['exploration_ratio'] = max(0.3, self.adaptive_parameters['exploration_ratio'] * 0.95)

        return adjustments

    def _suggest_compression_optimization(self, gap: float, metrics: Dict) -> Dict[str, float]:
        """建议压缩优化参数调整"""
        adjustments = {}

        # 根据学习风格调整压缩策略
        if self.learning_profile['abstraction_ability'] > 0.7:
            # 抽象能力强，可以接受更强的压缩
            adjustments['compression_threshold'] = max(0.3, self.adaptive_parameters['compression_threshold'] * 0.85)
        else:
            # 抽象能力一般，需要更温和的压缩
            adjustments['compression_threshold'] = max(0.35, self.adaptive_parameters['compression_threshold'] * 0.9)

        # 增加探索性以发现更多压缩机会
        adjustments['exploration_ratio'] = min(0.6, self.adaptive_parameters['exploration_ratio'] * 1.2)

        return adjustments

    # 修正后的迁移优化逻辑
    def _suggest_migration_optimization(self, gap: float, metrics: Dict) -> Dict[str, float]:
        """修正的迁移优化建议"""
        adjustments = {}

        # 目标导向：必须增加探索性
        if gap > 2:  # 迁移多样性严重不足
            # 强制增加探索，忽略学习风格的保守倾向
            adjustments['cognitive_temperature'] = min(2.0, self.adaptive_parameters['cognitive_temperature'] * 1.3)
            adjustments['exploration_ratio'] = min(0.7, self.adaptive_parameters['exploration_ratio'] * 1.4)
            adjustments['migration_efficiency_threshold'] = max(0.08, self.adaptive_parameters[
                'migration_efficiency_threshold'] * 0.8)

        # 基于学习风格的微调（不覆盖目标导向调整）
        elif self.learning_profile['cross_domain_facility'] > 0.6:
            adjustments['migration_efficiency_threshold'] = max(0.12, self.adaptive_parameters[
                'migration_efficiency_threshold'] * 0.9)

        return adjustments

    def _personalize_parameters(self, metrics: Dict) -> Dict[str, float]:
        """基于随机学习风格的动态个性化参数调整"""
        adjustments = {}

        # 基于随机生成的学习风格进行更精细的映射
        focus = self.learning_profile['focus_strength']
        exploration = self.learning_profile['exploration_tendency']
        memory = self.learning_profile['memory_persistence']
        abstraction = self.learning_profile['abstraction_ability']
        cross_domain = self.learning_profile['cross_domain_facility']

        # 更精细的参数映射
        adjustments.update({
            # 学习率: 专注力强则更高，但避免极端值
            'learning_rate': 0.08 + (focus * 0.12),

            # 遗忘率: 记忆力强则更低，但保持合理遗忘
            'forgetting_rate': 0.003 - (memory * 0.002),

            # 压缩阈值: 抽象能力强则更低，但保持适度挑战
            'compression_threshold': 0.5 - (abstraction * 0.2),

            # 迁移效率要求: 跨领域能力强则更低
            'migration_efficiency_threshold': 0.2 - (cross_domain * 0.08),

            # 认知温度: 探索倾向强则更高
            'cognitive_temperature': 0.8 + (exploration * 0.7),

            # 探索比例: 平衡探索与专注
            'exploration_ratio': 0.3 + (exploration * 0.3)
        })

        return adjustments

    def apply_optimization(self, analysis: Dict) -> Dict[str, float]:
        """应用优化建议并记录"""
        if not analysis['optimization_needed'] and len(analysis['parameter_adjustments']) == 0:
            return self.adaptive_parameters.copy()

        # 应用调整
        old_parameters = self.adaptive_parameters.copy()

        for param, new_value in analysis['parameter_adjustments'].items():
            # 确保参数在合理范围内
            if param in self.adaptive_parameters:
                self.adaptive_parameters[param] = self._clamp_parameter(param, new_value)

        # 记录优化决策
        optimization_record = {
            'iteration': analysis['iteration'],
            'old_parameters': old_parameters,
            'new_parameters': self.adaptive_parameters.copy(),
            'reasoning': analysis['reasoning'],
            'metrics_before': analysis['current_metrics']
        }
        self.optimization_log.append(optimization_record)
        self.parameter_evolution.append((analysis['iteration'], self.adaptive_parameters.copy()))

        # 输出优化决策
        self._explain_optimization(optimization_record)

        return self.adaptive_parameters.copy()

    def _clamp_parameter(self, param_name: str, value: float) -> float:
        """确保参数在合理范围内"""
        param_ranges = {
            'learning_rate': (0.05, 0.2),
            'forgetting_rate': (0.0005, 0.005),
            'compression_threshold': (0.25, 0.7),
            'migration_efficiency_threshold': (0.08, 0.3),
            'cognitive_temperature': (0.5, 2.0),
            'exploration_ratio': (0.2, 0.8)
        }

        min_val, max_val = param_ranges.get(param_name, (0.1, 1.0))
        return max(min_val, min(max_val, value))

    def _explain_optimization(self, record: Dict):
        """解释优化决策"""
        print(f"\n🎯 认知AI优化报告 (迭代{record['iteration']}):")
        print("=" * 50)

        for reason in record['reasoning']:
            print(f"   • {reason}")

        print("\n📊 参数调整详情:")
        for param, old_val in record['old_parameters'].items():
            new_val = record['new_parameters'][param]
            if abs(new_val - old_val) > 0.001:  # 只显示显著变化
                change_pct = (new_val - old_val) / old_val * 100
                print(f"   {param:30s}: {old_val:.4f} → {new_val:.4f} ({change_pct:+.1f}%)")

        # 解释参数调整的认知意义
        self._explain_cognitive_meaning(record)

    def _explain_cognitive_meaning(self, record: Dict):
        """解释参数调整的认知意义"""
        print("\n🧠 认知意义解读:")

        params = record['new_parameters']
        old_params = record['old_parameters']

        # 学习率变化
        if abs(params['learning_rate'] - old_params['learning_rate']) > 0.01:
            if params['learning_rate'] > old_params['learning_rate']:
                print("   • 提高学习率：加速知识吸收，适合当前学习阶段")
            else:
                print("   • 降低学习率：更深入理解，避免浅层学习")

        # 遗忘率变化
        if abs(params['forgetting_rate'] - old_params['forgetting_rate']) > 0.0005:
            if params['forgetting_rate'] > old_params['forgetting_rate']:
                print("   • 提高遗忘率：加强知识筛选，保留核心概念")
            else:
                print("   • 降低遗忘率：增强记忆持久性，适合重要知识")

        # 压缩阈值变化
        if abs(params['compression_threshold'] - old_params['compression_threshold']) > 0.05:
            if params['compression_threshold'] < old_params['compression_threshold']:
                print("   • 降低压缩阈值：更容易形成概念集群，促进知识整合")
            else:
                print("   • 提高压缩阈值：更严格的概念形成，确保压缩质量")

        # 认知温度变化
        if abs(params['cognitive_temperature'] - old_params['cognitive_temperature']) > 0.1:
            if params['cognitive_temperature'] > old_params['cognitive_temperature']:
                print("   • 提高认知温度：增加探索性，发现新连接")
            else:
                print("   • 降低认知温度：增强专注力，深化现有知识")

        print("=" * 50)

    def _resolve_optimization_conflicts(self, target_gaps: Dict, metrics: Dict) -> Dict[str, float]:
        """解决个性化偏好与优化目标的冲突"""
        forced_adjustments = {}

        # 冲突1: 需要迁移多样性但探索性偏低
        migration_gap = target_gaps.get('migration_diversity', 0)
        current_exploration = self.adaptive_parameters['exploration_ratio']

        if migration_gap > 2 and current_exploration < 0.4:
            # 强制提升探索性，忽略保守的学习风格
            exploration_boost = min(0.3, migration_gap * 0.1)
            forced_adjustments['exploration_ratio'] = min(0.7, current_exploration + exploration_boost)
            forced_adjustments['cognitive_temperature'] = min(1.8,
                                                              self.adaptive_parameters['cognitive_temperature'] * (
                                                                          1 + exploration_boost))

        # 冲突2: 需要压缩但抽象能力偏低
        compression_gap = target_gaps.get('compression_frequency', 0)
        abstraction_level = self.learning_profile['abstraction_ability']

        if compression_gap > 0.05 and abstraction_level < 0.6:
            # 提供温和的压缩支持，不过度挑战抽象能力
            compression_support = min(0.15, compression_gap * 2)
            forced_adjustments['compression_threshold'] = max(0.35,
                                                              self.adaptive_parameters[
                                                                  'compression_threshold'] - compression_support)

        return forced_adjustments

    def _adapt_optimization_targets(self, learning_profile: Dict):
        """根据学习风格动态调整优化目标"""
        # 基于学习风格调整期望值
        focus = learning_profile['focus_strength']
        exploration = learning_profile['exploration_tendency']
        abstraction = learning_profile['abstraction_ability']
        cross_domain = learning_profile['cross_domain_facility']

        # 动态调整目标
        self.optimization_targets.update({
            'target_energy_reduction': 0.25 + (focus * 0.1),  # 专注力强 → 更高能耗改善
            'target_compression_frequency': 0.1 + (abstraction * 0.05),  # 抽象能力强 → 更多压缩
            'target_migration_diversity': 5 + int(cross_domain * 3),  # 跨领域能力强 → 更多迁移类型
            'target_learning_efficiency': 0.7 + (focus * 0.1)  # 专注力强 → 更高效率
        })

        print(f"🎯 动态优化目标: 能耗改善{self.optimization_targets['target_energy_reduction']:.1%}, "
              f"迁移类型{self.optimization_targets['target_migration_diversity']}种")