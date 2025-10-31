import numpy as np
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass
from copy import deepcopy
import random
import uuid


@dataclass
class ExplorationBranch:
    """探索分支 - 代表一个优化方向"""
    branch_id: str
    parameters: Dict[str, float]
    performance_history: List[Dict]
    exploration_direction: str  # 'aggressive', 'conservative', 'balanced'
    creation_iteration: int
    parent_branch: str = None
    branch_depth: int = 0

    # 分支特性
    exploration_aggressiveness: float = 0.5
    stability_preference: float = 0.5
    risk_tolerance: float = 0.5

    def calculate_fitness(self, current_iteration: int) -> float:
        """计算分支适应度 - 增强版本"""
        if not self.performance_history:
            return 0.1  # 新分支的基础适应度

        recent_performance = self.performance_history[-20:]  # 增加到最近20次
        if not recent_performance:
            return 0.1

        # 多目标适应度函数
        energy_improvements = [p.get('energy_improvement', 0) for p in recent_performance]
        migration_diversities = [p.get('migration_diversity', 0) for p in recent_performance]
        stability_scores = [p.get('stability', 1.0) for p in recent_performance]
        compression_counts = [p.get('compression_count', 0) for p in recent_performance]

        # 计算加权平均值
        avg_energy = np.mean(energy_improvements) if energy_improvements else 0
        avg_migration = np.mean(migration_diversities) if migration_diversities else 0
        avg_stability = np.mean(stability_scores) if stability_scores else 0
        avg_compression = np.mean(compression_counts) / 10.0 if compression_counts else 0  # 归一化

        # 基于分支特性的动态权重
        weights = {
            'energy': 0.3 + (0.2 * (1 - self.exploration_aggressiveness)),
            'migration': 0.25 * self.exploration_aggressiveness,
            'stability': 0.25 * self.stability_preference,
            'compression': 0.2
        }

        # 归一化权重
        total_weight = sum(weights.values())
        normalized_weights = {k: v / total_weight for k, v in weights.items()}

        fitness = (normalized_weights['energy'] * avg_energy +
                   normalized_weights['migration'] * avg_migration +
                   normalized_weights['stability'] * avg_stability +
                   normalized_weights['compression'] * avg_compression)

        # 深度惩罚（鼓励新分支探索）
        depth_penalty = 0.98 ** self.branch_depth

        # 新鲜度奖励（新分支有探索机会）
        age = current_iteration - self.creation_iteration
        freshness_bonus = 1.0 if age < 500 else max(0.7, 1.0 - (age - 500) / 5000)

        final_fitness = fitness * depth_penalty * freshness_bonus

        return max(0.01, min(1.0, final_fitness))  # 确保在合理范围内


class BranchExplorationOptimizer:
    """分支探索优化器 - 增强版本"""

    def __init__(self, base_parameters: Dict, learning_profile: Dict = None):
        self.base_parameters = base_parameters
        self.learning_profile = learning_profile or {}
        self.branches: Dict[str, ExplorationBranch] = {}
        self.active_branch_id: str = None
        self.iteration_count: int = 0
        self.branch_performance_log = []
        self.branch_lineage = {}  # 跟踪分支谱系

        # 分支管理配置 - 更宽松的设置
        self.max_branches = 8  # 增加到8个分支
        self.branch_evaluation_interval = 400  # 更频繁的评估
        self.branch_creation_threshold = 0.6  # 降低创建阈值
        self.branch_pruning_threshold = 0.2  # 降低修剪阈值
        self.min_branch_lifetime = 300  # 最小分支生命周期

        # 初始化根分支
        self._initialize_root_branch()

        self.mutation_templates = self._initialize_mutation_templates()  # 新增

    def _initialize_root_branch(self):
        """初始化根分支 - 考虑学习风格"""
        root_parameters = self._adapt_parameters_to_learning_style(self.base_parameters.copy())

        root_branch = ExplorationBranch(
            branch_id="root",
            parameters=root_parameters,
            performance_history=[],
            exploration_direction="balanced",
            creation_iteration=0,
            exploration_aggressiveness=0.5,
            stability_preference=0.5,
            risk_tolerance=0.5
        )

        self.branches["root"] = root_branch
        self.active_branch_id = "root"
        self.branch_lineage["root"] = {"parent": None, "children": []}

    def _adapt_parameters_to_learning_style(self, parameters: Dict) -> Dict:
        """根据学习风格调整基础参数"""
        if not self.learning_profile:
            return parameters

        focus = self.learning_profile.get('focus_strength', 0.5)
        exploration = self.learning_profile.get('exploration_tendency', 0.5)
        memory = self.learning_profile.get('memory_persistence', 0.5)

        # 基于学习风格的参数调整
        parameters.update({
            'learning_rate': parameters['learning_rate'] * (0.8 + 0.4 * focus),
            'forgetting_rate': parameters['forgetting_rate'] * (1.2 - 0.4 * memory),
            'cognitive_temperature': parameters['cognitive_temperature'] * (0.7 + 0.6 * exploration),
            'exploration_ratio': parameters['exploration_ratio'] * (0.6 + 0.8 * exploration)
        })

        return parameters

    def _initialize_mutation_templates(self) -> Dict[str, Dict[str, float]]:
        """预定义参数突变模板 - 避免重复计算"""
        return {
            "aggressive_exploration": {
                'cognitive_temperature': 1.4,
                'exploration_ratio': 1.3,
                'migration_efficiency_threshold': 0.7,
                'learning_rate': 1.15,
                'compression_threshold': 0.9
            },
            "conservative_focus": {
                'cognitive_temperature': 0.8,
                'exploration_ratio': 0.8,
                'compression_threshold': 1.15,
                'forgetting_rate': 0.9,
                'migration_efficiency_threshold': 1.1
            },
            "balanced_adaptation": {
                'cognitive_temperature': 1.0,
                'exploration_ratio': 1.0,
                'learning_rate': 1.0,
                'compression_threshold': 1.0
            },
            "energy_focused": {
                'learning_rate': 1.1,
                'forgetting_rate': 0.85,
                'compression_threshold': 0.95,
                'cognitive_temperature': 0.9,
                'exploration_ratio': 0.9
            },
            "migration_focused": {
                'cognitive_temperature': 1.2,
                'exploration_ratio': 1.15,
                'migration_efficiency_threshold': 0.85,
                'learning_rate': 1.05,
                'compression_threshold': 0.95
            }
        }

    def create_new_branch(self, parent_branch: ExplorationBranch, direction: str) -> ExplorationBranch:
        """优化版本：使用预定义模板 + 微调"""
        # 生成唯一分支ID
        branch_id = f"{direction}_{uuid.uuid4().hex[:8]}"

        # 使用预定义模板 + 随机微调
        if direction in self.mutation_templates:
            template = self.mutation_templates[direction]
            new_parameters = self._apply_template_with_variation(parent_branch.parameters, template)
        else:
            # 回退到原有逻辑
            new_parameters = self._mutate_parameters_for_direction(parent_branch.parameters, direction)

        # 设置分支特性（原有逻辑不变）
        branch_traits = self._calculate_branch_traits(direction)
        branch_traits = self._adapt_traits_to_learning_style(branch_traits)

        new_branch = ExplorationBranch(
            branch_id=branch_id,
            parameters=new_parameters,
            performance_history=[],
            exploration_direction=direction,
            creation_iteration=self.iteration_count,
            parent_branch=parent_branch.branch_id,
            branch_depth=parent_branch.branch_depth + 1,
            **branch_traits
        )

        # 更新谱系（原有逻辑不变）
        self.branch_lineage[branch_id] = {
            "parent": parent_branch.branch_id,
            "children": []
        }
        self.branch_lineage[parent_branch.branch_id]["children"].append(branch_id)

        return new_branch

    def _apply_template_with_variation(self, base_parameters: Dict, template: Dict) -> Dict:
        """应用模板并添加随机微调"""
        mutated = base_parameters.copy()

        for param, multiplier in template.items():
            if param in mutated:
                # 添加 ±10% 的随机变化
                variation = random.uniform(0.9, 1.1)
                mutated[param] = mutated[param] * multiplier * variation

        return self._clamp_parameters(mutated)

    def _mutate_parameters_for_direction(self, base_parameters: Dict, direction: str) -> Dict:
        """基于探索方向突变参数 - 增强版本"""
        mutated = deepcopy(base_parameters)

        # 基础突变强度
        if direction == "aggressive_exploration":
            # 激进探索：高探索性，高风险
            mutation_strength = 1.4
            mutated.update({
                'cognitive_temperature': min(2.0, base_parameters['cognitive_temperature'] * mutation_strength),
                'exploration_ratio': min(0.8, base_parameters['exploration_ratio'] * 1.3),
                'migration_efficiency_threshold': max(0.08, base_parameters['migration_efficiency_threshold'] * 0.7),
                'learning_rate': min(0.2, base_parameters['learning_rate'] * 1.15),
                'compression_threshold': max(0.25, base_parameters['compression_threshold'] * 0.9)
            })

        elif direction == "conservative_focus":
            # 保守专注：低探索性，高稳定性
            mutation_strength = 0.8
            mutated.update({
                'cognitive_temperature': max(0.5, base_parameters['cognitive_temperature'] * mutation_strength),
                'exploration_ratio': max(0.2, base_parameters['exploration_ratio'] * 0.8),
                'compression_threshold': min(0.7, base_parameters['compression_threshold'] * 1.15),
                'forgetting_rate': max(0.001, base_parameters['forgetting_rate'] * 0.9),
                'migration_efficiency_threshold': min(0.25, base_parameters['migration_efficiency_threshold'] * 1.1)
            })

        elif direction == "balanced_adaptation":
            # 平衡适应：中等调整
            mutated.update({
                'cognitive_temperature': base_parameters['cognitive_temperature'] * random.uniform(0.9, 1.1),
                'exploration_ratio': base_parameters['exploration_ratio'] * random.uniform(0.9, 1.1),
                'learning_rate': base_parameters['learning_rate'] * random.uniform(0.95, 1.05),
                'compression_threshold': base_parameters['compression_threshold'] * random.uniform(0.95, 1.05)
            })

        elif direction == "energy_focused":
            # 能耗专注：优先降低能耗
            mutated.update({
                'learning_rate': min(0.18, base_parameters['learning_rate'] * 1.1),
                'forgetting_rate': max(0.001, base_parameters['forgetting_rate'] * 0.85),
                'compression_threshold': max(0.3, base_parameters['compression_threshold'] * 0.95),
                'cognitive_temperature': max(0.6, base_parameters['cognitive_temperature'] * 0.9),
                'exploration_ratio': max(0.25, base_parameters['exploration_ratio'] * 0.9)
            })

        elif direction == "migration_focused":
            # 迁移专注：优先增加迁移多样性
            mutated.update({
                'cognitive_temperature': min(1.8, base_parameters['cognitive_temperature'] * 1.2),
                'exploration_ratio': min(0.75, base_parameters['exploration_ratio'] * 1.15),
                'migration_efficiency_threshold': max(0.1, base_parameters['migration_efficiency_threshold'] * 0.85),
                'learning_rate': min(0.15, base_parameters['learning_rate'] * 1.05),
                'compression_threshold': max(0.35, base_parameters['compression_threshold'] * 0.95)
            })

        # 确保参数在合理范围内
        return self._clamp_parameters(mutated)

    def _clamp_parameters(self, parameters: Dict) -> Dict:
        """确保参数在合理范围内"""
        ranges = {
            'learning_rate': (0.05, 0.2),
            'forgetting_rate': (0.0005, 0.005),
            'compression_threshold': (0.25, 0.7),
            'migration_efficiency_threshold': (0.08, 0.3),
            'cognitive_temperature': (0.5, 2.0),
            'exploration_ratio': (0.2, 0.8)
        }

        for param, (min_val, max_val) in ranges.items():
            if param in parameters:
                parameters[param] = max(min_val, min(max_val, parameters[param]))

        return parameters

    def _calculate_branch_traits(self, direction: str) -> Dict[str, float]:
        """计算分支特性"""
        traits_map = {
            "aggressive_exploration": {'exploration_aggressiveness': 0.8, 'stability_preference': 0.2,
                                       'risk_tolerance': 0.8},
            "conservative_focus": {'exploration_aggressiveness': 0.2, 'stability_preference': 0.8,
                                   'risk_tolerance': 0.2},
            "balanced_adaptation": {'exploration_aggressiveness': 0.5, 'stability_preference': 0.5,
                                    'risk_tolerance': 0.5},
            "energy_focused": {'exploration_aggressiveness': 0.3, 'stability_preference': 0.7, 'risk_tolerance': 0.4},
            "migration_focused": {'exploration_aggressiveness': 0.7, 'stability_preference': 0.3, 'risk_tolerance': 0.6}
        }
        return traits_map.get(direction,
                              {'exploration_aggressiveness': 0.5, 'stability_preference': 0.5, 'risk_tolerance': 0.5})

    def _adapt_traits_to_learning_style(self, traits: Dict) -> Dict:
        """根据学习风格调整分支特性"""
        if not self.learning_profile:
            return traits

        exploration = self.learning_profile.get('exploration_tendency', 0.5)
        focus = self.learning_profile.get('focus_strength', 0.5)

        # 调整探索攻击性
        traits['exploration_aggressiveness'] = min(1.0,
                                                   traits['exploration_aggressiveness'] * (0.7 + 0.6 * exploration))
        traits['stability_preference'] = min(1.0, traits['stability_preference'] * (0.7 + 0.6 * (1 - exploration)))
        traits['risk_tolerance'] = min(1.0, traits['risk_tolerance'] * (0.6 + 0.8 * exploration))

        return traits