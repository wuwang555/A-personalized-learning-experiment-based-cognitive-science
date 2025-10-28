import pandas as pd
import numpy as np
import json
from typing import Dict, List
import os
from datetime import datetime

# 从 common_utils 导入公共函数
from utils.common_utils import (
    calculate_efficiency_score, get_mode_strengths, get_mode_config_suggestions,
    get_mode_applications, get_top_concepts, get_top_principles,
    generate_comparison_learning_summary, find_common_concepts,
    get_mode_learning_tips, get_mode_selection_guide
)
class ReportAdvisor:
    """报告生成器 - 负责各种分析报告的生成"""

    def generate_ai_report(self, results: Dict, learning_profile: Dict):
        """生成AI优化报告"""
        print(f"\n🎲 学习风格分析")
        print("=" * 60)

        styles = {
            'focus_strength': ('专注力', '容易分心', '高度专注'),
            'exploration_tendency': ('探索倾向', '保守学习', '冒险探索'),
            'memory_persistence': ('记忆持久性', '快速遗忘', '过目不忘'),
            'abstraction_ability': ('抽象能力', '具体思维', '抽象思维'),
            'cross_domain_facility': ('跨领域能力', '专业深入', '跨界整合')
        }

        for key, (name, low, high) in styles.items():
            value = learning_profile[key]
            level = "低" if value < 0.5 else "高"
            descriptor = low if value < 0.4 else high if value > 0.7 else "中等"
            print(f"  {name}: {value:.1%} ({level}) → {descriptor}")

        print(f"\n🤖 AI优化适应结果:")
        optimizations = results['optimization_log']
        if optimizations:
            final_params = results['final_parameters']
            print(f"  执行 {len(optimizations)} 次参数调优")
            print(f"  最终学习率: {final_params['learning_rate']:.3f}")
            print(f"  最终遗忘率: {final_params['forgetting_rate']:.4f}")
            print(f"  最终探索比例: {final_params['exploration_ratio']:.3f}")

    def generate_branch_report(self, results, trainer):
        """生成分支探索报告"""
        print("\n" + "=" * 60)
        print("🌳 分支探索分析报告")
        print("=" * 60)

        branch_optimizer = trainer.branch_optimizer
        print(f"总分支切换次数: {len(trainer.branch_switch_log)}")
        print(f"最终活跃分支: {branch_optimizer.active_branch_id}")
        print(f"能耗总改善: {results['improvement']:.1f}%")

        # 分支表现排名
        branch_performance = []
        for branch_id, branch in branch_optimizer.branches.items():
            if branch.performance_history:
                final_fitness = branch.calculate_fitness(branch_optimizer.iteration_count)
                performance_count = len(branch.performance_history)
                branch_performance.append((branch_id, final_fitness, branch.exploration_direction, performance_count))

        branch_performance.sort(key=lambda x: x[1], reverse=True)

        print(f"\n📊 分支表现排名:")
        for i, (branch_id, fitness, direction, count) in enumerate(branch_performance):
            status = "🏆 活跃" if branch_id == branch_optimizer.active_branch_id else "📊"
            print(f"  {status} {i + 1}. {branch_id} ({direction}):")
            print(f"       适应度 {fitness:.3f}, 性能记录 {count}条")

