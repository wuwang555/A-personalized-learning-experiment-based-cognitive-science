import pandas as pd
import numpy as np
import json
from typing import Dict, List
import os
from datetime import datetime
from main import (calculate_efficiency_score,get_mode_strengths,get_mode_config_suggestions,
                  get_mode_applications,get_top_concepts,get_top_principles,generate_comparison_learning_summary,
                  find_common_concepts,get_mode_learning_tips,get_mode_selection_guide)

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

    def generate_comparison_report(self, all_results: dict, semantic_mode: str, save_results: bool = True):
        """生成模式对比分析报告 - 修复保存问题"""
        print("\n📊 训练模式对比分析报告")
        print("=" * 60)

        comparison_data = []

        for mode, results in all_results.items():
            # 提取关键指标
            improvement = results.get('improvement', 0)
            compression_count = len(results.get('compression_history', []))
            migration_count = len(results.get('migration_history', []))
            final_energy = results.get('final_energy', 0)

            # 计算迁移多样性
            migration_diversity = 0
            if 'migration_types' in results:
                migration_diversity = len(results['migration_types'])
            elif 'migration_history' in results:
                unique_migrations = set()
                for migration in results['migration_history']:
                    key = (migration.get('principle_node', ''),
                           migration.get('from_node', ''),
                           migration.get('to_node', ''))
                    unique_migrations.add(key)
                migration_diversity = len(unique_migrations)

            comparison_data.append({
                '训练模式': mode.upper(),
                '能耗改善(%)': round(improvement, 1),
                '压缩事件数': compression_count,
                '迁移事件数': migration_count,
                '迁移类型数': migration_diversity,
                '最终能耗': round(final_energy, 3),
                '学习效率评分': calculate_efficiency_score(improvement, compression_count, migration_diversity)
            })

        # 显示对比表格
        df_comparison = pd.DataFrame(comparison_data)
        print("\n模式对比结果:")
        print(df_comparison.to_string(index=False))

        # 找出最佳模式
        best_mode = max(comparison_data, key=lambda x: x['学习效率评分'])
        print(f"\n🏆 最佳表现模式: {best_mode['训练模式']}")
        print(f"   学习效率评分: {best_mode['学习效率评分']:.1f}")
        print(f"   能耗改善: {best_mode['能耗改善(%)']:.1f}%")
        print(f"   迁移多样性: {best_mode['迁移类型数']}种")

        # 保存对比报告
        if save_results:
            try:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"cognitive_results/{semantic_mode}_comparison_{timestamp}.xlsx"

                with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                    df_comparison.to_excel(writer, sheet_name='模式对比', index=False)

                    # 添加详细分析
                    detailed_analysis = []
                    for mode, results in all_results.items():
                        detailed_analysis.append({
                            '模式': mode.upper(),
                            '语义模式': semantic_mode,
                            '关键优势': get_mode_strengths(mode, results),
                            '适用场景': get_mode_applications(mode),
                            '配置建议': get_mode_config_suggestions(mode),
                            '最佳概念': get_top_concepts(results, 3),
                            '核心原理': get_top_principles(results, 2)
                        })

                    pd.DataFrame(detailed_analysis).to_excel(writer, sheet_name='模式分析', index=False)

                    # 添加学习建议总结
                    learning_summary = generate_comparison_learning_summary(all_results)
                    if learning_summary:
                        pd.DataFrame(learning_summary).to_excel(writer, sheet_name='学习建议总结', index=False)

                print(f"📁 对比报告已保存: {filename}")

            except Exception as e:
                print(f"⚠️ 保存对比报告时出错: {e}")

        return df_comparison

    def generate_comparison_learning_summary(self, all_results: dict) -> List[Dict]:
        """生成对比学习建议总结"""
        summary = []

        # 分析各模式的共同优势
        common_concepts = find_common_concepts(all_results)
        if common_concepts:
            summary.append({
                '建议类型': '共同核心概念',
                '内容': f"所有模式都识别出这些核心概念: {', '.join(common_concepts)}",
                '学习建议': '建议优先学习这些概念，它们是知识体系的基础'
            })

        # 找出最佳模式的学习建议
        best_mode = None
        best_score = -1
        for mode, results in all_results.items():
            efficiency_score = calculate_efficiency_score(
                results.get('improvement', 0),
                len(results.get('compression_history', [])),
                len(results.get('migration_history', []))
            )
            if efficiency_score > best_score:
                best_score = efficiency_score
                best_mode = mode

        if best_mode:
            summary.append({
                '建议类型': '最佳学习模式',
                '内容': f"推荐使用 {best_mode.upper()} 模式进行学习",
                '学习建议': get_mode_learning_tips(best_mode)
            })

        # 提供个性化选择建议
        summary.append({
            '建议类型': '模式选择指南',
            '内容': "根据学习目标选择适合的模式",
            '学习建议': get_mode_selection_guide()
        })

        return summary