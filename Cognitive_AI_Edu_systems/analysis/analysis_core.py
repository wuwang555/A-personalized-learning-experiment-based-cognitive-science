"""
统一的分析核心模块
整合 common_utils.py 和 main.py 中的分析函数
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple
from datetime import datetime


class AnalysisCore:
    """统一的分析核心，整合所有分析功能"""

    @staticmethod
    def calculate_efficiency_score(improvement: float, compression_count: int, migration_diversity: int) -> float:
        """计算学习效率综合评分"""
        improvement_score = min(100, improvement * 3)
        compression_score = min(30, compression_count * 0.3)
        migration_score = min(20, migration_diversity * 2)
        return improvement_score + compression_score + migration_score

    @staticmethod
    def get_mode_strengths(mode: str, results: dict) -> str:
        """获取模式优势描述"""
        strengths = {
            'basic': "稳定可靠，适合快速测试和基础学习",
            'ai': "个性化强，能根据学习风格自动调整参数",
            'branch': "探索性强，能发现多种学习策略",
            'hybrid': "平衡性好，结合AI优化和分支探索优势"
        }
        return strengths.get(mode, "未知模式")

    @staticmethod
    def get_mode_config_suggestions(mode: str) -> str:
        """获取模式配置建议"""
        suggestions = {
            'basic': "建议迭代次数: 5000-10000，适合所有学习者",
            'ai': "建议迭代次数: 8000-15000，配合详细学习风格分析",
            'branch': "建议迭代次数: 10000-20000，需要较多计算资源",
            'hybrid': "建议迭代次数: 12000-18000，平衡效果和效率"
        }
        return suggestions.get(mode, "根据具体需求调整")

    @staticmethod
    def get_mode_applications(mode: str) -> str:
        """获取模式适用场景"""
        applications = {
            'basic': "概念入门、快速验证、教学演示",
            'ai': "个性化学习、自适应调整、精准优化",
            'branch': "策略探索、创新学习、多路径尝试",
            'hybrid': "复杂概念、长期学习、综合提升"
        }
        return applications.get(mode, "通用场景")

    @staticmethod
    def get_top_concepts(results: dict, top_n: int = 3) -> str:
        """获取排名靠前的概念"""
        if 'compression_ranking' in results and results['compression_ranking']:
            top_concepts = [concept for concept, *_ in results['compression_ranking'][:top_n]]
            return ", ".join(top_concepts)
        return "未检测到核心概念"

    @staticmethod
    def get_top_principles(results: dict, top_n: int = 2) -> str:
        """获取排名靠前的原理"""
        if 'migration_ranking' in results and results['migration_ranking']:
            top_principles = [principle for principle, *_ in results['migration_ranking'][:top_n]]
            return ", ".join(top_principles)
        return "未检测到核心原理"

    @staticmethod
    def generate_comparison_learning_summary(all_results: dict) -> List[Dict]:
        """生成对比学习建议总结"""
        summary = []

        # 分析各模式的共同优势
        common_concepts = AnalysisCore.find_common_concepts(all_results)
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
            efficiency_score = AnalysisCore.calculate_efficiency_score(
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
                '学习建议': AnalysisCore.get_mode_learning_tips(best_mode)
            })

        # 提供个性化选择建议
        summary.append({
            '建议类型': '模式选择指南',
            '内容': "根据学习目标选择适合的模式",
            '学习建议': AnalysisCore.get_mode_selection_guide()
        })

        return summary

    @staticmethod
    def find_common_concepts(all_results: dict, min_appearance: int = 2) -> List[str]:
        """找出在多个模式中都出现的核心概念"""
        concept_appearance = {}

        for mode, results in all_results.items():
            if 'compression_ranking' in results and results['compression_ranking']:
                # 取前5个概念
                top_concepts = [concept for concept, *_ in results['compression_ranking'][:5]]
                for concept in top_concepts:
                    concept_appearance[concept] = concept_appearance.get(concept, 0) + 1

        # 返回出现次数达到阈值的概念
        return [concept for concept, count in concept_appearance.items() if count >= min_appearance]

    @staticmethod
    def get_mode_learning_tips(mode: str) -> str:
        """获取模式特定的学习建议"""
        tips = {
            'basic': "适合系统性学习，按照概念排名顺序逐步深入",
            'ai': "利用个性化参数调整，关注AI优化的学习路径",
            'branch': "尝试不同的学习策略，找到最适合自己的方法",
            'hybrid': "结合深度学习和探索学习，平衡效果和效率"
        }
        return tips.get(mode, "按照系统推荐的学习路径进行")

    @staticmethod
    def get_mode_selection_guide() -> str:
        """获取模式选择指南"""
        return """• 基础模式: 适合初学者，建立知识框架
• AI优化模式: 适合个性化学习，自动调整难度  
• 分支探索模式: 适合探索型学习者，发现多种路径
• 混合模式: 适合长期学习，平衡稳定性和探索性
"""

    @staticmethod
    def analyze_compression_stability(all_results: dict) -> float:
        """分析概念压缩的稳定性"""
        top_concepts_sets = []

        for mode, results in all_results.items():
            if 'compression_ranking' in results and results['compression_ranking']:
                top_concepts = set(concept for concept, *_ in results['compression_ranking'][:3])
                top_concepts_sets.append(top_concepts)

        if len(top_concepts_sets) < 2:
            return 0.0

        # 计算概念集合的重合度
        total_similarity = 0
        count = 0

        for i in range(len(top_concepts_sets)):
            for j in range(i + 1, len(top_concepts_sets)):
                intersection = len(top_concepts_sets[i] & top_concepts_sets[j])
                union = len(top_concepts_sets[i] | top_concepts_sets[j])
                if union > 0:
                    similarity = intersection / union * 100
                    total_similarity += similarity
                    count += 1

        return total_similarity / count if count > 0 else 0.0

    @staticmethod
    def extract_mode_detailed_data(mode: str, results: dict) -> List[Dict]:
        """提取模式的详细数据"""
        detailed_data = []

        # 基础指标
        detailed_data.append({
            '指标类型': '基础指标',
            '指标名称': '能耗改善',
            '数值': f"{results.get('improvement', 0):.1f}%",
            '说明': '认知效率提升程度'
        })

        detailed_data.append({
            '指标类型': '基础指标',
            '指标名称': '压缩事件数',
            '数值': len(results.get('compression_history', [])),
            '说明': '概念整合的次数'
        })

        detailed_data.append({
            '指标类型': '基础指标',
            '指标名称': '迁移事件数',
            '数值': len(results.get('migration_history', [])),
            '说明': '原理应用的次数'
        })

        # 模式特定指标
        if mode == 'ai' and 'optimization_log' in results:
            detailed_data.append({
                '指标类型': 'AI特有指标',
                '指标名称': '参数优化次数',
                '数值': len(results['optimization_log']),
                '说明': 'AI调整学习参数的次数'
            })

        elif mode == 'branch' and 'branch_data' in results:
            branch_data = results['branch_data']
            detailed_data.append({
                '指标类型': '分支特有指标',
                '指标名称': '分支数量',
                '数值': len(branch_data.get('branches', {})),
                '说明': '探索的不同策略数量'
            })

            detailed_data.append({
                '指标类型': '分支特有指标',
                '指标名称': '分支切换次数',
                '数值': len(branch_data.get('switch_log', [])),
                '说明': '策略调整的次数'
            })

        elif mode == 'hybrid' and 'hybrid_data' in results:
            hybrid_data = results['hybrid_data']
            detailed_data.append({
                '指标类型': '混合特有指标',
                '指标名称': '模式切换次数',
                '数值': len(hybrid_data.get('mode_switch_log', [])),
                '说明': 'AI和分支模式切换次数'
            })

        return detailed_data


    @staticmethod
    def generate_comparison_report(all_results: dict, semantic_mode: str, save_results: bool = True):
        print("\n📊 训练模式对比分析报告")
        print("=" * 60)

        # 调试：检查输入数据
        print(f"🔍 调试信息: all_results 包含 {len(all_results)} 个模式")
        for mode, result in all_results.items():
            print(f"  - {mode}: {type(result)}")
            if hasattr(result, 'to_dict'):
                print(f"    有 to_dict 方法")
            else:
                print(f"    无 to_dict 方法，直接使用字典")

        comparison_data = []

        for mode, result in all_results.items():
            try:
                print(f"\n🔍 处理模式: {mode}")

                # 从TrainingResult对象中提取数据
                if hasattr(result, 'to_dict'):
                    result_data = result.to_dict()
                    print(f"  ✅ 使用 to_dict() 转换")
                else:
                    result_data = result
                    print(f"  ✅ 直接使用字典")

                # 调试：检查关键字段
                print(f"  📋 数据字段: {list(result_data.keys())}")

                improvement = result_data.get('improvement', 0)
                compression_count = len(result_data.get('compression_history', []))
                migration_count = len(result_data.get('migration_history', []))

                print(f"  📊 基础指标 - 改善: {improvement}, 压缩: {compression_count}, 迁移: {migration_count}")

                # 修复能耗数据提取
                energy_history = result_data.get('energy_history', [])
                print(f"  🔋 能耗历史长度: {len(energy_history)}")

                if energy_history and len(energy_history) > 0:
                    final_energy = energy_history[-1]
                    print(f"  ✅ 最终能耗: {final_energy}")
                else:
                    # 如果没有能耗历史，基于改善率估算
                    initial_energy = 1.405
                    final_energy = initial_energy * (1 - improvement / 100)
                    print(f"  ⚠️  估算能耗: {final_energy} (基于改善率 {improvement}%)")

                # 计算迁移多样性
                migration_diversity = 0
                migration_history = result_data.get('migration_history', [])
                if migration_history:
                    unique_migrations = set()
                    for migration in migration_history:
                        if isinstance(migration, dict):
                            key = (migration.get('principle_node', ''),
                                   migration.get('from_node', ''),
                                   migration.get('to_node', ''))
                            unique_migrations.add(key)
                        else:
                            # 处理非字典格式的迁移记录
                            unique_migrations.add(str(migration))
                    migration_diversity = len(unique_migrations)
                    print(f"  🔄 迁移多样性: {migration_diversity}")

                # 构建数据行
                row_data = {
                    '训练模式': mode.upper(),
                    '能耗改善(%)': round(improvement, 1),
                    '压缩事件数': compression_count,
                    '迁移事件数': migration_count,
                    '迁移类型数': migration_diversity,
                    '最终能耗': round(final_energy, 3),
                    '学习效率评分': AnalysisCore.calculate_efficiency_score(improvement, compression_count,
                                                                            migration_diversity)
                }

                print(f"  ✅ 添加行数据: {row_data}")
                comparison_data.append(row_data)

            except Exception as e:
                print(f"  ❌ 处理模式 {mode} 时出错: {e}")
                import traceback
                traceback.print_exc()
                continue

        # 显示对比表格
        print(f"\n📋 最终comparison_data: {comparison_data}")

        if comparison_data:
            df_comparison = pd.DataFrame(comparison_data)
            print("\n模式对比结果:")
            print(df_comparison.to_string(index=False))

            # 找出最佳模式
            if len(comparison_data) > 0:
                best_mode = max(comparison_data, key=lambda x: x['学习效率评分'])
                print(f"\n🏆 最佳表现模式: {best_mode['训练模式']}")
                print(f"   学习效率评分: {best_mode['学习效率评分']:.1f}")
                print(f"   能耗改善: {best_mode['能耗改善(%)']:.1f}%")
                print(f"   迁移多样性: {best_mode['迁移类型数']}种")
        else:
            print("❌ 没有数据可生成对比报告")
            df_comparison = pd.DataFrame()

        return df_comparison
