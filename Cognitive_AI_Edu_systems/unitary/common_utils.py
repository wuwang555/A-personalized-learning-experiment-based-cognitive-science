import pandas as pd
from typing import Dict, List

def calculate_efficiency_score(improvement: float, compression_count: int, migration_diversity: int) -> float:
    """计算学习效率综合评分"""
    improvement_score = min(100, improvement * 3)
    compression_score = min(30, compression_count * 0.3)
    migration_score = min(20, migration_diversity * 2)
    return improvement_score + compression_score + migration_score

def get_mode_strengths(mode: str, results: dict) -> str:
    """获取模式优势描述"""
    strengths = {
        'basic': "稳定可靠，适合快速测试和基础学习",
        'ai': "个性化强，能根据学习风格自动调整参数",
        'branch': "探索性强，能发现多种学习策略",
        'hybrid': "平衡性好，结合AI优化和分支探索优势"
    }
    return strengths.get(mode, "未知模式")

def get_mode_config_suggestions(mode: str) -> str:
    """获取模式配置建议"""
    suggestions = {
        'basic': "建议迭代次数: 5000-10000，适合所有学习者",
        'ai': "建议迭代次数: 8000-15000，配合详细学习风格分析",
        'branch': "建议迭代次数: 10000-20000，需要较多计算资源",
        'hybrid': "建议迭代次数: 12000-18000，平衡效果和效率"
    }
    return suggestions.get(mode, "根据具体需求调整")

def get_mode_applications(mode: str) -> str:
    """获取模式适用场景"""
    applications = {
        'basic': "概念入门、快速验证、教学演示",
        'ai': "个性化学习、自适应调整、精准优化",
        'branch': "策略探索、创新学习、多路径尝试",
        'hybrid': "复杂概念、长期学习、综合提升"
    }
    return applications.get(mode, "通用场景")

def get_top_concepts(results: dict, top_n: int = 3) -> str:
    """获取排名靠前的概念"""
    if 'compression_ranking' in results and results['compression_ranking']:
        top_concepts = [concept for concept, *_ in results['compression_ranking'][:top_n]]
        return ", ".join(top_concepts)
    return "未检测到核心概念"

def get_top_principles(results: dict, top_n: int = 2) -> str:
    """获取排名靠前的原理"""
    if 'migration_ranking' in results and results['migration_ranking']:
        top_principles = [principle for principle, *_ in results['migration_ranking'][:top_n]]
        return ", ".join(top_principles)
    return "未检测到核心原理"

def generate_comparison_learning_summary(all_results: dict) -> List[Dict]:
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

def get_mode_learning_tips(mode: str) -> str:
    """获取模式特定的学习建议"""
    tips = {
        'basic': "适合系统性学习，按照概念排名顺序逐步深入",
        'ai': "利用个性化参数调整，关注AI优化的学习路径",
        'branch': "尝试不同的学习策略，找到最适合自己的方法",
        'hybrid': "结合深度学习和探索学习，平衡效果和效率"
    }
    return tips.get(mode, "按照系统推荐的学习路径进行")

def get_mode_selection_guide() -> str:
    """获取模式选择指南"""
    return """• 基础模式: 适合初学者，建立知识框架
• AI优化模式: 适合个性化学习，自动调整难度  
• 分支探索模式: 适合探索型学习者，发现多种路径
• 混合模式: 适合长期学习，平衡稳定性和探索性
"""