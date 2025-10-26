from trainers.AI_enhanced_trainer import AIEnhancedCognitiveTrainer
from typing import  Dict,List
import random
def main(iterations=8000):
    # 定义学习风格档案（可来自问卷）
    learning_profile = {
        'focus_strength': random.uniform(0.3,0.9),  # 高专注力
        'exploration_tendency': random.uniform(0.3,0.9),  # 中等探索倾向
        'memory_persistence': random.uniform(0.3,0.9), # 优秀记忆力
        'abstraction_ability': random.uniform(0.3,0.9),  # 良好抽象能力
        'cross_domain_facility': random.uniform(0.3,0.9)  # 中等跨领域能力
    }

    # 教育概念集
    education_concepts = [
        "算法", "数据结构", "递归", "优化", "抽象",
        "微积分", "几何学", "概率论",
        "机器学习", "神经网络", "深度学习",
        "工作记忆", "长期记忆", "元认知", "知识迁移"
    ]
    education_concepts=get_enhanced_concept_set()
    # 启动AI优化训练
    ai_trainer = AIEnhancedCognitiveTrainer(learning_profile)
    results = ai_trainer.train_with_ai_optimization(education_concepts, iterations=iterations)

    # 生成个性化学习报告
    generate_personalized_report(results, learning_profile)


# 在 main_ai.py 中修改 generate_personalized_report 函数
def generate_personalized_report(results: Dict, learning_profile: Dict):
    """增强的个性化学习报告"""
    print(f"\n🎲 随机学习风格分析 (本次模拟)")
    print("=" * 60)

    # 学习风格雷达图描述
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

    # AI优化总结
    print(f"\n🤖 AI优化适应结果:")
    optimizations = results['optimization_log']
    if optimizations:
        final_params = results['final_parameters']
        print(f"  执行 {len(optimizations)} 次参数调优")
        print(f"  最终学习率: {final_params['learning_rate']:.3f} (适应你的专注力)")
        print(f"  最终遗忘率: {final_params['forgetting_rate']:.4f} (适应你的记忆力)")
        print(f"  最终探索比例: {final_params['exploration_ratio']:.3f} (平衡探索与专注)")

    # 动态学习建议
    print(f"\n💡 个性化学习策略:")
    suggestions = generate_dynamic_suggestions(learning_profile, results)
    for suggestion in suggestions:
        print(f"  • {suggestion}")


def generate_dynamic_suggestions(profile: Dict, results: Dict) -> List[str]:
    """基于随机学习风格和优化结果的动态建议"""
    suggestions = []

    focus = profile['focus_strength']
    exploration = profile['exploration_tendency']
    memory = profile['memory_persistence']
    abstraction = profile['abstraction_ability']
    cross_domain = profile['cross_domain_facility']

    # 基于学习风格的建议
    if focus > 0.7:
        suggestions.append("利用你的高度专注力进行深度学习")
    elif focus < 0.5:
        suggestions.append("采用番茄工作法提升专注效率")

    if exploration < 0.4:
        suggestions.append("刻意练习跨领域思考，提升探索能力")
    elif exploration > 0.7:
        suggestions.append("将探索发现系统化整理，避免知识碎片化")

    if memory > 0.8:
        suggestions.append("发挥优秀记忆力优势，建立知识体系")

    if abstraction < 0.5:
        suggestions.append("从具体案例入手，逐步培养抽象思维")

    if cross_domain < 0.4:
        suggestions.append("尝试将不同学科知识连接，培养迁移能力")

    # 基于优化结果的建议
    final_params = results.get('final_parameters', {})
    if final_params.get('exploration_ratio', 0) < 0.3:
        suggestions.append("AI检测到探索不足，建议增加学习多样性")

    if final_params.get('learning_rate', 0) > 0.15:
        suggestions.append("当前适合快速学习模式，保持学习节奏")

    return suggestions[:5]  # 返回最重要的5条建议


def get_enhanced_concept_set() -> List[str]:
    """获取增强版教育概念集"""
    return [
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
        "优化", "抽象", "系统思维"
    ]

if __name__ == "__main__":
    main(10000)