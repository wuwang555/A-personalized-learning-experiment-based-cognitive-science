from trainers.branch_enhanced_trainer import BranchEnhancedCognitiveTrainer
import random
import matplotlib.pyplot as plt
import numpy as np

def main_branch_exploration(iterations=12000):
    """运行分支探索实验"""
    # 学习风格档案
    learning_profile = {
        'focus_strength': random.uniform(0.3, 0.9),
        'exploration_tendency': random.uniform(0.3, 0.9),
        'memory_persistence': random.uniform(0.3, 0.9),
        'abstraction_ability': random.uniform(0.3, 0.9),
        'cross_domain_facility': random.uniform(0.3, 0.9)
    }

    # 增强概念集
    enhanced_concepts = [
        "微积分", "几何学", "概率论", "线性代数", "离散数学", "统计学",
        "算法", "数据结构", "递归", "迭代", "分治策略", "动态规划",
        "机器学习", "神经网络", "深度学习", "梯度下降", "注意力机制", "强化学习",
        "牛顿定律", "能量守恒", "动量守恒", "相对论",
        "工作记忆", "长期记忆", "元认知", "知识迁移", "建构主义",
        "优化", "抽象", "系统思维"
    ]

    print("🌳 启动分支探索认知训练系统")
    print(f"学习风格: {learning_profile}")

    # 运行分支探索训练
    branch_trainer = BranchEnhancedCognitiveTrainer(learning_profile)
    results = branch_trainer.train_with_branch_exploration(
        enhanced_concepts,
        iterations=iterations
    )

    # 生成分支分析报告
    generate_branch_analysis_report(results, branch_trainer)

    # 可视化分支探索过程
    visualize_branch_exploration(branch_trainer)

    return results, branch_trainer


def generate_branch_analysis_report(results, trainer):
    """生成分支分析报告"""
    print("\n" + "=" * 60)
    print("🌳 分支探索分析报告")
    print("=" * 60)

    branch_optimizer = trainer.branch_optimizer
    print(f"总分支切换次数: {len(trainer.branch_switch_log)}")
    print(f"最终活跃分支: {branch_optimizer.active_branch_id}")
    print(f"能耗总改善: {results['improvement']:.1f}%")

    # 分析各分支表现
    print("\n📊 分支表现排名:")
    branch_performance = []
    for branch_id, branch in branch_optimizer.branches.items():
        if branch.performance_history:
            final_fitness = branch.calculate_fitness(branch_optimizer.iteration_count)
            performance_count = len(branch.performance_history)
            branch_performance.append((branch_id, final_fitness, branch.exploration_direction, performance_count))

    branch_performance.sort(key=lambda x: x[1], reverse=True)

    for i, (branch_id, fitness, direction, count) in enumerate(branch_performance):
        status = "🏆 活跃" if branch_id == branch_optimizer.active_branch_id else "📊"
        print(f"  {status} {i + 1}. {branch_id} ({direction}):")
        print(f"       适应度 {fitness:.3f}, 性能记录 {count}条")

    # 分析切换模式
    if trainer.branch_switch_log:
        print(f"\n🔄 分支切换分析:")
        switches_by_reason = {}
        switch_timeline = []

        for switch in trainer.branch_switch_log:
            reason = switch['reason']
            switches_by_reason[reason] = switches_by_reason.get(reason, 0) + 1
            switch_timeline.append((switch['iteration'], switch['to_branch']))

        for reason, count in switches_by_reason.items():
            print(f"  {reason}: {count}次")

        # 分析切换趋势
        if len(switch_timeline) > 1:
            early_switches = len([s for s in switch_timeline if s[0] < 4000])
            late_switches = len([s for s in switch_timeline if s[0] >= 4000])
            print(f"  早期切换(<4000): {early_switches}次, 后期切换: {late_switches}次")

    # 分支谱系分析
    print(f"\n🌿 分支谱系分析:")
    root_children = branch_optimizer.branch_lineage.get("root", {}).get("children", [])
    print(f"  根分支衍生: {len(root_children)}个子分支")

    total_children = 0
    for branch_id, lineage in branch_optimizer.branch_lineage.items():
        if lineage["children"]:
            total_children += len(lineage["children"])
            print(f"  {branch_id}: {len(lineage['children'])}个子分支")

    print(f"  总分支衍生: {total_children}次")


def visualize_branch_exploration(trainer):
    """可视化分支探索过程"""
    try:
        plt.figure(figsize=(12, 8))

        # 1. 能量收敛曲线
        plt.subplot(2, 2, 1)
        plt.plot(trainer.energy_history, 'b-', alpha=0.7, linewidth=1)

        # 标记分支切换点
        for switch in trainer.branch_switch_log:
            plt.axvline(x=switch['iteration'], color='red', alpha=0.3, linestyle='--')

        plt.xlabel('迭代次数')
        plt.ylabel('平均认知能耗')
        plt.title('分支探索能耗收敛')
        plt.grid(True, alpha=0.3)

        # 2. 分支适应度演化
        plt.subplot(2, 2, 2)
        branch_optimizer = trainer.branch_optimizer
        colors = plt.cm.Set3(np.linspace(0, 1, len(branch_optimizer.branches)))

        for i, (branch_id, branch) in enumerate(branch_optimizer.branches.items()):
            if branch.performance_history:
                iterations = [p['iteration'] for p in branch.performance_history]
                fitness_values = [branch.calculate_fitness(iter) for iter in iterations]
                plt.plot(iterations, fitness_values,
                         label=f"{branch_id[:8]}", color=colors[i], alpha=0.7)

        plt.xlabel('迭代次数')
        plt.ylabel('分支适应度')
        plt.title('分支适应度演化')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)

        # 3. 迁移多样性
        plt.subplot(2, 2, 3)
        migration_diversity = []
        iterations = []

        for i in range(0, len(trainer.migration_history), 100):  # 每100次采样
            if i < len(trainer.migration_history):
                unique_migrations = len(set(
                    (m['principle_node'], m['from_node'], m['to_node'])
                    for m in trainer.migration_history[:i + 1]
                ))
                migration_diversity.append(unique_migrations)
                iterations.append(i)

        plt.plot(iterations, migration_diversity, 'g-', alpha=0.7)
        plt.xlabel('迭代次数')
        plt.ylabel('迁移类型数量')
        plt.title('迁移多样性增长')
        plt.grid(True, alpha=0.3)

        # 4. 分支活跃时间
        plt.subplot(2, 2, 4)
        branch_activity = {}

        for branch_id in branch_optimizer.branches:
            branch_events = [e for e in trainer.compression_history
                             if e.get('active_branch') == branch_id]
            if branch_events:
                first_active = min(e['iteration'] for e in branch_events)
                last_active = max(e['iteration'] for e in branch_events)
                branch_activity[branch_id] = (first_active, last_active)

        for i, (branch_id, (start, end)) in enumerate(branch_activity.items()):
            plt.plot([start, end], [i, i], 'o-', linewidth=3,
                     label=f"{branch_id[:8]}", alpha=0.7)

        plt.xlabel('迭代次数')
        plt.ylabel('分支')
        plt.title('分支活跃时间线')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    except Exception as e:
        print(f"可视化生成失败: {e}")


if __name__ == "__main__":
    results, trainer = main_branch_exploration()