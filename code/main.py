import argparse
import random
from typing import Dict, List

# 直接导入，避免通过 __init__.py
from core.data_loader import CognitiveGraphDataset
from trainers.train import CognitiveTrainer, main as train_main
from trainers.AI_enhanced_trainer import AIEnhancedCognitiveTrainer
from trainers.branch_enhanced_trainer import BranchEnhancedCognitiveTrainer
from trainers.hybrid_trainer import HybridCognitiveTrainer
from utils.data_saver import CognitiveDataSaver

# 直接从配置子模块导入
from config.concept_definitions import CORE_CONCEPT_DEFINITIONS, CONCEPT_DOMAINS
from config.semantic_config import SEMANTIC_CONFIG

def get_semantic_mode_choice() -> str:
    """获取语义模式选择"""
    print("\n请选择语义模式:")
    print("1. 英文语义 (基于英文元结构)")
    print("2. 中文语义 (基于中文元概念和文化语义)")
    print("3. 混合模式 (中英文结合)")
    print("4. 自适应模式 (根据概念特性自动选择,伪，实际上为固定)")

    mode_choice = input("请输入选择 (1-4, 默认2): ").strip()
    mode_map = {'1': 'english', '2': 'chinese', '3': 'hybrid', '4': 'adaptive'}
    return mode_map.get(mode_choice, 'chinese')


def get_concept_set(concept_type: str = 'enhanced') -> List[str]:
    """获取概念集"""
    basic_concepts = [
        "算法", "数据结构", "递归", "优化", "抽象",
        "微积分", "几何学", "概率论", "机器学习", "神经网络"
    ]

    enhanced_concepts = [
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
        "优化", "抽象", "系统思维","变换","建模","对称","归纳"

        "行为经济学","数学分析","组合数学","时间复杂度","空间复杂度",
    ]

    full_concepts = enhanced_concepts + [
        # 扩展概念
        "算术", "代数", "时间复杂度", "空间复杂度",
        "监督学习", "无监督学习", "过拟合", "正则化",
        "电磁感应", "量子力学", "认知负荷", "注意力"
    ]

    concept_sets = {
        'small': basic_concepts[:8],  # 小规模测试
        'basic': basic_concepts,
        'enhanced': enhanced_concepts,
        'full': full_concepts
    }

    return concept_sets.get(concept_type, enhanced_concepts)


def generate_random_learning_profile() -> Dict:
    """生成随机学习风格档案"""
    # return {
    #     'focus_strength': random.uniform(0.3, 0.9),
    #     'exploration_tendency': random.uniform(0.3, 0.9),
    #     'memory_persistence': random.uniform(0.3, 0.9),
    #     'abstraction_ability': random.uniform(0.3, 0.9),
    #     'cross_domain_facility': random.uniform(0.3, 0.9)
    # }
    # 测试
    return {
        'focus_strength': 0.99,
        'exploration_tendency': 0.99,
        'memory_persistence': 0.99,
        'abstraction_ability': 0.99,
        'cross_domain_facility': 0.99
    }

def run_basic_training(concepts: List[str], semantic_mode: str = 'chinese', iterations: int = 10000,
                       save_results: bool = False):
    """运行基础训练模式"""
    print(f"🚀 启动基础认知训练 - 语义模式: {semantic_mode}...")

    # 设置语义模式
    trainer = CognitiveTrainer()
    trainer.dataset.set_semantic_mode(semantic_mode)

    trained_graph, improvement, migration_types = trainer.train(concepts, iterations=iterations)
    trainer.visualize_training(migration_types)

    # 深度分析
    print("\n" + "=" * 50)
    print("开始深度分析训练结果...")
    print("=" * 50)

    from trainers.train import analyze_compression_centers_optimized, analyze_migration_patterns_statistical, \
        generate_enhanced_learning_paths_optimized

    compression_ranking = analyze_compression_centers_optimized(trainer, trained_graph)
    migration_ranking = analyze_migration_patterns_statistical(trainer, migration_types)

    # 如果是中文模式，添加中文语义分析
    if semantic_mode == 'chinese':
        analyze_chinese_semantic_patterns(trainer, trained_graph, concepts)

    generate_enhanced_learning_paths_optimized(trained_graph, compression_ranking, migration_ranking)

    if save_results:
        saver = CognitiveDataSaver()
        saver.save_comprehensive_results(
            trainer, trained_graph, concepts,
            compression_ranking, migration_ranking
        )

    return {
        'graph': trained_graph,
        'improvement': improvement,
        'compression_ranking': compression_ranking,
        'migration_ranking': migration_ranking
    }


def run_ai_training(concepts: List[str], learning_profile: Dict, semantic_mode: str = 'chinese',
                    iterations: int = 10000):
    """运行AI优化训练模式"""
    print(f"🚀 启动AI优化认知训练 - 语义模式: {semantic_mode}...")
    print(f"学习风格档案: {learning_profile}")

    ai_trainer = AIEnhancedCognitiveTrainer(learning_profile)
    # 设置语义模式
    ai_trainer.dataset.set_semantic_mode(semantic_mode)

    results = ai_trainer.train_with_ai_optimization(concepts, iterations=iterations)

    # 生成个性化报告
    generate_ai_report(results, learning_profile)

    return results


def run_branch_training(concepts: List[str], learning_profile: Dict, semantic_mode: str = 'chinese',
                        iterations: int = 12000):
    """运行分支探索训练模式"""
    print(f"🌳 启动分支探索认知训练 - 语义模式: {semantic_mode}...")
    print(f"学习风格档案: {learning_profile}")

    branch_trainer = BranchEnhancedCognitiveTrainer(learning_profile)
    # 设置语义模式
    branch_trainer.dataset.set_semantic_mode(semantic_mode)

    results = branch_trainer.train_with_branch_exploration(concepts, iterations=iterations)

    # 生成分支分析报告
    generate_branch_report(results, branch_trainer)

    return results


def run_hybrid_training(concepts: List[str], learning_profile: Dict, semantic_mode: str = 'chinese',
                        iterations: int = 15000):
    """运行混合训练模式"""
    print(f"🔄 启动AI-分支混合训练 - 语义模式: {semantic_mode}...")
    print(f"学习风格档案: {learning_profile}")

    hybrid_trainer = HybridCognitiveTrainer(learning_profile)
    # 设置语义模式
    hybrid_trainer.dataset.set_semantic_mode(semantic_mode)

    results = hybrid_trainer.train_hybrid(concepts, iterations=iterations)

    return results


def analyze_chinese_semantic_patterns(trainer, graph, concepts):
    """分析中文语义模式"""
    print("\n=== 中文语义模式分析 ===")

    # 获取概念数据
    concept_data = trainer.dataset.load_concepts(concepts)

    semantic_analysis = {}
    for concept, data in concept_data.items():
        if 'meta_features' in data:
            features = data['meta_features']
            semantic_analysis[concept] = {
                '抽象层次': features.get('abstraction_level', 0),
                '语义关系密度': features.get('relation_density', 0),
                '认知匹配度': features.get('cognitive_match', 0),
                '教育相关性': features.get('education_relevance', 0)
            }

    # 按抽象层次排序
    if semantic_analysis:
        sorted_by_abstraction = sorted(
            semantic_analysis.items(),
            key=lambda x: x[1]['抽象层次'],
            reverse=True
        )

        print("\n🎯 概念抽象层次排名:")
        for concept, features in sorted_by_abstraction[:10]:
            abstraction = features['抽象层次']
            level_desc = "高度抽象" if abstraction > 0.7 else "中等抽象" if abstraction > 0.4 else "具体概念"
            print(f"  {concept:12s}: {abstraction:.3f} ({level_desc})")

        # 分析语义关系模式
        high_relation_concepts = [
            concept for concept, features in semantic_analysis.items()
            if features.get('语义关系密度', 0) > 0.3
        ]

        if high_relation_concepts:
            print(f"\n🔗 高语义关系密度概念: {', '.join(high_relation_concepts[:5])}")

    return semantic_analysis

def generate_ai_report(results: Dict, learning_profile: Dict):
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


def generate_branch_report(results, trainer):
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


def interactive_mode():
    """交互式模式 - 在PyCharm中直接运行"""
    print("🧠 认知教育系统 - 交互式模式")
    print("=" * 50)

    # 语义模式选择
    semantic_mode = get_semantic_mode_choice()

    # 模式选择
    print("\n请选择训练模式:")
    print("1. 基础模式 (快速测试)")
    print("2. AI优化模式 (个性化学习)")
    print("3. 分支探索模式 (多策略优化)")
    print("4. AI-分支混合模式 (解决局部最优)")
    print("5. 完整测试 (所有模式)")

    mode_map = {'1': 'basic', '2': 'ai', '3': 'branch', '4': 'hybrid', '5': 'all'}
    mode_choice = input("请输入选择 (1-5, 默认1): ").strip()
    mode = mode_map.get(mode_choice, 'basic')

    # 概念集选择
    print("\n请选择概念集规模:")
    print("1. 小规模 (8个概念, 快速测试)")
    print("2. 基础规模 (10个概念)")
    print("3. 增强规模 (30个概念, 推荐)")
    print("4. 完整规模 (40+个概念)")

    concept_choice = input("请输入选择 (1-4, 默认3): ").strip()
    concept_map = {'1': 'small', '2': 'basic', '3': 'enhanced', '4': 'full'}
    concept_type = concept_map.get(concept_choice, 'enhanced')

    # 迭代次数
    print("\n请选择迭代次数:")
    print("1. 快速测试 (3000次迭代)")
    print("2. 标准训练 (10000次迭代)")
    print("3. 深度训练 (20000次迭代)")
    print("4. 自定义迭代次数")

    iter_choice = input("请输入选择 (1-4, 默认2): ").strip()
    if iter_choice == '1':
        iterations = 3000
    elif iter_choice == '2':
        iterations = 10000
    elif iter_choice == '3':
        iterations = 20000
    elif iter_choice == '4':
        try:
            iterations = int(input("请输入自定义迭代次数: "))
        except:
            iterations = 10000
            print("输入无效，使用默认10000次迭代")
    else:
        iterations = 10000

    # 是否保存结果
    save_choice = input("\n是否保存详细结果到文件? (y/n, 默认n): ").strip().lower()
    save_results = save_choice in ['y', 'yes', '是']

    # 显示配置摘要
    concepts = get_concept_set(concept_type)
    print(f"\n📋 训练配置摘要:")
    print(f"  语义模式: {semantic_mode}")
    print(f"  训练模式: {mode}")
    print(f"  概念集: {concept_type} ({len(concepts)}个概念)")
    print(f"  迭代次数: {iterations}")
    print(f"  保存结果: {'是' if save_results else '否'}")
    print("=" * 50)

    # 确认开始
    confirm = input("\n确认开始训练? (按Enter开始，输入q退出): ").strip()
    if confirm.lower() in ['q', 'quit', 'exit']:
        print("训练已取消")
        return

    # 执行训练
    learning_profile = generate_random_learning_profile()

    if mode == 'basic' or mode == 'all':
        print("\n" + "=" * 50)
        print("模式1: 基础认知训练")
        print("=" * 50)
        basic_results = run_basic_training(concepts, semantic_mode, iterations, save_results)

    if mode == 'ai' or mode == 'all':
        print("\n" + "=" * 50)
        print("模式2: AI优化训练")
        print("=" * 50)
        ai_results = run_ai_training(concepts, learning_profile, semantic_mode, iterations)

    if mode == 'branch' or mode == 'all':
        print("\n" + "=" * 50)
        print("模式3: 分支探索训练")
        print("=" * 50)
        branch_results = run_branch_training(concepts, learning_profile, semantic_mode, iterations)

    if mode == 'hybrid' or mode == 'all':
        print("\n" + "=" * 50)
        print("模式4: AI-分支混合训练")
        print("=" * 50)
        hybrid_results = run_hybrid_training(concepts, learning_profile, semantic_mode, iterations)

    print("\n🎉 所有训练完成！")


def direct_run(mode: str = 'basic', concept_type: str = 'enhanced',
               semantic_mode: str = 'chinese', iterations: int = 10000,
               save_results: bool = False):
    """直接运行模式 - 通过参数调用"""
    print("🧠 认知教育系统 - 直接运行模式")
    print("=" * 50)

    concepts = get_concept_set(concept_type)
    learning_profile = generate_random_learning_profile()

    print(f"📋 训练配置:")
    print(f"  语义模式: {semantic_mode}")
    print(f"  训练模式: {mode}")
    print(f"  概念集: {concept_type} ({len(concepts)}个概念)")
    print(f"  迭代次数: {iterations}")
    print(f"  保存结果: {'是' if save_results else '否'}")
    print("=" * 50)

    results = {}

    if mode == 'basic' or mode == 'all':
        print("\n" + "=" * 50)
        print("模式1: 基础认知训练")
        print("=" * 50)
        results['basic'] = run_basic_training(concepts, semantic_mode, iterations, save_results)

    if mode == 'ai' or mode == 'all':
        print("\n" + "=" * 50)
        print("模式2: AI优化训练")
        print("=" * 50)
        results['ai'] = run_ai_training(concepts, learning_profile, semantic_mode, iterations)

    if mode == 'branch' or mode == 'all':
        print("\n" + "=" * 50)
        print("模式3: 分支探索训练")
        print("=" * 50)
        results['branch'] = run_branch_training(concepts, learning_profile, semantic_mode, iterations)

    if mode == 'hybrid' or mode == 'all':
        print("\n" + "=" * 50)
        print("模式4: AI-分支混合训练")
        print("=" * 50)
        results['hybrid'] = run_hybrid_training(concepts, learning_profile, semantic_mode, iterations)

    print("\n🎉 所有训练完成！")
    return results


def main():
    """主函数 - 支持命令行参数和直接运行"""
    # 检查是否有命令行参数
    import sys
    if len(sys.argv) > 1:
        # 使用命令行参数
        parser = argparse.ArgumentParser(description='认知教育系统')
        parser.add_argument('--mode', type=str, choices=['basic', 'ai', 'branch', 'all'],
                            default='basic', help='训练模式')
        parser.add_argument('--iterations', type=int, default=10000, help='迭代次数')
        parser.add_argument('--save', type=int, default=0, help='是否保存结果')
        parser.add_argument('--concepts', type=str, default='enhanced',
                            choices=['small', 'basic', 'enhanced', 'full'], help='概念集类型')

        args = parser.parse_args()
        direct_run(args.mode, args.concepts, args.iterations, bool(args.save))
    else:
        # 交互式模式
        interactive_mode()


# 直接运行示例函数
# 更新快速测试函数，支持语义模式
def quick_test(semantic_mode='chinese'):
    """快速测试函数 - 在PyCharm中直接点击运行"""
    return direct_run(mode='basic', concept_type='small',
                     semantic_mode=semantic_mode, iterations=3000, save_results=False)

def full_ai_training(semantic_mode='chinese'):
    """完整的AI优化训练 - 在PyCharm中直接点击运行"""
    return direct_run(mode='ai', concept_type='enhanced',
                     semantic_mode=semantic_mode, iterations=15000, save_results=True)

def complete_comparison(semantic_mode='chinese'):
    """完整对比测试 - 在PyCharm中直接点击运行"""
    return direct_run(mode='all', concept_type='enhanced',
                     semantic_mode=semantic_mode, iterations=8000, save_results=True)

def hybrid_quick_test(semantic_mode='chinese'):
    """混合模式快速测试"""
    return direct_run(mode='hybrid', concept_type='small',
                     semantic_mode=semantic_mode, iterations=5000, save_results=False)

def full_hybrid_training(semantic_mode='chinese'):
    """完整混合训练"""
    return direct_run(mode='hybrid', concept_type='enhanced',
                     semantic_mode=semantic_mode, iterations=15000, save_results=True)

if __name__ == "__main__":
    # 在PyCharm中，你可以:
    # 1. 直接运行 main() 进入交互式模式
    # 2. 运行 quick_test() 进行快速测试
    # 3. 运行 full_ai_training() 进行完整AI训练
    # 4. 运行 complete_comparison() 进行对比测试

    # 默认使用交互式模式
    interactive_mode()

    # 或者取消注释下面一行使用快速测试
    # quick_test()