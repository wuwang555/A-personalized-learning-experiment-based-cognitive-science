# main.py - 主要重构部分
import argparse
import random
import pandas as pd
from typing import Dict, List
import sys
from datetime import datetime

# 新的导入
from unitary.config_manager import ConfigManager
from unitary.trainer_interface import BaseTrainer, TrainingResult
from utils.multi_person_analyzer import MultiPersonAnalyzer
from trainers.train import CognitiveTrainer, main as train_main
from trainers.AI_enhanced_trainer import AIEnhancedCognitiveTrainer
from trainers.branch_enhanced_trainer import BranchEnhancedCognitiveTrainer
from trainers.hybrid_trainer import HybridCognitiveTrainer
from utils.data_saver import CognitiveDataSaver
from unitary.common_utils import *

# 创建全局配置管理器实例
config_manager = ConfigManager()


class TrainingOrchestrator:
    """训练流程协调器"""

    def __init__(self, config_manager: ConfigManager):
        self.config = config_manager
        self.results = {}

    def run_training(self, mode: str, concepts: List[str], learning_profile: Dict = None,
                     save_results: bool = False, custom_config: Dict = None) -> TrainingResult:
        """运行指定模式的训练"""

        # 更新配置
        if custom_config:
            self.config.update_saving_config(**custom_config)

        # 选择训练器
        trainer = self._create_trainer(mode, learning_profile)
        trainer.dataset.set_semantic_mode(self.config.semantic_mode)

        # 运行训练
        if mode == 'basic':
            raw_results = self._run_basic_trainer(trainer, concepts)
        elif mode == 'ai':
            raw_results = self._run_ai_trainer(trainer, concepts, learning_profile)
        elif mode == 'branch':
            raw_results = self._run_branch_trainer(trainer, concepts, learning_profile)
        elif mode == 'hybrid':
            raw_results = self._run_hybrid_trainer(trainer, concepts, learning_profile)
        else:
            raise ValueError(f"不支持的训练模式: {mode}")

        # 转换为统一结果格式
        result = self._format_training_result(raw_results, mode, learning_profile)

        # 保存结果
        if save_results:
            self._save_training_results(result, mode, concepts, learning_profile)

        return result

    def _create_trainer(self, mode: str, learning_profile: Dict):
        """创建训练器实例"""
        if mode == 'basic':
            return CognitiveTrainer()
        elif mode == 'ai':
            return AIEnhancedCognitiveTrainer(learning_profile)
        elif mode == 'branch':
            return BranchEnhancedCognitiveTrainer(learning_profile)
        elif mode == 'hybrid':
            return HybridCognitiveTrainer(learning_profile)
        else:
            raise ValueError(f"未知的训练模式: {mode}")

    def _run_basic_trainer(self, trainer, concepts: List[str]) -> Dict:
        """运行基础训练器"""
        graph, improvement, migration_types = trainer.train(concepts, iterations=self.config.iterations)

        # 深度分析
        from trainers.train import analyze_compression_centers_optimized, analyze_migration_patterns_statistical
        compression_ranking = analyze_compression_centers_optimized(trainer, graph)
        migration_ranking = analyze_migration_patterns_statistical(trainer, migration_types)

        return {
            'graph': graph,
            'improvement': improvement,
            'compression_ranking': compression_ranking,
            'migration_ranking': migration_ranking,
            'energy_history': trainer.energy_history,
            'compression_history': trainer.compression_history,
            'migration_types': migration_types
        }

    def _run_ai_trainer(self, trainer, concepts: List[str], learning_profile: Dict) -> Dict:
        """运行AI训练器"""
        results = trainer.train_with_ai_optimization(concepts, iterations=self.config.iterations)
        return results

    def _run_branch_trainer(self, trainer, concepts: List[str], learning_profile: Dict) -> Dict:
        """运行分支训练器"""
        results = trainer.train_with_branch_exploration(concepts, iterations=self.config.iterations)
        return results

    def _run_hybrid_trainer(self, trainer, concepts: List[str], learning_profile: Dict) -> Dict:
        """运行混合训练器"""
        results = trainer.train_hybrid(concepts, iterations=self.config.iterations)
        return results

    def _format_training_result(self, raw_results: Dict, mode: str, learning_profile: Dict) -> TrainingResult:
        """格式化训练结果"""
        result = TrainingResult()

        # 基础字段映射
        result.graph = raw_results.get('graph')
        result.improvement = raw_results.get('improvement', 0.0)
        result.compression_history = raw_results.get('compression_history', [])
        result.migration_history = raw_results.get('migration_history', [])
        result.energy_history = raw_results.get('energy_history', [])

        # 模式特定的额外数据
        if mode == 'ai':
            result.additional_data['optimization_log'] = raw_results.get('optimization_log', [])
            result.additional_data['final_parameters'] = raw_results.get('final_parameters', {})
        elif mode == 'branch':
            result.additional_data['branch_data'] = raw_results.get('branch_data', {})
            result.additional_data['branch_switch_log'] = raw_results.get('branch_switch_log', [])
        elif mode == 'hybrid':
            result.additional_data['hybrid_data'] = raw_results.get('hybrid_data', {})
            result.additional_data['mode_switch_log'] = raw_results.get('switch_log', [])

        result.additional_data['learning_profile'] = learning_profile
        result.additional_data['training_mode'] = mode

        return result

    def _save_training_results(self, result: TrainingResult, mode: str, concepts: List[str], learning_profile: Dict):
        """保存训练结果"""
        saver = CognitiveDataSaver()
        saver.set_mode_info(mode, self.config.semantic_mode)
        saver.set_saving_config(self.config.saving_config)
        saver.set_learning_templates(self.config.learning_templates)
        saver.set_advisors(
            learning_advisor=self.config.learning_advisor,
            efficiency_advisor=self.config.efficiency_advisor
        )

        # 提取压缩和迁移排名
        compression_ranking = []
        migration_ranking = []

        if hasattr(result, 'compression_ranking'):
            compression_ranking = result.compression_ranking
        if hasattr(result, 'migration_ranking'):
            migration_ranking = result.migration_ranking

        saver.save_comprehensive_results(
            trainer=None,  # 可能需要调整
            graph=result.graph,
            concept_list=concepts,
            compression_ranking=compression_ranking,
            migration_ranking=migration_ranking,
            learning_profile=learning_profile,
            **result.additional_data
        )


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
        "优化", "抽象", "系统思维" , "变换" , "建模","对称","归纳"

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


def run_interactive_mode():
    """交互式模式 - 使用新的协调器"""
    print("🧠 认知教育系统 - 交互式模式")
    print("=" * 50)

    # 获取用户输入
    semantic_mode = get_semantic_mode_input()
    training_mode = get_training_mode_input()
    concept_type = get_concept_type_input()
    iterations = get_iterations_input()
    save_config = get_save_config_input()

    # 配置管理器
    config_manager.set_semantic_mode(semantic_mode)
    config_manager.set_training_mode(training_mode)
    config_manager.set_concept_type(concept_type)
    config_manager.set_iterations(iterations)

    # 创建协调器
    orchestrator = TrainingOrchestrator(config_manager)
    concepts = get_concept_set(concept_type)
    learning_profile = generate_random_learning_profile()

    # 显示配置摘要
    print(f"\n📋 训练配置摘要:")
    print(f"  语义模式: {semantic_mode}")
    print(f"  训练模式: {training_mode}")
    print(f"  概念集: {concept_type} ({len(concepts)}个概念)")
    print(f"  迭代次数: {iterations}")
    print(f"  保存详细程度: {save_config['custom_config'].get('learning_suggestions_level', 'detailed')}")
    print(f"  保存结果: {'是' if save_config['save_results'] else '否'}")
    print("=" * 50)

    # 确认开始
    confirm = input("\n确认开始训练? (按Enter开始，输入q退出): ").strip()
    if confirm.lower() in ['q', 'quit', 'exit']:
        print("训练已取消")
        return

    # 运行训练
    if training_mode == 'all':
        results = {}
        for mode in ['basic', 'ai', 'branch', 'hybrid']:
            print(f"\n" + "=" * 50)
            print(f"模式: {mode}认知训练")
            print("=" * 50)

            if mode == 'basic':
                results[mode] = orchestrator.run_training(
                    mode, concepts, None, save_config['save_results'], save_config['custom_config']
                )
            else:
                results[mode] = orchestrator.run_training(
                    mode, concepts, learning_profile, save_config['save_results'], save_config['custom_config']
                )
    else:
        if training_mode == 'basic':
            results = orchestrator.run_training(
                training_mode, concepts, None, save_config['save_results'], save_config['custom_config']
            )
        else:
            results = orchestrator.run_training(
                training_mode, concepts, learning_profile, save_config['save_results'], save_config['custom_config']
            )

    print("\n🎉 所有训练完成！")
    return results

# 交互式模式的辅助函数
def get_semantic_mode_input() -> str:
    """获取语义模式输入"""
    print("\n请选择语义模式:")
    print("1. 英文语义 (基于英文元结构)")
    print("2. 中文语义 (基于中文元概念和文化语义)")
    print("3. 混合模式 (中英文结合)")
    print("4. 自适应模式")

    mode_choice = input("请输入选择 (1-4, 默认2): ").strip()
    mode_map = {'1': 'english', '2': 'chinese', '3': 'hybrid', '4': 'adaptive'}
    return mode_map.get(mode_choice, 'chinese')


def get_training_mode_input() -> str:
    """获取训练模式输入"""
    print("\n请选择训练模式:")
    print("1. 基础模式 (快速测试)")
    print("2. AI优化模式 (个性化学习)")
    print("3. 分支探索模式 (多策略优化)")
    print("4. AI-分支混合模式")
    print("5. 完整测试 (所有模式)")

    mode_choice = input("请输入选择 (1-5, 默认1): ").strip()
    mode_map = {'1': 'basic', '2': 'ai', '3': 'branch', '4': 'hybrid', '5': 'all'}
    return mode_map.get(mode_choice, 'basic')


def get_concept_type_input() -> str:
    """获取概念集类型输入"""
    print("\n请选择概念集规模:")
    print("1. 小规模 (8个概念, 快速测试)")
    print("2. 基础规模 (10个概念)")
    print("3. 增强规模 (30个概念, 推荐)")
    print("4. 完整规模 (40+个概念)")

    concept_choice = input("请输入选择 (1-4, 默认3): ").strip()
    concept_map = {'1': 'small', '2': 'basic', '3': 'enhanced', '4': 'full'}
    return concept_map.get(concept_choice, 'enhanced')


def get_iterations_input() -> int:
    """获取迭代次数输入"""
    print("\n请选择迭代次数:")
    print("1. 快速测试 (3000次迭代)")
    print("2. 标准训练 (8000次迭代)")
    print("3. 深度训练 (15000次迭代)")
    print("4. 自定义迭代次数")

    iter_choice = input("请输入选择 (1-4, 默认2): ").strip()
    if iter_choice == '1':
        return 3000
    elif iter_choice == '2':
        return 8000
    elif iter_choice == '3':
        return 15000
    elif iter_choice == '4':
        try:
            return int(input("请输入自定义迭代次数: "))
        except:
            print("输入无效，使用默认8000次迭代")
            return 8000
    else:
        return 8000


def get_save_config_input() -> Dict:
    """获取保存配置输入"""
    print("\n请选择保存详细程度:")
    print("1. 简练版 (只保存核心结果)")
    print("2. 详细版 (保存完整分析)")
    print("3. 全面版 (保存所有数据)")
    print("4. 自定义配置")

    save_choice = input("请输入选择 (1-4, 默认2): ").strip()
    if save_choice == '1':
        custom_config = {'learning_suggestions_level': 'brief', 'include_practice_exercises': False}
    elif save_choice == '2':
        custom_config = {'learning_suggestions_level': 'detailed', 'include_practice_exercises': True}
    elif save_choice == '3':
        custom_config = {'learning_suggestions_level': 'comprehensive', 'include_practice_exercises': True,
                         'compression_ranking_count': 25, 'learning_plan_weeks': 8}
    elif save_choice == '4':
        custom_config = get_custom_save_config()
    else:
        custom_config = {'learning_suggestions_level': 'detailed'}

    save_choice = input("\n是否保存详细结果到文件? (y/n, 默认y): ").strip().lower()
    save_results = save_choice not in ['n', 'no', '否']

    return {
        'custom_config': custom_config,
        'save_results': save_results
    }


def get_custom_save_config():
    """获取自定义保存配置"""
    print("\n📝 自定义保存配置:")

    config = {}

    # 学习建议详细程度
    level = input("学习建议详细程度 (brief/detailed/comprehensive, 默认detailed): ").strip()
    if level in ['brief', 'detailed', 'comprehensive']:
        config['learning_suggestions_level'] = level

    # 是否包含练习建议
    practice = input("是否包含练习建议? (y/n, 默认y): ").strip().lower()
    config['include_practice_exercises'] = practice not in ['n', 'no']

    # 是否包含时间估计
    time_est = input("是否包含学习时间估计? (y/n, 默认y): ").strip().lower()
    config['include_time_estimates'] = time_est not in ['n', 'no']

    # 压缩排名数量
    try:
        compression_count = int(input("压缩排名显示数量 (默认20): ") or "20")
        config['compression_ranking_count'] = compression_count
    except:
        pass

    # 学习计划周数
    try:
        plan_weeks = int(input("学习计划周数 (默认6): ") or "6")
        config['learning_plan_weeks'] = plan_weeks
    except:
        pass

    return config

def direct_run(mode: str = 'basic', concept_type: str = 'enhanced',
               semantic_mode: str = 'chinese', iterations: int = 10000,
               save_results: bool = False):
    """直接运行模式 - 使用新的协调器"""
    print("🧠 认知教育系统 - 直接运行模式")
    print("=" * 50)

    # 配置管理器设置
    config_manager.set_training_mode(mode)
    config_manager.set_semantic_mode(semantic_mode)
    config_manager.set_concept_type(concept_type)
    config_manager.set_iterations(iterations)

    # 创建协调器
    orchestrator = TrainingOrchestrator(config_manager)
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
        results['basic'] = orchestrator.run_training(
            'basic', concepts, None, save_results
        )

    if mode == 'ai' or mode == 'all':
        print("\n" + "=" * 50)
        print("模式2: AI优化训练")
        print("=" * 50)
        results['ai'] = orchestrator.run_training(
            'ai', concepts, learning_profile, save_results
        )

    if mode == 'branch' or mode == 'all':
        print("\n" + "=" * 50)
        print("模式3: 分支探索训练")
        print("=" * 50)
        results['branch'] = orchestrator.run_training(
            'branch', concepts, learning_profile, save_results
        )

    if mode == 'hybrid' or mode == 'all':
        print("\n" + "=" * 50)
        print("模式4: AI-分支混合训练")
        print("=" * 50)
        results['hybrid'] = orchestrator.run_training(
            'hybrid', concepts, learning_profile, save_results
        )

    print("\n🎉 所有训练完成！")
    return results

def main():
    """统一的主函数"""
    if len(sys.argv) > 1:
        run_command_line()
    else:
        run_interactive_mode()


def run_command_line():
    """命令行模式"""
    parser = argparse.ArgumentParser(description='认知教育系统')
    parser.add_argument('--mode', type=str, choices=['basic', 'ai', 'branch', 'hybrid', 'all'],
                        default='basic', help='训练模式')
    parser.add_argument('--iterations', type=int, default=10000, help='迭代次数')
    parser.add_argument('--save', type=int, default=0, help='是否保存结果')
    parser.add_argument('--concepts', type=str, default='enhanced',
                        choices=['small', 'basic', 'enhanced', 'full'], help='概念集类型')
    parser.add_argument('--semantic', type=str, default='chinese',
                        choices=['english', 'chinese', 'hybrid', 'adaptive'], help='语义模式')

    args = parser.parse_args()

    # 配置管理器设置
    config_manager.set_training_mode(args.mode)
    config_manager.set_semantic_mode(args.semantic)
    config_manager.set_concept_type(args.concepts)
    config_manager.set_iterations(args.iterations)

    # 运行训练
    orchestrator = TrainingOrchestrator(config_manager)
    concepts = get_concept_set(args.concepts)
    learning_profile = generate_random_learning_profile()

    if args.mode == 'all':
        results = {}
        for mode in ['basic', 'ai', 'branch', 'hybrid']:
            print(f"\n=== 运行 {mode} 模式 ===")
            results[mode] = orchestrator.run_training(
                mode, concepts, learning_profile, bool(args.save)
            )
    else:
        results = orchestrator.run_training(
            args.mode, concepts, learning_profile, bool(args.save)
        )

    return results

# 直接运行示例函数
# 更新快速测试函数，支持语义模式
def quick_test(semantic_mode='chinese'):
    """快速测试函数"""
    config_manager.set_training_mode('basic')
    config_manager.set_semantic_mode(semantic_mode)
    config_manager.set_concept_type('small')
    config_manager.set_iterations(3000)

    orchestrator = TrainingOrchestrator(config_manager)
    concepts = get_concept_set('small')
    return orchestrator.run_training('basic', concepts, save_results=False)

def full_ai_training(semantic_mode='chinese'):
    """完整的AI优化训练"""
    config_manager.set_training_mode('ai')
    config_manager.set_semantic_mode(semantic_mode)
    config_manager.set_concept_type('enhanced')
    config_manager.set_iterations(15000)

    orchestrator = TrainingOrchestrator(config_manager)
    concepts = get_concept_set('enhanced')
    learning_profile = generate_random_learning_profile()
    return orchestrator.run_training('ai', concepts, learning_profile, save_results=True)


def complete_comparison(semantic_mode='chinese', save_results=True, custom_config=None):
    """完整对比测试 - 使用新的协调器"""
    print("🧠 启动完整模式对比测试...")

    # 配置管理器设置
    config_manager.set_semantic_mode(semantic_mode)
    config_manager.set_concept_type('enhanced')
    config_manager.set_iterations(8000)

    # 更新配置
    if custom_config:
        config_manager.update_saving_config(**custom_config)

    # 创建协调器
    orchestrator = TrainingOrchestrator(config_manager)
    concepts = get_concept_set('enhanced')
    learning_profile = generate_random_learning_profile()

    all_results = {}

    # 1. 基础模式
    print("\n" + "=" * 50)
    print("模式1: 基础认知训练")
    print("=" * 50)
    all_results['basic'] = orchestrator.run_training(
        'basic', concepts, None, save_results, custom_config
    )

    # 2. AI优化模式
    print("\n" + "=" * 50)
    print("模式2: AI优化训练")
    print("=" * 50)
    all_results['ai'] = orchestrator.run_training(
        'ai', concepts, learning_profile, save_results, custom_config
    )

    # 3. 分支探索模式
    print("\n" + "=" * 50)
    print("模式3: 分支探索训练")
    print("=" * 50)
    all_results['branch'] = orchestrator.run_training(
        'branch', concepts, learning_profile, save_results, custom_config
    )

    # 4. 混合模式
    print("\n" + "=" * 50)
    print("模式4: AI-分支混合训练")
    print("=" * 50)
    all_results['hybrid'] = orchestrator.run_training(
        'hybrid', concepts, learning_profile, save_results, custom_config
    )

    # 生成对比分析报告
    comparison_df = generate_comparison_report(all_results, semantic_mode, save_results)

    # 添加额外分析
    if save_results:
        save_detailed_comparison_analysis(all_results, semantic_mode, comparison_df)

    return {
        'all_results': all_results,
        'comparison_df': comparison_df,
        'best_mode': comparison_df.loc[comparison_df['学习效率评分'].idxmax(), '训练模式']
    }

def save_detailed_comparison_analysis(all_results: dict, semantic_mode: str, comparison_df: pd.DataFrame):
    """保存详细的对比分析"""
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"cognitive_results/{semantic_mode}_detailed_comparison_{timestamp}.xlsx"

        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            # 1. 模式对比表
            comparison_df.to_excel(writer, sheet_name='模式对比', index=False)

            # 2. 各模式详细数据
            for mode, results in all_results.items():
                mode_data = extract_mode_detailed_data(mode, results)
                if mode_data:
                    sheet_name = f"{mode.upper()}详情"
                    # 截断sheet名称，确保不超过31个字符
                    if len(sheet_name) > 31:
                        sheet_name = sheet_name[:31]
                    pd.DataFrame(mode_data).to_excel(writer, sheet_name=sheet_name, index=False)

            # 3. 交叉分析
            cross_analysis = generate_cross_analysis(all_results)
            if cross_analysis:
                pd.DataFrame(cross_analysis).to_excel(writer, sheet_name='交叉分析', index=False)

            # 4. 学习路径推荐
            learning_recommendations = generate_comparison_learning_recommendations(all_results)
            if learning_recommendations:
                pd.DataFrame(learning_recommendations).to_excel(writer, sheet_name='学习推荐', index=False)

        print(f"📊 详细对比分析已保存: {filename}")

    except Exception as e:
        print(f"⚠️ 保存详细对比分析时出错: {e}")


def generate_comparison_report(all_results: dict, semantic_mode: str, save_results: bool = True):
    """生成模式对比分析报告 - 支持新的TrainingResult格式"""
    print("\n📊 训练模式对比分析报告")
    print("=" * 60)

    comparison_data = []

    for mode, result in all_results.items():
        # 从TrainingResult对象中提取数据
        if hasattr(result, 'to_dict'):
            result_data = result.to_dict()
        else:
            result_data = result

        improvement = result_data.get('improvement', 0)
        compression_count = len(result_data.get('compression_history', []))
        migration_count = len(result_data.get('migration_history', []))
        final_energy = result_data.get('energy_history', [0])[-1] if result_data.get('energy_history') else 0

        # 计算迁移多样性
        migration_diversity = 0
        migration_history = result_data.get('migration_history', [])
        if migration_history:
            unique_migrations = set()
            for migration in migration_history:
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
                for mode, result in all_results.items():
                    if hasattr(result, 'to_dict'):
                        result_data = result.to_dict()
                    else:
                        result_data = result

                    detailed_analysis.append({
                        '模式': mode.upper(),
                        '语义模式': semantic_mode,
                        '关键优势': get_mode_strengths(mode, result_data),
                        '适用场景': get_mode_applications(mode),
                        '配置建议': get_mode_config_suggestions(mode),
                        '最佳概念': get_top_concepts(result_data, 3),
                        '核心原理': get_top_principles(result_data, 2)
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


def generate_cross_analysis(all_results: dict) -> List[Dict]:
    """生成交叉分析"""
    analysis = []

    # 分析各模式在概念识别上的一致性
    common_concepts = find_common_concepts(all_results, min_appearance=2)
    if common_concepts:
        analysis.append({
            '分析维度': '概念识别一致性',
            '发现': f"多个模式共同识别出 {len(common_concepts)} 个核心概念",
            '具体内容': f"包括: {', '.join(common_concepts[:5])}",
            '意义': '这些概念是知识体系的关键节点'
        })

    # 分析各模式的效率差异
    efficiency_scores = {}
    for mode, results in all_results.items():
        score = calculate_efficiency_score(
            results.get('improvement', 0),
            len(results.get('compression_history', [])),
            len(results.get('migration_history', []))
        )
        efficiency_scores[mode] = score

    best_mode = max(efficiency_scores, key=efficiency_scores.get)
    analysis.append({
        '分析维度': '学习效率对比',
        '发现': f"{best_mode.upper()} 模式学习效率最高",
        '具体内容': f"效率评分: {efficiency_scores[best_mode]:.1f}",
        '意义': '建议优先使用该模式进行学习'
    })

    # 分析概念压缩的稳定性
    compression_stability = analyze_compression_stability(all_results)
    if compression_stability:
        analysis.append({
            '分析维度': '概念压缩稳定性',
            '发现': '各模式在核心概念识别上表现稳定',
            '具体内容': f"前3个核心概念重合度: {compression_stability:.1f}%",
            '意义': '核心知识结构具有稳定性'
        })

    return analysis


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


def generate_comparison_learning_recommendations(all_results: dict) -> List[Dict]:
    """生成对比学习推荐"""
    recommendations = []

    # 基于最佳模式的推荐
    best_mode_info = find_best_mode_info(all_results)
    if best_mode_info:
        recommendations.append({
            '推荐类型': '最佳模式推荐',
            '推荐内容': f"使用 {best_mode_info['mode'].upper()} 模式进行学习",
            '理由': best_mode_info['reason'],
            '预期效果': best_mode_info['expected_effect']
        })

    # 基于概念稳定性的推荐
    stable_concepts = find_common_concepts(all_results, min_appearance=3)
    if stable_concepts:
        recommendations.append({
            '推荐类型': '核心概念学习顺序',
            '推荐内容': f"优先学习: {', '.join(stable_concepts[:3])}",
            '理由': '这些概念在多个模式中都被识别为核心',
            '预期效果': '建立稳固的知识基础'
        })

    # 基于学习阶段的推荐
    recommendations.append({
        '推荐类型': '分阶段学习策略',
        '推荐内容': '基础阶段→应用阶段→整合阶段',
        '理由': '符合认知发展的自然规律',
        '预期效果': '循序渐进，效果持久'
    })

    return recommendations


def find_best_mode_info(all_results: dict) -> dict:
    """找出最佳模式的信息"""
    best_mode = None
    best_score = -1
    best_reason = ""

    for mode, results in all_results.items():
        score = calculate_efficiency_score(
            results.get('improvement', 0),
            len(results.get('compression_history', [])),
            len(results.get('migration_history', []))
        )

        if score > best_score:
            best_score = score
            best_mode = mode
            best_reason = get_mode_strength_reason(mode, results)

    if best_mode:
        return {
            'mode': best_mode,
            'score': best_score,
            'reason': best_reason,
            'expected_effect': get_expected_effect(best_mode)
        }

    return None

def hybrid_quick_test(semantic_mode='chinese'):
    """混合模式快速测试"""
    return direct_run(mode='hybrid', concept_type='small',
                     semantic_mode=semantic_mode, iterations=5000, save_results=False)

def full_hybrid_training(semantic_mode='chinese'):
    """完整混合训练"""
    return direct_run(mode='hybrid', concept_type='enhanced',
                     semantic_mode=semantic_mode, iterations=15000, save_results=True)


def get_mode_strength_reason(mode: str, results: dict) -> str:
    """获取模式优势的原因"""
    improvement = results.get('improvement', 0)
    compression_count = len(results.get('compression_history', []))
    migration_count = len(results.get('migration_history', []))

    reasons = []

    if improvement > 25:
        reasons.append("认知效率提升显著")

    if compression_count > 50:
        reasons.append("概念整合能力强")

    if migration_count > 20:
        reasons.append("原理应用广泛")

    if mode == 'ai' and 'optimization_log' in results:
        reasons.append("个性化参数调优")

    if mode == 'branch' and 'branch_data' in results:
        reasons.append("多策略探索")

    if mode == 'hybrid' and 'hybrid_data' in results:
        reasons.append("平衡优化与探索")

    return "；".join(reasons) if reasons else "综合表现优秀"

def get_expected_effect(mode: str) -> str:
    """获取预期效果"""
    effects = {
        'basic': "建立系统的知识框架",
        'ai': "获得个性化的学习体验",
        'branch': "发现适合自己的学习策略",
        'hybrid': "平衡学习深度和广度"
    }
    return effects.get(mode, "提升学习效果")

#未来AI接口设计
# # 新增AI增强训练模式
# def run_ai_enhanced_training(concepts, student_profile=None, semantic_mode='chinese',
#                              iterations=10000, save_results=False):
#     """运行AI增强训练"""
#
#     # 初始化AI组件
#     generative_advisor = GenerativeLearningAdvisor(use_mock=True)
#     education_ai = PersonalizedEducationAI(student_profile, [])
#
#     # 运行基础训练
#     results = run_basic_training(concepts, semantic_mode, iterations, False)
#
#     # AI增强分析
#     ai_analysis = generative_advisor.analyze_learning_patterns(
#         results,
#         results['compression_ranking'],
#         results['migration_ranking']
#     )
#
#     # 生成AI建议
#     ai_advice = generative_advisor.generate_personalized_advice(
#         student_profile,
#         results,
#         {'semantic_mode': semantic_mode, 'iterations': iterations}
#     )
#
#     # 保存结果（包含AI建议）
#     if save_results:
#         enhanced_saver = AIEnhancedDataSaver()
#         enhanced_saver.save_ai_enhanced_results(
#             results, ai_analysis, ai_advice, student_profile
#         )
#
#     return {
#         'training_results': results,
#         'ai_analysis': ai_analysis,
#         'ai_advice': ai_advice
#     }


if __name__ == "__main__":
    # 在PyCharm中，你可以:
    # 1. 直接运行 main() 进入交互式模式
    # 2. 运行 quick_test() 进行快速测试
    # 3. 运行 full_ai_training() 进行完整AI训练
    # 4. 运行 complete_comparison() 进行对比测试

    # 默认使用交互式模式
    main()

    # 或者取消注释下面一行使用快速测试
    # quick_test()