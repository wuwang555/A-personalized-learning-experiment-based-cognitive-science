# main.py - 重构后的精简版本
import argparse
import sys
from typing import Dict, List

# 新的导入 - 使用重构后的模块
from unitary.config_unitary.config_manager import ConfigManager
from unitary.trainer_unitary.trainer_interface import TrainingResult
from unitary.trainer_unitary.training_dispatcher import TrainingDispatcher
from unitary.interaction_handler import InteractionHandler
from unitary.trainer_unitary.training_utils import TrainingUtils
from utils.data_saver import CognitiveDataSaver
from utils.report_generator import ReportGenerator
from unitary.multi_person_orchestrator import MultiPersonOrchestrator
# 创建全局配置管理器实例
config_manager = ConfigManager()


class TrainingOrchestrator:
    """训练流程协调器 - 最终简化版本"""

    def __init__(self, config_manager: ConfigManager):
        self.config = config_manager
        self.dispatcher = TrainingDispatcher(config_manager)
        self.report_generator = ReportGenerator(
            saving_config=config_manager.saving_config,
            learning_advisor=config_manager.learning_advisor,
            efficiency_advisor=config_manager.efficiency_advisor
        )

    def run_training(self, mode: str, concepts: List[str], learning_profile: Dict = None,
                     save_results: bool = False, custom_config: Dict = None) -> TrainingResult:
        """运行指定模式的训练"""

        # 使用分发器执行训练
        raw_results = self.dispatcher.dispatch_training(mode, concepts, learning_profile, custom_config)

        # 格式化结果
        result = self.dispatcher.format_training_result(raw_results, mode, learning_profile)

        # 保存结果
        if save_results:
            self._save_training_results(result, mode, concepts)

        return result

    def run_comparison(self, concepts: List[str], learning_profile: Dict = None,
                       save_results: bool = False, custom_config: Dict = None) -> Dict:
        """运行完整对比测试"""
        all_results = {}

        # 运行所有模式
        for mode in ['basic', 'ai', 'branch', 'hybrid']:
            print(f"\n" + "=" * 50)
            print(f"模式: {mode}认知训练")
            print("=" * 50)

            if mode == 'basic':
                all_results[mode] = self.run_training(mode, concepts, None, save_results, custom_config)
            else:
                all_results[mode] = self.run_training(mode, concepts, learning_profile, save_results, custom_config)

        # 生成对比报告
        comparison_df = self.report_generator.generate_comparison_report(
            all_results, self.config.semantic_mode, save_results
        )

        return {
            'all_results': all_results,
            'comparison_df': comparison_df,
            'best_mode': comparison_df.loc[
                comparison_df['学习效率评分'].idxmax(), '训练模式'] if not comparison_df.empty else 'basic'
        }

    def _save_training_results(self, result: TrainingResult, mode: str, concepts: List[str]):
        """保存训练结果"""
        saver = CognitiveDataSaver()
        saver.set_mode_info(mode, self.config.semantic_mode)
        saver.set_saving_config(self.config.saving_config)
        saver.set_learning_templates(self.config.learning_templates)
        saver.set_advisors(
            learning_advisor=self.config.learning_advisor,
            efficiency_advisor=self.config.efficiency_advisor
        )

        # 确保历史数据附加到图上
        result.attach_to_graph()

        # 使用专门的保存方法
        saver.save_from_training_result(result, concepts, self.config)


def run_multi_person_test():
    """运行多人测试模式 - 更新版本"""
    print("👥 启动多人测试模式")
    print("=" * 50)

    # 获取配置
    interaction = InteractionHandler()
    multi_config = interaction.get_multi_person_config()
    semantic_mode = interaction.get_semantic_mode_input()

    # 配置管理器
    config_manager.set_semantic_mode(semantic_mode)
    config_manager.set_training_mode(multi_config['training_mode'])
    config_manager.set_concept_type(multi_config['concept_type'])
    config_manager.set_iterations(multi_config['iterations'])

    # 创建协调器
    orchestrator = MultiPersonOrchestrator(config_manager)

    # 显示配置摘要
    print(f"\n📋 多人测试配置:")
    print(f"  测试人数: {multi_config['num_people']}")
    print(f"  训练模式: {multi_config['training_mode']}")
    print(f"  概念集: {multi_config['concept_type']}")
    print(f"  迭代次数: {multi_config['iterations']}")
    print(f"  语义模式: {semantic_mode}")
    print("=" * 50)

    # 确认开始
    confirm = input("\n确认开始多人测试? (按Enter开始，输入q退出): ").strip()
    if confirm.lower() in ['q', 'quit', 'exit']:
        print("多人测试已取消")
        return None

    # 执行测试
    population_results = orchestrator.run_multi_person_test(multi_config)

    # 分析结果
    if population_results:
        results = orchestrator.analyze_and_save_results(
            population_results, multi_config['training_mode'], semantic_mode, multi_config
        )
        return results
    else:
        print("❌ 多人测试没有产生有效结果")
        return {}

def run_interactive_mode():
    """交互式模式 - 修复版本"""
    print("🧠 认知教育系统 - 交互式模式")
    print("=" * 50)

    # 🆕 修复：多人测试选择
    print("\n请选择运行模式:")
    print("1. 单人训练模式")
    print("2. 多人测试模式")

    mode_choice = input("请输入选择 (1-2, 默认1): ").strip()

    if mode_choice == '2':
        # 🆕 修复：直接调用函数，不使用 return
        results = run_multi_person_test()
        return results  # 🆕 返回结果而不是函数名

    # 原有的单人训练流程...
    print("\n🎯 启动单人训练模式")

    # 使用交互处理器获取输入
    interaction = InteractionHandler()
    semantic_mode = interaction.get_semantic_mode_input()
    training_mode = interaction.get_training_mode_input()
    concept_type = interaction.get_concept_type_input()
    iterations = interaction.get_iterations_input()
    save_config = interaction.get_save_config_input()

    # 配置管理器
    config_manager.set_semantic_mode(semantic_mode)
    config_manager.set_training_mode(training_mode)
    config_manager.set_concept_type(concept_type)
    config_manager.set_iterations(iterations)

    # 创建协调器
    orchestrator = TrainingOrchestrator(config_manager)
    concepts = TrainingUtils.get_concept_set(concept_type)
    learning_profile = TrainingUtils.generate_random_learning_profile()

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
        results = orchestrator.run_comparison(
            concepts, learning_profile, save_config['save_results'], save_config['custom_config']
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

    # 创建协调器
    orchestrator = TrainingOrchestrator(config_manager)
    concepts = TrainingUtils.get_concept_set(args.concepts)
    learning_profile = TrainingUtils.generate_random_learning_profile()

    # 运行训练
    if args.mode == 'all':
        results = orchestrator.run_comparison(concepts, learning_profile, bool(args.save))
    else:
        results = orchestrator.run_training(args.mode, concepts, learning_profile, bool(args.save))

    return results


# 直接运行示例函数
def quick_test(semantic_mode='chinese'):
    """快速测试函数"""
    config_manager.set_training_mode('basic')
    config_manager.set_semantic_mode(semantic_mode)
    config_manager.set_concept_type('small')
    config_manager.set_iterations(3000)

    orchestrator = TrainingOrchestrator(config_manager)
    concepts = TrainingUtils.get_concept_set('small')
    return orchestrator.run_training('basic', concepts, save_results=False)


def full_ai_training(semantic_mode='chinese'):
    """完整的AI优化训练"""
    config_manager.set_training_mode('ai')
    config_manager.set_semantic_mode(semantic_mode)
    config_manager.set_concept_type('enhanced')
    config_manager.set_iterations(15000)

    orchestrator = TrainingOrchestrator(config_manager)
    concepts = TrainingUtils.get_concept_set('enhanced')
    learning_profile = TrainingUtils.generate_random_learning_profile()
    return orchestrator.run_training('ai', concepts, learning_profile, save_results=True)


def complete_comparison(semantic_mode='chinese', save_results=True, custom_config=None):
    """完整对比测试"""
    config_manager.set_semantic_mode(semantic_mode)
    config_manager.set_concept_type('enhanced')
    config_manager.set_iterations(8000)

    if custom_config:
        config_manager.update_saving_config(**custom_config)

    orchestrator = TrainingOrchestrator(config_manager)
    concepts = TrainingUtils.get_concept_set('enhanced')
    learning_profile = TrainingUtils.generate_random_learning_profile()

    return orchestrator.run_comparison(concepts, learning_profile, save_results, custom_config)




def main():
    """统一的主函数"""
    if len(sys.argv) > 1:
        run_command_line()
    else:
        run_interactive_mode()


if __name__ == "__main__":
    main()