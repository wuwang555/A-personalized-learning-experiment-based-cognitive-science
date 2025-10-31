"""
训练流程协调器
放在 unitary 文件夹中
"""

from typing import Dict, List
from unitary.config_manager import ConfigManager
from unitary.trainer_interface import TrainingResult
from unitary.training_dispatcher import TrainingDispatcher
from unitary.training_utils import TrainingUtils
from utils.data_saver import CognitiveDataSaver
from utils.report_generator import ReportGenerator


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