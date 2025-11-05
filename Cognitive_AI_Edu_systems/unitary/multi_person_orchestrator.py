"""
多人测试协调器 - 修复版本
"""

from typing import Dict, List, Any
import pandas as pd
from unitary.config_unitary.config_manager import ConfigManager
from unitary.trainer_unitary.training_dispatcher import TrainingDispatcher
from unitary.trainer_unitary.training_utils import TrainingUtils
from analysis.multi_person.multi_person_linear_analyzer import MultiPersonLinearAnalyzer
from analysis.multi_person.multi_person_analysis_orchestrator import MultiPersonAnalysisOrchestrator

class MultiPersonOrchestrator:
    """多人测试协调器 - 修复版本"""

    def __init__(self, config_manager: ConfigManager):
        self.config = config_manager
        self.dispatcher = TrainingDispatcher(config_manager)
        self.analysis_orchestrator = MultiPersonAnalysisOrchestrator(config_manager)  # 使用新的协调器

    def run_multi_person_test(self, multi_config: Dict) -> List[Dict]:
        """运行多人测试 - 最终版本"""
        num_people = multi_config['num_people']
        training_mode = multi_config['training_mode']
        concept_type = multi_config['concept_type']
        iterations = multi_config['iterations']

        print(f"\n🎯 开始执行{num_people}人{training_mode.upper()}模式测试...")

        population_results = []
        concepts = TrainingUtils.get_concept_set(concept_type)

        for i in range(num_people):
            print(f"\n👤 测试用户 {i + 1}/{num_people}")

            try:
                # 生成随机学习风格
                learning_profile = TrainingUtils.generate_random_learning_profile()

                # 配置训练参数
                custom_config = {
                    'iterations': iterations,
                    'learning_suggestions_level': 'brief'  # 多人测试使用简版建议
                }

                # 运行训练
                raw_results = self.dispatcher.dispatch_training(
                    training_mode,
                    concepts,
                    learning_profile,
                    custom_config
                )

                # 格式化结果
                result = self.dispatcher.format_training_result(
                    raw_results, training_mode, learning_profile
                )

                # 收集结果
                population_results.append({
                    'profile': learning_profile,
                    'result': result.to_dict() if hasattr(result, 'to_dict') else result,
                    'user_id': i + 1
                })

                print(f"   ✅ 用户{i + 1}测试完成")

            except Exception as e:
                print(f"   ❌ 用户{i + 1}测试失败: {e}")
                import traceback
                print(f"   详细错误: {traceback.format_exc()}")
                continue

        return population_results

    def analyze_and_save_results(self, population_results: List[Dict],
                                 training_mode: str, semantic_mode: str,
                                 multi_config: Dict) -> Dict[str, Any]:
        """分析并保存多人测试结果 - 确保传递所有必要参数"""
        if not population_results:
            print("❌ 没有有效的测试结果可分析")
            return {}

        print(f"\n📊 开始分析{len(population_results)}人测试结果...")

        # 使用新的分析协调器，传递所有必要参数
        comprehensive_results = self.analysis_orchestrator.perform_comprehensive_analysis(
            population_results=population_results,
            training_mode=training_mode,
            semantic_mode=semantic_mode,
            num_people=multi_config['num_people'],
            iterations=multi_config['iterations']
        )

        # 保存原始数据
        if 'metrics_dataframe' in comprehensive_results:
            self._save_raw_data(comprehensive_results['metrics_dataframe'],
                                comprehensive_results.get('save_directory', ''))

        print(f"🎉 多人测试分析完成!")
        if 'save_directory' in comprehensive_results:
            print(f"📁 所有结果保存在: {comprehensive_results['save_directory']}")

        return comprehensive_results

    def _save_raw_data(self, df: pd.DataFrame, base_dir: str):
        """保存原始数据"""
        if not base_dir or df.empty:
            return

        try:
            raw_data_file = f"{base_dir}/raw_data/原始指标数据.xlsx"
            df.to_excel(raw_data_file, index=False)
            print(f"✅ 原始数据已保存: {raw_data_file}")
        except Exception as e:
            print(f"❌ 保存原始数据时出错: {e}")
