"""
多人测试协调器 - 修复版本
"""

from typing import Dict, List, Any

from unitary.config_unitary.config_manager import ConfigManager
from unitary.trainer_unitary.training_dispatcher import TrainingDispatcher
from unitary.trainer_unitary.training_utils import TrainingUtils
from analysis.multi_person.multi_person_linear_analyzer import MultiPersonAnalyzer


class MultiPersonOrchestrator:
    """多人测试协调器 - 修复版本"""

    def __init__(self, config_manager: ConfigManager):
        self.config = config_manager
        self.dispatcher = TrainingDispatcher(config_manager)
        self.analyzer = MultiPersonAnalyzer()

    def run_multi_person_test(self, multi_config: Dict) -> List[Dict]:
        """运行多人测试 - 修复版本"""
        num_people = multi_config['num_people']
        training_mode = multi_config['training_mode']
        concept_type = multi_config['concept_type']
        iterations = multi_config['iterations']

        print(f"\n🎯 开始执行{num_people}人{training_mode.upper()}模式测试...")

        population_results = []
        concepts = TrainingUtils.get_concept_set(concept_type)

        for i in range(num_people):
            print(f"\n👤 测试用户 {i+1}/{num_people}")

            try:
                # 生成随机学习风格
                learning_profile = TrainingUtils.generate_random_learning_profile()

                # 🆕 修复：确保使用正确的参数传递方式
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

                print(f"   ✅ 用户{i+1}测试完成")

            except Exception as e:
                print(f"   ❌ 用户{i+1}测试失败: {e}")
                # 🆕 添加详细错误信息
                import traceback
                print(f"   详细错误: {traceback.format_exc()}")
                continue

        return population_results

    def analyze_and_save_results(self, population_results: List[Dict],
                                 training_mode: str, semantic_mode: str) -> Dict[str, Any]:
        """分析并保存多人测试结果 - 最终修复版本"""
        if not population_results:
            print("❌ 没有有效的测试结果可分析")
            return {}

        # 添加结果到分析器
        self.analyzer.add_population_results(population_results)

        # 执行分析
        print(f"\n📊 开始分析{len(population_results)}人测试结果...")

        # 🆕 使用兼容方法确保稳定性
        try:
            # 首先尝试获取完整分析结果
            full_results = self.analyzer.analyze_population_performance(
                training_mode, semantic_mode
            )

            # 根据返回值数量处理
            if len(full_results) == 4:
                df, cluster_results, cluster_correlations, anova_results = full_results
            elif len(full_results) == 2:
                df, cluster_results = full_results
                # 🆕 如果没有增强分析结果，尝试单独计算
                cluster_correlations = self.analyzer.analyze_cluster_correlations(df)
                anova_results = self.analyzer.perform_anova_analysis(df)
            else:
                print(f"❌ 分析结果返回值数量异常: {len(full_results)}")
                return {}

        except Exception as e:
            print(f"❌ 分析过程中出错: {e}")
            # 回退到基础分析
            print("🔄 回退到基础分析...")
            df, cluster_results = self.analyzer.analyze_population_performance_compatible(
                training_mode, semantic_mode
            )
            cluster_correlations = {}
            anova_results = {}

        print(f"\n🎉 多人测试分析完成!")
        if cluster_results:
            print(f"📈 识别出 {len(cluster_results)} 种学习类型")

        return {
            'population_results': population_results,
            'analysis_df': df,
            'cluster_results': cluster_results,
            'cluster_correlations': cluster_correlations,
            'anova_results': anova_results
        }