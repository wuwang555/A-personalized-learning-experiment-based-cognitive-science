"""
解决循环依赖的评估器 - 使用延迟导入
"""
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import os
from datetime import datetime


class CircularFreeEvaluator:
    """无循环依赖的评估器"""

    def __init__(self):
        self.results_dir = "results/evaluation"
        self._ensure_dirs()

    def _ensure_dirs(self):
        """确保目录存在"""
        os.makedirs(self.results_dir, exist_ok=True)

    def evaluate_real_training(self, semantic_mode: str, training_mode: str,
                               iterations: int, concept_set: List[str]) -> Dict:
        """评估真实训练过程 - 使用延迟导入避免循环"""
        print(f"\n🧠 开始真实评估: {semantic_mode.upper()}语义 + {training_mode.upper()}训练")

        try:
            # 延迟导入训练相关模块
            from unitary.config_unitary.config_manager import ConfigManager
            from unitary.trainer_unitary.training_dispatcher import TrainingDispatcher
            from unitary.trainer_unitary.training_utils import TrainingUtils

            # 创建配置
            config = ConfigManager()
            config.set_semantic_mode(semantic_mode)
            config.set_training_mode(training_mode)
            config.set_iterations(iterations)

            # 创建分发器
            dispatcher = TrainingDispatcher(config)

            # 执行训练
            print("   执行真实训练...")
            raw_results = dispatcher.dispatch_training(training_mode, concept_set, None)
            training_result = dispatcher.format_training_result(raw_results, training_mode, None)

            # 分析性能
            performance_metrics = self._analyze_real_performance(training_result, semantic_mode, training_mode)

            # 生成报告
            report = self._generate_performance_report(performance_metrics, semantic_mode, training_mode)
            print(report)

            # 保存结果
            self._save_evaluation_results(performance_metrics, semantic_mode, training_mode, iterations)

            return performance_metrics

        except ImportError as e:
            print(f"❌ 导入错误: {e}")
            return self._create_fallback_evaluation(semantic_mode, training_mode, iterations)

    def _analyze_real_performance(self, training_result, semantic_mode: str, training_mode: str) -> Dict:
        """分析真实训练性能"""
        # 从训练结果中提取数据
        energy_history = getattr(training_result, 'energy_history', [])
        compression_history = getattr(training_result, 'compression_history', [])
        migration_history = getattr(training_result, 'migration_history', [])
        improvement = getattr(training_result, 'improvement', 0)

        if not energy_history:
            return self._create_fallback_evaluation(semantic_mode, training_mode, 0)

        # 计算指标
        initial_energy = energy_history[0] if energy_history else 2.0
        final_energy = energy_history[-1] if energy_history else 1.5
        improvement_percent = ((initial_energy - final_energy) / initial_energy * 100)

        # 稳定性分析
        stability_score = self._calculate_stability(energy_history)

        # 压缩分析
        compression_count = len(compression_history)
        avg_compression_strength = np.mean(
            [c.get('compression_strength', 0) for c in compression_history]) if compression_history else 0

        # 迁移分析
        migration_count = len(migration_history)
        avg_migration_efficiency = np.mean(
            [m.get('efficiency', 0) for m in migration_history]) if migration_history else 0

        # 综合评分
        overall_score = self._calculate_overall_score(
            improvement_percent, stability_score, compression_count,
            avg_compression_strength, migration_count, avg_migration_efficiency
        )

        return {
            'semantic_mode': semantic_mode,
            'training_mode': training_mode,
            'improvement_percent': improvement_percent,
            'final_energy': final_energy,
            'initial_energy': initial_energy,
            'stability_score': stability_score,
            'compression_count': compression_count,
            'avg_compression_strength': avg_compression_strength,
            'migration_count': migration_count,
            'avg_migration_efficiency': avg_migration_efficiency,
            'learning_speed': self._calculate_learning_speed(energy_history),
            'overall_score': overall_score,
            'iterations': len(energy_history),
            'is_real_data': True
        }

    def _calculate_stability(self, energy_history: List[float]) -> float:
        """计算学习稳定性"""
        if len(energy_history) < 100:
            return 0.5

        # 使用最后20%的迭代计算稳定性
        recent_energy = energy_history[-len(energy_history) // 5:]
        stability = 1 / (1 + np.std(recent_energy))
        return min(1.0, stability)

    def _calculate_learning_speed(self, energy_history: List[float]) -> float:
        """计算学习速度"""
        if len(energy_history) < 100:
            return 0.5

        # 前25%迭代的改善速度
        quarter_point = len(energy_history) // 4
        early_improvement = ((energy_history[0] - energy_history[quarter_point]) / energy_history[0] * 100)
        return min(1.0, early_improvement / 25)

    def _calculate_overall_score(self, improvement_percent, stability_score,
                                 compression_count, compression_strength,
                                 migration_count, migration_efficiency) -> float:
        """计算综合评分"""
        energy_score = min(1.0, improvement_percent / 50)
        compression_score = min(1.0, compression_count / 50) * (0.5 + 0.5 * compression_strength)
        migration_score = min(1.0, migration_count / 20) * (0.6 + 0.4 * migration_efficiency)

        return (
                0.4 * energy_score +
                0.25 * stability_score +
                0.2 * compression_score +
                0.15 * migration_score
        )

    def _create_fallback_evaluation(self, semantic_mode: str, training_mode: str, iterations: int) -> Dict:
        """创建回退评估结果"""
        print("⚠️ 使用回退评估数据")

        return {
            'semantic_mode': semantic_mode,
            'training_mode': training_mode,
            'improvement_percent': 15.0,
            'final_energy': 1.3,
            'initial_energy': 1.5,
            'stability_score': 0.6,
            'compression_count': 8,
            'avg_compression_strength': 0.4,
            'migration_count': 5,
            'avg_migration_efficiency': 0.35,
            'learning_speed': 0.5,
            'overall_score': 0.65,
            'iterations': iterations,
            'is_real_data': False
        }

    def _generate_performance_report(self, metrics: Dict, semantic_mode: str, training_mode: str) -> str:
        """生成性能报告"""
        data_source = "真实训练数据" if metrics.get('is_real_data', False) else "模拟数据"

        report = [
            "=" * 70,
            f"模型性能评估报告 ({data_source})",
            f"语义模式: {semantic_mode.upper():<10} 训练模式: {training_mode.upper()}",
            "=" * 70,
            "",
            "📊 核心性能指标:",
            f"  综合评分: {metrics['overall_score']:.3f}/1.000",
            f"  能耗改善: {metrics['improvement_percent']:.2f}%",
            f"  最终能耗: {metrics['final_energy']:.4f}",
            f"  学习稳定性: {metrics['stability_score']:.3f}",
            f"  学习速度: {metrics['learning_speed']:.3f}",
            "",
            "🧠 认知事件统计:",
            f"  压缩事件: {metrics['compression_count']}次",
            f"  平均压缩强度: {metrics['avg_compression_strength']:.3f}",
            f"  迁移事件: {metrics['migration_count']}次",
            f"  平均迁移效率: {metrics['avg_migration_efficiency']:.3f}",
            "",
            "⚙️ 训练配置:",
            f"  迭代次数: {metrics['iterations']}",
            f"  初始能耗: {metrics['initial_energy']:.4f}",
            "=" * 70
        ]

        return "\n".join(report)

    def _save_evaluation_results(self, metrics: Dict, semantic_mode: str,
                                 training_mode: str, iterations: int):
        """保存评估结果"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.results_dir}/real_performance_{semantic_mode}_{training_mode}_{iterations}iter_{timestamp}.csv"

        # 创建DataFrame
        df = pd.DataFrame([metrics])
        df.to_csv(filename, index=False, encoding='utf-8-sig')

        print(f"💾 评估结果已保存: {filename}")

    def compare_real_modes(self, semantic_modes: List[str], training_modes: List[str],
                           iterations: int, concept_set: List[str]) -> pd.DataFrame:
        """比较真实训练模式"""
        print("🔍 开始真实模式性能比较分析")
        print("=" * 60)

        all_results = []

        for semantic_mode in semantic_modes:
            for training_mode in training_modes:
                print(f"\n评估: {semantic_mode} + {training_mode}")

                # 评估该模式
                metrics = self.evaluate_real_training(semantic_mode, training_mode, iterations, concept_set)
                all_results.append(metrics)

        # 创建比较表格
        comparison_df = pd.DataFrame(all_results)

        # 保存比较结果
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        comparison_file = f"{self.results_dir}/real_mode_comparison_{iterations}iter_{timestamp}.csv"
        comparison_df.to_csv(comparison_file, index=False, encoding='utf-8-sig')

        print(f"\n📈 真实模式比较完成!")
        print(f"💾 比较结果已保存: {comparison_file}")

        # 显示比较结果
        self._display_comparison_table(comparison_df)

        return comparison_df

    def _display_comparison_table(self, comparison_df: pd.DataFrame):
        """显示比较表格"""
        if comparison_df.empty:
            return

        print("\n🏆 模式性能排名:")
        print("-" * 80)

        # 按综合评分排序
        ranked_df = comparison_df.sort_values('overall_score', ascending=False)

        for i, (_, row) in enumerate(ranked_df.iterrows()):
            mode_label = f"{row['semantic_mode']}_{row['training_mode']}"
            print(f"{i + 1:2d}. {mode_label:<20} | 评分: {row['overall_score']:.3f} | "
                  f"改善: {row['improvement_percent']:5.1f}% | "
                  f"压缩: {row['compression_count']:2d}次 | "
                  f"迁移: {row['migration_count']:2d}次")


# 使用示例
def demo_real_evaluation():
    """演示真实评估功能"""
    evaluator = CircularFreeEvaluator()

    # 定义测试参数
    semantic_modes = ["chinese", "english"]
    training_modes = ["basic", "ai", "branch", "hybrid"]
    iterations = 3000  # 快速测试
    concept_set = ["机器学习", "深度学习", "神经网络", "数据挖掘", "自然语言处理"]

    print("🧪 真实模型性能评估演示")
    print("=" * 50)

    # 执行模式比较
    comparison_results = evaluator.compare_real_modes(
        semantic_modes, training_modes, iterations, concept_set
    )

    return comparison_results


if __name__ == "__main__":
    demo_real_evaluation()