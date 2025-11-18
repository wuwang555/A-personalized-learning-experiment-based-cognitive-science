"""
评估运行器 - 使用无循环依赖的版本
"""
import sys
import os

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)

from utils.evaluators.lightweight_evaluator import CircularFreeEvaluator
from unitary.interaction_handler import InteractionHandler


class EvaluationRunner:
    """评估运行器"""

    def __init__(self):
        self.evaluator = CircularFreeEvaluator()
        self.interaction = InteractionHandler()

    def run_evaluation(self):
        """运行评估流程"""
        print("🚀 启动模型性能评估系统 (无循环依赖版本)")
        print("=" * 50)

        # 获取用户配置
        semantic_mode = self.interaction.get_semantic_mode_input()
        training_mode = self.interaction.get_training_mode_input()
        concept_type = self.interaction.get_concept_type_input()
        iterations = self.interaction.get_iterations_input()

        # 获取概念集 - 延迟导入
        try:
            from unitary.trainer_unitary.training_utils import TrainingUtils
            concept_set = TrainingUtils.get_concept_set(concept_type)
        except ImportError:
            # 回退方案
            concept_set = ["机器学习", "深度学习", "神经网络", "数据挖掘", "自然语言处理"]

        print(f"\n📋 评估配置:")
        print(f"   语义模式: {semantic_mode}")
        print(f"   训练模式: {training_mode}")
        print(f"   概念规模: {concept_type} ({len(concept_set)}个概念)")
        print(f"   迭代次数: {iterations}")
        print("=" * 50)

        # 执行评估
        if training_mode == "all":
            # 评估所有模式
            semantic_modes = ["chinese", "english"]
            training_modes = ["basic", "ai", "branch", "hybrid"]
            results = self.evaluator.compare_real_modes(semantic_modes, training_modes, iterations, concept_set)
        else:
            # 评估单个模式
            results = self.evaluator.evaluate_real_training(semantic_mode, training_mode, iterations, concept_set)

        print("\n✅ 评估完成!")
        return results


def main():
    """主函数"""
    runner = EvaluationRunner()
    runner.run_evaluation()


if __name__ == "__main__":
    main()