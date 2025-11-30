"""
参数映射器
将问卷回答转换为学习风格参数
"""

import numpy as np
from typing import Dict, List, Any
from questionnaire_ai_torch.data.question_bank import ANSWER_MAPPING_RULES


class ParameterMapper:
    """学习风格参数映射器"""

    def __init__(self):
        self.mapping_rules = ANSWER_MAPPING_RULES
        self.base_parameters = {
            'focus_strength': 0.5,
            'exploration_tendency': 0.5,
            'memory_persistence': 0.5,
            'abstraction_ability': 0.5,
            'cross_domain_facility': 0.5
        }

    def map_learning_style_responses(self, responses: Dict[str, Any]) -> Dict[str, float]:
        """
        映射学习风格问卷回答到参数

        Args:
            responses: 用户问卷回答字典
                {
                    'focus_1': 'A',
                    'focus_2': 'B',
                    'explore_1': 'C',
                    ...
                }

        Returns:
            学习风格参数字典
        """
        # 初始化参数计数器
        param_sums = {key: [] for key in self.base_parameters.keys()}

        # 处理每个问题的回答
        for question_id, answer in responses.items():
            if question_id in self.mapping_rules and answer in self.mapping_rules[question_id]:
                mapping = self.mapping_rules[question_id][answer]

                # 累加参数值
                for param, value in mapping.items():
                    param_sums[param].append(value)

        # 计算最终参数值
        final_params = {}
        for param, values in param_sums.items():
            if values:
                # 使用加权平均
                final_params[param] = np.mean(values)
            else:
                # 如果没有相关回答，使用基准值
                final_params[param] = self.base_parameters[param]

        return self._normalize_parameters(final_params)

    def map_learning_style_answers(self, responses: Dict[str, Any]) -> Dict[str, float]:
        """
        兼容方法：映射学习风格问卷回答到参数
        此方法与 map_learning_style_responses 功能相同
        """
        return self.map_learning_style_responses(responses)

    def _normalize_parameters(self, params: Dict[str, float]) -> Dict[str, float]:
        """归一化参数值到合理范围"""
        normalized = {}

        for param, value in params.items():
            # 确保参数在0.1-0.9范围内，避免极端值
            normalized_value = max(0.1, min(0.9, value))

            # 对特定参数进行微调
            if param == 'focus_strength' and normalized_value > 0.8:
                # 高专注力可能伴随较低的探索倾向
                if 'exploration_tendency' in params and params['exploration_tendency'] > 0.7:
                    normalized_value *= 0.9

            normalized[param] = round(normalized_value, 3)

        return normalized


    def calculate_consistency_score(self, responses: Dict[str, Any]) -> float:
        """计算回答一致性分数"""
        if not responses:
            return 0.0

        # 检查相关问题的回答一致性
        consistency_checks = []

        # 示例：检查专注力相关问题的一致性
        focus_answers = []
        for qid, answer in responses.items():
            if 'focus' in qid:
                focus_answers.append(answer)

        if len(focus_answers) > 1:
            # 简单的相似度检查
            unique_answers = len(set(focus_answers))
            consistency_checks.append(1.0 - (unique_answers - 1) / len(focus_answers))

        # 如果没有足够的检查项，返回默认值
        if not consistency_checks:
            return 0.7  # 默认中等一致性

        return round(np.mean(consistency_checks), 3)

    def generate_learning_profile_report(self, params: Dict[str, float]) -> Dict[str, Any]:
        """生成学习风格分析报告"""
        report = {
            'parameters': params,
            'learning_style': self._classify_learning_style(params),
            'strengths': self._identify_strengths(params),
            'recommendations': self._generate_recommendations(params)
        }
        return report

    def _classify_learning_style(self, params: Dict[str, float]) -> str:
        """分类学习风格"""
        focus = params.get('focus_strength', 0.5)
        explore = params.get('exploration_tendency', 0.5)

        if focus > 0.7 and explore < 0.4:
            return "深度专注型"
        elif focus < 0.4 and explore > 0.7:
            return "广泛探索型"
        elif focus > 0.6 and explore > 0.6:
            return "平衡综合型"
        else:
            return "灵活适应型"

    def _identify_strengths(self, params: Dict[str, float]) -> List[str]:
        """识别学习优势"""
        strengths = []

        if params.get('focus_strength', 0) > 0.7:
            strengths.append("深度专注能力")
        if params.get('exploration_tendency', 0) > 0.7:
            strengths.append("广泛探索兴趣")
        if params.get('abstraction_ability', 0) > 0.7:
            strengths.append("抽象思维能力")
        if params.get('cross_domain_facility', 0) > 0.7:
            strengths.append("跨领域迁移能力")
        if params.get('memory_persistence', 0) > 0.7:
            strengths.append("持久记忆能力")

        return strengths if strengths else ["均衡学习能力"]

    def _generate_recommendations(self, params: Dict[str, float]) -> List[str]:
        """生成个性化学习建议"""
        recommendations = []

        # 基于参数生成针对性建议
        if params.get('focus_strength', 0) < 0.4:
            recommendations.append("建议采用番茄工作法提升专注力")

        if params.get('exploration_tendency', 0) < 0.4:
            recommendations.append("尝试多角度学习，拓展知识广度")

        if params.get('abstraction_ability', 0) < 0.4:
            recommendations.append("多进行模式识别和原理归纳练习")

        if params.get('cross_domain_facility', 0) < 0.4:
            recommendations.append("尝试在不同学科间建立联系")

        return recommendations if recommendations else ["保持当前学习策略，定期反思调整"]


# 简易使用示例
def create_sample_questionnaire():
    """创建示例问卷回答"""
    return {
        'focus_1': 'A',  # 深度钻研
        'focus_2': 'A',  # 长时间集中
        'explore_1': 'B',  # 快速浏览框架
        'explore_2': ['A', 'C'],  # 结构清晰教材 + 互动工具
        'memory_1': 'B',  # 理解原理
        'abstract_1': 'B',  # 寻找通用模式
        'cross_1': 'B'  # 学科间有深层次联系
    }


if __name__ == "__main__":
    # 测试参数映射器
    mapper = ParameterMapper()
    sample_responses = create_sample_questionnaire()

    params = mapper.map_learning_style_responses(sample_responses)
    consistency = mapper.calculate_consistency_score(sample_responses)
    report = mapper.generate_learning_profile_report(params)

    print("=== 问卷分析结果 ===")
    print(f"参数: {params}")
    print(f"一致性: {consistency}")
    print(f"学习风格: {report['learning_style']}")
    print(f"优势: {', '.join(report['strengths'])}")
    print(f"建议: {', '.join(report['recommendations'])}")
