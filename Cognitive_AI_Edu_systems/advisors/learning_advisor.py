import pandas as pd
import numpy as np
import json
from typing import Dict, List, Any, Tuple
import os


class LearningAdvisor:
    """学习建议生成器 - 负责生成各类学习建议和指导"""

    def __init__(self, saving_config=None, learning_templates=None):
        self.saving_config = saving_config or {}
        self.learning_templates = learning_templates or {}

    def generate_detailed_practice_suggestions(self, concept: str) -> str:
        """获取详细的练习建议"""
        practice_map = {
            '递归': """练习步骤：
        1. 基础递归：斐波那契数列、阶乘计算
        2. 递归思维：汉诺塔问题、树的遍历
        3. 递归优化：记忆化、尾递归优化
        4. 综合应用：分治算法、回溯算法""",

            '迭代': """练习步骤：
        1. 基础迭代：数组遍历、简单循环
        2. 迭代思维：收敛性分析、循环不变式
        3. 迭代优化：算法复杂度分析
        4. 综合应用：数值计算、优化算法""",

            '优化': """练习步骤：
        1. 基础优化：函数极值求解
        2. 约束优化：拉格朗日乘子法
        3. 多目标优化：帕累托最优
        4. 实际应用：工程优化、资源分配""",

            '抽象': """练习步骤：
        1. 模式识别：从具体问题中发现模式
        2. 特征提取：提取问题的本质特征
        3. 模型构建：建立抽象数学模型
        4. 验证应用：在多个场景验证抽象模型""",

            '变换': """练习步骤：
        1. 表示变换：同一问题的不同表示
        2. 坐标变换：坐标系转换练习
        3. 数据变换：数据格式和结构转换
        4. 思维变换：多角度思考问题""",

            '系统思维': """练习步骤：
        1. 系统分析：识别系统组成部分
        2. 关系分析：分析组件间的关系
        3. 动态分析：理解系统演化过程
        4. 整体优化：从系统角度进行优化""",

            '知识迁移': """练习步骤：
        1. 类比学习：在不同领域寻找相似模式
        2. 原理应用：将已知原理应用到新领域
        3. 方法移植：移植成功的问题解决方法
        4. 创新组合：组合不同领域的方法"""
        }

        return practice_map.get(concept,
                                """练习建议：
                        1. 理解概念的核心思想
                        2. 寻找实际应用案例
                        3. 在不同场景中应用
                        4. 总结应用经验和模式""")

    def generate_enhanced_learning_strategy(self, concept: str, rank: int, total: int) -> str:
        """获取增强的学习策略"""
        if rank == 0:
            return """学习策略：
        • 作为知识体系的基石概念
        • 建议深度学习并建立多个应用场景
        • 重点理解其核心思想和本质特征
        • 建立与其他核心概念的强连接"""
        elif rank < 3:
            return """学习策略：
        • 作为核心概念深入学习
        • 理论+实践结合，注重应用
        • 建立跨领域连接
        • 定期复习巩固"""
        elif rank < 6:
            return """学习策略：
        • 在掌握前几个概念后学习
        • 注重实际应用和问题解决
        • 与其他概念建立关联
        • 通过练习加深理解"""
        else:
            return """学习策略：
        • 作为知识体系的扩展概念
        • 按需学习，注重实用性
        • 建立与核心概念的联系
        • 在具体应用中掌握"""

    def generate_expected_mastery_level(self, rank: int) -> str:
        """获取预期掌握程度"""
        if rank == 0:
            return "精通级：能够深刻理解并创造性应用"
        elif rank < 3:
            return "熟练级：能够熟练应用并解决复杂问题"
        elif rank < 6:
            return "掌握级：能够正确应用解决标准问题"
        else:
            return "了解级：理解概念并能基本应用"

    def generate_phase_tasks(self, concepts: List[str], phase_type: str) -> str:
        """获取阶段学习任务"""
        if phase_type == 'foundation':
            tasks = [
                "理解每个概念的核心定义和本质特征",
                "掌握概念间的内在联系和层次结构",
                "完成基础练习巩固概念理解",
                "建立概念与实际问题的联系",
                "制作概念思维导图整理知识结构"
            ]
        elif phase_type == 'application':
            tasks = [
                "分析原理在不同领域的应用模式",
                "完成跨领域应用练习",
                "解决实际问题验证原理有效性",
                "总结原理应用的通用模式",
                "创新性地应用原理解决新问题"
            ]
        else:  # integration
            tasks = [
                "梳理完整知识网络结构",
                "整合不同概念和原理的联系",
                "构建个人知识体系",
                "应用知识体系解决综合性问题",
                "总结学习经验和认知模式"
            ]

        return "\n".join([f"{i + 1}. {task}" for i, task in enumerate(tasks)])

    def generate_learning_resources(self, concepts: List[str]) -> str:
        """获取学习资源建议"""
        resource_map = {
            '递归': "《算法导论》递归章节、LeetCode递归专题",
            '迭代': "数值分析教材、优化理论资料",
            '优化': "《凸优化》、优化算法实践",
            '抽象': "《计算机程序的构造和解释》、抽象思维训练",
            '变换': "线性代数教材、信号处理资料",
            '系统思维': "《系统思考》、复杂系统理论",
            '知识迁移': "《如何学习》、迁移学习论文"
        }

        resources = []
        for concept in concepts[:3]:  # 每个阶段最多3个主要资源
            if concept in resource_map:
                resources.append(f"{concept}: {resource_map[concept]}")
            else:
                resources.append(f"{concept}: 相关教科书和在线课程")

        return "；".join(resources)

    def generate_migration_learning_tips(self, principle: str, efficiency: float, domain_span: float) -> str:
        """获取迁移学习建议"""
        tips = []

        if efficiency > 0.7:
            tips.append("该原理迁移效率很高，可以快速掌握跨领域应用")
        elif efficiency > 0.4:
            tips.append("该原理需要适当练习来掌握跨领域应用")
        else:
            tips.append("该原理需要更多实践来掌握，建议从基础应用开始")

        if domain_span > 2.5:
            tips.append("跨多个领域应用，具有广泛的适用性")
        elif domain_span > 1.5:
            tips.append("在2-3个主要领域有重要应用")
        else:
            tips.append("在特定领域有深度应用")

        if principle in ['递归', '迭代', '优化']:
            tips.append("注重计算思维和问题分解能力的培养")
        elif principle in ['抽象', '变换']:
            tips.append("注重概念理解和多角度思考能力")
        elif principle == '系统思维':
            tips.append("注重整体分析和系统优化能力")

        return "；".join(tips)

    def generate_personalized_plan(self, compression_ranking, migration_ranking) -> List[Dict]:
        """生成个性化学习计划"""
        plan = []

        # 第一阶段：核心概念建立
        if compression_ranking:
            core_concepts = [concept for concept, _, _, _, _, _, _ in compression_ranking[:3]]
            plan.append({
                '学习阶段': '第一阶段（1-2周）',
                '重点目标': '建立核心概念体系',
                '具体内容': f"深度学习: {', '.join(core_concepts)}",
                '预期成果': '掌握知识体系的基础框架',
                '学习建议': '每天专注学习1-2个概念，建立概念间的联系'
            })

        # 第二阶段：原理迁移应用
        if migration_ranking:
            top_principles = [principle for principle, _, _, _, _, _ in migration_ranking[:2]]
            plan.append({
                '学习阶段': '第二阶段（2-3周）',
                '重点目标': '掌握核心原理的跨领域应用',
                '具体内容': f"重点原理: {', '.join(top_principles)}",
                '预期成果': '能够将原理应用到不同领域',
                '学习建议': '通过项目实践来应用原理，注重思维迁移'
            })

        # 第三阶段：知识整合
        if compression_ranking and len(compression_ranking) > 5:
            extension_concepts = [concept for concept, _, _, _, _, _, _ in compression_ranking[3:6]]
            plan.append({
                '学习阶段': '第三阶段（1-2周）',
                '重点目标': '知识整合和系统化',
                '具体内容': f"扩展概念: {', '.join(extension_concepts)}",
                '预期成果': '形成完整的知识网络',
                '学习建议': '进行知识梳理和总结，建立个人知识体系'
            })

        return plan

