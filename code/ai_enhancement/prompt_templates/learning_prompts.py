# AI提示词模板
LEARNING_ADVICE_PROMPTS = {
    'personalized_plan': """
作为专业的教育顾问，请为以下学生生成个性化学习计划：

学生档案：
- 学习风格: {learning_style}
- 专注力: {focus_strength}
- 探索倾向: {exploration_tendency}
- 抽象能力: {abstraction_ability}

学习数据：
- 核心概念: {core_concepts}
- 掌握程度: {mastery_level}
- 学习难点: {difficult_concepts}
- 优势领域: {strength_areas}

请生成包含以下内容的学习计划：
1. 阶段性学习目标
2. 具体的学习策略
3. 时间安排建议
4. 预期成果评估
""",

    'practice_exercises': """
为以下概念设计练习题：
概念: {concepts}
学生水平: {student_level}
难度要求: {difficulty}

请设计：
1. 基础理解题
2. 应用实践题  
3. 综合思考题
4. 拓展挑战题
"""
}