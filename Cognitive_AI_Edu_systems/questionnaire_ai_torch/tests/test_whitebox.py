# test_whitebox.py
from questionnaire_ai_torch import SemanticQuestionnaireAnalyzer

# 创建测试数据
test_responses = {
    'learning_style': {
        'focus_1': 'A',
        'focus_2': 'A',
        'explore_1': 'B',
        'memory_1': 'B',
        'abstract_1': 'B',
        'cross_1': 'B'
    },
    'concept_descriptions': {
        '机器学习': '机器学习是人工智能的重要分支，通过算法从数据中学习模式并做出预测。',
        '算法': '算法是解决问题的明确步骤序列，包括输入、输出和有限步骤。',
        'Python程序设计': 'Python是一种高级编程语言，以简洁易读的语法和丰富的库支持著称。',
        '数据结构': '数据结构是计算机中组织和存储数据的方式，影响算法的效率。'
    },
    'user_info': {
        'background': '计算机科学',
        'experience_level': '中级',
        'learning_goal': '掌握人工智能核心技术'
    }
}

# 测试白箱分析
analyzer = SemanticQuestionnaireAnalyzer()
results = analyzer.analyze_questionnaire_whitebox(test_responses)

print("=== 白箱分析结果 ===")
print(f"分析成功: {results['success']}")
print(f"分析方法: {results['analysis_method']}")
print(f"置信度: {results['overall_confidence']:.3f}")

# 显示认知参数
cognitive_params = results['components']['learning_style']['parameters']
print("\n=== 认知参数 ===")
for param, value in cognitive_params.items():
    print(f"{param}: {value:.3f}")

# 显示个性化配置
config = results['personalized_config']
print(f"\n=== 推荐策略 ===")
for strategy in config['recommended_strategies']:
    print(f"- {strategy}")