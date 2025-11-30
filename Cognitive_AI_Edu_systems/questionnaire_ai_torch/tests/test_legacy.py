# test_legacy.py
from questionnaire_ai_torch import QuestionnaireAnalyzer, InteractiveQuestionnaire

# 测试原有问卷系统
questionnaire = InteractiveQuestionnaire()
user_responses = questionnaire.run_complete_questionnaire()

if user_responses:
    analyzer = QuestionnaireAnalyzer()
    results = analyzer.analyze_complete_questionnaire(user_responses)
    print("传统分析完成")