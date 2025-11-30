# correct_semantic_test.py
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from core.semantic_network import EnhancedSemanticConceptNetwork
    from questionnaire_ai_torch.core.semantic_concept_mapper import SemanticConceptMapper

    print("🎯 测试正确的语义分析流程...")

    # 初始化
    network = EnhancedSemanticConceptNetwork()
    network.build_comprehensive_network()
    mapper = SemanticConceptMapper(network)

    print("✅ 组件初始化完成")

    # 阶段1：学习目标收集 - 使用概念名称匹配
    print("\n1. 🎯 学习目标收集阶段 (概念名称匹配)")
    learning_goals = [
        "我想学习机器学习算法",
        "对人工智能和神经网络感兴趣",
        "需要掌握编程和数据结构",
        "想了解数学建模和数据分析"
    ]

    for goal in learning_goals:
        print(f"\n🔍 学习目标: '{goal}'")
        concepts = mapper.extract_concept_names_from_text(goal, top_k=5)
        if concepts:
            print(f"   匹配概念: {[concept for concept, score in concepts]}")
        else:
            print("   未匹配到概念")

    # 阶段2：概念理解评估 - 使用语义相似度
    print("\n2. 📚 概念理解评估阶段 (语义相似度)")
    concept_descriptions = {
        "机器学习": "机器学习是通过数据训练模型来预测结果的技术，包括监督学习和无监督学习",
        "算法": "算法是解决问题的明确步骤序列，需要考虑时间复杂度和空间复杂度",
        "神经网络": "神经网络模仿人脑神经元结构，通过多层处理进行模式识别"
    }

    for concept, description in concept_descriptions.items():
        print(f"\n🔍 概念理解: '{concept}'")
        print(f"   描述: '{description}'")
        concepts = mapper.extract_concepts_from_text(description, concept, threshold=0.1, top_k=3)
        if concepts:
            print(f"   语义相关概念: {[f'{c}({s:.2f})' for c, s in concepts]}")
        else:
            print("   未找到语义相关概念")

    print("\n✅ 正确的语义分析流程测试完成")

except Exception as e:
    print(f"❌ 测试失败: {e}")
    import traceback

    traceback.print_exc()