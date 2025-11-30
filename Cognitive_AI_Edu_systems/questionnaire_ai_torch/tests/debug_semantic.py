# detailed_debug_semantic.py
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from core.semantic_network import EnhancedSemanticConceptNetwork
    from questionnaire_ai_torch.core.semantic_concept_mapper import SemanticConceptMapper
    import jieba

    print("🧪 详细调试语义网络和概念映射...")

    # 测试语义网络
    network = EnhancedSemanticConceptNetwork()
    network.build_comprehensive_network()

    print(f"概念定义数量: {len(network.concept_definitions)}")
    print(f"概念关键词数量: {len(network.concept_keywords)}")

    # 检查前10个概念的关键词
    concepts = list(network.concept_definitions.keys())[:10]
    print("\n🔍 检查概念关键词:")
    for concept in concepts:
        keywords = network.concept_keywords.get(concept, [])
        definition = network.concept_definitions[concept]['definition'][:50] + "..."
        print(f"  '{concept}': {len(keywords)}个关键词 - 定义: {definition}")
        if keywords:
            print(f"      关键词: {keywords}")

    # 测试概念映射器
    print("\n🧪 测试概念映射器...")
    mapper = SemanticConceptMapper(network)

    # 测试不同的文本
    test_texts = [
        "机器学习算法",
        "人工智能",
        "神经网络",
        "编程",
        "数学建模"
    ]

    for test_text in test_texts:
        print(f"\n🔍 测试文本: '{test_text}'")
        results = mapper.extract_concepts_from_text(test_text, threshold=0.1)  # 降低阈值测试

        if results:
            print(f"✅ 找到 {len(results)} 个相关概念:")
            for concept, score in results[::]:  # 显示前5个
                print(f"  - {concept}: {score:.3f}")
        else:
            print("❌ 未找到相关概念")

            # 手动检查相似度计算
            print("🔍 手动检查相似度计算:")
            for concept in concepts:
                similarity = mapper._calculate_text_concept_similarity(test_text, concept, None)
                if similarity > 0.05:  # 显示所有大于0.05的相似度
                    print(f"  - {concept}: {similarity:.3f}")

except Exception as e:
    print(f"❌ 调试失败: {e}")
    import traceback

    traceback.print_exc()