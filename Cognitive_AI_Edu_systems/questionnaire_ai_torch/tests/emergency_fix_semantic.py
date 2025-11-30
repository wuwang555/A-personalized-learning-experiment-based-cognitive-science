# emergency_fix_semantic.py
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from core.semantic_network import EnhancedSemanticConceptNetwork
    import jieba

    print("🚨 紧急修复语义分析问题...")

    # 测试基础功能
    print("1. 测试jieba分词...")
    test_text = "机器学习算法"
    words = list(jieba.cut(test_text))
    print(f"   '{test_text}' -> {words}")

    # 测试语义网络
    print("2. 测试语义网络...")
    network = EnhancedSemanticConceptNetwork()
    network.build_comprehensive_network()

    # 检查概念和关键词
    concepts = list(network.concept_definitions.keys())[:5]
    print("3. 检查概念关键词:")
    for concept in concepts:
        keywords = network.concept_keywords.get(concept, [])
        print(f"   '{concept}': {keywords}")

    # 手动测试相似度计算
    print("4. 手动测试相似度计算...")
    test_concept = concepts[0] if concepts else "机器学习"

    # 手动计算Jaccard相似度
    text_words = set(jieba.cut(test_text))
    concept_words = set(network.concept_keywords.get(test_concept, []))

    print(f"   文本词汇: {text_words}")
    print(f"   概念词汇: {concept_words}")

    intersection = len(text_words.intersection(concept_words))
    union = len(text_words.union(concept_words))
    similarity = intersection / union if union > 0 else 0

    print(f"   相似度: {intersection}/{union} = {similarity:.3f}")

    # 测试概念映射器的关键方法
    print("5. 测试概念映射器核心方法...")
    try:
        from questionnaire_ai_torch.core.semantic_concept_mapper import SemanticConceptMapper

        mapper = SemanticConceptMapper(network)

        # 测试单个概念
        single_similarity = mapper._calculate_text_concept_similarity(test_text, test_concept, None)
        print(f"   单个概念相似度: {single_similarity:.3f}")

    except Exception as e:
        print(f"   ❌ 概念映射器测试失败: {e}")
        import traceback

        traceback.print_exc()

    print("✅ 紧急修复测试完成")

except Exception as e:
    print(f"❌ 紧急修复失败: {e}")
    import traceback

    traceback.print_exc()