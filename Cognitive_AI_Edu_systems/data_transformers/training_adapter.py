"""
data_transformers/training_adapter.py
训练系统适配器 - 将问卷数据适配到训练系统
"""
from typing import Dict, Any, List
from .parameter_validator import ParameterValidator

class TrainingAdapter:
    """训练系统适配器 - 确保训练系统接收正确的数据格式"""

    def __init__(self):
        self.validator = ParameterValidator()

    def adapt_questionnaire_for_training(self, questionnaire_results: Dict) -> Dict:
        """将问卷结果适配到训练系统"""
        print("🔄 适配问卷数据到训练系统...")

        try:
            # 🎯 深度验证问卷数据
            print("📊 输入问卷数据结构:")
            self.validator.debug_data_structure(questionnaire_results, "questionnaire_results")

            validated_data = self.validator.validate_complete_questionnaire_data(questionnaire_results)

            # 🎯 提取学习参数
            learning_parameters = self._extract_training_parameters(validated_data)

            # 🎯 生成训练配置
            training_config = {
                'learning_profile': learning_parameters,
                'concepts': self._extract_training_concepts(validated_data),
                'personalized': True,
                'questionnaire_results': validated_data,
                'understanding_consistency': validated_data.get('components', {}).get('learning_style', {}).get('understanding_consistency', 0.7),
                'network_features': validated_data.get('enhanced_data', {}).get('network_analysis', {}),
                'learning_path': validated_data.get('enhanced_data', {}).get('learning_path', {})
            }

            print("✅ 训练数据适配完成")
            print("📊 输出训练配置:")
            self.validator.debug_data_structure(training_config, "training_config")

            return training_config

        except Exception as e:
            print(f"❌ 训练数据适配失败: {e}")
            import traceback
            traceback.print_exc()
            return self._create_fallback_training_config()

    def _extract_training_parameters(self, questionnaire_data: Dict) -> Dict[str, float]:
        """提取训练参数"""
        print("🔍 提取训练参数...")

        # 优先级1: 增强数据中的最终参数
        enhanced_data = questionnaire_data.get('enhanced_data', {})
        if 'final_parameters' in enhanced_data:
            print("  📍 使用 enhanced_data.final_parameters")
            return self.validator.validate_learning_parameters(
                enhanced_data['final_parameters'], "training.final_parameters"
            )

        # 优先级2: 学习风格参数
        components = questionnaire_data.get('components', {})
        learning_style = components.get('learning_style', {})
        if 'parameters' in learning_style:
            print("  📍 使用 components.learning_style.parameters")
            return self.validator.validate_learning_parameters(
                learning_style['parameters'], "training.learning_style_parameters"
            )

        # 优先级3: 默认参数
        print("  ⚠️ 未找到训练参数，使用默认参数")
        return self.validator.get_default_parameters()


    def _extract_training_concepts(self, questionnaire_data: Dict) -> List[str]:
        """提取训练概念"""
        concepts = []

        # 从增强数据中提取
        enhanced_data = questionnaire_data.get('enhanced_data', {})
        if 'analyzed_concepts' in enhanced_data:
            concepts.extend(enhanced_data['analyzed_concepts'])

        # 从学习路径中提取
        learning_path = enhanced_data.get('learning_path', {})
        if 'recommended_concepts' in learning_path:
            concepts.extend(learning_path['recommended_concepts'])

        # 去重并限制数量
        unique_concepts = list(set(concepts))
        final_concepts = unique_concepts[:15] if unique_concepts else ['机器学习', '算法', '神经网络', '数据结构']

        print(f"  📚 提取到 {len(final_concepts)} 个训练概念")
        return final_concepts

    def _create_fallback_training_config(self) -> Dict:
        """创建回退训练配置"""
        return {
            'learning_profile': self.validator.get_default_parameters(),
            'concepts': ['机器学习', '算法', '神经网络', '数据结构'],
            'personalized': False,
            'error': 'training_adaptation_failed'
        }

    def prepare_training_custom_config(self, questionnaire_results: Dict, training_mode: str) -> Dict:
        """准备训练自定义配置"""
        print(f"🔄 准备 {training_mode} 训练自定义配置...")

        validated_data = self.validator.validate_complete_questionnaire_data(questionnaire_results)

        custom_config = {
            'enhanced_questionnaire_analysis': {
                'method': validated_data.get('analysis_method', 'enhanced_semantic_network'),
                'confidence': validated_data.get('overall_confidence', 0.5),
                'style_classification': validated_data.get('components', {}).get('learning_style', {}).get('style_classification', 'balanced'),
                'understanding_consistency': validated_data.get('components', {}).get('learning_style', {}).get('understanding_consistency', 0.7)
            }
        }

        # 基于训练模式添加特定配置
        if training_mode == 'ai':
            custom_config.update(self._prepare_ai_training_config(validated_data))
        elif training_mode == 'branch':
            custom_config.update(self._prepare_branch_training_config(validated_data))
        elif training_mode == 'hybrid':
            custom_config.update(self._prepare_hybrid_training_config(validated_data))

        print(f"✅ {training_mode} 训练自定义配置准备完成")
        return custom_config

    def _prepare_ai_training_config(self, validated_data: Dict) -> Dict:
        """准备AI训练配置"""
        return {
            'learning_parameters': self._extract_training_parameters(validated_data),
            'personalized_strategies': validated_data.get('personalized_config', {}).get('recommended_strategies', [])
        }

    def _prepare_branch_training_config(self, validated_data: Dict) -> Dict:
        """准备分支训练配置"""
        return {
            'learning_focus': validated_data.get('personalized_config', {}).get('focus_areas', [])[:3]
        }

    def _prepare_hybrid_training_config(self, validated_data: Dict) -> Dict:
        """准备混合训练配置"""
        return {
            'difficulty_adjustment': validated_data.get('personalized_config', {}).get('difficulty_adjustment', 1.0),
            'learning_pace': validated_data.get('personalized_config', {}).get('learning_pace', 'standard')
        }