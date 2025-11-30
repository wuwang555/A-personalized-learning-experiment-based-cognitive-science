# safe_data_transformer.py
"""
安全数据转换器 - 类型安全的增强问卷到训练系统转换
"""

from typing import Dict, Any, List, Optional
import copy


class SafeDataTransformer:
    """安全数据转换器 - 解决 _ensure_numeric_parameters 问题"""

    def __init__(self):
        from data_diagnosis_tool import DataFlowDiagnoser
        self.diagnoser = DataFlowDiagnoser()
        self.conversion_log = []

    def create_safe_data_pipeline(self) -> List[callable]:
        """创建安全数据管道"""
        return [
            self.stage1_object_detection,
            self.stage2_emergency_cleaning,
            self.stage3_parameter_extraction,
            self.stage4_type_validation,
            self.stage5_contract_compliance
        ]

    def transform_enhanced_to_training_safe(self, enhanced_report: Dict) -> Dict:
        """安全转换增强问卷数据到训练格式"""
        print("\n🛡️ 启动安全数据转换管道...")

        try:
            # 阶段0: 数据诊断
            diagnosis_report = self.diagnoser.generate_diagnosis_report(enhanced_report)
            print(diagnosis_report)

            # 执行安全管道
            pipeline = self.create_safe_data_pipeline()
            current_data = copy.deepcopy(enhanced_report)

            for i, stage in enumerate(pipeline):
                stage_name = stage.__name__
                print(f"\n🔧 阶段 {i + 1}/{len(pipeline)}: {stage_name}")
                current_data = stage(current_data)

                if current_data is None:
                    print(f"❌ 阶段 {stage_name} 失败，使用紧急回退")
                    return self.emergency_fallback_pipeline(enhanced_report)

            print("✅ 安全数据转换完成!")
            return current_data

        except Exception as e:
            print(f"❌ 安全转换失败: {e}")
            import traceback
            traceback.print_exc()
            return self.emergency_fallback_pipeline(enhanced_report)

    def stage1_object_detection(self, data: Dict) -> Dict:
        """阶段1: 对象检测和标记"""
        detected_objects = self._find_problem_objects(data)

        if detected_objects:
            print(f"  发现 {len(detected_objects)} 个问题对象:")
            for obj_path in detected_objects:
                print(f"    🚨 {obj_path}")

        # 添加检测标记
        data['_conversion_metadata'] = {
            'problem_objects_detected': len(detected_objects),
            'detected_object_paths': detected_objects,
            'conversion_stage': 'object_detection'
        }

        return data

    def stage2_emergency_cleaning(self, data: Dict) -> Dict:
        """阶段2: 紧急对象清理"""
        print("  执行紧急对象清理...")

        # 深度清理问题对象
        cleaned_data = self._deep_clean_problem_objects(data)

        # 验证清理结果
        remaining_objects = self._find_problem_objects(cleaned_data)
        if remaining_objects:
            print(f"  ⚠️ 清理后仍有 {len(remaining_objects)} 个问题对象")
        else:
            print("  ✅ 所有问题对象已清理")

        cleaned_data['_conversion_metadata']['conversion_stage'] = 'emergency_cleaning'
        cleaned_data['_conversion_metadata']['remaining_objects_after_cleaning'] = len(remaining_objects)

        return cleaned_data

    def stage3_parameter_extraction(self, data: Dict) -> Dict:
        """阶段3: 参数提取和标准化"""
        print("  提取和标准化参数...")

        # 提取最终参数
        final_parameters = self._safe_extract_final_parameters(data)
        data['final_parameters'] = final_parameters

        # 提取学习风格参数
        learning_style_params = self._safe_extract_learning_style_parameters(data)
        if 'learning_style' in data:
            if isinstance(data['learning_style'], dict):
                data['learning_style']['parameters'] = learning_style_params
            else:
                # 如果learning_style不是字典，重建它
                data['learning_style'] = {
                    'parameters': learning_style_params,
                    'style': 'balanced',
                    'style_description': '平衡型学习者'
                }

        data['_conversion_metadata']['conversion_stage'] = 'parameter_extraction'
        data['_conversion_metadata']['parameters_extracted'] = True

        return data

    def stage4_type_validation(self, data: Dict) -> Dict:
        """阶段4: 类型验证"""
        print("  验证数据类型...")

        # 验证关键字段类型
        validation_issues = self._validate_critical_fields(data)

        if validation_issues:
            print(f"  ⚠️ 发现 {len(validation_issues)} 个类型问题:")
            for issue in validation_issues:
                print(f"    - {issue}")

            # 尝试修复问题
            data = self._fix_type_issues(data, validation_issues)

        data['_conversion_metadata']['conversion_stage'] = 'type_validation'
        data['_conversion_metadata']['validation_issues'] = validation_issues

        return data

    def stage5_contract_compliance(self, data: Dict) -> Dict:
        """阶段5: 契约合规性检查"""
        print("  检查数据契约合规性...")

        # 移除转换元数据
        if '_conversion_metadata' in data:
            del data['_conversion_metadata']

        # 确保符合训练系统契约
        training_data = self._ensure_training_contract(data)

        print("  ✅ 数据契约合规性检查完成")
        return training_data

    def _find_problem_objects(self, data: Any, path: str = "root") -> List[str]:
        """查找问题对象"""
        problem_paths = []

        if hasattr(data, '_ensure_numeric_parameters'):
            problem_paths.append(path)

        if isinstance(data, dict):
            for key, value in data.items():
                new_path = f"{path}.{key}" if path != "root" else key
                problem_paths.extend(self._find_problem_objects(value, new_path))
        elif isinstance(data, (list, tuple)):
            for i, item in enumerate(data):
                new_path = f"{path}[{i}]"
                problem_paths.extend(self._find_problem_objects(item, new_path))

        return problem_paths

    def _deep_clean_problem_objects(self, data: Any) -> Any:
        """深度清理问题对象"""
        if hasattr(data, '_ensure_numeric_parameters'):
            # 清理问题对象，提取有用数据
            return self._extract_data_from_problem_object(data)

        if isinstance(data, dict):
            cleaned_dict = {}
            for key, value in data.items():
                cleaned_dict[key] = self._deep_clean_problem_objects(value)
            return cleaned_dict

        if isinstance(data, (list, tuple)):
            cleaned_list = []
            for item in data:
                cleaned_list.append(self._deep_clean_problem_objects(item))
            return cleaned_list if isinstance(data, list) else tuple(cleaned_list)

        return data

    def _extract_data_from_problem_object(self, obj: Any) -> Dict:
        """从问题对象中提取数据"""
        extracted_data = {}

        # 尝试从常见属性提取数据
        extraction_sources = [
            'parameters', 'final_parameters', 'learning_parameters',
            'baseline_parameters', 'params', 'param_dict'
        ]

        for attr in extraction_sources:
            if hasattr(obj, attr):
                value = getattr(obj, attr)
                if isinstance(value, dict):
                    extracted_data[attr] = value
                    print(f"    ✅ 从 {attr} 提取数据")

        # 如果没有任何参数属性，尝试从 __dict__ 提取
        if not extracted_data and hasattr(obj, '__dict__'):
            for key, value in obj.__dict__.items():
                if not key.startswith('_') and isinstance(value, (dict, int, float, str, list)):
                    extracted_data[key] = value

        # 如果还是空的，返回一个标记
        if not extracted_data:
            extracted_data = {'_object_cleaned': True, 'original_type': type(obj).__name__}

        return extracted_data

    def _safe_extract_final_parameters(self, data: Dict) -> Dict[str, float]:
        """安全提取最终参数"""
        # 优先级1: final_parameters
        if 'final_parameters' in data:
            params = data['final_parameters']
            if isinstance(params, dict):
                return self._ensure_numeric_parameters_safe(params)
            elif hasattr(params, 'parameters'):
                # 如果是对象，尝试提取parameters属性
                return self._ensure_numeric_parameters_safe(params.parameters)

        # 优先级2: learning_style.parameters
        if 'learning_style' in data:
            learning_style = data['learning_style']
            if isinstance(learning_style, dict) and 'parameters' in learning_style:
                params = learning_style['parameters']
                if isinstance(params, dict):
                    return self._ensure_numeric_parameters_safe(params)
            elif hasattr(learning_style, 'parameters'):
                # 如果是对象，尝试提取parameters属性
                return self._ensure_numeric_parameters_safe(learning_style.parameters)

        # 优先级3: 增强数据中的参数
        if 'enhanced_data' in data and isinstance(data['enhanced_data'], dict):
            enhanced_data = data['enhanced_data']
            if 'final_parameters' in enhanced_data:
                params = enhanced_data['final_parameters']
                if isinstance(params, dict):
                    return self._ensure_numeric_parameters_safe(params)

        # 回退: 默认参数
        print("  ⚠️ 未找到参数，使用默认参数")
        return self._get_default_parameters()

    def _safe_extract_learning_style_parameters(self, data: Dict) -> Dict[str, float]:
        """安全提取学习风格参数"""
        if 'learning_style' in data:
            learning_style = data['learning_style']
            if isinstance(learning_style, dict) and 'parameters' in learning_style:
                params = learning_style['parameters']
                if isinstance(params, dict):
                    return self._ensure_numeric_parameters_safe(params)
            elif hasattr(learning_style, 'parameters'):
                # 如果是对象，尝试提取parameters属性
                return self._ensure_numeric_parameters_safe(learning_style.parameters)

        # 回退到最终参数或默认参数
        final_params = self._safe_extract_final_parameters(data)
        return final_params if final_params else self._get_default_parameters()

    def _ensure_numeric_parameters_safe(self, parameters: Dict) -> Dict[str, float]:
        """安全确保参数为数值类型"""
        safe_parameters = {}

        param_defaults = {
            'focus_strength': 0.5,
            'exploration_tendency': 0.5,
            'memory_persistence': 0.55,
            'abstraction_ability': 0.55,
            'cross_domain_facility': 0.5
        }

        for param, default in param_defaults.items():
            value = parameters.get(param, default)
            if isinstance(value, (int, float)):
                safe_parameters[param] = max(0.1, min(0.9, float(value)))
            else:
                print(f"    ⚠️ 参数 {param} 类型错误: {type(value)}，使用默认值 {default}")
                safe_parameters[param] = default

        return safe_parameters

    def _validate_critical_fields(self, data: Dict) -> List[str]:
        """验证关键字段类型"""
        issues = []

        critical_fields = {
            'final_parameters': dict,
            'learning_style': (dict, str),  # 允许dict或str（清理后的标记）
            'concept_understanding': dict,
            'recommendations': dict
        }

        for field, expected_type in critical_fields.items():
            if field in data:
                actual_value = data[field]
                if not isinstance(actual_value, expected_type):
                    # 如果是清理后的对象标记，也允许
                    if field == 'learning_style' and isinstance(actual_value,
                                                                dict) and '_object_cleaned' in actual_value:
                        continue
                    issues.append(f"{field}: 期望 {expected_type.__name__}, 实际 {type(actual_value).__name__}")

        return issues

    def _fix_type_issues(self, data: Dict, issues: List[str]) -> Dict:
        """修复类型问题"""
        fixed_data = data.copy()

        for issue in issues:
            field = issue.split(':')[0]

            if field == 'final_parameters' and not isinstance(data.get('final_parameters'), dict):
                fixed_data['final_parameters'] = self._get_default_parameters()

            elif field == 'learning_style' and not isinstance(data.get('learning_style'), (dict, str)):
                fixed_data['learning_style'] = {
                    'style': 'balanced',
                    'parameters': self._get_default_parameters(),
                    'style_description': '平衡型学习者'
                }

        return fixed_data

    def _ensure_training_contract(self, data: Dict) -> Dict:
        """确保符合训练系统数据契约"""
        training_contract = {
            'learning_profile': self._safe_extract_final_parameters(data),
            'concepts': data.get('analyzed_concepts', ['机器学习', '算法', '神经网络', '数据结构']),
            'personalized': True,
            'questionnaire_results': data,
            'understanding_consistency': data.get('concept_understanding', {}).get('overall_understanding', 0.7),
            'network_features': data.get('network_analysis', {}),
            'learning_path': data.get('learning_path', {})
        }

        return training_contract

    def _get_default_parameters(self) -> Dict[str, float]:
        """获取默认参数"""
        return {
            'focus_strength': 0.5,
            'exploration_tendency': 0.5,
            'memory_persistence': 0.55,
            'abstraction_ability': 0.55,
            'cross_domain_facility': 0.5
        }

    def emergency_fallback_pipeline(self, enhanced_report: Dict) -> Dict:
        """紧急回退管道"""
        print("\n🚨 启动紧急回退管道...")

        # 直接从原始数据中提取关键信息
        fallback_data = {
            'learning_profile': self._get_default_parameters(),
            'concepts': self._extract_concepts_emergency(enhanced_report),
            'personalized': False,
            'questionnaire_results': enhanced_report,
            'fallback_mode': True,
            'fallback_reason': 'safe_transformation_failed'
        }

        print("✅ 紧急回退管道完成")
        return fallback_data

    def _extract_concepts_emergency(self, data: Dict) -> List[str]:
        """紧急提取概念列表"""
        concepts = []

        # 尝试从多个位置提取概念
        potential_sources = [
            data.get('analyzed_concepts', []),
            list(data.get('concept_understanding', {}).get('concept_scores', {}).keys()),
            data.get('learning_path', {}).get('recommended_concepts', [])
        ]

        for source in potential_sources:
            if isinstance(source, list) and source:
                concepts.extend(source)

        # 去重并限制数量
        unique_concepts = list(set(concepts))
        return unique_concepts[:10] if unique_concepts else ['机器学习', '算法', '神经网络', '数据结构']