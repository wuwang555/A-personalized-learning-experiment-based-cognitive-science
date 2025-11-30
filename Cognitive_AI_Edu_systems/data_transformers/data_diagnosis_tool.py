# data_diagnosis_tool.py
"""
数据流诊断工具 - 精确识别增强问卷到训练系统的数据转换问题
"""

import sys
import inspect
from typing import Dict, Any, List, Set
import traceback


class DataFlowDiagnoser:
    """数据流诊断器 - 专门解决 _ensure_numeric_parameters 问题"""

    def __init__(self):
        self.problem_objects = set()
        self.type_mapping = {}
        self.conversion_issues = []

    def diagnose_enhanced_questionnaire_output(self, enhanced_report: Dict) -> Dict:
        """诊断增强问卷输出数据结构"""
        print("\n" + "🔍" * 20)
        print("  增强问卷输出诊断")
        print("🔍" * 20)

        diagnosis = {
            'structure_analysis': {},
            'problem_objects': [],
            'type_violations': [],
            'recommendations': []
        }

        # 1. 深度分析数据结构
        self._deep_analyze_structure(enhanced_report, "enhanced_report", diagnosis)

        # 2. 检查数据契约合规性
        self._check_data_contract(enhanced_report, diagnosis)

        # 3. 生成建议
        if diagnosis['problem_objects'] or diagnosis['type_violations']:
            diagnosis['recommendations'] = self._generate_recommendations(diagnosis)

        return diagnosis

    def _deep_analyze_structure(self, data: Any, path: str, diagnosis: Dict, depth: int = 0):
        """深度分析数据结构"""
        if depth > 5:  # 防止无限递归
            return

        indent = "  " * depth
        current_type = type(data).__name__

        # 记录类型信息
        if path not in diagnosis['structure_analysis']:
            diagnosis['structure_analysis'][path] = {
                'type': current_type,
                'value_preview': str(data)[:100] if data else str(data),
                'has_ensure_numeric': False
            }

        # 检查 _ensure_numeric_parameters
        if hasattr(data, '_ensure_numeric_parameters'):
            diagnosis['structure_analysis'][path]['has_ensure_numeric'] = True
            print(f"{indent}🚨 发现问题对象: {path} (类型: {current_type})")

            # 分析问题对象
            obj_info = self._analyze_problem_object(data, path)
            diagnosis['problem_objects'].append(obj_info)

        # 递归分析字典和列表
        if isinstance(data, dict):
            for key, value in data.items():
                new_path = f"{path}.{key}" if path != "enhanced_report" else f"enhanced_report['{key}']"
                self._deep_analyze_structure(value, new_path, diagnosis, depth + 1)
        elif isinstance(data, (list, tuple)):
            for i, item in enumerate(data[:3]):  # 只检查前3个元素
                new_path = f"{path}[{i}]"
                self._deep_analyze_structure(item, new_path, diagnosis, depth + 1)

    def _analyze_problem_object(self, obj: Any, path: str) -> Dict:
        """分析问题对象"""
        obj_info = {
            'path': path,
            'type': type(obj).__name__,
            'attributes': [],
            'methods': [],
            'parameters_source': None
        }

        try:
            # 检查对象属性
            if hasattr(obj, '__dict__'):
                for attr_name, attr_value in obj.__dict__.items():
                    obj_info['attributes'].append({
                        'name': attr_name,
                        'type': type(attr_value).__name__,
                        'value_preview': str(attr_value)[:50]
                    })

            # 检查方法
            for method_name in dir(obj):
                if not method_name.startswith('_'):
                    method = getattr(obj, method_name)
                    if callable(method):
                        obj_info['methods'].append(method_name)

            # 检查参数来源
            obj_info['parameters_source'] = self._find_parameters_source(obj)

        except Exception as e:
            obj_info['error'] = f"分析失败: {e}"

        return obj_info

    def _find_parameters_source(self, obj: Any) -> str:
        """查找参数来源"""
        potential_sources = [
            ('parameters', 'parameters属性'),
            ('final_parameters', 'final_parameters属性'),
            ('learning_parameters', 'learning_parameters属性'),
            ('baseline_parameters', 'baseline_parameters属性'),
            ('_parameters', '私有_parameters属性')
        ]

        for attr_name, source_desc in potential_sources:
            if hasattr(obj, attr_name):
                attr_value = getattr(obj, attr_name)
                if isinstance(attr_value, dict):
                    return f"{source_desc} (类型: {type(attr_value).__name__})"

        return "未找到参数属性"

    def _check_data_contract(self, data: Dict, diagnosis: Dict):
        """检查数据契约合规性 - 修复嵌套字典问题"""
        contract_violations = []

        # 定义期望的数据契约 - 只检查顶层字段类型
        expected_contract = {
            'learning_style': (dict, type(None)),  # 允许字典或None
            'final_parameters': (dict, type(None)),
            'concept_understanding': (dict, type(None)),
            'recommendations': (dict, type(None)),
            'network_analysis': (dict, type(None)),
            'analyzed_concepts': (list, type(None)),
            'learning_path': (dict, type(None))
        }

        for key, expected_types in expected_contract.items():
            if key in data:
                actual_value = data[key]
                if not isinstance(actual_value, expected_types):
                    contract_violations.append({
                        'field': key,
                        'expected': [t.__name__ for t in expected_types],
                        'actual': type(actual_value).__name__,
                        'value': str(actual_value)[:100]
                    })

        diagnosis['type_violations'] = contract_violations

    def _generate_recommendations(self, diagnosis: Dict) -> List[str]:
        """生成修复建议"""
        recommendations = []

        if diagnosis['problem_objects']:
            recommendations.append("🚨 发现包含 _ensure_numeric_parameters 的对象，需要进行对象清理")
            for obj in diagnosis['problem_objects']:
                recommendations.append(f"   - 清理对象: {obj['path']} (类型: {obj['type']})")
                if obj['parameters_source']:
                    recommendations.append(f"     参数来源: {obj['parameters_source']}")

        if diagnosis['type_violations']:
            recommendations.append("📊 发现数据类型违反契约:")
            for violation in diagnosis['type_violations']:
                recommendations.append(
                    f"   - {violation['field']}: 期望 {violation['expected']}, 实际 {violation['actual']}")

        # 添加具体修复建议
        if any('learning_style' in obj['path'] for obj in diagnosis['problem_objects']):
            recommendations.append("💡 修复建议: 从 learning_style 对象中提取 parameters 字典")

        if any('final_parameters' in obj['path'] for obj in diagnosis['problem_objects']):
            recommendations.append("💡 修复建议: 从 final_parameters 对象中提取数值字典")

        recommendations.append("🛠️ 建议使用 SafeDataTransformer 进行安全转换")

        return recommendations

    def generate_diagnosis_report(self, enhanced_report: Dict) -> str:
        """生成诊断报告"""
        diagnosis = self.diagnose_enhanced_questionnaire_output(enhanced_report)

        report_lines = [
            "=" * 60,
            "          数据流诊断报告",
            "=" * 60,
            f"📊 数据结构分析:",
        ]

        for path, info in diagnosis['structure_analysis'].items():
            problem_indicator = " 🚨" if info['has_ensure_numeric'] else ""
            report_lines.append(f"  {path}: {info['type']}{problem_indicator}")

        if diagnosis['problem_objects']:
            report_lines.append(f"\n🚨 发现问题对象 ({len(diagnosis['problem_objects'])}个):")
            for obj in diagnosis['problem_objects']:
                report_lines.append(f"  📍 {obj['path']} (类型: {obj['type']})")
                if obj['parameters_source']:
                    report_lines.append(f"     参数来源: {obj['parameters_source']}")

        if diagnosis['type_violations']:
            report_lines.append(f"\n📊 数据类型违规 ({len(diagnosis['type_violations'])}个):")
            for violation in diagnosis['type_violations']:
                report_lines.append(
                    f"  ❌ {violation['field']}: 期望 {violation['expected']}, 实际 {violation['actual']}")

        if diagnosis['recommendations']:
            report_lines.append(f"\n💡 修复建议:")
            for recommendation in diagnosis['recommendations']:
                report_lines.append(f"  {recommendation}")

        report_lines.append("\n" + "=" * 60)

        return "\n".join(report_lines)