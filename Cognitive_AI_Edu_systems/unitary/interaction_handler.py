"""
统一的用户交互处理器
整合 main.py 中的交互输入函数
"""

from typing import Dict


class InteractionHandler:
    """统一处理用户交互输入"""

    @staticmethod
    def get_semantic_mode_input() -> str:
        """获取语义模式输入"""
        print("\n请选择语义模式:")
        print("1. 英文语义 (基于英文元结构)")
        print("2. 中文语义 (基于中文元概念和文化语义)")
        print("3. 混合模式 (中英文结合)")
        print("4. 自适应模式")

        mode_choice = input("请输入选择 (1-4, 默认2): ").strip()
        mode_map = {'1': 'english', '2': 'chinese', '3': 'hybrid', '4': 'adaptive'}
        return mode_map.get(mode_choice, 'chinese')

    @staticmethod
    def get_training_mode_input() -> str:
        """获取训练模式输入"""
        print("\n请选择训练模式:")
        print("1. 基础模式 (快速测试)")
        print("2. AI优化模式 (个性化学习)")
        print("3. 分支探索模式 (多策略优化)")
        print("4. AI-分支混合模式")
        print("5. 完整测试 (所有模式)")

        mode_choice = input("请输入选择 (1-5, 默认1): ").strip()
        mode_map = {'1': 'basic', '2': 'ai', '3': 'branch', '4': 'hybrid', '5': 'all'}
        return mode_map.get(mode_choice, 'basic')

    @staticmethod
    def get_concept_type_input() -> str:
        """获取概念集类型输入"""
        print("\n请选择概念集规模:")
        print("1. 小规模 (8个概念)")
        print("2. 基础规模 (10个概念)")
        print("3. 增强规模 (30个概念)")
        print("4. 完整规模 (40+个概念)")

        concept_choice = input("请输入选择 (1-4, 默认3): ").strip()
        concept_map = {'1': 'small', '2': 'basic', '3': 'enhanced', '4': 'full'}
        return concept_map.get(concept_choice, 'enhanced')

    @staticmethod
    def get_iterations_input() -> int:
        """获取迭代次数输入"""
        print("\n请选择迭代次数:")
        print("1. 快速测试 (3000次迭代)")
        print("2. 标准训练 (8000次迭代)")
        print("3. 深度训练 (15000次迭代)")
        print("4. 自定义迭代次数")

        iter_choice = input("请输入选择 (1-4, 默认2): ").strip()
        if iter_choice == '1':
            return 3000
        elif iter_choice == '2':
            return 8000
        elif iter_choice == '3':
            return 15000
        elif iter_choice == '4':
            try:
                return int(input("请输入自定义迭代次数: "))
            except:
                print("输入无效，使用默认8000次迭代")
                return 8000
        else:
            return 8000

    @staticmethod
    def get_save_config_input() -> Dict:
        """获取保存配置输入"""
        print("\n请选择保存详细程度:")
        print("1. 简练版 (只保存核心结果)")
        print("2. 详细版 (保存完整分析)")
        print("3. 全面版 (保存所有数据)")
        print("4. 自定义配置")

        save_choice = input("请输入选择 (1-4, 默认2): ").strip()
        if save_choice == '1':
            custom_config = {'learning_suggestions_level': 'brief', 'include_practice_exercises': False}
        elif save_choice == '2':
            custom_config = {'learning_suggestions_level': 'detailed', 'include_practice_exercises': True}
        elif save_choice == '3':
            custom_config = {'learning_suggestions_level': 'comprehensive', 'include_practice_exercises': True,
                             'compression_ranking_count': 25, 'learning_plan_weeks': 8}
        elif save_choice == '4':
            custom_config = InteractionHandler._get_custom_save_config()
        else:
            custom_config = {'learning_suggestions_level': 'detailed'}

        save_choice = input("\n是否保存详细结果到文件? (y/n, 默认y): ").strip().lower()
        save_results = save_choice not in ['n', 'no', '否']

        return {
            'custom_config': custom_config,
            'save_results': save_results
        }

    @staticmethod
    def _get_custom_save_config():
        """获取自定义保存配置"""
        print("\n📝 自定义保存配置:")

        config = {}

        # 学习建议详细程度
        level = input("学习建议详细程度 (brief/detailed/comprehensive, 默认detailed): ").strip()
        if level in ['brief', 'detailed', 'comprehensive']:
            config['learning_suggestions_level'] = level

        # 是否包含练习建议
        practice = input("是否包含练习建议? (y/n, 默认y): ").strip().lower()
        config['include_practice_exercises'] = practice not in ['n', 'no']

        # 是否包含时间估计
        time_est = input("是否包含学习时间估计? (y/n, 默认y): ").strip().lower()
        config['include_time_estimates'] = time_est not in ['n', 'no']

        # 压缩排名数量
        try:
            compression_count = int(input("压缩排名显示数量 (默认20): ") or "20")
            config['compression_ranking_count'] = compression_count
        except:
            pass

        # 学习计划周数
        try:
            plan_weeks = int(input("学习计划周数 (默认6): ") or "6")
            config['learning_plan_weeks'] = plan_weeks
        except:
            pass

        return config

    @staticmethod
    def get_multi_person_config() -> Dict:
        """获取多人测试配置 - 修复版本"""
        print("\n👥 多人测试配置")
        print("-" * 30)

        try:
            num_people = int(input("测试人数 (默认10人): ") or "10")
            num_people = max(3, min(1000, num_people))  # 限制3-50人
        except:
            num_people = 10

        # 🆕 修复：为多人测试单独提供训练模式选择，排除 'all' 模式
        training_mode = InteractionHandler._get_multi_person_training_mode()
        concept_type = InteractionHandler.get_concept_type_input()
        iterations = InteractionHandler.get_iterations_input()

        return {
            'num_people': num_people,
            'training_mode': training_mode,
            'concept_type': concept_type,
            'iterations': iterations
        }

    @staticmethod
    def _get_multi_person_training_mode() -> str:
        """获取多人测试的训练模式 - 排除 'all' 模式"""
        print("\n请选择训练模式 (多人测试不支持'all'模式):")
        print("1. 基础模式 (快速测试)")
        print("2. AI优化模式 (个性化学习)")
        print("3. 分支探索模式 (多策略优化)")
        print("4. AI-分支混合模式")

        mode_choice = input("请输入选择 (1-4, 默认2): ").strip()
        mode_map = {'1': 'basic', '2': 'ai', '3': 'branch', '4': 'hybrid'}
        return mode_map.get(mode_choice, 'ai')  # 默认使用 AI 模式
