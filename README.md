# 🧠 认知图论与个性化学习实验项目

> **一个基于认知科学与图论的个性化学习模拟实验**  
> *个人在认知建模方向的初步尝试，探索如何让学习过程更贴合个体思维*

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Project Status](https://img.shields.io/badge/status-personal--experiment-orange.svg)]()

## 📋 项目简介

这是一个我个人发起的**实验性研究项目**，尝试将认知科学理论、图论与机器学习方法相结合，模拟人类学习过程中的认知路径演化与知识结构形成。项目旨在探索个性化学习的计算建模方法，验证关于"人如何快速学习"的假设。

### 🎯 核心目标
- **认知过程建模**：将知识表示为图结构，模拟学习过程中的认知变化
- **个性化学习模拟**：引入学习风格参数，探索个体差异对学习路径的影响
- **动态适应机制**：开发能够根据学习进展自动调整策略的模拟系统
- **跨领域知识迁移**：研究不同概念域间的联想与迁移机制

## ✨ 核心特性

### 🚀 运行模式
| 模式 | 描述 | 适用场景 |
|------|------|----------|
| **单人训练** | 基础学习过程模拟 | 个体认知研究 |
| **多人测试** | 批量运行统计分析 | 群体模式分析 |
| **标准问卷** | 基于问卷的参数提取 | 快速个性化设置 |
| **智能问卷** | 交互式参数优化 | 深度个性化配置 |
| **中文语义问卷** | 中文概念关系分析 | 中文语境研究 |

### 🧪 训练策略
| 策略 | 核心思想 | 技术特点 |
|------|----------|----------|
| **基础训练** | 传统认知模拟 | 稳定可复现 |
| **参数优化** | 自适应参数调整 | 动态调优 |
| **分支探索** | 多路径并行探索 | 创造性学习 |
| **混合策略** | 综合多种方法 | 平衡探索与利用 |

### 🌐 语义支持
- **英文语义**：精确的概念关系（清晰微观）
- **中文语义**：模糊的概念关联（宏观整体）
- **混合语义**：中英文结合（可配置比例）
- **自适应语义**：动态语义调整（实验性）

### 📊 分析功能
- **概念压缩分析**：识别知识整合关键节点
- **原理迁移追踪**：跨领域概念迁移路径
- **学习效果评估**：多维度的量化评估
- **个性化建议生成**：基于模拟结果的指导建议（模板）

## 🏗️ 项目架构

```
Cognitive_AI_Edu_systems/
├── 📁 advisors/                    # 学习顾问系统
│   ├── learning_advisor.py        # 学习策略建议
│   ├── efficiency_advisor.py      # 效率优化建议
│   └── report_advisor.py          # 报告生成建议
├── 📁 analysis/                   # 数据分析模块
│   ├── analysis_core.py          # 分析核心逻辑
│   └── multi_person/             # 多人分析
├── 📁 config/                     # 配置文件
│   ├── core_config/              # 核心配置
│   │   ├── semantic_config.py    # 语义配置
│   │   ├── chinese_semantic.py   # 中文语义
│   │   ├── concept_definitions.py # 概念定义
│   │   ├── network_config.py     # 网络配置
│   │   └── training_config.py    # 训练配置
│   ├── learning_advisor_config.py
│   └── saving_config.py
├── 📁 core/                       # 核心引擎
│   ├── data_loader.py            # 数据加载
│   ├── model.py                  # 核心模型
│   └── semantic_network.py       # 语义网络
├── 📁 optimizers/                 # 优化器
│   ├── branch_explorer.py        # 分支探索
│   └── AI_Cognitive_optimizer.py # AI认知优化
├── 📁 questionnaire_ai/           # 问卷AI系统
│   ├── analyzers/                # 分析器
│   ├── core/                     # 核心逻辑
│   ├── data/                     # 问卷数据
│   ├── interfaces/               # 交互接口
│   └── utils/                    # 工具集
├── 📁 trainers/                   # 训练器
│   ├── AI_enhanced_trainer.py    # AI增强训练
│   ├── branch_enhanced_trainer.py # 分支增强训练
│   ├── hybrid_trainer.py         # 混合训练
│   └── train.py                  # 基础训练
├── 📁 unitary/                    # 单元模块
│   ├── config_unitary/           # 配置单元
│   ├── trainer_unitary/          # 训练器单元
│   ├── common_utils.py           # 通用工具
│   ├── interaction_handler.py    # 交互处理器
│   └── multi_person_orchestrator.py # 多人协调器
├── 📁 utils/                      # 工具集
│   ├── data_saver.py             # 数据保存
│   ├── report_generator.py       # 报告生成
│   └── evaluations/              # 评估模块
├── 📄 __init__.py
└── 📄 main.py                     # 程序入口
```

*详细包依赖关系请查看 `Cognitive_AI_Edu_systems.png` 或相关文档*

## 🚀 快速开始

### 环境要求
- **Python**: 3.9 或更高版本

### 安装依赖

**科学计算与数据处理**：
```bash
pip install numpy>=1.21.0
pip install pandas>=1.3.0
pip install scipy>=1.7.0
pip install scikit-learn>=1.0.0
pip install statsmodels>=0.13.0
```

**可视化与绘图**：
```bash
pip install matplotlib>=3.5.0
pip install seaborn>=0.11.0
```

**图论与网络分析**：
```bash
pip install networkx>=2.6.3
```

**中文文本处理**：
```bash
pip install jieba>=0.42.1
```

**数据文件处理**：
```bash
pip install openpyxl>=3.0.0
```

### 一键安装
创建 `requirements.txt` 文件：
```txt
numpy>=1.21.0
pandas>=1.3.0
scipy>=1.7.0
scikit-learn>=1.0.0
statsmodels>=0.13.0
matplotlib>=3.5.0
seaborn>=0.11.0
networkx>=2.6.3
jieba>=0.42.1
openpyxl>=3.0.0
```

然后运行：
```bash
pip install -r requirements.txt
```

### 基础运行示例

```bash
# 启动交互式界面
python main.py

# 命令行模式（指定参数）
python main.py --mode ai --semantic chinese --iterations 5000

# 使用中文语义问卷模式
python main.py --mode questionnaire --semantic chinese

# 运行多人分析模式
python main.py --mode multi-person --participants 10
```

### 配置示例

```python
# 简单的学习风格设置
learning_profile = {
    'focus_strength': 0.8,    # 专注程度 [0,1]
    'exploration_tendency': 0.6,  # 探索倾向 [0,1]
    'memory_persistence': 0.55,   # 记忆持久性
    'abstraction_ability': 0.55,  # 抽象能力
    'cross_domain_facility': 0.5  # 跨领域能力
}

# 实验配置
training_config = {
    'iterations': 5000,       # 模拟次数
    'semantic_mode': 'chinese', # 语义模式
    'optimization_strategy': 'hybrid', # 优化策略
    'visualization': True,    # 可视化
    'save_interval': 100      # 保存间隔
}
```

## 📖 详细使用指南

### 交互模式选项

运行 `python main.py` 后，系统提供以下选项：

```
请选择运行模式:
1. 单人训练模式          # 基础训练配置
2. 多人测试模式          # 批量统计分析
3. 个性化问卷模式        # 标准问卷 + 训练
4. 🧠 智能增强问卷模式   # 语义分析增强问卷
5. 🀄 中文语义增强问卷   # 中文语义分析特别版(开发中)
```

### 核心模块使用示例

#### 1. 问卷系统使用

```python
from questionnaire_ai.interfaces.questionnaire_cli import InteractiveQuestionnaire

# 创建问卷实例
questionnaire = InteractiveQuestionnaire(semantic_mode='chinese')

# 运行完整问卷
user_responses = questionnaire.run_complete_questionnaire()
# 包含：learning_goals, learning_style, concept_descriptions, user_info

# 运行增强问卷
enhanced_report = questionnaire.run_enhanced_questionnaire()
# 包含：concept_understanding, learning_path, final_parameters, network_features
```

#### 2. 训练引擎使用

```python
from Cognitive_AI_Edu_systems.trainers.train import CognitiveTrainer

# 创建训练器
trainer = CognitiveTrainer()

# 训练认知模型
graph, improvement, migration_types = trainer.train(
    concept_list=[
        "机器学习", "算法", "神经网络", "深度学习", 
        "数据挖掘", "自然语言处理", "计算机视觉"
    ],
    iterations=5000
)

# 可视化训练过程
trainer.visualize_training(migration_types)
```

#### 3. 评估系统使用

```python
from utils.evaluators.lightweight_evaluator import CircularFreeEvaluator

# 创建评估器
evaluator = CircularFreeEvaluator()

# 评估单个训练模式
metrics = evaluator.evaluate_real_training(
    semantic_mode='chinese',
    training_mode='ai',
    iterations=3000,
    concept_set=['机器学习', '算法', '神经网络']
)
```

### 配置文件说明

系统内置 **200+ 个核心概念**，覆盖9大领域：

```python
# 查看核心概念定义
from config.core_config.concept_definitions import CORE_CONCEPT_DEFINITIONS

print(f"系统包含 {len(CORE_CONCEPT_DEFINITIONS)} 个核心概念")
for concept, definition in list(CORE_CONCEPT_DEFINITIONS.items())[:3]:
    print(f"📚 {concept}: {definition[:50]}...")
```

## 🛠️ 技术思路说明

### 基本想法
项目基于一个核心假设：**学习过程可以看作是认知网络的结构优化过程**。尝试用能量最小化的思路来模拟认知能耗的降低过程。

### 实现方法
- **图结构表示**：用网络图表示概念之间的关系
- **认知能耗模型**：用能量函数量化学习过程中的认知负荷
- **多策略探索**：对比不同学习策略的效果
- **动态适应**：基于学习进展自动调整参数

## 📈 输出结果

训练完成后，系统会生成：

1. **可视化结果**：
   - 认知网络演化图
   - 学习曲线与能耗变化图
   - 概念压缩与迁移事件图

2. **数据文件**：
   - `results/cognitive_results/chinese(or english)_ai(or basic,branch,hybrid)/20251030_141223(time)/chinese(or english)_ai(or basic,branch,hybrid)_analysis_*time_config.json` - 训练摘要
   - `results/cognitive_results/chinese(or english)_ai(or basic,branch,hybrid)/20251030_141223(time)/chinese(or english)_ai(or basic,branch,hybrid)_analysis_*time_compression_envents.xlsx` - 概念压缩记录
   - `results/cognitive_results/chinese(or english)_ai(or basic,branch,hybrid)/20251030_141223(time)/chinese(or english)_ai(or basic,branch,hybrid)_analysis_*time_energy_history.xlsx` - 能耗优化记录
   - `results/cognitive_results/chinese(or english)_ai(or basic,branch,hybrid)/20251030_141223(time)/chinese(or english)_ai(or basic,branch,hybrid)_analysis_*time_learning_guide.xlsx` - 建议指导（模板）
   - `results/cognitive_results/chinese(or english)_ai(or basic,branch,hybrid)/20251030_141223(time)/chinese(or english)_ai(or basic,branch,hybrid)_analysis_*time_ai_optimization.xlsx` - ai模式下的记录，记录参数优化过程
   - `results/cognitive_results/chinese(or english)_ai(or basic,branch,hybrid)/20251030_141223(time)/chinese(or english)_ai(or basic,branch,hybrid)_analysis_*time_basic(or hybird)_analysis.xlsx` - basic或hybrid下的更具体的分析,包含迁移排名、压缩排名
   - `results/cognitive_results/chinese(or english)_ai(or basic,branch,hybrid)/20251030_141223(time)/chinese(or english)_ai(or basic,branch,hybrid)_analysis_*time_branch_exploration.xlsx` - branch下的具体分析，和basic(or hybird)_analysis基本一样
   - `results/cognitive_results/chinese(or english)_ai(or basic,branch,hybrid)/20251030_141223(time)/chinese(or english)_ai(or basic,branch,hybrid)_analysis_*time_questionnaire_analysis.json` - 问卷得到的具体的配置
   - `results/cognitive_results/chinese(or english)_ai(or basic,branch,hybrid)/20251030_141223(time)/chinese(or english)_ai(or basic,branch,hybrid)_analysis_*time_questionnaire_summary.xlsx` - 问卷配置的摘要（现在存在保存的问题）
3. **个性化建议**：
   - 学习策略优化建议
   - 知识结构改善建议
   - 跨领域迁移能力评估

## 🔬 研究应用

### 个人学习研究
- 了解不同的学习策略效果
- 观察认知过程的特点
- 探索个性化学习的可能性

### 认知科学实验
- 学习过程的模拟验证
- 认知负荷的理论建模
- 知识迁移的机制探索

### 教育技术探索
- 个性化学习路径设计
- 学习效果预测模型
- 自适应教学系统原型

## 📅 版本说明

### 当前版本 v2.0.0
- ✅ 基础框架搭建完成
- ✅ 中文语义支持
- ✅ 多训练模式实现
- ✅ 问卷系统集成
- 🔄 持续完善中...

> 这是一个个人学习研究项目，版本号主要用来跟踪研究进展

## 📝 后续计划

### 近期目标
- [ ] 完善问卷摘要的保存
- [ ] 增加能从问卷得到节点之间边的能耗的关系
- [ ] 单选改为多选，中文语义下的问卷优化
- [ ] 完善基础模拟逻辑
- [ ] 增加更多分析维度，如语义网络的结构分析
- [ ] 更多可视化图，如语义概念图
- [ ] 优化代码结构和文档
- [ ] 添加Web界面原型

### 研究目标
- [ ] 收集更多实证数据验证模型
- [ ] 探索与其他认知模型的对比
- [ ] 发表研究论文或技术报告

### 技术目标
- [ ] 性能优化，支持更大规模网络
- [ ] 添加并行计算支持
- [ ] 实现实时交互可视化

## 👨‍🎓 关于作者

我是一个人工智能专业的大二学生，这个项目是我在**对自我为何能快速学习的探讨中得到的**。通过这个项目，我希望能够：
- 验证一些关于学习的想法
- 提升编程和系统设计能力
- 探索技术与教育的结合点
- 为个性化学习研究提供新的思路

项目还有很多不完善的地方，欢迎交流想法和建议！

## 🤝 参与讨论

如果你对这个方向也感兴趣，欢迎：
- 提出建议和想法
- 指出代码中的问题
- 分享相关的学习资源
- 合作开展相关研究

## 📄 版权说明

本项目采用 MIT 许可证，详见 [LICENSE](LICENSE) 文件。主要为了分享学习思路和研究方法。

## 🙏 致谢

感谢所有为认知科学和图论研究做出贡献的研究者，特别感谢在个性化学习领域的前沿探索。同时感谢开源社区提供的各种工具和库。

---

<div align="center">

**🚀 探索认知的边界，理解学习的本质**

*这是一个学习中的项目，记录着一个学生的好奇与尝试*  
*进步没有尽头，人的潜力也是。*  
*认知无界，学习无止，技术只是我们理解世界的工具*

</div>