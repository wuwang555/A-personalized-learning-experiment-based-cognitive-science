# 🧠 认知教育系统 (Cognitive Education System)

> **基于认知图论与AI优化的个性化学习系统**  
> *让机器理解人类如何学习，让学习变得更高效、更智能*

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Project Status](https://img.shields.io/badge/status-active--development-orange.svg)]()
[![Version](https://img.shields.io/badge/version-1.6.0-brightgreen.svg)](CHANGELOG.md)

## 🌟 系统概述

这是一个融合**认知科学、图论算法和人工智能**的创新型教育系统，通过模拟人类认知过程来优化学习路径，提供真正个性化的学习体验。

### 🎯 核心理念

- **认知映射**: 将抽象的学习过程转化为可视化的认知网络
- **个性化优化**: 基于学习风格和认知特征的AI调参  
- **动态适应**: 实时调整学习策略以适应认知发展
- **原理迁移**: 促进跨领域知识应用和创造性思维

## 🚀 主要特性

### 🧩 多模式训练系统
- **基础认知训练** - 快速测试和验证
- **AI优化训练** - 基于学习风格的个性化参数调优
- **分支探索训练** - 多策略参数空间探索
- **混合智能训练** - AI与分支探索的动态平衡

### 🌐 多语义支持
- **中文语义模式** - 基于中文元概念和文化语义
- **英文语义模式** - 基于英文元结构
- **混合语义模式** - 中英文结合
- **自适应语义模式** - 智能选择最优语义

### 📊 深度认知分析
- **概念压缩检测** - 识别知识整合的关键节点
- **原理迁移分析** - 发现跨领域应用的认知桥梁
- **学习效率评估** - 多维度量化学习效果
- **个性化建议生成** - 基于认知差距的精准推荐

## 🏗️ 系统架构

```
NewEduAITry/
├── 📂 advisors/                    # 智能建议系统
│   ├── efficiency_advisor.py      # 学习效率分析与建议
│   ├── learning_advisor.py        # 个性化学习策略
│   └── report_advisor.py          # 报告生成与分析
│
├── 📂 config/                     # 统一配置管理
│   ├── saving_config.py           # 保存配置
│   ├── semantic_config.py         # 语义配置
│   └── training_config.py         # 训练配置
│
├── 📂 core/                       # 核心算法引擎
│   ├── data_loader.py            # 多语义数据加载
│   ├── model.py                  # 认知能量最小化模型
│   └── semantic_network.py       # 语义网络构建
│
├── 📂 optimizers/                 # 智能优化器
│   ├── AI_Cognitive_optimizer.py # AI认知优化器
│   └── branch_explorer.py        # 分支探索优化器
│
├── 📂 trainers/                   # 多模式训练器
│   ├── train.py                  # 基础训练器
│   ├── AI_enhanced_trainer.py    # AI增强训练器
│   ├── branch_enhanced_trainer.py # 分支增强训练器
│   └── hybrid_trainer.py         # 混合训练器
│
├── 📂 unitary/                    # 公共工具模块
│   ├── config_manager.py         # 配置管理器
│   ├── trainer_interface.py      # 训练器统一接口
│   └── common_utils.py           # 通用工具函数
│
├── 📂 utils/                      # 实用工具
│   ├── data_saver.py             # 增强数据保存器
│   └── multi_person_analyzer.py  # 多人分析器
│
└── 📄 main.py                     # 统一入口点
```

## ⚡ 快速开始

### 环境要求
- Python 3.9+
- 依赖包: `numpy`, `networkx`, `pandas`, `matplotlib`, `openpyxl`

### 安装步骤

1. **克隆项目**
```bash
git clone <repository-url>
cd NewAITry
```

2. **安装依赖**
```bash
pip install numpy networkx pandas matplotlib openpyxl
```

3. **运行系统**

**交互式模式** (推荐新手):
```bash
python main.py
```

**命令行模式**:
```bash
# 完整混合训练
python main.py --mode hybrid --iterations 15000 --save 1 --concepts enhanced --semantic chinese

# 快速测试
python main.py --mode basic --iterations 3000 --save 0 --concepts small
```

**直接调用**:
```python
from main import quick_test, full_hybrid_training, complete_comparison

# 快速测试
results = quick_test()

# 完整混合训练
results = full_hybrid_training()

# 多模式对比
comparison = complete_comparison(semantic_mode='chinese', save_results=True)
```

## 📖 使用指南

### 选择训练模式

| 模式 | 适用场景 | 特点 |
|------|----------|------|
| 🎯 **基础模式** | 快速测试、概念验证 | 稳定可靠，适合建立知识框架 |
| 🤖 **AI优化模式** | 个性化学习、精准优化 | 基于学习风格自动调参 |
| 🌳 **分支探索模式** | 策略探索、创新学习 | 多路径尝试，发现最优策略 |
| 🔀 **混合模式** | 长期学习、综合提升 | 平衡AI优化与分支探索 |

### 配置学习参数

系统支持丰富的配置选项：

```python
# 学习风格档案示例
learning_profile = {
    'focus_strength': 0.8,        # 专注力强度
    'exploration_tendency': 0.6,  # 探索倾向  
    'memory_persistence': 0.7,    # 记忆持久性
    'abstraction_ability': 0.5,   # 抽象能力
    'cross_domain_facility': 0.4  # 跨领域能力
}

# 训练配置
training_config = {
    'iterations': 10000,          # 迭代次数
    'semantic_mode': 'chinese',   # 语义模式
    'concept_type': 'enhanced'    # 概念集规模
}
```

### 结果解读

训练完成后，系统会生成详细分析报告：

- **📈 能量收敛曲线** - 认知效率提升过程
- **🎯 核心概念排名** - 最重要的知识节点
- **🌉 迁移模式分析** - 跨领域应用能力
- **💡 个性化建议** - 基于认知特征的学习策略

## 🔬 技术原理

### 认知图论基础
系统基于**认知能量最小化原理**，将学习过程建模为认知网络的能量优化：

```
学习过程 = 认知网络能量最小化 + 概念压缩 + 原理迁移
```

### AI优化算法
- **自适应参数调优** - 基于性能反馈动态调整学习参数
- **多目标优化** - 平衡学习速度、深度、广度等多个目标
- **分支探索策略** - 并行探索多个优化方向

### 语义网络构建
- **多语言元结构** - 支持中英文语义网络
- **概念层次关系** - 构建抽象到具体的概念层次
- **跨领域连接** - 建立学科间的原理迁移路径

## 📋 版本历史

### 当前版本 v1.6.0-article
- **主联合器系统** - 完整的训练流程协调和管理
- **AL.com集成** - 增强的AI学习组件集成

### 近期更新
- **v1.5.0-article** - 工具类优化和数据处理改进
- **v1.4.0-article** - 顾问模块增强和个性化建议
- **v1.3.0-article** - 配置系统优化和语义配置增强
- **v1.2.0-article** - 优化器系统和参数调优
- **v1.1.0-article** - 多模式训练器和训练流程优化

> 详细更新日志请参阅 [CHANGELOG.md](CHANGELOG.md)

## 🎯 应用场景

### 🏫 教育机构
- **个性化教学** - 为每个学生定制学习路径
- **课程优化** - 发现课程设计中的认知盲点
- **教学评估** - 深度评估教学效果

### 👨‍🎓 学习者
- **自我认知** - 了解自己的思维模式和认知特征
- **高效学习** - 获得基于认知科学的学习建议
- **跨领域能力** - 培养原理迁移和应用能力

### 🔬 研究人员
- **认知科学研究** - 验证认知理论和发展新模型
- **学习分析** - 基于大数据的认知发展规律研究

## 🚧 开发计划

### 近期目标 (v2.0)
- [ ] **自适应语义网络** - AI自动调参的语义模式
- [ ] **问卷型AI系统** - 智能认知特征评估
- [ ] **生成式建议引擎** - 基于认知数据的智能建议
- [ ] **多人对比分析** - 群体认知特征统计分析
- [ ] **完成文档实验1** - 模块化架构的性能影响分析
- [ ] **完成文档实验2** - 训练分发器在不同负载下的表现
- [ ] **完成文档实验3** - 数据保存与报告生成验证
- [ ] **完成文档实验4** - 评估三个建议器在个性化学习中的效果
- [ ] **完成文档实验5** - 基于聚类分析识别不同学习风格群体的训练效果差异

### 中期规划 (v3.0)  
- [ ] **实时学习监控** - 动态认知状态追踪
- [ ] **跨平台应用** - Web和移动端支持
- [ ] **社交认知网络** - 群体学习互动分析
- [ ] **多模态学习** - 整合多种学习资源类型

### 远景展望
- [ ] **终身学习伴侣** - 伴随用户成长的认知助手
- [ ] **神经科学集成** - 与脑科学研究深度结合
- [ ] **全球认知图谱** - 构建人类知识的大统一模型

## 🤝 参与贡献

本项目目前由个人开发和维护，欢迎以下形式的贡献：

- **问题反馈** - 提交Issue报告bug或建议新功能
- **代码贡献** - 提交Pull Request改进代码
- **文档完善** - 帮助改进文档和示例
- **理念交流** - 讨论认知科学和教育技术的新想法

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件。

## 📚 相关文献

- 《认知的几何与动力学图论》- 项目自建的理论基础
- 建构主义学习理论
- 元认知与自我调节学习
- 复杂系统与网络科学

## 🆘 获取帮助

- 提交 [Issue](https://github.com/your-repo/issues) 报告问题
- 查看 [Wiki](https://github.com/your-repo/wiki) 获取详细文档
- 邮件联系: 2401620659@qq.com

---

<div align="center">

**让机器理解学习，让学习改变人生** ✨

*开发者为大二学生，项目在持续学习和完善中*  
*6天快速迭代开发，体现敏捷开发的高效推进*

</div>