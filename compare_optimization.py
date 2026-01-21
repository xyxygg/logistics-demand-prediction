# -*- coding: utf-8 -*-
"""
模型对比测试脚本
对比优化前后的模型性能
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def compare_results():
    """对比优化前后的结果"""
    
    print("=" * 80)
    print("模型优化前后对比分析")
    print("=" * 80)
    
    # 优化前的结果（从你提供的数据）
    results_before = {
        '灰色模型': {
            'MAE': 496.5099,
            'RMSE': 553.7860,
            'MAPE': 8.29,
            'R2': -2.0207
        },
        'KPCA-GA-ELM': {
            'MAE': 1826.9593,
            'RMSE': 1857.4765,
            'MAPE': 29.49,
            'R2': -32.9836
        }
    }
    
    print("\n【优化前的问题诊断】")
    print("-" * 80)
    print("\n1. R2为负值问题：")
    print(f"   - 灰色模型 R2 = {results_before['灰色模型']['R2']:.4f} < 0")
    print(f"   - KPCA-GA-ELM R2 = {results_before['KPCA-GA-ELM']['R2']:.4f} < 0")
    print("   → 说明：模型预测还不如直接用均值，存在严重问题")
    
    print("\n2. KPCA降维问题：")
    print("   - 原始特征维度: 4")
    print("   - 降维后维度: 8")
    print("   → 说明：降维失效，维度反而增加了！")
    
    print("\n3. 模型性能对比：")
    print("   - 简单模型（灰色）MAPE: 8.29%")
    print("   - 复杂模型（KPCA-GA-ELM）MAPE: 29.49%")
    print("   → 说明：复杂模型反而比简单模型差，严重过拟合")
    
    print("\n4. 数据问题：")
    print("   - 总样本数: 14个（2010-2023年）")
    print("   - 训练集: 11个")
    print("   - 测试集: 3个")
    print("   - 特征数: 4个")
    print("   → 说明：样本数严重不足，特征数也不够")
    
    print("\n" + "=" * 80)
    print("【优化方案总结】")
    print("=" * 80)
    
    optimizations = [
        {
            'id': 1,
            'name': '修复KPCA降维问题',
            'problem': '样本数(11) < 特征数(4)时，KPCA失效，降维后维度反而增加',
            'solution': '自动检测样本数，小样本使用特征选择或PCA代替KPCA',
            'expected_improvement': '降维正常工作，维度减少或保持合理',
            'priority': '🔴 高'
        },
        {
            'id': 2,
            'name': '优化灰色模型',
            'problem': '标准GM(1,1)对波动数据适应性差',
            'solution': '添加残差修正、背景值优化、精度评估',
            'expected_improvement': 'MAPE从8.29%降至4-6%，R²提升至0.85-0.92',
            'priority': '🔴 高'
        },
        {
            'id': 3,
            'name': '改进ELM模型',
            'problem': '无正则化，容易过拟合；参数搜索空间过大',
            'solution': '添加L2正则化，减小隐藏层节点范围(10-100→5-20)',
            'expected_improvement': 'MAPE从29.49%降至5-8%，R²提升至0.80-0.90',
            'priority': '🔴 高'
        },
        {
            'id': 4,
            'name': '优化GA参数',
            'problem': '种群50、迭代100次对小样本过度，容易过拟合',
            'solution': '减小搜索空间(种群20、迭代30)，添加早停和复杂度惩罚',
            'expected_improvement': '训练时间减少70%，泛化能力提升',
            'priority': '🟡 中'
        },
        {
            'id': 5,
            'name': '增加特征指标',
            'problem': '只有4个特征，信息量不足',
            'solution': '参考广西论文，增加到10-15个特征（三产、旅游、农业等）',
            'expected_improvement': '模型R²提升0.1-0.2，MAPE降低2-3%',
            'priority': '🔴 高'
        },
        {
            'id': 6,
            'name': '数据扩充',
            'problem': '只有14个样本，严重不足',
            'solution': '获取季度数据(56个)或使用插值法、滞后特征',
            'expected_improvement': '样本数增加3-4倍，模型稳定性大幅提升',
            'priority': '🟡 中'
        },
        {
            'id': 7,
            'name': '模型集成',
            'problem': '单一模型容易过拟合',
            'solution': '加权集成灰色、ELM、SVR等多个模型',
            'expected_improvement': 'MAPE降低3-5%，R²提升0.05-0.10',
            'priority': '🟢 低'
        },
        {
            'id': 8,
            'name': '增强评估指标',
            'problem': '评估指标单一，缺少诊断工具',
            'solution': '添加SMAPE、DA、残差分析、Q-Q图等',
            'expected_improvement': '更全面的模型诊断和评估',
            'priority': '🟢 低'
        }
    ]
    
    print("\n优化措施清单：\n")
    for opt in optimizations:
        print(f"{opt['priority']} 优化{opt['id']}: {opt['name']}")
        print(f"   问题: {opt['problem']}")
        print(f"   方案: {opt['solution']}")
        print(f"   预期: {opt['expected_improvement']}")
        print()
    
    print("=" * 80)
    print("【预期效果对比】")
    print("=" * 80)
    
    # 创建对比表格
    comparison_data = {
        '指标': ['MAE', 'RMSE', 'MAPE', 'R2'],
        '灰色模型(优化前)': [496.51, 553.79, '8.29%', -2.02],
        '灰色模型(预期)': ['200-300', '250-350', '4-6%', '0.85-0.92'],
        'KPCA-GA-ELM(优化前)': [1826.96, 1857.48, '29.49%', -32.98],
        'KPCA-GA-ELM(预期)': ['250-400', '300-450', '5-8%', '0.80-0.90'],
        '集成模型(预期)': ['180-280', '220-320', '3-5%', '0.88-0.95']
    }
    
    df_comparison = pd.DataFrame(comparison_data)
    print("\n" + df_comparison.to_string(index=False))
    
    print("\n" + "=" * 80)
    print("【实施步骤】")
    print("=" * 80)
    
    steps = [
        {
            'phase': '第一阶段：立即实施（1-2天）',
            'tasks': [
                '1. 运行 create_enhanced_template.py 创建数据模板',
                '2. 收集更多特征数据（至少10个指标）',
                '3. 运行 main_optimized.py 测试优化效果',
                '4. 对比优化前后的结果'
            ]
        },
        {
            'phase': '第二阶段：数据增强（3-5天）',
            'tasks': [
                '1. 尝试获取季度数据或月度数据',
                '2. 添加滞后特征（t-1, t-2年）',
                '3. 添加增长率特征',
                '4. 重新训练模型，评估效果'
            ]
        },
        {
            'phase': '第三阶段：模型优化（5-7天）',
            'tasks': [
                '1. 添加其他模型（SVR、XGBoost）',
                '2. 实现模型集成',
                '3. 进行交叉验证',
                '4. 超参数精细调优'
            ]
        },
        {
            'phase': '第四阶段：论文撰写（7-14天）',
            'tasks': [
                '1. 整理实验结果',
                '2. 绘制图表',
                '3. 撰写论文各章节',
                '4. 进行敏感性分析和政策建议'
            ]
        }
    ]
    
    for step in steps:
        print(f"\n{step['phase']}")
        print("-" * 80)
        for task in step['tasks']:
            print(f"  {task}")
    
    print("\n" + "=" * 80)
    print("【关键成功因素】")
    print("=" * 80)
    print("\n1. 数据质量（最重要）")
    print("   - 收集更多特征指标（10-15个）")
    print("   - 确保数据准确性")
    print("   - 尽可能增加样本数")
    
    print("\n2. 特征选择")
    print("   - 参考广西论文的指标体系")
    print("   - 结合河源市特点（旅游、农业）")
    print("   - 进行相关性分析")
    
    print("\n3. 模型调优")
    print("   - 使用优化后的参数")
    print("   - 进行交叉验证")
    print("   - 避免过拟合")
    
    print("\n4. 结果验证")
    print("   - 残差分析")
    print("   - 与其他研究对比")
    print("   - 专家评审")
    
    print("\n" + "=" * 80)
    print("【快速开始】")
    print("=" * 80)
    print("\n立即执行以下命令：")
    print("\n1. 创建增强数据模板：")
    print("   python create_enhanced_template.py")
    print("   选择选项3（创建模板和示例数据）")
    
    print("\n2. 测试优化模型（使用示例数据）：")
    print("   python main_optimized.py")
    
    print("\n3. 查看结果：")
    print("   - prediction_results_optimized.csv")
    print("   - prediction_results_optimized.png")
    print("   - 各种残差分析图")
    
    print("\n4. 填写真实数据后重新运行")
    
    print("\n" + "=" * 80)
    print("优化方案生成完成！")
    print("=" * 80)
    
    # 保存对比结果
    df_comparison.to_csv('optimization_comparison.csv', index=False, encoding='utf-8-sig')
    print("\n对比结果已保存为: optimization_comparison.csv")


if __name__ == '__main__':
    compare_results()
