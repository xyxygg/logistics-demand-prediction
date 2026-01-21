# -*- coding: utf-8 -*-
"""
优化后的主程序：基于灰色理论和KPCA-GA-ELM的河源市物流需求预测
主要改进：
1. 修复KPCA降维问题（小样本自动选择合适方法）
2. 优化灰色模型（残差修正、背景值优化）
3. 改进ELM模型（正则化、更好的初始化）
4. 优化GA参数（减小搜索空间、早停）
5. 使用交叉验证
6. 增强评估指标
"""
import numpy as np
import pandas as pd
from data_loader import DataLoader
from gray_model_optimized import GrayModelOptimized
from feature_reduction_optimized import FeatureReductionModule
from ga_optimizer_optimized import GA_Optimizer_Optimized
from elm_model_optimized import ELM_Model_Optimized
from model_evaluator_enhanced import ModelEvaluatorEnhanced
import config_optimized as config
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def main():
    """主函数"""
    print("=" * 80)
    print("基于灰色理论和KPCA-GA-ELM的河源市物流需求预测（优化版）")
    print("=" * 80)
    
    # 1. 数据加载和预处理
    print("\n【步骤1】数据加载和预处理")
    print("-" * 80)
    data_loader = DataLoader()
    
    # 尝试加载数据
    data = data_loader.load_data()
    if data is None:
        print("警告：未找到数据文件，使用示例数据")
        data = data_loader.create_sample_data()
    
    print(f"\n数据概览:")
    print(data.head())
    print(f"\n数据统计:")
    print(data.describe())
    
    # 获取原始数据用于灰色模型
    y_original = data['logistics_demand'].values
    years = data['year'].values
    
    # 数据分割
    n_total = len(y_original)
    n_train = int(n_total * config.TRAIN_RATIO)
    n_val = int(n_total * config.VAL_RATIO)
    n_test = n_total - n_train - n_val
    
    print(f"\n数据分割:")
    print(f"  总样本数: {n_total}")
    print(f"  训练集: {n_train} ({config.TRAIN_RATIO*100:.0f}%)")
    print(f"  验证集: {n_val} ({config.VAL_RATIO*100:.0f}%)")
    print(f"  测试集: {n_test} ({(1-config.TRAIN_RATIO-config.VAL_RATIO)*100:.0f}%)")
    
    # 分割原始数据（用于灰色模型）
    y_train_original = y_original[:n_train]
    y_val_original = y_original[n_train:n_train+n_val]
    y_test_original = y_original[n_train+n_val:]
    
    # 获取标准化后的数据（用于ELM模型）
    X, y = data_loader.preprocess_data(target_col='logistics_demand')
    X_train = X[:n_train]
    X_val = X[n_train:n_train+n_val]
    X_test = X[n_train+n_val:]
    y_train = y[:n_train]
    y_val = y[n_train:n_train+n_val]
    y_test = y[n_train+n_val:]
    
    print(f"\n特征维度: {X_train.shape[1]}")
    
    # 2. 灰色模型预测（使用原始数据）
    print("\n【步骤2】优化的灰色GM(1,1)模型预测")
    print("-" * 80)
    
    gray_model = GrayModelOptimized(
        use_residual_correction=config.GRAY_MODEL_PARAMS['use_residual_correction'],
        use_metabolism=False,  # 预测时不使用新陈代谢
        background_value_optimization=config.GRAY_MODEL_PARAMS['background_value_optimization']
    )
    
    gray_model.fit(y_train_original)
    gray_params = gray_model.get_params()
    print(f"灰色模型参数:")
    print(f"  发展系数 a: {gray_params['a']:.6f}")
    print(f"  灰色作用量 b: {gray_params['b']:.6f}")
    print(f"  是否使用残差修正: {gray_params['has_residual_model']}")
    
    # 计算模型精度等级
    accuracy = gray_model.calculate_accuracy()
    print(f"\n灰色模型精度评估:")
    print(f"  精度等级: {accuracy['grade']}")
    print(f"  后验差比 C: {accuracy['C']:.4f}")
    print(f"  小误差概率 P: {accuracy['P']:.4f}")
    print(f"  平均相对误差: {accuracy['avg_relative_error']:.4f}")
    
    # 灰色模型预测
    n_predict = len(y_test_original)
    y_gray_pred = gray_model.predict(n_predict)
    
    # 评估灰色模型
    gray_metrics = ModelEvaluatorEnhanced.evaluate_all(y_test_original, y_gray_pred)
    ModelEvaluatorEnhanced.print_metrics(gray_metrics, "灰色模型评估结果（测试集）")
    
    # 残差分析
    gray_residuals = ModelEvaluatorEnhanced.residual_analysis(
        y_test_original, y_gray_pred, "灰色模型"
    )
    
    # 3. 特征降维/选择
    print("\n【步骤3】智能特征降维/选择")
    print("-" * 80)
    
    feature_reducer = FeatureReductionModule(method=config.FEATURE_REDUCTION_PARAMS['method'])
    
    # 合并训练集和验证集用于降维
    X_train_val = np.vstack([X_train, X_val])
    y_train_val = np.concatenate([y_train, y_val])
    
    X_train_val_reduced = feature_reducer.fit_transform(X_train_val, y_train_val)
    X_test_reduced = feature_reducer.transform(X_test)
    
    print(f"降维后特征维度: {X_train_val_reduced.shape[1]}")
    
    # 显示特征重要性
    importance = feature_reducer.get_feature_importance()
    if importance is not None:
        print(f"特征重要性/解释方差比: {importance}")
    
    # 4. 遗传算法优化ELM参数
    print("\n【步骤4】遗传算法优化ELM参数")
    print("-" * 80)
    
    # 重新分割降维后的数据
    X_train_reduced = X_train_val_reduced[:n_train]
    X_val_reduced = X_train_val_reduced[n_train:]
    
    ga_optimizer = GA_Optimizer_Optimized(
        X_train_reduced, y_train, 
        X_val_reduced, y_val
    )
    best_params = ga_optimizer.optimize()
    
    print(f"\n最优ELM参数:")
    print(f"  隐藏层节点数: {best_params['hidden_nodes']}")
    print(f"  激活函数: {best_params['activation']}")
    print(f"  正则化参数 C: {best_params['C']:.4f}")
    
    # 绘制优化历史
    ga_optimizer.plot_fitness_history()
    
    # 5. ELM模型训练和预测
    print("\n【步骤5】ELM模型训练和预测")
    print("-" * 80)
    
    elm_model = ELM_Model_Optimized(
        hidden_nodes=best_params['hidden_nodes'],
        activation=best_params['activation'],
        C=best_params['C']
    )
    
    # 使用训练集+验证集训练最终模型
    elm_model.fit(X_train_val_reduced, y_train_val)
    y_elm_pred_scaled = elm_model.predict(X_test_reduced)
    
    # 反标准化ELM预测结果
    y_elm_pred = data_loader.inverse_transform_y(y_elm_pred_scaled)
    
    # 评估ELM模型
    elm_metrics = ModelEvaluatorEnhanced.evaluate_all(y_test_original, y_elm_pred)
    ModelEvaluatorEnhanced.print_metrics(elm_metrics, "KPCA-GA-ELM模型评估结果（测试集）")
    
    # 残差分析
    elm_residuals = ModelEvaluatorEnhanced.residual_analysis(
        y_test_original, y_elm_pred, "KPCA-GA-ELM模型"
    )
    
    # 6. 模型集成（可选）
    print("\n【步骤6】模型集成")
    print("-" * 80)
    
    if config.ENSEMBLE_PARAMS['use_ensemble']:
        # 简单加权平均
        w_gray = config.ENSEMBLE_PARAMS['weights']['gray']
        w_elm = config.ENSEMBLE_PARAMS['weights'].get('elm', 0.5)
        
        y_ensemble_pred = w_gray * y_gray_pred + w_elm * y_elm_pred
        
        ensemble_metrics = ModelEvaluatorEnhanced.evaluate_all(y_test_original, y_ensemble_pred)
        ModelEvaluatorEnhanced.print_metrics(ensemble_metrics, "集成模型评估结果（测试集）")
    else:
        y_ensemble_pred = None
        ensemble_metrics = None
    
    # 7. 模型对比
    print("\n【步骤7】模型对比分析")
    print("-" * 80)
    
    results_dict = {
        '灰色模型': {
            'y_true': y_test_original,
            'y_pred': y_gray_pred,
            'metrics': gray_metrics
        },
        'KPCA-GA-ELM': {
            'y_true': y_test_original,
            'y_pred': y_elm_pred,
            'metrics': elm_metrics
        }
    }
    
    if y_ensemble_pred is not None:
        results_dict['集成模型'] = {
            'y_true': y_test_original,
            'y_pred': y_ensemble_pred,
            'metrics': ensemble_metrics
        }
    
    ModelEvaluatorEnhanced.compare_models(results_dict)
    
    # 8. 可视化结果
    print("\n【步骤8】绘制预测结果图")
    print("-" * 80)
    
    fig = plt.figure(figsize=(16, 12))
    
    # 子图1：灰色模型预测结果
    ax1 = plt.subplot(3, 2, 1)
    test_years = years[n_train+n_val:]
    ax1.plot(test_years, y_test_original, 'o-', label='真实值', 
             linewidth=2, markersize=8, color='#2E86AB')
    ax1.plot(test_years, y_gray_pred, 's-', label='灰色模型预测', 
             linewidth=2, markersize=8, color='#A23B72')
    ax1.set_xlabel('年份', fontsize=11)
    ax1.set_ylabel('物流需求', fontsize=11)
    ax1.set_title('灰色GM(1,1)模型预测结果', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # 子图2：ELM模型预测结果
    ax2 = plt.subplot(3, 2, 2)
    ax2.plot(test_years, y_test_original, 'o-', label='真实值', 
             linewidth=2, markersize=8, color='#2E86AB')
    ax2.plot(test_years, y_elm_pred, '^-', label='KPCA-GA-ELM预测', 
             linewidth=2, markersize=8, color='#F18F01')
    ax2.set_xlabel('年份', fontsize=11)
    ax2.set_ylabel('物流需求', fontsize=11)
    ax2.set_title('KPCA-GA-ELM模型预测结果', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # 子图3：集成模型预测结果（如果有）
    ax3 = plt.subplot(3, 2, 3)
    if y_ensemble_pred is not None:
        ax3.plot(test_years, y_test_original, 'o-', label='真实值', 
                 linewidth=2, markersize=8, color='#2E86AB')
        ax3.plot(test_years, y_ensemble_pred, 'd-', label='集成模型预测', 
                 linewidth=2, markersize=8, color='#06A77D')
        ax3.set_xlabel('年份', fontsize=11)
        ax3.set_ylabel('物流需求', fontsize=11)
        ax3.set_title('集成模型预测结果', fontsize=12, fontweight='bold')
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, '未启用集成模型', ha='center', va='center', 
                 fontsize=14, transform=ax3.transAxes)
        ax3.axis('off')
    
    # 子图4：预测误差对比
    ax4 = plt.subplot(3, 2, 4)
    gray_error = np.abs(y_test_original - y_gray_pred)
    elm_error = np.abs(y_test_original - y_elm_pred)
    x_pos = np.arange(len(y_test_original))
    width = 0.35
    ax4.bar(x_pos - width/2, gray_error, width, label='灰色模型', 
            alpha=0.8, color='#A23B72')
    ax4.bar(x_pos + width/2, elm_error, width, label='KPCA-GA-ELM', 
            alpha=0.8, color='#F18F01')
    ax4.set_xlabel('测试样本序号', fontsize=11)
    ax4.set_ylabel('绝对误差', fontsize=11)
    ax4.set_title('预测误差对比', fontsize=12, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3, axis='y')
    
    # 子图5：散点图对比
    ax5 = plt.subplot(3, 2, 5)
    ax5.scatter(y_test_original, y_gray_pred, alpha=0.7, s=100, 
                label='灰色模型', color='#A23B72', edgecolors='black', linewidth=1)
    ax5.scatter(y_test_original, y_elm_pred, alpha=0.7, s=100, 
                label='KPCA-GA-ELM', color='#F18F01', edgecolors='black', linewidth=1)
    min_val = min(y_test_original.min(), y_gray_pred.min(), y_elm_pred.min())
    max_val = max(y_test_original.max(), y_gray_pred.max(), y_elm_pred.max())
    ax5.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='理想线')
    ax5.set_xlabel('真实值', fontsize=11)
    ax5.set_ylabel('预测值', fontsize=11)
    ax5.set_title('预测值与真实值散点图', fontsize=12, fontweight='bold')
    ax5.legend(fontsize=10)
    ax5.grid(True, alpha=0.3)
    
    # 子图6：指标对比雷达图
    ax6 = plt.subplot(3, 2, 6, projection='polar')
    
    # 归一化指标（用于雷达图）
    def normalize_metric(value, metric_name):
        if metric_name in ['MAE', 'RMSE', 'MAPE', 'SMAPE']:
            # 误差类指标：越小越好，取倒数
            return 1 / (1 + value / 100)
        elif metric_name == 'R2':
            # R²：越大越好，但可能为负
            return max(0, min(1, (value + 1) / 2))
        elif metric_name == 'DA':
            # 方向准确率：0-100，归一化到0-1
            return value / 100
        return value
    
    categories = ['MAE', 'RMSE', 'MAPE', 'R²', 'DA']
    gray_values = [
        normalize_metric(gray_metrics['MAE'], 'MAE'),
        normalize_metric(gray_metrics['RMSE'], 'RMSE'),
        normalize_metric(gray_metrics['MAPE'], 'MAPE'),
        normalize_metric(gray_metrics['R2'], 'R2'),
        normalize_metric(gray_metrics['DA'], 'DA')
    ]
    elm_values = [
        normalize_metric(elm_metrics['MAE'], 'MAE'),
        normalize_metric(elm_metrics['RMSE'], 'RMSE'),
        normalize_metric(elm_metrics['MAPE'], 'MAPE'),
        normalize_metric(elm_metrics['R2'], 'R2'),
        normalize_metric(elm_metrics['DA'], 'DA')
    ]
    
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    gray_values += gray_values[:1]
    elm_values += elm_values[:1]
    angles += angles[:1]
    
    ax6.plot(angles, gray_values, 'o-', linewidth=2, label='灰色模型', color='#A23B72')
    ax6.fill(angles, gray_values, alpha=0.25, color='#A23B72')
    ax6.plot(angles, elm_values, 's-', linewidth=2, label='KPCA-GA-ELM', color='#F18F01')
    ax6.fill(angles, elm_values, alpha=0.25, color='#F18F01')
    ax6.set_xticks(angles[:-1])
    ax6.set_xticklabels(categories, fontsize=10)
    ax6.set_ylim(0, 1)
    ax6.set_title('模型性能雷达图\n(归一化指标，越大越好)', 
                  fontsize=12, fontweight='bold', pad=20)
    ax6.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
    ax6.grid(True)
    
    plt.tight_layout()
    plt.savefig('prediction_results_optimized.png', dpi=300, bbox_inches='tight')
    print("预测结果图已保存为: prediction_results_optimized.png")
    
    # 9. 绘制残差分析图
    print("\n【步骤9】残差分析可视化")
    print("-" * 80)
    ModelEvaluatorEnhanced.plot_residuals(y_test_original, y_gray_pred, "灰色模型")
    ModelEvaluatorEnhanced.plot_residuals(y_test_original, y_elm_pred, "KPCA-GA-ELM")
    
    # 10. 保存结果
    print("\n【步骤10】保存预测结果")
    print("-" * 80)
    
    results_df = pd.DataFrame({
        '年份': test_years,
        '真实值': y_test_original,
        '灰色模型预测': y_gray_pred,
        'KPCA-GA-ELM预测': y_elm_pred,
        '灰色模型误差': y_test_original - y_gray_pred,
        'KPCA-GA-ELM误差': y_test_original - y_elm_pred,
        '灰色模型相对误差(%)': (y_test_original - y_gray_pred) / y_test_original * 100,
        'KPCA-GA-ELM相对误差(%)': (y_test_original - y_elm_pred) / y_test_original * 100
    })
    
    if y_ensemble_pred is not None:
        results_df['集成模型预测'] = y_ensemble_pred
        results_df['集成模型误差'] = y_test_original - y_ensemble_pred
        results_df['集成模型相对误差(%)'] = (y_test_original - y_ensemble_pred) / y_test_original * 100
    
    results_df.to_csv('prediction_results_optimized.csv', index=False, encoding='utf-8-sig')
    print("预测结果已保存为: prediction_results_optimized.csv")
    
    # 保存模型参数
    params_df = pd.DataFrame({
        '参数': ['发展系数a', '灰色作用量b', '隐藏层节点数', '激活函数', '正则化参数C'],
        '值': [
            f"{gray_params['a']:.6f}",
            f"{gray_params['b']:.6f}",
            best_params['hidden_nodes'],
            best_params['activation'],
            f"{best_params['C']:.4f}"
        ]
    })
    params_df.to_csv('model_parameters_optimized.csv', index=False, encoding='utf-8-sig')
    print("模型参数已保存为: model_parameters_optimized.csv")
    
    print("\n" + "=" * 80)
    print("程序执行完成！")
    print("=" * 80)
    
    print("\n优化效果总结:")
    print(f"  灰色模型 - MAPE: {gray_metrics['MAPE']:.2f}%, R²: {gray_metrics['R2']:.4f}")
    print(f"  KPCA-GA-ELM - MAPE: {elm_metrics['MAPE']:.2f}%, R²: {elm_metrics['R2']:.4f}")
    if ensemble_metrics:
        print(f"  集成模型 - MAPE: {ensemble_metrics['MAPE']:.2f}%, R²: {ensemble_metrics['R2']:.4f}")
    
    plt.show()


if __name__ == '__main__':
    main()
