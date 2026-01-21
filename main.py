# -*- coding: utf-8 -*-
"""
主程序：基于灰色理论和KPCA-GA-ELM的河源市物流需求预测
"""
import numpy as np
import pandas as pd
from data_loader import DataLoader
from gray_model import GrayModel
from kpca_module import KPCA_Module
from ga_optimizer import GA_Optimizer
from elm_model import ELM_Model
from model_evaluator import ModelEvaluator
import config
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号


def main():
    """主函数"""
    print("=" * 60)
    print("基于灰色理论和KPCA-GA-ELM的河源市物流需求预测")
    print("=" * 60)
    
    # 1. 数据加载和预处理
    print("\n【步骤1】数据加载和预处理")
    data_loader = DataLoader()
    
    # 尝试加载数据，如果不存在则创建示例数据
    data = data_loader.load_data()
    if data is None:
        print("创建示例数据...")
        data = data_loader.create_sample_data()
    
    # 获取原始数据用于灰色模型
    y_original = data['logistics_demand'].values
    n_train = int(len(y_original) * config.TRAIN_RATIO)
    y_train_original = y_original[:n_train]
    y_test_original = y_original[n_train:]
    
    # 获取标准化后的数据用于ELM模型
    X, y = data_loader.preprocess_data(target_col='logistics_demand')
    X_train, X_test, y_train, y_test = data_loader.split_data(X, y, config.TRAIN_RATIO)
    
    print(f"训练集大小: {X_train.shape[0]}, 测试集大小: {X_test.shape[0]}")
    
    # 2. 灰色模型预测（使用原始数据）
    print("\n【步骤2】灰色GM(1,1)模型预测")
    gray_model = GrayModel()
    gray_model.fit(y_train_original)
    gray_params = gray_model.get_params()
    print(f"灰色模型参数 - a: {gray_params['a']:.6f}, b: {gray_params['b']:.6f}")
    
    # 灰色模型预测
    n_predict = len(y_test_original)
    y_gray_pred = gray_model.predict(n_predict)
    
    # 评估灰色模型（在原始尺度上）
    gray_metrics = ModelEvaluator.evaluate_all(y_test_original, y_gray_pred)
    ModelEvaluator.print_metrics(gray_metrics, "灰色模型评估结果")
    
    # 3. KPCA降维（处理小样本情况）
    print("\n【步骤3】KPCA特征降维")
    # 如果样本数小于特征数，跳过KPCA降维
    if X_train.shape[0] < X_train.shape[1]:
        print(f"警告：训练样本数({X_train.shape[0]})小于特征数({X_train.shape[1]})，跳过KPCA降维")
        X_train_kpca = X_train
        X_test_kpca = X_test
    else:
        kpca = KPCA_Module(
            kernel=config.KPCA_PARAMS['kernel'],
            gamma=config.KPCA_PARAMS['gamma']
        )
        X_train_kpca = kpca.fit_transform(X_train)
        X_test_kpca = kpca.transform(X_test)
        
        print(f"原始特征维度: {X_train.shape[1]} -> 降维后: {X_train_kpca.shape[1]}")
        explained_ratio = kpca.get_explained_variance_ratio()
        print(f"累积解释方差比: {np.sum(explained_ratio):.4f}")
    
    # 4. 遗传算法优化ELM参数
    print("\n【步骤4】遗传算法优化ELM参数")
    # 划分验证集用于GA优化
    n_val = max(1, int(len(X_train_kpca) * 0.2))  # 至少1个样本
    if len(X_train_kpca) > n_val:
        X_train_ga = X_train_kpca[:-n_val]
        X_val_ga = X_train_kpca[-n_val:]
        y_train_ga = y_train[:-n_val]
        y_val_ga = y_train[-n_val:]
    else:
        # 如果样本太少，直接用全部训练集
        X_train_ga = X_train_kpca
        X_val_ga = X_train_kpca
        y_train_ga = y_train
        y_val_ga = y_train
    
    ga_optimizer = GA_Optimizer(X_train_ga, y_train_ga, X_val_ga, y_val_ga)
    best_params = ga_optimizer.optimize()
    
    print(f"最优ELM参数: {best_params}")
    
    # 5. ELM模型训练和预测
    print("\n【步骤5】ELM模型训练和预测")
    elm_model = ELM_Model(
        hidden_nodes=best_params['hidden_nodes'],
        activation=best_params['activation']
    )
    elm_model.fit(X_train_kpca, y_train)
    y_elm_pred_scaled = elm_model.predict(X_test_kpca)
    
    # 反标准化ELM预测结果到原始尺度
    y_elm_pred = data_loader.inverse_transform_y(y_elm_pred_scaled)
    
    # 评估ELM模型（在原始尺度上）
    elm_metrics = ModelEvaluator.evaluate_all(y_test_original, y_elm_pred)
    ModelEvaluator.print_metrics(elm_metrics, "ELM模型评估结果")
    
    # 6. 模型对比
    print("\n【步骤6】模型对比分析")
    print("\n模型性能对比:")
    print(f"{'模型':<15} {'MAE':<10} {'RMSE':<10} {'MAPE':<10} {'R2':<10}")
    print("-" * 60)
    print(f"{'灰色模型':<15} {gray_metrics['MAE']:<10.4f} {gray_metrics['RMSE']:<10.4f} "
          f"{gray_metrics['MAPE']:<10.2f}% {gray_metrics['R2']:<10.4f}")
    print(f"{'KPCA-GA-ELM':<15} {elm_metrics['MAE']:<10.4f} {elm_metrics['RMSE']:<10.4f} "
          f"{elm_metrics['MAPE']:<10.2f}% {elm_metrics['R2']:<10.4f}")
    
    # 7. 可视化结果（在原始尺度上）
    print("\n【步骤7】绘制预测结果图")
    plt.figure(figsize=(15, 10))
    
    # 子图1：灰色模型预测结果
    plt.subplot(2, 2, 1)
    plt.plot(y_test_original, 'o-', label='真实值', linewidth=2, markersize=6)
    plt.plot(y_gray_pred, 's-', label='灰色模型预测', linewidth=2, markersize=6)
    plt.xlabel('样本序号')
    plt.ylabel('物流需求')
    plt.title('灰色GM(1,1)模型预测结果')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图2：ELM模型预测结果
    plt.subplot(2, 2, 2)
    plt.plot(y_test_original, 'o-', label='真实值', linewidth=2, markersize=6)
    plt.plot(y_elm_pred, '^-', label='KPCA-GA-ELM预测', linewidth=2, markersize=6)
    plt.xlabel('样本序号')
    plt.ylabel('物流需求')
    plt.title('KPCA-GA-ELM模型预测结果')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图3：预测误差对比
    plt.subplot(2, 2, 3)
    gray_error = y_test_original - y_gray_pred
    elm_error = y_test_original - y_elm_pred
    x_pos = np.arange(len(y_test_original))
    width = 0.35
    plt.bar(x_pos - width/2, np.abs(gray_error), width, label='灰色模型', alpha=0.7)
    plt.bar(x_pos + width/2, np.abs(elm_error), width, label='KPCA-GA-ELM', alpha=0.7)
    plt.xlabel('样本序号')
    plt.ylabel('绝对误差')
    plt.title('预测误差对比')
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    
    # 子图4：散点图对比
    plt.subplot(2, 2, 4)
    plt.scatter(y_test_original, y_gray_pred, alpha=0.6, label='灰色模型', s=50)
    plt.scatter(y_test_original, y_elm_pred, alpha=0.6, label='KPCA-GA-ELM', s=50)
    plt.plot([y_test_original.min(), y_test_original.max()], 
             [y_test_original.min(), y_test_original.max()], 
             'r--', lw=2, label='理想线')
    plt.xlabel('真实值')
    plt.ylabel('预测值')
    plt.title('预测值与真实值散点图')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('prediction_results.png', dpi=300, bbox_inches='tight')
    print("预测结果图已保存为: prediction_results.png")
    plt.show()
    
    # 8. 保存结果
    print("\n【步骤8】保存预测结果")
    results_df = pd.DataFrame({
        '真实值': y_test_original,
        '灰色模型预测': y_gray_pred,
        'KPCA-GA-ELM预测': y_elm_pred,
        '灰色模型误差': y_test_original - y_gray_pred,
        'KPCA-GA-ELM误差': y_test_original - y_elm_pred
    })
    results_df.to_csv('prediction_results.csv', index=False, encoding='utf-8-sig')
    print("预测结果已保存为: prediction_results.csv")
    
    print("\n" + "=" * 60)
    print("程序执行完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()
