# -*- coding: utf-8 -*-
"""
增强的模型评估器
添加更多评估指标和诊断功能
"""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class ModelEvaluatorEnhanced:
    """增强的模型评估器"""
    
    @staticmethod
    def calculate_mae(y_true, y_pred):
        """平均绝对误差"""
        return mean_absolute_error(y_true, y_pred)
    
    @staticmethod
    def calculate_rmse(y_true, y_pred):
        """均方根误差"""
        return np.sqrt(mean_squared_error(y_true, y_pred))
    
    @staticmethod
    def calculate_mape(y_true, y_pred):
        """平均绝对百分比误差"""
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        # 避免除以零
        mask = y_true != 0
        if not np.any(mask):
            return float('inf')
        
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    @staticmethod
    def calculate_smape(y_true, y_pred):
        """对称平均绝对百分比误差（更稳定）"""
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        numerator = np.abs(y_pred - y_true)
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
        
        # 避免除以零
        mask = denominator != 0
        if not np.any(mask):
            return float('inf')
        
        return np.mean(numerator[mask] / denominator[mask]) * 100
    
    @staticmethod
    def calculate_r2(y_true, y_pred):
        """R²决定系数"""
        return r2_score(y_true, y_pred)
    
    @staticmethod
    def calculate_direction_accuracy(y_true, y_pred):
        """方向准确率"""
        if len(y_true) < 2:
            return np.nan
        
        true_direction = np.diff(y_true) > 0
        pred_direction = np.diff(y_pred) > 0
        
        return np.mean(true_direction == pred_direction) * 100
    
    @staticmethod
    def evaluate_all(y_true, y_pred):
        """
        计算所有评估指标
        :param y_true: 真实值
        :param y_pred: 预测值
        :return: 指标字典
        """
        metrics = {
            'MAE': ModelEvaluatorEnhanced.calculate_mae(y_true, y_pred),
            'RMSE': ModelEvaluatorEnhanced.calculate_rmse(y_true, y_pred),
            'MAPE': ModelEvaluatorEnhanced.calculate_mape(y_true, y_pred),
            'SMAPE': ModelEvaluatorEnhanced.calculate_smape(y_true, y_pred),
            'R2': ModelEvaluatorEnhanced.calculate_r2(y_true, y_pred),
            'DA': ModelEvaluatorEnhanced.calculate_direction_accuracy(y_true, y_pred)
        }
        
        return metrics
    
    @staticmethod
    def print_metrics(metrics, title="模型评估结果"):
        """打印评估指标"""
        print("\n" + "=" * 60)
        print(title)
        print("=" * 60)
        print(f"MAE (平均绝对误差)        : {metrics['MAE']:.4f}")
        print(f"RMSE (均方根误差)         : {metrics['RMSE']:.4f}")
        print(f"MAPE (平均绝对百分比误差) : {metrics['MAPE']:.2f}%")
        print(f"SMAPE (对称MAPE)          : {metrics['SMAPE']:.2f}%")
        print(f"R² (决定系数)             : {metrics['R2']:.4f}")
        print(f"DA (方向准确率)           : {metrics['DA']:.2f}%")
        print("=" * 60)
    
    @staticmethod
    def residual_analysis(y_true, y_pred, model_name="模型"):
        """
        残差分析
        :param y_true: 真实值
        :param y_pred: 预测值
        :param model_name: 模型名称
        """
        residuals = y_true - y_pred
        
        print(f"\n{model_name}残差分析:")
        print(f"残差均值: {np.mean(residuals):.4f}")
        print(f"残差标准差: {np.std(residuals):.4f}")
        print(f"残差最大值: {np.max(residuals):.4f}")
        print(f"残差最小值: {np.min(residuals):.4f}")
        
        # 正态性检验
        from scipy import stats
        _, p_value = stats.shapiro(residuals)
        print(f"Shapiro-Wilk正态性检验 p值: {p_value:.4f}")
        if p_value > 0.05:
            print("  → 残差服从正态分布（p > 0.05）")
        else:
            print("  → 残差不服从正态分布（p ≤ 0.05）")
        
        return residuals
    
    @staticmethod
    def plot_residuals(y_true, y_pred, model_name="模型"):
        """
        绘制残差图
        :param y_true: 真实值
        :param y_pred: 预测值
        :param model_name: 模型名称
        """
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # 残差序列图
        axes[0, 0].plot(residuals, 'o-', linewidth=2, markersize=6)
        axes[0, 0].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[0, 0].set_xlabel('样本序号')
        axes[0, 0].set_ylabel('残差')
        axes[0, 0].set_title(f'{model_name} - 残差序列图')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 残差直方图
        axes[0, 1].hist(residuals, bins=10, edgecolor='black', alpha=0.7)
        axes[0, 1].set_xlabel('残差')
        axes[0, 1].set_ylabel('频数')
        axes[0, 1].set_title(f'{model_name} - 残差分布直方图')
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        
        # 残差vs预测值
        axes[1, 0].scatter(y_pred, residuals, alpha=0.6, s=50)
        axes[1, 0].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[1, 0].set_xlabel('预测值')
        axes[1, 0].set_ylabel('残差')
        axes[1, 0].set_title(f'{model_name} - 残差vs预测值')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Q-Q图
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1, 1])
        axes[1, 1].set_title(f'{model_name} - Q-Q图')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        filename = f'{model_name}_residual_analysis.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"残差分析图已保存为: {filename}")
        
        return fig
    
    @staticmethod
    def compare_models(results_dict):
        """
        比较多个模型
        :param results_dict: {模型名: {'y_true': ..., 'y_pred': ..., 'metrics': ...}}
        """
        print("\n" + "=" * 80)
        print("模型性能对比")
        print("=" * 80)
        
        # 打印表头
        print(f"{'模型':<20} {'MAE':<12} {'RMSE':<12} {'MAPE':<12} {'R²':<12}")
        print("-" * 80)
        
        # 打印每个模型的指标
        for model_name, result in results_dict.items():
            metrics = result['metrics']
            print(f"{model_name:<20} "
                  f"{metrics['MAE']:<12.4f} "
                  f"{metrics['RMSE']:<12.4f} "
                  f"{metrics['MAPE']:<11.2f}% "
                  f"{metrics['R2']:<12.4f}")
        
        print("=" * 80)
        
        # 找出最佳模型
        best_model_mae = min(results_dict.items(), key=lambda x: x[1]['metrics']['MAE'])
        best_model_r2 = max(results_dict.items(), key=lambda x: x[1]['metrics']['R2'])
        
        print(f"\n最佳模型（MAE）: {best_model_mae[0]} (MAE={best_model_mae[1]['metrics']['MAE']:.4f})")
        print(f"最佳模型（R²）: {best_model_r2[0]} (R²={best_model_r2[1]['metrics']['R2']:.4f})")
