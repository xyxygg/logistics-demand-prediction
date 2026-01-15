# -*- coding: utf-8 -*-
"""
模型评估模块
"""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class ModelEvaluator:
    """模型评估类"""
    
    @staticmethod
    def mae(y_true, y_pred):
        """平均绝对误差"""
        return mean_absolute_error(y_true, y_pred)
    
    @staticmethod
    def rmse(y_true, y_pred):
        """均方根误差"""
        return np.sqrt(mean_squared_error(y_true, y_pred))
    
    @staticmethod
    def mape(y_true, y_pred):
        """平均绝对百分比误差"""
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        # 避免除以0
        mask = y_true != 0
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    @staticmethod
    def r2(y_true, y_pred):
        """R²决定系数"""
        return r2_score(y_true, y_pred)
    
    @staticmethod
    def evaluate_all(y_true, y_pred):
        """
        计算所有评估指标
        :param y_true: 真实值
        :param y_pred: 预测值
        :return: 评估指标字典
        """
        metrics = {
            'MAE': ModelEvaluator.mae(y_true, y_pred),
            'RMSE': ModelEvaluator.rmse(y_true, y_pred),
            'MAPE': ModelEvaluator.mape(y_true, y_pred),
            'R2': ModelEvaluator.r2(y_true, y_pred)
        }
        return metrics
    
    @staticmethod
    def print_metrics(metrics, title="模型评估结果"):
        """打印评估指标"""
        print(f"\n{title}")
        print("-" * 40)
        for metric, value in metrics.items():
            if metric == 'MAPE':
                print(f"{metric:10s}: {value:.2f}%")
            elif metric == 'R2':
                print(f"{metric:10s}: {value:.4f}")
            else:
                print(f"{metric:10s}: {value:.4f}")
        print("-" * 40)
