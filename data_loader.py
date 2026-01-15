# -*- coding: utf-8 -*-
"""
数据加载和预处理模块
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import config


class DataLoader:
    """数据加载和预处理类"""
    
    def __init__(self, data_path=None):
        """
        初始化
        :param data_path: 数据文件路径
        """
        self.data_path = data_path or config.DATA_FILE
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.data = None
        
    def load_data(self):
        """
        加载数据
        :return: DataFrame
        """
        try:
            self.data = pd.read_csv(self.data_path, encoding='utf-8')
            print(f"数据加载成功，形状: {self.data.shape}")
            return self.data
        except FileNotFoundError:
            print(f"错误：找不到数据文件 {self.data_path}")
            print("请确保数据文件存在，或使用create_sample_data()创建示例数据")
            return None
        except Exception as e:
            print(f"数据加载出错: {e}")
            return None
    
    def create_sample_data(self):
        """
        创建示例数据（用于测试）
        :return: DataFrame
        """
        # 生成示例数据：年份、GDP、人口、工业产值、物流需求等
        years = range(2010, 2024)
        np.random.seed(42)
        
        # 生成相关指标数据
        gdp = np.cumsum(np.random.randn(len(years)) * 50 + 1000)
        population = np.cumsum(np.random.randn(len(years)) * 2 + 500)
        industry = np.cumsum(np.random.randn(len(years)) * 30 + 800)
        retail = np.cumsum(np.random.randn(len(years)) * 20 + 600)
        
        # 物流需求（目标变量，与其他指标相关）
        logistics_demand = (
            0.3 * gdp + 
            0.2 * population + 
            0.25 * industry + 
            0.15 * retail + 
            np.random.randn(len(years)) * 50
        )
        
        data = pd.DataFrame({
            'year': years,
            'GDP': gdp,
            'population': population,
            'industry_output': industry,
            'retail_sales': retail,
            'logistics_demand': logistics_demand
        })
        
        # 保存示例数据
        import os
        os.makedirs(config.DATA_DIR, exist_ok=True)
        data.to_csv(self.data_path, index=False, encoding='utf-8-sig')
        print(f"示例数据已创建并保存到: {self.data_path}")
        self.data = data
        return data
    
    def preprocess_data(self, target_col='logistics_demand', feature_cols=None):
        """
        数据预处理
        :param target_col: 目标变量列名
        :param feature_cols: 特征列名列表，如果为None则自动选择
        :return: X, y (特征和目标变量)
        """
        if self.data is None:
            self.load_data()
        
        if self.data is None:
            return None, None
        
        # 自动选择特征列（排除年份和目标变量）
        if feature_cols is None:
            feature_cols = [col for col in self.data.columns 
                          if col not in ['year', target_col]]
        
        X = self.data[feature_cols].values
        y = self.data[target_col].values.reshape(-1, 1)
        
        # 数据标准化
        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y)
        
        return X_scaled, y_scaled.flatten()
    
    def split_data(self, X, y, train_ratio=0.8):
        """
        划分训练集和测试集
        :param X: 特征数据
        :param y: 目标变量
        :param train_ratio: 训练集比例
        :return: X_train, X_test, y_train, y_test
        """
        n_train = int(len(X) * train_ratio)
        
        X_train = X[:n_train]
        X_test = X[n_train:]
        y_train = y[:n_train]
        y_test = y[n_train:]
        
        return X_train, X_test, y_train, y_test
    
    def inverse_transform_y(self, y_scaled):
        """
        反标准化目标变量
        :param y_scaled: 标准化后的目标变量
        :return: 原始尺度的目标变量
        """
        return self.scaler_y.inverse_transform(y_scaled.reshape(-1, 1)).flatten()
