# -*- coding: utf-8 -*-
"""
极限学习机(ELM)模型
"""
import numpy as np


class ELM_Model:
    """极限学习机模型"""
    
    def __init__(self, hidden_nodes=20, activation='sigmoid'):
        """
        初始化ELM模型
        :param hidden_nodes: 隐藏层节点数
        :param activation: 激活函数类型
        """
        self.hidden_nodes = hidden_nodes
        self.activation = activation
        self.input_weights = None
        self.biases = None
        self.output_weights = None
        
        # 激活函数映射
        self.activation_functions = {
            'sigmoid': self._sigmoid,
            'tanh': self._tanh,
            'relu': self._relu
        }
        
    def _sigmoid(self, x):
        """Sigmoid激活函数"""
        return 1.0 / (1.0 + np.exp(-np.clip(x, -250, 250)))
    
    def _tanh(self, x):
        """Tanh激活函数"""
        return np.tanh(x)
    
    def _relu(self, x):
        """ReLU激活函数"""
        return np.maximum(0, x)
    
    def _activate(self, x):
        """应用激活函数"""
        func = self.activation_functions.get(self.activation, self._sigmoid)
        return func(x)
    
    def fit(self, X, y):
        """
        训练ELM模型
        :param X: 输入特征 (n_samples, n_features)
        :param y: 目标变量 (n_samples,)
        :return: self
        """
        X = np.array(X)
        y = np.array(y).reshape(-1, 1)
        
        n_samples, n_features = X.shape
        
        # 随机初始化输入权重和偏置
        np.random.seed(42)
        self.input_weights = np.random.randn(n_features, self.hidden_nodes)
        self.biases = np.random.randn(self.hidden_nodes)
        
        # 计算隐藏层输出
        H = X @ self.input_weights + self.biases
        H = self._activate(H)
        
        # 计算输出权重（使用伪逆）
        try:
            self.output_weights = np.linalg.pinv(H) @ y
        except:
            # 如果伪逆计算失败，使用最小二乘
            self.output_weights = np.linalg.lstsq(H, y, rcond=None)[0]
        
        return self
    
    def predict(self, X):
        """
        预测
        :param X: 输入特征
        :return: 预测值
        """
        if self.output_weights is None:
            raise ValueError("模型未训练，请先调用fit()方法")
        
        X = np.array(X)
        
        # 计算隐藏层输出
        H = X @ self.input_weights + self.biases
        H = self._activate(H)
        
        # 计算输出
        y_pred = H @ self.output_weights
        
        return y_pred.flatten()
