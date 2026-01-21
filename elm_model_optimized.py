# -*- coding: utf-8 -*-
"""
优化后的ELM模型
添加正则化、更好的初始化等
"""
import numpy as np


class ELM_Model_Optimized:
    """优化的极限学习机模型"""
    
    def __init__(self, hidden_nodes=20, activation='sigmoid', C=1.0, random_state=42):
        """
        初始化ELM模型
        :param hidden_nodes: 隐藏层节点数
        :param activation: 激活函数类型
        :param C: 正则化参数（越大正则化越弱）
        :param random_state: 随机种子
        """
        self.hidden_nodes = hidden_nodes
        self.activation = activation
        self.C = C
        self.random_state = random_state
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
        
        # 随机初始化输入权重和偏置（使用更好的初始化）
        np.random.seed(self.random_state)
        
        # Xavier初始化
        limit = np.sqrt(6.0 / (n_features + self.hidden_nodes))
        self.input_weights = np.random.uniform(-limit, limit, 
                                               (n_features, self.hidden_nodes))
        self.biases = np.random.uniform(-limit, limit, self.hidden_nodes)
        
        # 计算隐藏层输出
        H = X @ self.input_weights + self.biases
        H = self._activate(H)
        
        # 计算输出权重（使用正则化最小二乘）
        try:
            # 正则化最小二乘：(H^T H + I/C)^(-1) H^T y
            H_T_H = H.T @ H
            identity = np.eye(self.hidden_nodes)
            
            # 添加正则化项
            regularization = identity / self.C
            
            # 求解
            self.output_weights = np.linalg.solve(
                H_T_H + regularization, 
                H.T @ y
            )
        except:
            # 如果求解失败，使用伪逆
            try:
                self.output_weights = np.linalg.pinv(H) @ y
            except:
                # 最后的备选方案：最小二乘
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
    
    def get_params(self):
        """获取模型参数"""
        return {
            'hidden_nodes': self.hidden_nodes,
            'activation': self.activation,
            'C': self.C
        }
