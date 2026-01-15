# -*- coding: utf-8 -*-
"""
灰色GM(1,1)模型
"""
import numpy as np


class GrayModel:
    """灰色GM(1,1)预测模型"""
    
    def __init__(self):
        self.a = None  # 发展系数
        self.b = None  # 灰色作用量
        self.x0 = None  # 原始序列
        self.x1 = None  # 一次累加序列
        
    def fit(self, data):
        """
        训练灰色模型
        :param data: 一维数组，原始数据序列
        :return: self
        """
        data = np.array(data)
        if len(data) < 4:
            raise ValueError("数据长度至少需要4个")
        
        self.x0 = data.copy()
        n = len(data)
        
        # 一次累加生成（1-AGO）
        self.x1 = np.cumsum(data)
        
        # 构建数据矩阵B和常数向量Y
        B = np.zeros((n - 1, 2))
        Y = np.zeros(n - 1)
        
        for i in range(n - 1):
            B[i, 0] = -(self.x1[i] + self.x1[i + 1]) / 2
            B[i, 1] = 1
            Y[i] = data[i + 1]
        
        # 最小二乘估计参数
        # [a, b]^T = (B^T * B)^(-1) * B^T * Y
        try:
            params = np.linalg.lstsq(B, Y, rcond=None)[0]
            self.a = params[0]
            self.b = params[1]
        except:
            # 如果求解失败，使用伪逆
            params = np.linalg.pinv(B) @ Y
            self.a = params[0]
            self.b = params[1]
        
        return self
    
    def predict(self, n_steps):
        """
        预测未来n_steps步
        :param n_steps: 预测步数
        :return: 预测值数组
        """
        if self.a is None or self.b is None:
            raise ValueError("模型未训练，请先调用fit()方法")
        
        predictions = []
        n = len(self.x0)
        
        # 预测一次累加序列
        for k in range(n, n + n_steps):
            x1_pred = (self.x0[0] - self.b / self.a) * np.exp(-self.a * k) + self.b / self.a
            predictions.append(x1_pred)
        
        # 还原为原始序列预测值
        x1_all = np.concatenate([self.x1, np.array(predictions)])
        x0_pred = np.diff(x1_all)[-n_steps:]
        
        return x0_pred
    
    def predict_single(self, k):
        """
        预测第k步的值
        :param k: 预测步数（从原始序列末尾开始计数）
        :return: 预测值
        """
        if self.a is None or self.b is None:
            raise ValueError("模型未训练，请先调用fit()方法")
        
        n = len(self.x0)
        # 预测一次累加序列
        x1_pred = (self.x0[0] - self.b / self.a) * np.exp(-self.a * (n + k - 1)) + self.b / self.a
        
        if k == 1:
            x0_pred = x1_pred - self.x1[-1]
        else:
            x1_pred_prev = (self.x0[0] - self.b / self.a) * np.exp(-self.a * (n + k - 2)) + self.b / self.a
            x0_pred = x1_pred - x1_pred_prev
        
        return x0_pred
    
    def get_params(self):
        """获取模型参数"""
        return {'a': self.a, 'b': self.b}
