# -*- coding: utf-8 -*-
"""
优化后的灰色GM(1,1)模型
包含残差修正、新陈代谢、背景值优化等改进
"""
import numpy as np


class GrayModelOptimized:
    """优化的灰色GM(1,1)预测模型"""
    
    def __init__(self, use_residual_correction=True, 
                 use_metabolism=False,
                 background_value_optimization=True):
        """
        初始化优化的灰色模型
        :param use_residual_correction: 是否使用残差修正
        :param use_metabolism: 是否使用新陈代谢模型
        :param background_value_optimization: 是否优化背景值
        """
        self.a = None  # 发展系数
        self.b = None  # 灰色作用量
        self.x0 = None  # 原始序列
        self.x1 = None  # 一次累加序列
        self.use_residual_correction = use_residual_correction
        self.use_metabolism = use_metabolism
        self.background_value_optimization = background_value_optimization
        self.residual_model = None  # 残差模型
        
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
            if self.background_value_optimization:
                # 优化的背景值：使用0.5作为权重（可调整）
                z = 0.5 * self.x1[i] + 0.5 * self.x1[i + 1]
            else:
                # 标准背景值
                z = (self.x1[i] + self.x1[i + 1]) / 2
            
            B[i, 0] = -z
            B[i, 1] = 1
            Y[i] = data[i + 1]
        
        # 最小二乘估计参数
        try:
            params = np.linalg.lstsq(B, Y, rcond=None)[0]
            self.a = params[0]
            self.b = params[1]
        except:
            params = np.linalg.pinv(B) @ Y
            self.a = params[0]
            self.b = params[1]
        
        # 残差修正
        if self.use_residual_correction:
            self._fit_residual_model()
        
        return self
    
    def _fit_residual_model(self):
        """拟合残差修正模型"""
        # 计算拟合值
        n = len(self.x0)
        fitted_values = []
        
        for k in range(1, n):
            x1_pred = (self.x0[0] - self.b / self.a) * np.exp(-self.a * k) + self.b / self.a
            if k == 0:
                x0_pred = x1_pred
            else:
                x1_pred_prev = (self.x0[0] - self.b / self.a) * np.exp(-self.a * (k-1)) + self.b / self.a
                x0_pred = x1_pred - x1_pred_prev
            fitted_values.append(x0_pred)
        
        # 计算残差
        residuals = self.x0[1:] - np.array(fitted_values)
        
        # 如果残差序列长度足够，建立残差的灰色模型
        if len(residuals) >= 4:
            try:
                self.residual_model = GrayModelOptimized(
                    use_residual_correction=False,  # 避免递归
                    use_metabolism=False,
                    background_value_optimization=self.background_value_optimization
                )
                self.residual_model.fit(residuals)
            except:
                self.residual_model = None
        else:
            self.residual_model = None
    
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
        
        # 残差修正
        if self.use_residual_correction and self.residual_model is not None:
            try:
                residual_pred = self.residual_model.predict(n_steps)
                x0_pred = x0_pred + residual_pred
            except:
                pass  # 如果残差预测失败，使用原始预测
        
        return x0_pred
    
    def predict_with_metabolism(self, new_data_point):
        """
        新陈代谢预测：加入新数据点，去掉最旧的数据点，重新训练
        :param new_data_point: 新的数据点
        :return: 下一步预测值
        """
        if not self.use_metabolism:
            raise ValueError("未启用新陈代谢模型")
        
        # 更新数据序列
        updated_data = np.append(self.x0[1:], new_data_point)
        
        # 重新训练
        self.fit(updated_data)
        
        # 预测下一步
        return self.predict(1)[0]
    
    def get_params(self):
        """获取模型参数"""
        return {
            'a': self.a, 
            'b': self.b,
            'has_residual_model': self.residual_model is not None
        }
    
    def get_fitted_values(self):
        """获取拟合值（用于模型诊断）"""
        n = len(self.x0)
        fitted_values = []
        
        for k in range(n):
            if k == 0:
                fitted_values.append(self.x0[0])
            else:
                x1_pred = (self.x0[0] - self.b / self.a) * np.exp(-self.a * k) + self.b / self.a
                x1_pred_prev = (self.x0[0] - self.b / self.a) * np.exp(-self.a * (k-1)) + self.b / self.a
                x0_pred = x1_pred - x1_pred_prev
                fitted_values.append(x0_pred)
        
        return np.array(fitted_values)
    
    def calculate_accuracy(self):
        """
        计算模型精度等级
        :return: 精度等级和相关指标
        """
        fitted = self.get_fitted_values()
        
        # 计算残差
        residuals = self.x0 - fitted
        
        # 计算相对误差
        relative_errors = np.abs(residuals / self.x0)
        avg_relative_error = np.mean(relative_errors)
        
        # 计算后验差比C
        s1 = np.std(self.x0)  # 原始序列标准差
        s2 = np.std(residuals)  # 残差序列标准差
        C = s2 / s1 if s1 != 0 else float('inf')
        
        # 计算小误差概率P
        threshold = 0.6745 * s1
        P = np.sum(np.abs(residuals) < threshold) / len(residuals)
        
        # 确定精度等级
        if C < 0.35 and P > 0.95:
            grade = "一级（好）"
        elif C < 0.50 and P > 0.80:
            grade = "二级（合格）"
        elif C < 0.65 and P > 0.70:
            grade = "三级（勉强）"
        else:
            grade = "四级（不合格）"
        
        return {
            'grade': grade,
            'C': C,
            'P': P,
            'avg_relative_error': avg_relative_error
        }
