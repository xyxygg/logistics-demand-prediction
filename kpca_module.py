# -*- coding: utf-8 -*-
"""
核主成分分析(KPCA)降维模块
"""
import numpy as np
from sklearn.decomposition import KernelPCA
from sklearn.preprocessing import StandardScaler
import config


class KPCA_Module:
    """核主成分分析模块"""
    
    def __init__(self, kernel='rbf', gamma=1.0, n_components=None):
        """
        初始化KPCA
        :param kernel: 核函数类型
        :param gamma: RBF核参数
        :param n_components: 主成分数量
        """
        self.kernel = kernel
        self.gamma = gamma
        self.n_components = n_components
        self.kpca = None
        self.scaler = StandardScaler()
        self.explained_variance_ratio_ = None
        
    def fit_transform(self, X, cumulative_threshold=0.95):
        """
        拟合模型并转换数据
        :param X: 输入特征
        :param cumulative_threshold: 累积贡献率阈值
        :return: 降维后的数据
        """
        # 数据标准化
        X_scaled = self.scaler.fit_transform(X)
        
        # 如果未指定主成分数量，根据累积贡献率确定
        if self.n_components is None:
            # 先使用所有主成分
            temp_kpca = KernelPCA(kernel=self.kernel, gamma=self.gamma)
            X_transformed = temp_kpca.fit_transform(X_scaled)
            
            # 计算特征值（通过方差）
            eigenvalues = np.var(X_transformed, axis=0)
            eigenvalues = np.sort(eigenvalues)[::-1]
            
            # 计算累积贡献率
            cumulative_ratio = np.cumsum(eigenvalues) / np.sum(eigenvalues)
            
            # 确定主成分数量
            self.n_components = np.argmax(cumulative_ratio >= cumulative_threshold) + 1
            print(f"根据累积贡献率{cumulative_threshold:.2%}，选择主成分数量: {self.n_components}")
        
        # 使用确定的主成分数量重新训练
        self.kpca = KernelPCA(
            kernel=self.kernel,
            gamma=self.gamma,
            n_components=self.n_components
        )
        
        X_transformed = self.kpca.fit_transform(X_scaled)
        
        # 计算解释方差比
        eigenvalues = np.var(X_transformed, axis=0)
        eigenvalues_norm = eigenvalues / np.sum(eigenvalues)
        self.explained_variance_ratio_ = eigenvalues_norm
        
        return X_transformed
    
    def transform(self, X):
        """
        转换新数据
        :param X: 输入特征
        :return: 降维后的数据
        """
        if self.kpca is None:
            raise ValueError("模型未训练，请先调用fit_transform()")
        
        X_scaled = self.scaler.transform(X)
        return self.kpca.transform(X_scaled)
    
    def get_explained_variance_ratio(self):
        """获取解释方差比"""
        return self.explained_variance_ratio_
