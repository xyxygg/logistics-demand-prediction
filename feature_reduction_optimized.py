# -*- coding: utf-8 -*-
"""
优化后的降维/特征选择模块
根据样本数自动选择合适的方法
"""
import numpy as np
from sklearn.decomposition import PCA, KernelPCA
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
from sklearn.preprocessing import StandardScaler
import config_optimized as config


class FeatureReductionModule:
    """智能特征降维/选择模块"""
    
    def __init__(self, method='auto'):
        """
        初始化
        :param method: 'auto', 'pca', 'kpca', 'feature_selection', 'none'
        """
        self.method = method
        self.reducer = None
        self.scaler = StandardScaler()
        self.n_components = None
        self.selected_features = None
        self.explained_variance_ratio_ = None
        
    def fit_transform(self, X, y=None):
        """
        拟合并转换数据
        :param X: 输入特征
        :param y: 目标变量（用于特征选择）
        :return: 降维/选择后的数据
        """
        n_samples, n_features = X.shape
        
        # 数据标准化
        X_scaled = self.scaler.fit_transform(X)
        
        # 自动选择方法
        if self.method == 'auto':
            if n_samples < config.FEATURE_REDUCTION_PARAMS['min_samples_for_kpca']:
                if n_samples < n_features * 2:
                    # 样本数太少，使用特征选择
                    self.method = 'feature_selection'
                    print(f"样本数({n_samples})较少，自动选择特征选择方法")
                else:
                    # 使用PCA
                    self.method = 'pca'
                    print(f"样本数({n_samples})适中，自动选择PCA方法")
            else:
                # 样本数足够，使用KPCA
                self.method = 'kpca'
                print(f"样本数({n_samples})充足，自动选择KPCA方法")
        
        # 根据选择的方法进行降维/特征选择
        if self.method == 'none':
            print("不进行降维/特征选择")
            return X_scaled
        
        elif self.method == 'feature_selection':
            return self._feature_selection(X_scaled, y)
        
        elif self.method == 'pca':
            return self._pca_reduction(X_scaled)
        
        elif self.method == 'kpca':
            return self._kpca_reduction(X_scaled)
        
        else:
            raise ValueError(f"未知的方法: {self.method}")
    
    def _feature_selection(self, X, y):
        """特征选择"""
        n_samples, n_features = X.shape
        
        # 确定选择的特征数
        k = min(
            max(2, int(n_features * 0.6)),  # 至少2个，最多60%
            n_samples - 1  # 不超过样本数-1
        )
        
        print(f"使用特征选择：{n_features} → {k}")
        
        # 使用F检验选择特征
        self.reducer = SelectKBest(f_regression, k=k)
        X_selected = self.reducer.fit_transform(X, y)
        
        # 记录选择的特征索引
        self.selected_features = self.reducer.get_support(indices=True)
        print(f"选择的特征索引: {self.selected_features}")
        
        # 计算特征重要性
        scores = self.reducer.scores_
        self.explained_variance_ratio_ = scores / np.sum(scores)
        
        return X_selected
    
    def _pca_reduction(self, X):
        """PCA降维"""
        n_samples, n_features = X.shape
        
        # 确定主成分数量
        max_components = min(
            n_samples - 1,
            n_features,
            int(n_features * config.FEATURE_REDUCTION_PARAMS['max_components_ratio'])
        )
        
        # 先用全部主成分拟合
        temp_pca = PCA(n_components=max_components)
        temp_pca.fit(X)
        
        # 根据累积方差确定主成分数
        cumsum_var = np.cumsum(temp_pca.explained_variance_ratio_)
        threshold = config.PCA_PARAMS['variance_threshold']
        n_components = np.argmax(cumsum_var >= threshold) + 1
        n_components = max(2, min(n_components, max_components))  # 至少2个
        
        print(f"使用PCA降维：{n_features} → {n_components}")
        print(f"累积解释方差: {cumsum_var[n_components-1]:.4f}")
        
        # 使用确定的主成分数重新拟合
        self.reducer = PCA(n_components=n_components)
        X_reduced = self.reducer.fit_transform(X)
        
        self.n_components = n_components
        self.explained_variance_ratio_ = self.reducer.explained_variance_ratio_
        
        return X_reduced
    
    def _kpca_reduction(self, X):
        """KPCA降维"""
        n_samples, n_features = X.shape
        
        # 确定主成分数量
        max_components = min(
            n_samples - 1,
            n_features,
            int(n_features * config.FEATURE_REDUCTION_PARAMS['max_components_ratio'])
        )
        
        # KPCA不能直接获取解释方差，先用较少的主成分
        n_components = max(2, int(max_components * 0.8))
        
        print(f"使用KPCA降维：{n_features} → {n_components}")
        
        self.reducer = KernelPCA(
            kernel=config.KPCA_PARAMS['kernel'],
            gamma=config.KPCA_PARAMS['gamma'],
            n_components=n_components
        )
        
        X_reduced = self.reducer.fit_transform(X)
        
        self.n_components = n_components
        
        # 估计解释方差比
        eigenvalues = np.var(X_reduced, axis=0)
        self.explained_variance_ratio_ = eigenvalues / np.sum(eigenvalues)
        
        return X_reduced
    
    def transform(self, X):
        """转换新数据"""
        if self.reducer is None and self.method != 'none':
            raise ValueError("模型未训练，请先调用fit_transform()")
        
        X_scaled = self.scaler.transform(X)
        
        if self.method == 'none':
            return X_scaled
        
        return self.reducer.transform(X_scaled)
    
    def get_feature_importance(self):
        """获取特征重要性"""
        if self.explained_variance_ratio_ is not None:
            return self.explained_variance_ratio_
        return None
