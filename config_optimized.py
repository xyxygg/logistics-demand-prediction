# -*- coding: utf-8 -*-
"""
优化后的配置文件
"""
import os

# 项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 数据路径
DATA_DIR = os.path.join(BASE_DIR, 'data')
DATA_FILE = os.path.join(DATA_DIR, 'logistics_data_enhanced.csv')  # 增强数据文件
DATA_FILE_ORIGINAL = os.path.join(DATA_DIR, 'logistics_data.csv')  # 原始数据文件

# 模型参数
# 灰色模型参数
GRAY_MODEL_PARAMS = {
    'use_residual_correction': True,  # 使用残差修正
    'use_metabolism': True,  # 使用新陈代谢模型
    'background_value_optimization': True  # 背景值优化
}

# 降维/特征选择参数
FEATURE_REDUCTION_PARAMS = {
    'method': 'auto',  # 'auto', 'pca', 'kpca', 'feature_selection', 'none'
    'min_samples_for_kpca': 20,  # 使用KPCA的最小样本数
    'variance_threshold': 0.95,  # 累积方差阈值
    'max_components_ratio': 0.7,  # 最大主成分数占特征数的比例
}

# PCA参数（小样本更稳定）
PCA_PARAMS = {
    'n_components': None,  # 自动确定
    'variance_threshold': 0.95
}

# KPCA参数（仅在样本数足够时使用）
KPCA_PARAMS = {
    'kernel': 'rbf',
    'gamma': 0.5,  # 1.0 → 0.5（降低复杂度）
    'n_components': None
}

# 遗传算法参数（优化后）
GA_PARAMS = {
    'population_size': 20,    # 50 → 20（减小搜索空间）
    'generations': 30,        # 100 → 30（防止过拟合）
    'crossover_rate': 0.8,
    'mutation_rate': 0.2,     # 0.1 → 0.2（增加探索）
    'elitism_rate': 0.2,      # 0.1 → 0.2（保留更多优秀个体）
    'early_stopping': True,   # 早停
    'patience': 10            # 早停耐心值
}

# ELM参数范围（优化后）
ELM_PARAMS_RANGE = {
    'hidden_nodes': (5, 20),  # (10, 100) → (5, 20)（小样本用小网络）
    'activation': ['sigmoid', 'tanh'],  # 移除relu（小样本不稳定）
    'C': (0.1, 10.0)  # 正则化参数范围
}

# 数据分割
TRAIN_RATIO = 0.7  # 0.8 → 0.7（留更多测试数据）
VAL_RATIO = 0.15   # 验证集比例

# 交叉验证
CV_PARAMS = {
    'use_cv': True,  # 使用交叉验证
    'n_splits': 5,   # 折数
    'method': 'timeseries'  # 'timeseries' 或 'kfold'
}

# 模型集成
ENSEMBLE_PARAMS = {
    'use_ensemble': True,
    'models': ['gray', 'elm', 'svr'],  # 可选: 'gray', 'elm', 'svr', 'rf', 'xgboost'
    'weights': {
        'gray': 0.4,
        'elm': 0.3,
        'svr': 0.3
    }
}

# 评估指标
METRICS = ['MAE', 'RMSE', 'MAPE', 'SMAPE', 'R2', 'DA']

# 特征工程
FEATURE_ENGINEERING = {
    'use_lag_features': True,  # 使用滞后特征
    'lag_periods': [1, 2],     # 滞后期数
    'use_growth_rate': True,   # 使用增长率特征
    'use_ratio_features': True,  # 使用比例特征
    'use_interaction': False   # 使用交互特征（小样本不建议）
}

# 数据增强
DATA_AUGMENTATION = {
    'use_augmentation': False,  # 是否使用数据增强
    'method': 'interpolation',  # 'interpolation', 'smote', 'noise'
    'interpolation_method': 'cubic',  # 'linear', 'cubic', 'spline'
    'target_samples': 50  # 目标样本数
}

# 可视化
VISUALIZATION = {
    'save_plots': True,
    'plot_format': 'png',
    'dpi': 300,
    'figsize': (15, 10)
}
