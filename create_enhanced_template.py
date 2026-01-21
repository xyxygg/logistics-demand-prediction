# -*- coding: utf-8 -*-
"""
数据收集模板 - 增强版
根据广西论文的指标体系，为河源市定制
"""
import pandas as pd
import os

def create_enhanced_data_template():
    """
    创建增强的数据模板
    参考《基于灰色理论的广西果蔬冷链物流需求及其影响因素预测研究》
    """
    
    # 年份范围
    years = list(range(2010, 2024))
    
    # 创建数据框架
    template = pd.DataFrame({
        # 基本信息
        'year': years,
        
        # === 目标变量（物流需求指标）===
        'logistics_demand': [None] * len(years),  # 货运量（万吨）或货运周转量（万吨公里）
        
        # === 经济指标 ===
        'GDP': [None] * len(years),  # 地区生产总值（亿元）
        'GDP_per_capita': [None] * len(years),  # 人均GDP（元）
        'primary_industry': [None] * len(years),  # 第一产业增加值（亿元）
        'secondary_industry': [None] * len(years),  # 第二产业增加值（亿元）
        'tertiary_industry': [None] * len(years),  # 第三产业增加值（亿元）
        'fixed_asset_investment': [None] * len(years),  # 固定资产投资（亿元）
        'import_export': [None] * len(years),  # 进出口总额（亿美元）
        
        # === 社会指标 ===
        'population': [None] * len(years),  # 常住人口（万人）
        'urbanization_rate': [None] * len(years),  # 城镇化率（%）
        'retail_sales': [None] * len(years),  # 社会消费品零售总额（亿元）
        'urban_income': [None] * len(years),  # 城镇居民人均可支配收入（元）
        'rural_income': [None] * len(years),  # 农村居民人均可支配收入（元）
        
        # === 产业指标 ===
        'agriculture_output': [None] * len(years),  # 农林牧渔业总产值（亿元）
        'industry_output': [None] * len(years),  # 工业总产值（亿元）
        'tourism_revenue': [None] * len(years),  # 旅游业总收入（亿元）- 河源特色
        'industrial_enterprises': [None] * len(years),  # 规模以上工业企业数量（个）
        
        # === 基础设施指标 ===
        'highway_mileage': [None] * len(years),  # 公路里程（公里）
        'expressway_mileage': [None] * len(years),  # 高速公路里程（公里）
        'railway_mileage': [None] * len(years),  # 铁路营业里程（公里）
        
        # === 物流相关指标 ===
        'freight_volume': [None] * len(years),  # 货运量（万吨）
        'freight_turnover': [None] * len(years),  # 货运周转量（万吨公里）
        'postal_business': [None] * len(years),  # 邮政业务总量（亿元）
        'express_volume': [None] * len(years),  # 快递业务量（万件）
    })
    
    # 保存模板
    output_path = 'data/logistics_data_template_enhanced.csv'
    os.makedirs('data', exist_ok=True)
    template.to_csv(output_path, index=False, encoding='utf-8-sig')
    
    print("=" * 80)
    print("增强版数据模板创建成功！")
    print("=" * 80)
    print(f"\n模板文件位置：{output_path}")
    print(f"包含指标数量：{len(template.columns) - 1}个（不含年份）")
    
    print("\n【指标说明】")
    print("\n1. 目标变量（必填）：")
    print("   - logistics_demand: 物流需求指标")
    print("     可选：货运量（万吨）、货运周转量（万吨公里）、物流业增加值（亿元）")
    
    print("\n2. 核心指标（优先级高，建议必填）：")
    print("   - GDP: 地区生产总值（亿元）")
    print("   - population: 常住人口（万人）")
    print("   - primary_industry: 第一产业增加值（亿元）- 农业发达")
    print("   - tertiary_industry: 第三产业增加值（亿元）- 旅游业发达")
    print("   - retail_sales: 社会消费品零售总额（亿元）")
    print("   - fixed_asset_investment: 固定资产投资（亿元）")
    
    print("\n3. 重要指标（优先级中）：")
    print("   - urbanization_rate: 城镇化率（%）")
    print("   - agriculture_output: 农林牧渔业总产值（亿元）")
    print("   - tourism_revenue: 旅游业总收入（亿元）- 河源特色")
    print("   - highway_mileage: 公路里程（公里）")
    print("   - expressway_mileage: 高速公路里程（公里）")
    
    print("\n4. 补充指标（优先级低，可选）：")
    print("   - GDP_per_capita: 人均GDP")
    print("   - urban_income: 城镇居民人均可支配收入")
    print("   - rural_income: 农村居民人均可支配收入")
    print("   - import_export: 进出口总额")
    print("   - 其他指标...")
    
    print("\n【数据来源】")
    print("1. 河源市统计年鉴（主要来源）")
    print("2. 河源市国民经济和社会发展统计公报")
    print("3. 广东省统计年鉴（补充）")
    print("4. 中国城市统计年鉴")
    
    print("\n【填写说明】")
    print("1. 打开CSV文件，填写各年份对应的数据")
    print("2. 注意单位统一（亿元、万人、公里等）")
    print("3. 如果某个指标数据缺失，可以留空")
    print("4. 至少填写核心指标（6-8个）")
    print("5. 填写完成后，保存为 logistics_data_enhanced.csv")
    
    print("\n【特别提示】")
    print("河源市特点：")
    print("  - 第三产业发达（旅游业）→ 重点关注 tertiary_industry, tourism_revenue")
    print("  - 农业发达 → 重点关注 primary_industry, agriculture_output")
    print("  - 与广西相似 → 可参考广西论文的指标体系")
    
    return template


def create_sample_enhanced_data():
    """
    创建示例数据（用于测试）
    基于河源市的实际情况生成模拟数据
    """
    years = list(range(2010, 2024))
    n = len(years)
    
    import numpy as np
    np.random.seed(42)
    
    # 基于趋势生成数据
    t = np.arange(n)
    
    data = pd.DataFrame({
        'year': years,
        
        # 目标变量：物流需求（货运量，万吨）- 整体上升趋势
        'logistics_demand': 2000 + 300 * t + np.random.randn(n) * 100,
        
        # 经济指标
        'GDP': 450 + 70 * t + np.random.randn(n) * 20,  # 亿元
        'GDP_per_capita': 15000 + 2000 * t + np.random.randn(n) * 500,  # 元
        'primary_industry': 80 + 5 * t + np.random.randn(n) * 3,  # 亿元
        'secondary_industry': 200 + 30 * t + np.random.randn(n) * 10,  # 亿元
        'tertiary_industry': 170 + 35 * t + np.random.randn(n) * 8,  # 亿元
        'fixed_asset_investment': 300 + 40 * t + np.random.randn(n) * 15,  # 亿元
        'import_export': 5 + 1.5 * t + np.random.randn(n) * 0.5,  # 亿美元
        
        # 社会指标
        'population': 295 - 0.5 * t + np.random.randn(n) * 1,  # 万人（略有下降）
        'urbanization_rate': 45 + 1.5 * t + np.random.randn(n) * 0.5,  # %
        'retail_sales': 150 + 20 * t + np.random.randn(n) * 8,  # 亿元
        'urban_income': 18000 + 2500 * t + np.random.randn(n) * 500,  # 元
        'rural_income': 8000 + 1200 * t + np.random.randn(n) * 300,  # 元
        
        # 产业指标
        'agriculture_output': 120 + 8 * t + np.random.randn(n) * 4,  # 亿元
        'industry_output': 700 + 60 * t + np.random.randn(n) * 25,  # 亿元
        'tourism_revenue': 100 + 25 * t + np.random.randn(n) * 10,  # 亿元（河源特色）
        'industrial_enterprises': 200 + 15 * t + np.random.randn(n) * 5,  # 个
        
        # 基础设施指标
        'highway_mileage': 8000 + 500 * t + np.random.randn(n) * 100,  # 公里
        'expressway_mileage': 200 + 50 * t + np.random.randn(n) * 10,  # 公里
        'railway_mileage': 100 + 10 * t + np.random.randn(n) * 3,  # 公里
        
        # 物流相关指标
        'freight_volume': 2000 + 300 * t + np.random.randn(n) * 100,  # 万吨
        'freight_turnover': 50000 + 8000 * t + np.random.randn(n) * 2000,  # 万吨公里
        'postal_business': 2 + 0.8 * t + np.random.randn(n) * 0.2,  # 亿元
        'express_volume': 500 + 300 * t + np.random.randn(n) * 50,  # 万件
    })
    
    # 确保数据为正
    for col in data.columns:
        if col != 'year':
            data[col] = data[col].clip(lower=0)
    
    # 保存示例数据
    output_path = 'data/logistics_data_enhanced_sample.csv'
    os.makedirs('data', exist_ok=True)
    data.to_csv(output_path, index=False, encoding='utf-8-sig')
    
    print(f"\n示例数据已创建：{output_path}")
    print("可用于测试优化后的模型")
    
    return data


if __name__ == '__main__':
    print("河源市物流需求数据收集工具（增强版）")
    print("\n请选择操作：")
    print("1. 创建增强版数据模板（包含23个指标）")
    print("2. 创建示例数据（用于测试）")
    print("3. 两者都创建")
    
    choice = input("\n请输入选项（1-3）：").strip()
    
    if choice == '1':
        create_enhanced_data_template()
    elif choice == '2':
        create_sample_enhanced_data()
    elif choice == '3':
        create_enhanced_data_template()
        print("\n" + "=" * 80 + "\n")
        create_sample_enhanced_data()
    else:
        print("无效选项")
