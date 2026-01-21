# -*- coding: utf-8 -*-
"""
数据收集和整理工具
用于将从河源市人民政府网站获取的数据整理成标准格式
"""
import pandas as pd
import numpy as np
import os
import config


def create_data_template():
    """
    创建数据模板文件
    """
    # 创建年份列表
    years = list(range(2010, 2024))
    
    # 创建空的数据框架
    data_template = pd.DataFrame({
        'year': years,
        'GDP': [None] * len(years),
        'population': [None] * len(years),
        'industry_output': [None] * len(years),
        'retail_sales': [None] * len(years),
        'logistics_demand': [None] * len(years)
    })
    
    # 保存模板
    template_path = os.path.join(config.DATA_DIR, 'data_template.csv')
    os.makedirs(config.DATA_DIR, exist_ok=True)
    data_template.to_csv(template_path, index=False, encoding='utf-8-sig')
    
    print("=" * 60)
    print("数据模板创建成功！")
    print("=" * 60)
    print(f"\n模板文件位置：{template_path}")
    print("\n请按照以下说明填写数据：")
    print("1. 打开 data_template.csv 文件")
    print("2. 将从河源市人民政府网站获取的数据填入对应列")
    print("3. 保存文件为 logistics_data.csv（覆盖原文件或重命名）")
    print("\n数据列说明：")
    print("- year: 年份（已填写）")
    print("- GDP: 地区生产总值（亿元）")
    print("- population: 常住人口（万人）")
    print("- industry_output: 工业总产值或第二产业增加值（亿元）")
    print("- retail_sales: 社会消费品零售总额（亿元）")
    print("- logistics_demand: 物流需求指标（可以是货运量万吨、货运周转量万吨公里等）")
    print("\n提示：")
    print("- 如果某个年份数据缺失，可以留空，程序会自动处理")
    print("- 确保数据单位正确（亿元、万人等）")
    print("- 填写完成后，运行 'python data_collector.py' 选择选项2验证数据")
    
    return data_template


def validate_data(data_path=None):
    """
    验证数据文件的完整性和格式
    """
    if data_path is None:
        data_path = config.DATA_FILE
    
    try:
        df = pd.read_csv(data_path, encoding='utf-8')
        
        print("=" * 60)
        print("数据验证报告")
        print("=" * 60)
        print(f"\n数据文件：{data_path}")
        print(f"数据形状：{df.shape[0]} 行 × {df.shape[1]} 列")
        
        print(f"\n【数据预览】（前10行）：")
        print(df.head(10).to_string())
        
        print(f"\n【数据统计信息】：")
        print(df.describe().to_string())
        
        # 检查缺失值
        missing = df.isnull().sum()
        if missing.sum() > 0:
            print(f"\n【警告】发现缺失值：")
            for col, count in missing[missing > 0].items():
                print(f"  - {col}: {count} 个缺失值")
            print("\n建议：")
            print("  1. 如果缺失值较少，可以使用插值方法填补")
            print("  2. 如果缺失值较多，需要补充数据源")
        else:
            print("\n✓ 数据完整，无缺失值")
        
        # 检查数据类型
        print(f"\n【数据类型】：")
        for col, dtype in df.dtypes.items():
            print(f"  - {col}: {dtype}")
        
        # 检查年份连续性
        years = sorted(df['year'].unique())
        print(f"\n【年份范围】：{min(years)} - {max(years)}")
        expected_years = set(range(min(years), max(years) + 1))
        actual_years = set(years)
        missing_years = expected_years - actual_years
        if missing_years:
            print(f"【警告】缺失年份：{sorted(missing_years)}")
        else:
            print("✓ 年份连续")
        
        # 检查数据合理性
        print(f"\n【数据合理性检查】：")
        issues = []
        
        # 检查GDP是否为正数
        if 'GDP' in df.columns:
            if (df['GDP'] <= 0).any():
                issues.append("GDP存在非正数值")
            else:
                print("✓ GDP数据合理（均为正数）")
        
        # 检查人口是否为正数
        if 'population' in df.columns:
            if (df['population'] <= 0).any():
                issues.append("人口数据存在非正数值")
            else:
                print("✓ 人口数据合理（均为正数）")
        
        # 检查是否有异常大的值
        for col in ['GDP', 'population', 'industry_output', 'retail_sales', 'logistics_demand']:
            if col in df.columns:
                col_data = df[col].dropna()
                if len(col_data) > 0:
                    mean_val = col_data.mean()
                    std_val = col_data.std()
                    outliers = col_data[(col_data > mean_val + 3*std_val) | (col_data < mean_val - 3*std_val)]
                    if len(outliers) > 0:
                        issues.append(f"{col}存在异常值：{outliers.tolist()}")
        
        if issues:
            print("\n【警告】发现以下问题：")
            for issue in issues:
                print(f"  - {issue}")
        else:
            print("✓ 数据合理性检查通过")
        
        print("\n" + "=" * 60)
        print("数据验证完成！")
        print("=" * 60)
        
        return True
        
    except FileNotFoundError:
        print(f"\n【错误】找不到数据文件：{data_path}")
        print("\n请先：")
        print("1. 运行 'python data_collector.py' 选择选项1创建数据模板")
        print("2. 填写数据后保存为 logistics_data.csv")
        return False
    except Exception as e:
        print(f"\n【错误】数据验证出错：{e}")
        import traceback
        traceback.print_exc()
        return False


def fill_missing_values(data_path=None):
    """
    使用插值方法填补缺失值
    """
    if data_path is None:
        data_path = config.DATA_FILE
    
    try:
        df = pd.read_csv(data_path, encoding='utf-8')
        
        print("=" * 60)
        print("缺失值填补")
        print("=" * 60)
        
        # 对数值列进行线性插值
        numeric_cols = ['GDP', 'population', 'industry_output', 'retail_sales', 'logistics_demand']
        
        for col in numeric_cols:
            if col in df.columns:
                missing_count = df[col].isnull().sum()
                if missing_count > 0:
                    print(f"\n填补 {col} 的 {missing_count} 个缺失值...")
                    df[col] = df[col].interpolate(method='linear')
        
        # 保存填补后的数据
        backup_path = data_path.replace('.csv', '_backup.csv')
        pd.read_csv(data_path, encoding='utf-8').to_csv(backup_path, index=False, encoding='utf-8-sig')
        print(f"\n原数据已备份到：{backup_path}")
        
        df.to_csv(data_path, index=False, encoding='utf-8-sig')
        print(f"填补后的数据已保存到：{data_path}")
        
        print("\n✓ 缺失值填补完成！")
        return True
        
    except Exception as e:
        print(f"【错误】填补缺失值失败：{e}")
        return False


def main():
    """主函数"""
    print("=" * 60)
    print("河源市物流需求数据收集工具")
    print("=" * 60)
    
    print("\n请选择操作：")
    print("1. 创建数据模板（data_template.csv）")
    print("2. 验证数据文件（logistics_data.csv）")
    print("3. 填补缺失值（使用线性插值）")
    print("4. 退出")
    
    while True:
        choice = input("\n请输入选项（1-4）：").strip()
        
        if choice == '1':
            create_data_template()
            break
        elif choice == '2':
            validate_data()
            break
        elif choice == '3':
            fill_missing_values()
            break
        elif choice == '4':
            print("退出程序")
            break
        else:
            print("无效选项，请输入1-4")


if __name__ == '__main__':
    main()
