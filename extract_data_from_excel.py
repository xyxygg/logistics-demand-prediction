# -*- coding: utf-8 -*-
"""
从河源市统计年鉴Excel文件中提取数据
"""
import pandas as pd
import numpy as np
import os
import config

def extract_data_from_excel(excel_path='683853.xls'):
    """
    从Excel文件中提取所需数据
    """
    print("=" * 60)
    print("从Excel文件提取河源市统计数据")
    print("=" * 60)
    
    if not os.path.exists(excel_path):
        print(f"错误：找不到文件 {excel_path}")
        return None
    
    try:
        # 读取Excel文件，查看所有工作表
        print(f"\n正在读取文件: {excel_path}")
        xls = pd.ExcelFile(excel_path)
        print(f"发现 {len(xls.sheet_names)} 个工作表:")
        for i, sheet in enumerate(xls.sheet_names):
            print(f"  {i+1}. {sheet}")
        
        # 尝试读取每个工作表，查找包含所需数据的表格
        all_data = {}
        found_data = False
        
        for sheet_name in xls.sheet_names:
            try:
                print(f"\n正在检查工作表: {sheet_name}")
                df = pd.read_excel(excel_path, sheet_name=sheet_name, header=None)
                
                # 打印前20行以便查看结构
                print(f"数据形状: {df.shape}")
                print("前10行数据:")
                print(df.head(10).to_string())
                
                # 查找包含年份的行和列
                # 通常年份在第一列或第一行
                # 查找包含"2010"到"2023"的数据
                
                # 方法1: 查找第一列包含年份的数据
                year_col = None
                for col_idx in range(min(5, df.shape[1])):
                    col_data = df.iloc[:, col_idx].astype(str)
                    # 查找包含年份的数据
                    year_matches = col_data.str.contains('201[0-9]|202[0-3]', na=False, regex=True)
                    if year_matches.sum() >= 5:  # 至少找到5个年份
                        year_col = col_idx
                        print(f"  找到年份列: 第{col_idx+1}列")
                        break
                
                if year_col is not None:
                    # 提取年份数据
                    years = []
                    for idx, val in enumerate(df.iloc[:, year_col]):
                        val_str = str(val)
                        # 尝试提取年份
                        import re
                        year_match = re.search(r'(201[0-9]|202[0-3])', val_str)
                        if year_match:
                            year = int(year_match.group(1))
                            if 2010 <= year <= 2023:
                                years.append((idx, year))
                    
                    if len(years) >= 5:
                        print(f"  找到 {len(years)} 个年份数据")
                        # 保存这个工作表的信息
                        all_data[sheet_name] = {
                            'df': df,
                            'year_col': year_col,
                            'years': years
                        }
                        found_data = True
                        
            except Exception as e:
                print(f"  读取工作表 {sheet_name} 时出错: {e}")
                continue
        
        if not found_data:
            print("\n警告：未能自动识别数据格式")
            print("请手动查看Excel文件，找到包含以下数据的表格：")
            print("  - 年份（2010-2023）")
            print("  - GDP（地区生产总值，亿元）")
            print("  - 人口（常住人口，万人）")
            print("  - 工业产值（工业总产值或第二产业增加值，亿元）")
            print("  - 零售额（社会消费品零售总额，亿元）")
            print("  - 物流需求（货运量、货运周转量或物流业增加值）")
            print("\n然后手动填写 data/logistics_data.csv 文件")
            return None
        
        # 如果找到了数据，尝试提取
        print("\n" + "=" * 60)
        print("数据提取完成")
        print("=" * 60)
        print("\n由于Excel文件结构复杂，建议手动提取数据")
        print("请按照以下步骤操作：")
        print("1. 打开 683853.xls 文件")
        print("2. 找到包含以下指标的表格：")
        print("   - 年份（2010-2023）")
        print("   - GDP（地区生产总值）")
        print("   - 人口（常住人口）")
        print("   - 工业产值（工业总产值或第二产业增加值）")
        print("   - 零售额（社会消费品零售总额）")
        print("   - 物流需求（货运量、货运周转量等）")
        print("3. 将数据复制到 data/logistics_data.csv 文件中")
        print("4. 确保数据格式与模板一致")
        
        return None
        
    except Exception as e:
        print(f"\n错误：读取Excel文件失败")
        print(f"错误信息: {e}")
        import traceback
        traceback.print_exc()
        return None


def create_empty_template():
    """
    创建空的数据模板
    """
    years = list(range(2010, 2024))
    template = pd.DataFrame({
        'year': years,
        'GDP': [None] * len(years),
        'population': [None] * len(years),
        'industry_output': [None] * len(years),
        'retail_sales': [None] * len(years),
        'logistics_demand': [None] * len(years)
    })
    
    output_path = config.DATA_FILE
    os.makedirs(config.DATA_DIR, exist_ok=True)
    template.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n已创建空数据模板: {output_path}")
    print("请手动填写数据后保存")


if __name__ == '__main__':
    print("河源市统计数据提取工具")
    print("\n请选择操作：")
    print("1. 从Excel文件提取数据（自动识别）")
    print("2. 创建空数据模板（手动填写）")
    
    choice = input("\n请输入选项（1-2）：").strip()
    
    if choice == '1':
        extract_data_from_excel()
    elif choice == '2':
        create_empty_template()
    else:
        print("无效选项")
