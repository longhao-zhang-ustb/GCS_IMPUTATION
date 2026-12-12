import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
import numpy as np

if __name__ == '__main__':
    file = r'database\\20261116_dt_record_18plus_5.csv'
    df = pd.read_csv(file)
    print(df)
    print(df['PATIENT_ID'].nunique())
    # language_missing列为False的行
    df_not_miss = df[df['language_missing'] == False]
    df_miss = df[df['language_missing'] == True]
    # 保存文件

    # 打印df_miss的consciousness的唯一值
    print(df_miss['consciousness'].value_counts())
    print(df_not_miss['consciousness'].value_counts())
    
    print(df_miss['PATIENT_ID'].nunique())
    print(df_not_miss['PATIENT_ID'].nunique())
    
    # 查找df_miss和df_not_miss中相同的PATIENT_ID
    MISS_PATIENT_ID = df_miss['PATIENT_ID'].unique().tolist()
    NOT_PATIENT_ID = df_not_miss['PATIENT_ID'].unique().tolist()
    # 查找两个列表的交集
    common_PATIENT_ID = list(set(MISS_PATIENT_ID) & set(NOT_PATIENT_ID))
    print(len(common_PATIENT_ID))
    # 去掉df_not_miss中在common_PATIENT_ID中的行
    df_not_miss = df_not_miss[~df_not_miss['PATIENT_ID'].isin(common_PATIENT_ID)]
    print(df_not_miss['PATIENT_ID'].nunique())
    # 保存文件   
    df_not_miss.to_csv(r'exp_data\\20261116_dt_record_18plus_5_not_miss.csv', index=False)
    df_miss.to_csv(r'exp_data\\20261116_dt_record_18plus_5_miss.csv', index=False)
