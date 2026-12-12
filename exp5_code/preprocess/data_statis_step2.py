import pandas as pd
import numpy as np

if __name__ == '__main__':
    # 读取患者信息，计算年龄
    file = r'exp5_code\\data\\20261116_dt_record_step1.csv'
    df = pd.read_csv(file)
    # 打印consciousness列的唯一值
    print(df['consciousness'].unique())
    # 打印gcs_motor列的唯一值
    print(df['gcs_motor'].unique())
    # 去掉gcs_motor为空的列
    df = df.dropna(subset=['gcs_motor'])
    # 打印gcs_eyes列的唯一值
    print(df['gcs_eyes'].unique())
    # 去掉gcs_eyes为空的列
    df = df.dropna(subset=['gcs_eyes'])
    # # 打印gcs_verbal列的唯一值
    # print(df['gcs_verbal'].unique())
    # # 打印gcs_verbal取值为1的数量
    # print(df['gcs_verbal'].value_counts())
    # # 打印gcs_unable列的唯一值
    # print(df['gcs_unable'].value_counts())
    # # 保留gcs_unable=1的行
    # df = df[df['gcs_unable'] == 0]
    # print(df['gcs_verbal'].value_counts())
    # exit()
    # 如果gcs_verbal取值为0，则替换为np.nan
    df['gcs_verbal'] = df['gcs_verbal'].replace(0, np.nan)
    # 打印gcs_verbal列的缺失值数量
    print(df['gcs_verbal'].isnull().sum())
    # 打印gcs_unable列1的数量
    print(df['gcs_unable'].value_counts())
    exit()
    # 保存处理后的数据
    df.to_csv(r'exp5_code\\data\\d20261116_dt_record_step2.csv', index=False)
