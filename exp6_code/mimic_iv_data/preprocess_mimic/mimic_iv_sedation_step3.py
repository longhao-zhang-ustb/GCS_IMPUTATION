import pandas as pd
import numpy as np

if __name__ == '__main__':
    # 读取患者信息，计算年龄
    file = r'exp6_code\\data\\d20261126_sedation_step2.csv'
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
    # 打印gcs_verbal列的唯一值
    print(df['gcs_verbal'].unique())
    # 如果gcs_verbal取值为0，则替换为np.nan
    df['gcs_verbal'] = df['gcs_verbal'].replace(0, np.nan)
    # 保存处理后的数据
    df.to_csv(r'exp6_code\\data\\d20261126_sedation_step3.csv', index=False)