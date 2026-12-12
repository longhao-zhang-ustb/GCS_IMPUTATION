import pandas as pd
import numpy as np

if __name__ == '__main__':
    # 读取患者信息，计算年龄
    file = r'exp5_code\\data\\20261116_dt_record_step2.csv'
    df = pd.read_csv(file)
    # 打印左侧瞳孔直径left_pupil_size列的唯一值
    df['left_pupil_size'] = df['left_pupil_size'].replace('2mm', 2)
    df['left_pupil_size'] = df['left_pupil_size'].replace('4mm', 4)
    df['left_pupil_size'] = df['left_pupil_size'].replace('3mm', 3)
    df['left_pupil_size'] = df['left_pupil_size'].replace('5mm', 5)
    df['left_pupil_size'] = df['left_pupil_size'].replace('7mm', 7)
    df['left_pupil_size'] = df['left_pupil_size'].replace('6mm', 6)
    df['left_pupil_size'] = df['left_pupil_size'].replace('Pinpoint', np.nan)
    df['left_pupil_size'] = df['left_pupil_size'].replace('Surgical', np.nan)
    df['left_pupil_size'] = df['left_pupil_size'].replace('Fully Dilated', np.nan)
    df['left_pupil_size'] = df['left_pupil_size'].replace('20.6', np.nan)
    # 将left_pupil_size列转换为浮点数
    df['left_pupil_size'] = df['left_pupil_size'].astype(float)
    print(df['left_pupil_size'].unique())
    # 打印right_pupil_size列的唯一值
    df['right_pupil_size'] = df['right_pupil_size'].replace('2mm', 2)
    df['right_pupil_size'] = df['right_pupil_size'].replace('4mm', 4)
    df['right_pupil_size'] = df['right_pupil_size'].replace('3mm', 3)
    df['right_pupil_size'] = df['right_pupil_size'].replace('5mm', 5)
    df['right_pupil_size'] = df['right_pupil_size'].replace('7mm', 7)
    df['right_pupil_size'] = df['right_pupil_size'].replace('6mm', 6)
    df['right_pupil_size'] = df['right_pupil_size'].replace('Pinpoint', np.nan)
    df['right_pupil_size'] = df['right_pupil_size'].replace('Surgical', np.nan)
    df['right_pupil_size'] = df['right_pupil_size'].replace('Fully Dilated', np.nan)
    df['right_pupil_size'] = df['right_pupil_size'].replace('20.3', np.nan)
    df['right_pupil_size'] = df['right_pupil_size'].replace('42.2', np.nan)
    # 将right_pupil_size列转换为浮点数
    df['right_pupil_size'] = df['right_pupil_size'].astype(float)
    print(df['right_pupil_size'].unique())
    # 保存处理后的数据到新的CSV文件
    df.to_csv(r'exp5_code\\data\\20261116_dt_record_step3.csv', index=False)
