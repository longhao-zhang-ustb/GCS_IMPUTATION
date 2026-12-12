import pandas as pd
import numpy as np
pd.set_option('display.float_format', '{:.2f}'.format)

if __name__ == '__main__':
    # 读取患者信息，计算年龄
    file = r'exp5_code\\data\\20261116_dt_record_step4.csv'
    df = pd.read_csv(file)
    # 限定生命体征的取值范围
    df['heart_rate'] = df['heart_rate'].map(lambda x: np.nan if x < 0 or x > 300 else x)
    # 如果resp_rate存在异常值，就替换为np.nan
    df['resp_rate'] = df['resp_rate'].map(lambda x: np.nan if x < 0 or x > 60 else x)
    # 如果spo2存在异常值，就替换为np.nan
    df['spo2'] = df['spo2'].map(lambda x: np.nan if x < 0 or x > 100 else x)
    # 如果sbp存在异常值，就替换为np.nan
    df['sbp'] = df['sbp'].map(lambda x: np.nan if x < 0 or x > 300 else x)
    # 如果dbp存在异常值，就替换为np.nan
    df['dbp'] = df['dbp'].map(lambda x: np.nan if x < 0 or x > 200 else x)
    # 保存处理后的数据到文件
    df.to_csv(r'exp5_code\\data\\20261116_dt_record_step5.csv', index=False)
