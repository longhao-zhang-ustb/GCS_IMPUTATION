import pandas as pd
import numpy as np

# 处理一下异常值
if __name__ == '__main__':
    miss_file = r'exp_data\\20261116_dt_record_18plus_5_miss.csv'
    miss_df = pd.read_csv(miss_file)
    print(miss_df['Left_pupil_size'].describe())
    print(miss_df['Right_pupil_size'].describe())
    print(miss_df['temperature'].describe())
    
    
    # 如果heart_rate存在异常值，就替换为np.nan
    miss_df['heart_rate'] = miss_df['heart_rate'].map(lambda x: np.nan if x < 0 or x > 300 else x)
    # 如果breathing存在异常值，就替换为np.nan
    miss_df['breathing'] = miss_df['breathing'].map(lambda x: np.nan if x < 0 or x > 60 else x)
    # 如果Blood_oxygen_saturation存在异常值，就替换为np.nan
    miss_df['Blood_oxygen_saturation'] = miss_df['Blood_oxygen_saturation'].map(lambda x: np.nan if x < 0 or x > 100 else x)
    # 如果Blood_pressure_high存在异常值，就替换为np.nan
    miss_df['Blood_pressure_high'] = miss_df['Blood_pressure_high'].map(lambda x: np.nan if x < 0 or x > 300 else x)
    # 如果Blood_pressure_low存在异常值，就替换为np.nan
    miss_df['Blood_pressure_low'] = miss_df['Blood_pressure_low'].map(lambda x: np.nan if x < 0 or x > 200 else x)
    
    
    not_miss_file = r'exp_data\\20261116_dt_record_18plus_5_not_miss.csv'
    not_miss_df = pd.read_csv(not_miss_file)
    print(not_miss_df['Left_pupil_size'].describe())
    print(not_miss_df['Right_pupil_size'].describe())
    print(not_miss_df['temperature'].describe())
    exit()
    # 如果heart_rate存在异常值，就替换为np.nan
    not_miss_df['heart_rate'] = not_miss_df['heart_rate'].map(lambda x: np.nan if x < 0 or x > 300 else x)
    # 如果breathing存在异常值，就替换为np.nan
    not_miss_df['breathing'] = not_miss_df['breathing'].map(lambda x: np.nan if x < 0 or x > 60 else x)
    # 如果Blood_oxygen_saturation存在异常值，就替换为np.nan
    not_miss_df['Blood_oxygen_saturation'] = not_miss_df['Blood_oxygen_saturation'].map(lambda x: np.nan if x < 0 or x > 100 else x)
    # 如果Blood_pressure_high存在异常值，就替换为np.nan
    not_miss_df['Blood_pressure_high'] = not_miss_df['Blood_pressure_high'].map(lambda x: np.nan if x < 0 or x > 300 else x)
    # 如果Blood_pressure_low存在异常值，就替换为np.nan
    not_miss_df['Blood_pressure_low'] = not_miss_df['Blood_pressure_low'].map(lambda x: np.nan if x < 0 or x > 200 else x)
    
    # 保存到csv文件
    miss_df.to_csv(miss_file.replace('.csv', '_del.csv'), index=False)
    not_miss_df.to_csv(not_miss_file.replace('.csv', '_del.csv'), index=False)
    
    # print(miss_df.describe())
    # print(not_miss_df.describe())
    # #  # 保存到csv文件
    # miss_df.describe().to_csv(miss_file.replace('.csv', '_describe.csv'), index=False)
    # not_miss_df.describe().to_csv(not_miss_file.replace('.csv', '_describe.csv'), index=False)
    