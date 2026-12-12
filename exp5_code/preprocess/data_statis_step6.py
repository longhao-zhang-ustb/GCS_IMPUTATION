import pandas as pd
import numpy as np

if __name__ == '__main__':
    # 读取患者信息，计算年龄
    file = r'exp5_code\\data\\20261116_dt_record_step5.csv'
    df = pd.read_csv(file)
    # 查找subject_id唯一值的数量
    num_subjects = df['subject_id'].nunique()
    print(f"Number of unique subjects: {num_subjects}")
    # 查找gcs_verbal为np.nan的行对应的subject_id
    to_be_filled_group = set(df[df['gcs_verbal'].isnull()]['subject_id'].values.tolist())
    # 去掉这些subject_id后的subject_id
    control_group = set(df['subject_id'].values.tolist()) - set(to_be_filled_group)
    print(len(to_be_filled_group), len(control_group))
    # 获取df中subject_id在control_group中的行
    df_control = df[df['subject_id'].isin(control_group)]
    # 获取df中subject_id在to_be_filled_group中的行
    df_to_be_filled = df[df['subject_id'].isin(to_be_filled_group)]
    # 去掉其中gcs_verbal不为np.nan的行
    df_to_be_filled = df_to_be_filled[df_to_be_filled['gcs_verbal'].isnull()]
    # 保存数据
    df_control.to_csv(r'exp5_code\\data\\20261116_dt_record_step6_control.csv', index=False)
    df_to_be_filled.to_csv(r'exp5_code\\data\\20261116_dt_record_step6_to_be_filled.csv', index=False)
    
    
