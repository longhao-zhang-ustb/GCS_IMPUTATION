import pandas as pd
from scipy.stats import mannwhitneyu, chi2_contingency
import numpy as np

if __name__ == '__main__':
    # 需要填充的生命体征列
    vital_cols = ['temperature','heart_rate', 'breathing', 'Blood_oxygen_saturation', 'Blood_pressure_high', 'Blood_pressure_low', 'Left_pupil_size', 'Right_pupil_size']
    miss_file = r'exp5_code\\data\\20261116_dt_record_step6_to_be_filled_trauma.csv'
    df_miss = pd.read_csv(miss_file)
    not_miss_file = r'exp5_code\\data\\20261116_dt_record_step6_control_trauma.csv'
    df_not_miss = pd.read_csv(not_miss_file)
    
    # 根据subject_id分组
    miss_groups = df_miss.groupby('subject_id')
    not_miss_groups = df_not_miss.groupby('subject_id')
    
    # 统计每一组对应的icd_code_list是否全部为空
    miss_icd_code_counts = miss_groups['icd_code_list'].apply(lambda x: all(pd.isna(x)))
    not_miss_icd_code_counts = not_miss_groups['icd_code_list'].apply(lambda x: all(pd.isna(x)))
    print(miss_icd_code_counts.value_counts())
    print(not_miss_icd_code_counts.value_counts())
    
    # 统计每个subject_id对应的If_Trauma是否包含True
    miss_trauma_counts = miss_groups['If_Trauma'].any()
    # 统计True和False的数量
    miss_trauma_counts = miss_trauma_counts.value_counts()
    # 打印统计
    print(miss_trauma_counts)
    
    # 统计每个subject_id对应的If_Trauma是否包含True
    not_miss_trauma_counts = not_miss_groups['If_Trauma'].any()
    # 统计True和False的数量
    not_miss_trauma_counts = not_miss_trauma_counts.value_counts()
    # 打印统计
    print(not_miss_trauma_counts)
    
    df_not_miss_num = [2557, 30643]
    df_miss_num = [2768, 29241]
    table = np.array([df_not_miss_num, df_miss_num])
    _, p_value, _, _ = chi2_contingency(table, correction=False)
    print('意识ness分布差异显著:', p_value)
    print('校准后的p值:', p_value * 13)
    