import pandas as pd
from scipy.stats import chi2_contingency
import numpy as np

if __name__ == '__main__':
    file = r'exp6_code\\data\\d20261126_gcs_sedation.csv'
    df = pd.read_csv(file)
    # 获取sedation_exposure=1的记录
    df_sedation = df[df['sedation_exposure'] == 1]
    
    file_control = r'exp6_code\\data\\20261116_dt_record_step6_control_impute.csv'
    df_control = pd.read_csv(file_control)
    
    file_filled = r'exp6_code\\data\\20261116_dt_record_step6_to_be_filled_impute.csv'
    df_filled = pd.read_csv(file_filled)
    
    print(df_control['subject_id'].nunique())
    print(df_filled['subject_id'].nunique())
    
    
    # 获取df_control的subject_id
    subject_ids_control = df_control['subject_id'].values.tolist()
    # 获取df_filled的subject_id
    subject_ids_filled = df_filled['subject_id'].values.tolist()
    # 获取df_sedation的subject_id
    subject_ids_sedation = df_sedation['subject_id'].values.tolist()
       
    # df_control和df_sedation的交集
    subject_ids_intersect_control_sedation = list(set(subject_ids_control) & set(subject_ids_sedation))
    print(len(subject_ids_intersect_control_sedation))
    
    # df_filled和df_sedation的交集
    subject_ids_intersect_filled_sedation = list(set(subject_ids_filled) & set(subject_ids_sedation))
    print(len(subject_ids_intersect_filled_sedation))
    
    table = np.array([[1414, 31786],
                      [25897, 6112]])
    
    _, p_value, _, _ = chi2_contingency(table, correction=False)
    
    print('sedation患者分布差异显著:', p_value)
    print('校准后的p值:', p_value * 13)
