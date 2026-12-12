import pandas as pd

if __name__ == '__main__':
    # 读取临床记录层面的信息
    df_clinical = pd.read_csv(r'exp5_code\\data\\d20261116_mimic_iv.csv')
    df_clinical = df_clinical[['subject_id', 'anchor_age', 'anchor_year', 'age', 'gender', 
                               'temperature', 'heart_rate', 'resp_rate', 'spo2', 
                               'sbp', 'dbp', 'consciousness', 'left_pupil_size', 'right_pupil_size', 
                               'gcs_motor', 'gcs_eyes', 'gcs_verbal', 'gcs_unable', 'icd_code_list', 'icd_version']]
    # 保存到csv文件
    df_clinical.to_csv(r'exp5_code\\data\\20261116_dt_record_step0.csv', index=False)
    
    
    
    
    