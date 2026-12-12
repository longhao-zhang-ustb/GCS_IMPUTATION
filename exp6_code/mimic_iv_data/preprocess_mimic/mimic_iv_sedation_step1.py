import pandas as pd

if __name__ == '__main__':
    
    file = r'exp6_code\\data\\d20261126_sedation_step0.csv'
    df = pd.read_csv(file)
    df_clinical = df[['subject_id', 'anchor_age', 'anchor_year', 'age', 'gender', 
                        'temperature', 'heart_rate', 'resp_rate', 'spo2', 
                        'sbp', 'dbp', 'consciousness', 'left_pupil_size', 'right_pupil_size', 
                        'gcs_motor', 'gcs_eyes', 'gcs_verbal', 'gcs_unable', 'icd_code_list', 'icd_version']]
    
    
    # 保存到文件
    df_clinical.to_csv(r'exp6_code\\data\\d20261126_sedation_step1.csv', index=False)
