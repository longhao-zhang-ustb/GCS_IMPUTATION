import pandas as pd

if __name__ == '__main__':
    
    file = r'exp6_code\\data\\d20261126_gcs_sedation.csv'
    df = pd.read_csv(file)
    
    file_filled = r'exp6_code\\data\\20261116_dt_record_step6_to_be_filled_impute.csv'
    df_filled = pd.read_csv(file_filled)
    
    # 筛选df中sedation_exposure为1的行
    df_sedation = df[df['sedation_exposure'] == 1]
    
    # 获取df_filled的subject_id
    subject_ids_filled = list(set(df_filled['subject_id'].values.tolist()))
    
    # 根据subject_ids_filled从df_sedation中筛选出对应的行
    df_sedation_filled = df_sedation[df_sedation['subject_id'].isin(subject_ids_filled)]
    print(df_sedation_filled.head())
    
    # 保存到文件
    df_sedation_filled.to_csv(r'exp6_code\\data\\d20261126_sedation_step0.csv', index=False)
    
    
