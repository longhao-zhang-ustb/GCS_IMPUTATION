import pandas as pd

if __name__ == '__main__':
    
    file_all = r'exp6_code\\zigong_data\\database\\20261128_dt_record_18plus_step0.csv'
    file_seda = r'exp6_code\\zigong_data\\database\d20261127_zigong_sedation.csv'
    
    df_all = pd.read_csv(file_all)
    df_seda = pd.read_csv(file_seda)
    # 将df_seda的Drug_time的列名转为ChartTime
    df_seda.rename(columns={'Drug_time': 'ChartTime'}, inplace=True)
    
    # 根据PATIENT_ID和ChartTime合并df_all和df_seda
    df_all = pd.merge(df_all, df_seda, on=['PATIENT_ID', 'ChartTime'], how='left')
    # 去掉DrugName为空的行
    df_all = df_all.dropna(subset=['DrugName'])
    print(df_all)
    
    # 保存到csv文件
    df_all.to_csv(r'exp6_code\\zigong_data\\database\\20261128_dt_record_18plus_step1.csv', index=False)