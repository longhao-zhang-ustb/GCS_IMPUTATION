import pandas as pd

if __name__ == '__main__':
    
    # record_file = r'database\\20261105_dt_record_18plus_2.csv'
    base_file = r'database\\20261105_dt_patient_18plus.csv'
    record_file = r'database\\20261116_dt_record_18plus_2.csv'
    
    # 读取record文件
    df_record = pd.read_csv(record_file)
    # 读取base文件
    df_base = pd.read_csv(base_file)
    
    # 根据INP_NO合并record和base文件
    df = pd.merge(df_record, df_base, on='INP_NO', how='left')
    print(df)
    
    df_front = df[['PATIENT_ID', 'INP_NO', 'Age', 'SEX']]
    df_back = df.drop(columns=['PATIENT_ID', 'INP_NO', 'Age', 'SEX'])
    
    # 把PATIENT_ID, Age和SEX 3列移动到最前边
    df = pd.concat([df_front, df_back], axis=1)
    print(df)
    
    # 保存到csv文件
    df.to_csv(r'database\\20261116_dt_record_18plus_3.csv', index=False)
    