import pandas as pd

if __name__ == '__main__':
    # 读取患者的信息
    df = pd.read_csv(r'database\\dtBaseline.csv')
    print(df)
    # 保留PATIENT_ID, INP_NO, Age, SEX
    df = df[['PATIENT_ID', 'INP_NO', 'Age', 'SEX']]
    print(df)
    # 保存到csv文件
    df.to_csv(r'database\\20261105_dt_patient.csv', index=False)