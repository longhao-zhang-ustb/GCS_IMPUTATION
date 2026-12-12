import pandas as pd

if __name__ == '__main__':
    df = pd.read_csv(r'database\\20261105_dt_record.csv')
    df_18_plus = pd.read_csv(r'database\\20261105_dt_patient_18plus.csv')
    # 读取其中的INP_NO
    inp_no = df_18_plus['INP_NO'].tolist()
    # 保留df中INP_NO在inp_no中的行
    df = df[df['INP_NO'].isin(inp_no)]
    # 保存到csv文件
    df.to_csv(r'database\\20261105_dt_record_18plus.csv', index=False)
    