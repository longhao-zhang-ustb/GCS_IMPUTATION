import pandas as pd

if __name__ == '__main__':
    df = pd.read_csv(r'database\\20261105_dt_patient.csv')
    print(df)
    # 统计患者的人口统计学信息
    print(df['Age'].describe())
    print(df['SEX'].value_counts())
    # 统计其中年龄小于18岁的患者
    print(df[df['Age'] < 18])
    # 去掉其中年龄小于18岁的患者
    df = df[df['Age'] >= 18]
    print(df)
    # 保存到csv文件
    df.to_csv(r'database\\20261105_dt_patient_18plus.csv', index=False)