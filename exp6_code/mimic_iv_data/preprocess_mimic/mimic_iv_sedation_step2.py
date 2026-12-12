import pandas as pd

if __name__ == '__main__':
    # 读取患者信息，计算年龄
    file = r'exp6_code\\data\\d20261126_sedation_step1.csv'
    df = pd.read_csv(file)
    # anchor_age和anchor_year去掉
    df = df.drop(columns=['anchor_age', 'anchor_year'])
    # 去掉age列小于18的行（未成年患者）
    df = df[df['age'] >= 18]
    # 保存到csv文件
    df.to_csv(r'exp6_code\\data\\d20261126_sedation_step2.csv', index=False)
    