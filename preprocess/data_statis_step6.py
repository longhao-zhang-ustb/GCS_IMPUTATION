import pandas as pd
import numpy as np

"""
['3→呼唤睁眼' '4→自动睁眼' '1→无反应' '2→疼痛睁眼']
['6→遵嘱运动' '5→疼痛定位' '1→无反应' '3→疼痛屈曲' '2→疼痛伸直' '4→疼痛躲避']
['5→语言正确' '4→语言不正确' nan '2→只发声' '3→语言不确切' '1→无反应']
"""

if __name__ == '__main__':
    file = r'database\\20261116_dt_record_18plus_3.csv'
    df = pd.read_csv(file)
    print(df['PATIENT_ID'].nunique())
    print(df['INP_NO'].nunique())
    # 读取open_one's_eyes列的唯一值
    print(df['open_one\'s_eyes'].unique())
    # 统计language列的唯一值
    print(df['language'].unique())
    # 去掉取值为。的行
    df = df[df['language'] != '。']
    # 将language列的nan替换为字符串unknown
    df['language'] = df['language'].replace('T→人工气道', np.nan)
    df['language'] = df['language'].replace('→人工气道', np.nan)
    df['language'] = df['language'].replace('T→人工道', np.nan)
    df['language'] = df['language'].replace('→语言不确切', '3→语言不确切')
    df['language'] = df['language'].replace('工气道', np.nan)
    df['language'] = df['language'].replace('人工气道', np.nan)
    
    # 数值化
    df['open_one\'s_eyes'] = df['open_one\'s_eyes'].replace('1→无反应', 1)
    df['open_one\'s_eyes'] = df['open_one\'s_eyes'].replace('2→疼痛睁眼', 2)
    df['open_one\'s_eyes'] = df['open_one\'s_eyes'].replace('3→呼唤睁眼', 3)
    df['open_one\'s_eyes'] = df['open_one\'s_eyes'].replace('4→自动睁眼', 4)
    
    df['motion'] = df['motion'].replace('1→无反应', 1)
    df['motion'] = df['motion'].replace('2→疼痛伸直', 2)
    df['motion'] = df['motion'].replace('3→疼痛屈曲', 3)
    df['motion'] = df['motion'].replace('4→疼痛躲避', 4)
    df['motion'] = df['motion'].replace('5→疼痛定位', 5)
    df['motion'] = df['motion'].replace('6→遵嘱运动', 6)
    
    df['language'] = df['language'].replace('5→语言正确', 5)
    df['language'] = df['language'].replace('4→语言不正确', 4)
    df['language'] = df['language'].replace('2→只发声', 2)
    df['language'] = df['language'].replace('3→语言不确切', 3)
    df['language'] = df['language'].replace('1→无反应', 1)
    
    print(df['open_one\'s_eyes'].unique())
    print(df['motion'].unique())
    print(df['language'].unique())
    
    # 保存到csv文件
    df.to_csv(r'database\\20261116_dt_record_18plus_4.csv', index=False)
