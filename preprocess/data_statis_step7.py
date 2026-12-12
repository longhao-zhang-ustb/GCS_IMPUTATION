import pandas as pd

"""
'清醒'：0
'谵妄'： 1
'嗜睡'：2
'嗜睡状': 3
'深嗜睡': 4
'深嗜睡状': 5
'昏睡': 6
'模糊'： 7
'深模糊'： 8
'昏迷'： 9
'昏迷状'： 10
'浅昏迷'： 11
'浅昏迷状'： 12
'中昏迷'： 13
'深昏迷'： 14
'深昏迷状'： 15
'镇静'： 16
'镇静状'： 17
'全麻清醒'： 18
'全麻初醒'： 19
'全麻未醒'： 20
"""
consciousness_encoding = {
    '清醒':0,
    '谵妄': 1,
    '嗜睡': 2,
    '嗜睡状': 3,
    '深嗜睡': 4,
    '深嗜睡状': 5,
    '昏睡': 6,
    '模糊': 7,
    '深模糊': 8,
    '昏迷': 9,
    '昏迷状': 10,
    '浅昏迷': 11,
    '浅昏迷状': 12,
    '中昏迷': 13,
    '深昏迷': 14,
    '深昏迷状': 15,
    '镇静': 16,
    '镇静状': 17,
    '全麻清醒': 18,
    '全麻初醒': 19,
    '全麻未醒': 20
}

if __name__ == '__main__':
    
    file = r'database\\20261116_dt_record_18plus_4.csv'
    df = pd.read_csv(file)
    # 获取consciousness的唯一值
    consciousness = df['consciousness'].unique()
    print(consciousness)
    df['consciousness'] = df['consciousness'].replace('清醒 ', '清醒')
    df['consciousness'] = df['consciousness'].replace('镇静 ', '镇静')
    df['consciousness'] = df['consciousness'].replace('深嗜睡嗜睡', '深嗜睡')
    df['consciousness'] = df['consciousness'].replace('深嗜睡状状', '深嗜睡状')
    df['consciousness'] = df['consciousness'].replace(' 深嗜睡', '深嗜睡')
    print(df['consciousness'].unique())
    # 新增一列，如果language列为nan，则为True
    df['language_missing'] = df['language'].isnull()
    # 替换consciousness列，进行编码
    df['consciousness'] = df['consciousness'].map(consciousness_encoding)
    
    # 保存到csv文件
    df.to_csv(r'database\\20261116_dt_record_18plus_5.csv', index=False)
    