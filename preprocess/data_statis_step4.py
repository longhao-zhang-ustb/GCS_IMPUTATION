import pandas as pd

if __name__ == '__main__':
    file = r'database\\20261105_dt_record_18plus.csv'
    df = pd.read_csv(file)
    # 查找其中open_one's_eyes、motion、language同时为NaN的行
    df_gcs_not_null= df[~(df['open_one\'s_eyes'].isnull() & df['motion'].isnull() & df['language'].isnull())]
    print(df_gcs_not_null)
    # 打印concsiousness的唯一值
    print(df_gcs_not_null['consciousness'].unique())
    # 打印consciousness的缺失值数量
    print(df_gcs_not_null['consciousness'].isnull().sum())
    # 把consciousness值为空的行保存到csv文件
    # df_gcs_not_null[df_gcs_not_null['consciousness'].isnull()].to_csv('df_gcs_not_null_consciousness_null.csv', index=False)
    # exit()
    # 去掉consciousness为nan或者为字符串385的行
    # df_gcs_not_null = df_gcs_not_null[~(df_gcs_not_null['consciousness'].isnull() | (df_gcs_not_null['consciousness'] == '385'))]
    # print(df_gcs_not_null)
    # 打印open_one's_eyes的唯一值
    print(df_gcs_not_null['open_one\'s_eyes'].unique())
    # 去掉其中为  , nan,  , \x7f, \x7f\x7f\x7f,     的行
    df_gcs_not_null = df_gcs_not_null[~(df_gcs_not_null['open_one\'s_eyes'].isin(['  ', 'nan', '  ', '\x7f', '\x7f\x7f\x7f', '    ']))]
    # 去掉其中为nan的行
    df_gcs_not_null = df_gcs_not_null[~df_gcs_not_null['open_one\'s_eyes'].isnull()]
    print(df_gcs_not_null)
    # 打印motion的唯一值
    print(df_gcs_not_null['motion'].unique())
    # 去掉其中值为nan, \x7f的行
    df_gcs_not_null = df_gcs_not_null[~(df_gcs_not_null['motion'].isnull() | (df_gcs_not_null['motion'] == '\x7f'))]
    print(df_gcs_not_null)
    # 把open_one's_eyes列值为1→反应替换为1→无反应
    df_gcs_not_null['open_one\'s_eyes'] = df_gcs_not_null['open_one\'s_eyes'].replace('1→反应', '1→无反应')
    df_gcs_not_null['open_one\'s_eyes'] = df_gcs_not_null['open_one\'s_eyes'].replace('1无反应', '1→无反应')
    df_gcs_not_null['open_one\'s_eyes'] = df_gcs_not_null['open_one\'s_eyes'].replace('2→痛睁眼', '2→疼痛睁眼')
    # 去掉其中标记错误的3→自动睁眼的行
    df_gcs_not_null= df_gcs_not_null[~(df_gcs_not_null['open_one\'s_eyes'] == '3→自动睁眼')]
    # 将motion列的→疼痛屈曲替换为3→疼痛屈曲
    df_gcs_not_null['motion'] = df_gcs_not_null['motion'].replace('→疼痛屈曲', '3→疼痛屈曲')
    # 去掉其中的S→运动障碍
    df_gcs_not_null = df_gcs_not_null[~(df_gcs_not_null['motion'] == 'S→运动障碍')]
    print(df_gcs_not_null['open_one\'s_eyes'].unique())
    print(df_gcs_not_null['motion'].unique())
    # 保存到csv文件
    df_gcs_not_null.to_csv(r'database\\20261116_dt_record_18plus_2.csv', index=False)
