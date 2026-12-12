import pandas as pd
import numpy as np

consciousness_encoding = {
    'Alert': 0,
    'Lethargic': 1,
    'Arouse to Voice': 2,
    'Arouse to Stimulation': 3,
    'Arouse to Pain': 4,
    'Unresponsive': 5,
    'Awake/Unresponsive': 6
}

if __name__ == '__main__':
    # 读取患者信息，计算年龄
    file = r'exp6_code\\data\\d20261126_sedation_step4.csv'
    df = pd.read_csv(file)
    # 对consciousness编码
    print(df['consciousness'].unique())
    df['consciousness'] = df['consciousness'].map(consciousness_encoding)
    print(df['consciousness'].unique())
    # 保存处理后的数据到新的CSV文件
    df.to_csv(r'exp6_code\\data\\d20261126_sedation_step5.csv', index=False)
