import pandas as pd
import math

def rutledge_impute(data, flag):
    gcs_motor = data['motion']
    gcs_eye = data['open_one\'s_eyes']
    gcs_verbal = 2.3976 + (-0.9253) * gcs_motor + (-0.9214) * gcs_eye + 0.2208 * gcs_motor * gcs_motor + 0.2318 * gcs_eye * gcs_eye
    if flag == 'round':
        gcs_verbal = int(round(gcs_verbal))
    elif flag == 'floor':
        gcs_verbal = math.floor(gcs_verbal)
    elif flag == 'ceil':
        gcs_verbal = math.ceil(gcs_verbal)
    # 限定一下范围，1-5之间
    if gcs_verbal < 1:
        gcs_verbal = 1
    if gcs_verbal > 5:
        gcs_verbal = 5
    return gcs_verbal

def paul_impute(data):
    gcs_motor = data['motion']
    gcs_eye = data['open_one\'s_eyes']
    em = gcs_motor + gcs_eye
    if em >= 2 and em <= 6:
        gcs_verbal = 1
    if em == 7:
        gcs_verbal = 2
    if em == 8 or em == 9:
        gcs_verbal = 4
    if em == 10:
        gcs_verbal = 5
    return gcs_verbal

def meredith_impute(data, flag):
    gcs_motor = data['motion']
    gcs_eye = data['open_one\'s_eyes']
    gcs_verbal = -0.3756 + 0.5713 * gcs_motor + 0.4233 * gcs_eye
    if flag == 'round':
        gcs_verbal = int(round(gcs_verbal))
    elif flag == 'floor':
        gcs_verbal = math.floor(gcs_verbal)
    elif flag == 'ceil':
        gcs_verbal = math.ceil(gcs_verbal)
    # 限定一下范围，1-5之间
    if gcs_verbal < 1:
        gcs_verbal = 1
    if gcs_verbal > 5:
        gcs_verbal = 5
    return gcs_verbal



if __name__ == '__main__':
    fold = 4
    file_eval = r'exp2_code\\20261116_exp2_data\\20261116_dt_record_18plus_5_not_miss_eval_fold' + str(fold) + '.csv'
    out_file = r'exp2_code\\20261116_exp2_impute_data\\20261116_exp2_dt_record_18plus_5_not_miss_eval_fold' + str(fold) + '_impute.csv'
    df_eval = pd.read_csv(file_eval)
    df_eval['language_rutledge_round'] = df_eval.apply(lambda x: rutledge_impute(x, 'round'), axis=1)
    df_eval['language_rutledge_floor'] = df_eval.apply(lambda x: rutledge_impute(x, 'floor'), axis=1)
    df_eval['language_rutledge_ceil'] = df_eval.apply(lambda x: rutledge_impute(x, 'ceil'), axis=1)
    df_eval['language_paul'] = df_eval.apply(lambda x: paul_impute(x), axis=1)
    df_eval['language_meredith_round'] = df_eval.apply(lambda x: meredith_impute(x, 'round'), axis=1)
    df_eval['language_meredith_floor'] = df_eval.apply(lambda x: meredith_impute(x, 'floor'), axis=1)
    df_eval['language_meredith_ceil'] = df_eval.apply(lambda x: meredith_impute(x, 'ceil'), axis=1)
    print(df_eval)
    df_eval.to_csv(out_file, index=False)
    