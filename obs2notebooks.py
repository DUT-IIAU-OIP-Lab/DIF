import zipfile
import os
print("1")
files = zipfile.ZipFile('./data1.zip', 'r')
files.extractall(os.getcwd())
print("done")
files.close()

# import os
# import shutil
#
#
# dir_path_obs = 'obs://qcy-first-try/data/train_depth'  # obs路径
# dir_path_jupyter = '/home/ma-user/work/data/train_depth'  # jupyter路径
# list_labels = os.listdir(dir_path_obs)
# print(len(list_labels))
# print(list_labels[0])
# for txt_label in list_labels:
#     file_path_obs = os.path.join(dir_path_obs, txt_label)
#     file_path_jupyter = os.path.join(dir_path_jupyter, txt_label)
#     shutil.copyfile(file_path_obs, file_path_jupyter)  # 拷贝文件
#     print('【copy拷贝完成】 {}'.format(file_path_jupyter))
#
# len_obs = len(os.listdir(dir_path_obs))
# len_jupyter = len(os.listdir(dir_path_jupyter))
# print('len_obs: {}, len_jupyter: {}'.format(len_obs, len_jupyter))
# if len_obs == len_jupyter:
#     print('全部拷贝完成')