import pandas as pd
from pandas import DataFrame
from sklearn.metrics import roc_curve,auc,roc_auc_score
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.metrics import confusion_matrix

def auc_report_test(y_test1, y_pred_prob1, clf_path):

    fpr1, tpr1, thresholds1 = roc_curve(y_test1, y_pred_prob1, pos_label=1)#每个阈值对应一个fpr和tpr
    # 每个阈值对应一个fpr和tpr
    auc_result1 = roc_auc_score(y_test1, y_pred_prob1)

    plt.plot(fpr1, tpr1, linewidth=2, label='AUC = {:.3f}'.format(auc_result1))

    plt.plot()
    print("dce:", auc_result1)
    plt.rcParams['font.size'] = 12
    plt.legend(loc="lower right", fontsize=12)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.0])

    # plt.title('ROC curve for T2 classifier')
    plt.xlabel('1-Specificity',fontfamily='Times New Roman', fontsize=12, fontweight='bold')
    plt.ylabel('Sensitivity',fontfamily='Times New Roman', fontsize=12, fontweight='bold')
    font1 = {'family': 'Times New Roman', 'weight': 'bold', 'size': 12}
    plt.legend(prop=font1)
    # plt.title('ROC of Test Set')
    # plt.rcParams['font.size'] = 8#字体大小
    plt.savefig(os.path.join(clf_path, 'test_auc_lianhe1.tif'), bbox_inches=0, dpi=300)
    y1 = tpr1 - fpr1

    # 真阳率和假阳率的差值为约登指数
    Youden_index1 = np.argmax(y1)


    threshold_value1 = thresholds1[Youden_index1]


    print("阈值rad：", threshold_value1)


out_path = '/media/data/cyq/CESM_tiantian/cls_code/4'

train_new_df1 = pd.read_csv('/media/data/cyq/CESM_tiantian/cls_code/4/results/test_result-399.csv', encoding='utf=8')

y_true =train_new_df1['label'].tolist()


y1 =train_new_df1['1'].tolist()


auc_report_test(y_true, y1, out_path)




