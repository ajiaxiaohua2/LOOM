# from SELFRec import SELFRec
# from util.conf import ModelConf
# import time
#
# def print_models(title, models):
#     print(f"{'=' * 80}\n{title}\n{'-' * 80}")
#     for category, model_list in models.items():
#         print(f"{category}:\n   {'   '.join(model_list)}\n{'-' * 80}")
#
# if __name__ == '__main__':
#     models = {
#         'Graph-Based Baseline Models': ['LightGCN', 'DirectAU', 'MF'],
#         'Self-Supervised Graph-Based Models': ['SGL', 'SimGCL', 'SEPT', 'MHCN', 'BUIR', 'SelfCF', 'SSL4Rec', 'XSimGCL', 'NCL', 'MixGCF'],
#         'Sequential Baseline Models': ['SASRec'],
#         'Self-Supervised Sequential Models': ['CL4SRec', 'BERT4Rec', 'BERT4Rec_agu']
#     }
#
#     print('=' * 80)
#     print('   SELFRec: A library for self-supervised recommendation.   ')
#     print_models("Available Models", models)
#
#     model = input('Please enter the model you want to run:')
#
#     s = time.time()
#     all_models = sum(models.values(), [])
#     if model in all_models:
#         conf = ModelConf(f'./conf/{model}.yaml')
#         rec = SELFRec(conf)
#         rec.execute()
#         e = time.time()
#         print(f"Running time: {e - s:.2f} s")
#     else:
#         print('Wrong model name!')
#         exit(-1)
#

from SELFRec import SELFRec
from util.conf import ModelConf
import time
import os
import pandas as pd

def print_models(title, models):
    print(f"{'=' * 80}\n{title}\n{'-' * 80}")
    for category, model_list in models.items():
        print(f"{category}:\n   {'   '.join(model_list)}\n{'-' * 80}")

if __name__ == '__main__':
    models = {
        'Graph-Based Baseline Models': ['LightGCN', 'DirectAU', 'MF'],
        'Self-Supervised Graph-Based Models': ['SGL', 'SimGCL', 'SEPT', 'MHCN', 'BUIR', 'SelfCF', 'SSL4Rec', 'XSimGCL', 'NCL', 'MixGCF'],
        'Sequential Baseline Models': ['SASRec', 'BSARec', 'GSAU', 'SelfGNN'],
        'Self-Supervised Sequential Models': ['CL4SRec', 'BERT4Rec', 'FENRec', 'PTSR']
    }

    print('=' * 80)
    print('   SELFRec: A library for self-supervised recommendation.   ')
    print_models("Available Models", models)

    model = input('Please enter the model you want to run: ')

    s = time.time()
    all_models = sum(models.values(), [])
    if model in all_models:
        conf = ModelConf(f'./conf/{model}.yaml')
        rec = SELFRec(conf)
        rec.execute()

        # —— 导出 Top-K 推荐结果到 CSV ——
        topk = 10  # 或者从 conf 中读取，如 conf.get('evaluation', {}).get('topk', 10)
        # 确保 SELFRec 类中实现了 get_recommendations 方法
        preds = rec.get_recommendations(k=topk)

        # records = []
        # for user, items in preds.items():
        #     for rank, item in enumerate(items, start=1):
        #         records.append({'user_id': user, 'item_id': item, 'rank': rank})
        # df = pd.DataFrame(records)
        #
        # os.makedirs('results_graph2', exist_ok=True)
        # out_file = os.path.join('results_graph2', f"predictions_{model}.csv")
        # df.to_csv(out_file, index=False)
        # print(f"Top-{topk} recommendations for {model} saved to {out_file}")

        e = time.time()
        print(f"Running time: {e - s:.2f} s")
    else:
        print('Wrong model name!')
        exit(-1)

