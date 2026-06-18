import json
import pandas as pd

def yield_data(path):
    with open(path, 'r', encoding='utf8') as f:
        for line in f:
            yield json.loads(line)

def extract_true_and_error(ori_path, gene_path):
    ori_datas = pd.DataFrame([elem for elem in yield_data(ori_path)])
    gene_datas = pd.DataFrame([elem for elem in yield_data(gene_path)])
    merged = pd.merge(ori_datas, gene_datas, on='id', suffixes=('_ori', '_gene'))
    print(ori_datas.shape, gene_datas.shape, merged.shape)
    save_true = open('/mnt/code/zhaoxudong03/zxd_datas/X-Coder/generate/xcoder_sandbox_true.jsonl', 'w', encoding='utf8')
    save_error = open('/mnt/code/zhaoxudong03/zxd_datas/X-Coder/generate/xcoder_sandbox_error.jsonl', 'w', encoding='utf8')

    for elem in merged.to_dict(orient='records'):
        if elem['all_cases_passed']:
            save_true.write(json.dumps(elem) + '\n')
        else:
            save_error.write(json.dumps(elem) + '\n')

    save_true.close()
    save_error.close()
    
if __name__ == "__main__":
    ori_path = "/mnt/code/zhaoxudong03/zxd_datas/X-Coder/xcoder_train_modified_swift_122b_distill_1times.jsonl"
    gene_path = "/mnt/code/zhaoxudong03/zxd_datas/X-Coder/xcoder_train_modified_swift_122b_distill_1times_sandbox.jsonl.jsonl"
    extract_true_and_error(ori_path, gene_path)