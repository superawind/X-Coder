from typing import List, Tuple
import requests
import inspect
import re
import os
import json
import time
import random
import pandas as pd
from tqdm import tqdm 

from concurrent.futures import ThreadPoolExecutor, as_completed
import openai
from openai import *

# print(inspect.getfile(rllm_reward_fn_code))
# 1、逻辑子集规则 (Key Constraint): * 若答案为 JSON/Dictionary 格式，则其所有的 Key (键) 必须能原封不动地在问题中找到。
#     判定逻辑: 答案中绝对不能引入任何问题中未提及的新属性或新范畴。


# 3、严格遵守问题要求：
#     如果问题中明确要求回复格式，答案必须严格遵守

# 注意：你只需要按照上述规则判断答案格式是否符合输出要求，禁止解答具体题目，仅做格式判断。
    # 内部一致: 模型答案内部严禁出现无意义的中英混排（除非是专业术语，或者问题中也是中英文混排）。
# 
prompt = '''你是一个极其严苛的数据质量审计专家，专门负责筛选 LLM 训练语料中的问答对。你的任务是根据2项核心规则，扫描数据并识别其中的违规项。
**【输入数据】**:
**用户问题开始**
 %s
**用户问题结束**

**模型答案开始**
 %s
**模型答案结束**

**【规则如下】**:
1、语境一致性规则 (Language Consistency):
    外部一致: 模型答案的主语言必须与用户问题的主语言完全匹配（例如：问中文答中文，问英文答英文）。

2、翻译禁止规则 (No Translation):
    严禁模型答案将用户问题的内容进行“语种互换”（例如：问题是中文，答案是该问题中内容的英文翻译）。
    例如问题中提到要提取年龄，但是答案中是{"age": ...} 自动进行翻译的均为违反规则 

注意：这两项规则都是针对答案中语言的规则，你只需要判断答案的语言是否满足即可，禁止额外判断其他内容

**【输出格式要求】**:
    必须且仅返回一个 JSON 字典。
    若完全符合上述所有规则：返回 {"res": true}
    若违反任何一项规则：返回 {"res": false, "reason": "简述违规点"}。
'''

# /code/zhaoxudong03/data_pipelines/training_data_zxd/step2/clarity_over_8_to_10_and_cg_over_8_to_10/Data_Analysis.jsonl 
def get_from_local_api(elem, openai_api_base=None):
    openai_api_key = "EMPTY"
    openai_api_base = openai_api_base

    client = OpenAI(
        api_key=openai_api_key,
        base_url="http://10.159.0.45:6027/v1",
    )
    # print(prompt%(elem['messages'][0]['content'], elem['messages'][1]['content']))
    # print('\n\n')
    try:
        completion = client.chat.completions.create(
            model="/workspace/zxd/Qwen3.5-122B-A10B",
            messages=[
                {"role": "user", "content": prompt%(elem['messages'][0]['content'], elem['messages'][1]['content'])},
                # {"role": "user", "content": prompt%('从下面文本中抽取出面试者年龄和身高，我的年龄是18岁，身高171cm，', '{“age”:18, "身高":"171cm"}')},
            ],
            temperature=0.6,
            top_p=0.95,
            max_tokens=4096,
            extra_body={
                "top_k":20,
                "chat_template_kwargs": {"enable_thinking": False},
                # "chat_template_kwargs": {"thinking": True}
            }
        )
        content = completion.choices[0].message.content
        finish_reason = completion.choices[0].finish_reason
        output_len = completion.usage.completion_tokens
    except Exception as e:
        print('miss an error......................', e)
        content = ''; finish_reason = 'length'; output_len = 0
    
    elem.update({"model_gene": content})
    return elem


get_from_local_api("hello", )