import json
# import aiohttp
# import asyncio
# import nest_asyncio
import utils
import time
import torch
from transformers import BertModel, BertTokenizer
import sys
from rank_bm25 import BM25Okapi
from openai import OpenAI

'''setting'''
# model_name = "Llama"
# url = "http://0.0.0.0:8000/v1"
# model_name = r"/home/jsj201-10/Qwen-8b"
# url = "http://0.0.0.0:8000/v1"
url = "http://10.126.126.209:8000/v1"
model_name = 'llm'
api_key = 'EMPTY' # Your API key here
docEmbedding = r'./data/embeddings/embeddings_senBert.pt'
EmbeddingKey = r'./data/embeddings/keys.json'
prompt_file = r'./prompt/p1.txt'
prompt = open(prompt_file, "r").read()

if __name__ == '__main__':
    with open('./data/GeoQ&A250811.json', 'r') as f:
        QA = json.load(f)
    f.close()
    with open('./pdf_info.json', 'r') as f:
        publication_info = json.load(f)
    f.close()
    """Load RAG file"""
    """vector search"""
    # print(f"RAG Tensor Search...")
    # docTensor = torch.load(docEmbedding)
    # with open(EmbeddingKey, 'r') as f:
    #     keys = json.load(f)
    # f.close()
    """bm25 search"""
    # docList,keys = [],[]
    # for key in publication_info.keys():
    #     docList.append(publication_info[key]['Abstract'].split())##tokenized
    #     keys.append(key)
    # bm25 = BM25Okapi(docList)
    # print(f"BM25 model loaded with {len(docList)} documents.")
    """load LM"""
    # tokenizer = BertTokenizer.from_pretrained('/home/jsj201-10/.cache/modelscope/hub/models/deepset/sentence_bert')
    # model = BertModel.from_pretrained('/home/jsj201-10/.cache/modelscope/hub/models/deepset/sentence_bert').to('cuda:1')
    client = OpenAI(api_key=api_key,base_url=url)
    # QA accuracy
    results,Precision,Recall,F1,EM,BLEU,ROUGE = [],[],[],[],[],[],[]
    # Rtrieve accuracy
    hits, misses, RelatedD= [],[],[]
    print(f"prompt template:\n{prompt}")
    for k in QA.keys():
        print(f"Processing querry {k}...")
        """LLM"""
        print(f"Question: {QA[k]['Question']}")
        p = prompt.replace("</Question>", QA[k]['Question'])
        # p = p.replace("<\\Abstract>", QA[k]['Abstract'])
        print(f"Final prompt:\n{p}")
        result, metrics = utils.AnswerGenerate(QA[k],p,client,model_name)
        # """RAG"""
        # # Search for relevant documents
        # qEmbedding = utils.LM_encoder([QA[k]['Question']], tokenizer,model)
        # Rkey, Rdoc = utils.tensorSearch(qEmbedding,docTensor,keys,publication_info,topk=5)
        # # Rkey, Rdoc = utils.bm25Search(QA[k]['Question'], keys, publication_info, bm25)
        # RelatedD.append(Rdoc)
        # print(Rkey)
        # print(QA[k]['Paper ID'].strip())
        # if QA[k]['Paper ID'].strip() in Rkey:
        #     hits.append(QA[k]['Paper ID'].strip())
        #     print(f"Paper ID {QA[k]['Paper ID']} found in the top-k results.")
        # else:
        #     print(f"Paper ID {QA[k]['Paper ID']} not found in the top-k results.")
        #     misses.append(QA[k]['Paper ID'])
        # #RAG results
        # result, metrics = utils.RAG(QA[k], Rdoc, prompt, client, model_name)
        # If there was an error in generating the answer, skip to the next querry
        if result is None or metrics is None:
            print(f"Skipping querry {k} due to error in answer generation.")
            continue
        results.append(result)
        Precision.append(metrics['Precision'])
        Recall.append(metrics['Recall'])
        F1.append(metrics['F1'])
        EM.append(metrics['Exact Match'])
        BLEU.append(metrics['BLEU'])
        ROUGE.append(metrics['ROUGE-L'])
        # SCORE.append(metrics['LLM Judge Score'])
    # You can save the result and metrics to a file or database if needed
        # For example:
    t = time.strftime("%Y-%m-%d %H:%M", time.localtime())
    with open(f'./output/{model_name.split(r"/")[-1]}_p3_{t}_result.json', 'w') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    with open(f'./output/{model_name.split(r"/")[-1]}_p3_{t}_RelatedD.json', 'w') as f:
        json.dump(RelatedD, f, indent=4, ensure_ascii=False)
    print(f"Results saved to {t}_result.json and Related Documents saved to {t}_RelatedD.json")
    print(f"Total Hits: {len(hits)}, Total Misses: {len(misses)}")
    F1_mean = sum(F1) / len(F1)
    Precision_mean = sum(Precision) / len(Precision)
    Recall_mean = sum(Recall) / len(Recall)
    EM_mean = sum(EM) / len(EM)
    BLEU_mean = sum(BLEU) / len(BLEU)
    ROUGE_mean = sum(ROUGE) / len(ROUGE)
    print(f"F1 Mean: {F1_mean:.4f}, Precision Mean: {Precision_mean:.4f}, Recall Mean: {Recall_mean:.4f}, EM Mean: {EM_mean:.4f}, BLEU Mean: {BLEU_mean:.4f}, ROUGE Mean: {ROUGE_mean:.4f}")
    with open(f'./results/{model_name.split(r"/")[-1]}_p3_{t}_metrics.json', 'w') as f:
        json.dump({
            "F1": F1,
            "Precision": Precision,
            "Recall": Recall,
            "Exact Match": EM,
            "BLEU": BLEU,
            "ROUGE-L": ROUGE
        }, f, indent=4, ensure_ascii=False)
    print(f"Results and metrics saved to files.")
    print("All tasks completed.")
    # Note: Make sure to handle the session properly if you are using it in a larger application.
    # In this example, we are using a new session for each request, which is fine for small tasks.
    # For larger applications, consider reusing the session to improve performance.