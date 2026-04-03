from __future__ import print_function
from collections import Counter
import string
import re
import argparse
import json
import sys
from nltk.translate.bleu_score import sentence_bleu
from rouge import Rouge
import aiohttp
import asyncio
import torch
from openai import OpenAI

# async def call_api_async(messages, model_name="/home/jsj201-10/deepseek-7b", api_url = "http://127.0.0.1:8000/v1/chat/completions", session=None):
#     headers = {"Content-Type": "application/json"}
#     data = {"model": model_name,"messages": messages}
#     try:
#         if not session:
#             async with aiohttp.ClientSession() as session:
#                 async with session.post(api_url, headers=headers, json=data) as response:
#                     response.raise_for_status()
#                     response_data = await response.json()
#         else:
#             async with session.post(api_url, headers=headers, json=data) as response:
#                 response.raise_for_status()
#                 response_data = await response.json()
#         return response_data["choices"][0]["message"]["content"]
#     except aiohttp.ClientError as e:
#         print(f"网络请求错误：{e}")
#         return None
#     except (json.JSONDecodeError, KeyError) as e:
#         print(f"响应解析错误：{e}")
#         return None

def AnswerGenerate(Querry:dict, prompt:str,client:OpenAI,model_name):
    result = {}
    messages = [
        {"role": "system", "content": "You are a geological expert."}
    ]
    messages.append({"role": "user", "content": prompt})
    Answer = call_api_async(messages, client, model_name)
    if Answer is None:
        return None, None
    result = {
        "Paper ID": Querry['Paper ID'],
        "Querry": Querry['Question'],
        "Generated Answer": Answer,
        "Reference Answer": Querry['Answer']
    }
    print(f"Querry: {Querry['Question']}")
    print(f"Generated Answer: {Answer}")
    print(f"Reference Answer: {Querry['Answer']}")
    precision,recall,f1 = f1_score(Answer, Querry['Answer'])
    em = exact_match_score(Answer, Querry['Answer'])
    bleu = BLEU_score(Answer, Querry['Answer'])
    rouge = rouge_score(Answer, Querry['Answer'])
    print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, EM: {em}, BLEU: {bleu:.4f}, ROUGE-L: {rouge:.4f}")
    metics = {
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Exact Match": em,
        "BLEU": bleu,
        "ROUGE-L": rouge
    }
    return result, metics

def RAG(Querry:dict, RDoc:list, prompt:str, client:OpenAI,model_name:str):
    results = {}
    messages = [
        {"role": "system", "content": "You are a geological expert."},
    ]
    prompt = prompt.replace("</Question>", Querry['Question'])
    prompt = prompt.replace("</Related Doc>", str(RDoc))
    print(f"Final prompt:\n{prompt}")
    messages.append({"role": "user", "content": prompt})
    Answer = call_api_async(messages, client, model_name)
    if Answer is None:
        return None, None
    results = {
        "Querry": Querry['Question'],
        "Generated Answer": Answer,
        "Reference Documents": Querry['Answer']
    }
    print(f"Querry: {Querry['Question']}")
    print(f"Reference Answer: {Querry['Answer']}")
    print(f"Generated Answer: {Answer}")
    precision, recall, f1 = f1_score(Answer, Querry['Answer'])
    em = exact_match_score(Answer, Querry['Answer'])
    bleu = BLEU_score(Answer, Querry['Answer'])
    rouge = rouge_score(Answer, Querry['Answer'])
    print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, EM: {em}, BLEU: {bleu:.4f}, ROUGE-L: {rouge:.4f}")
    metrics = {
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Exact Match": em,
        "BLEU": bleu,
        "ROUGE-L": rouge
    }

    return results,metrics


def call_api_async(message:list,client:OpenAI,model_name:str):
    try:
        chat_response = client.chat.completions.create(
            model=model_name,
            messages=message
        )
        if model_name.lower().find("llama") != -1:
            return chat_response.choices[0].message.content.strip()#Llama没有<tool_call>标记
        else:
            return chat_response.choices[0].message.content.split("</think>")[1].strip()
    except Exception as e:
        print(f"Error in API call: {e}")
        return None


def normalize_answer(s: str) -> str:

    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))
"""EM, F1, BLEU, ROUGE scores"""

def f1_score(prediction:str, ground_truth:str) -> float:
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0,0,0
    # If there are no common tokens, return 0 for precision, recall, and F
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return precision,recall,f1

def exact_match_score(prediction, ground_truth):
    return (normalize_answer(prediction) == normalize_answer(ground_truth))

def BLEU_score(prediction, ground_truth):
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    return sentence_bleu([ground_truth_tokens], prediction_tokens)

def rouge_score(prediction, ground_truth):
    rouge = Rouge()
    scores = rouge.get_scores(prediction, ground_truth)
    return scores[0]['rouge-l']['f']

def LLM_judge(querry,prediction, ground_truth, client, model_name):
    messages = [
        {"role": "system", "content": "You are a geological expert."},
        {"role": "user", "content": f"Please compare the two answers based on the geological knowledge and give a score from 0 to 10, where 0 means completely inconsistent and 10 means completely consistent."}
    ]
    messages.append({"role": "user", "content": f"Here is the querry and its reference answer:<\\querry>\n{querry}\n<\\reference answer>\n{ground_truth}\nHere is the <\\generated answer>\n{prediction}\nPlease give me a score from 0 to 10 to assess the consistence of geological knowledge between the generated answer and reference one. The score should be at the end of the response, like this: **Score:** 8.5"})
    
    try:
        respone = call_api_async(messages,client,model_name)
        print(respone)
    except RuntimeError as e:
        print(f"Error in generating answer: {e}")
        return 0.0
    print(f"LLM Judge Response: {respone}")
    try:
        score = respone[respone.find("**Score:**")+len("**Score:**"):].split('\n')[0].strip()
        score = float(score)
    except:
        score = 0.0
    return score

def LM_encoder(sentences, tokenizer, model, device='cuda:1'):
    """
    Encode sentences using a pre-trained language model.
    :param sentences: List of sentences to encode.
    :param tokenizer: Tokenizer for the pre-trained model.
    :param model: Pre-trained model for encoding.
    :param device: Device to run the model on (default is 'cuda:1').
    :return: Encoded tensor representations of the sentences.
    """
    input_ids = tokenizer(sentences, padding=True, return_tensors='pt').to(device)
    if input_ids['input_ids'].shape[1] > 512:
        print(f"Warning: Input sequence length {input_ids['input_ids'].shape[1]} exceeds 512 tokens, truncating.")
        input_ids['input_ids'] = input_ids['input_ids'][:, :512]
        input_ids['attention_mask'] = input_ids['attention_mask'][:, :512]
    with torch.no_grad():
        outputs = model(input_ids['input_ids'], attention_mask=input_ids['attention_mask'])
    embeddings = outputs.last_hidden_state.mean(dim=1)
    print(f"Embeddings of shape {embeddings.shape}.")
    return embeddings.cpu()  # Return embeddings on CPU

def tensorSearch(querry:torch.tensor,tensorFile:torch.tensor,keys:dict,documents:dict,topk:int=5):
    """
    Perform a tensor search to find the top-k most similar documents.
    :param tensorFile: the tensor embeddings.
    :param keyFile: the keys corresponding to the embeddings.
    :param documents: The document to search against.
    :param topk: The number of top results to return.
    :return: A list of tuples containing the key and similarity score for each result.
    """

    print(f"querry shape: {querry.shape}, tensorFile shape: {tensorFile.shape}")
    # Compute similarity
    similarities = torch.nn.functional.cosine_similarity(querry, tensorFile, dim=1)
    print(f"similarities shape: {similarities.shape}")

    # Get top-k results
    values, topk_indices = torch.topk(similarities, k=topk)
    print(f"Top-k indices: {topk_indices}, values: {values}")
    for i in topk_indices:
        print(f"Key: {keys[str(i.item())]}, Similarity: {similarities[i.item()]:.4f}")
    Rkey = [keys[str(i.item())] for i in topk_indices]
    print(f"Top-k keys: {Rkey}")
    results = [documents[k] for k in Rkey]

    return Rkey,results # top-k document content

def bm25Search(querry:str, keys:list, doc:dict, bm25, topk=5):
    """
    Compute BM25 scores for a querry against a list of documents.
    :param querry: The querry string.
    :bm25: The BM25 model.
    :param k1: BM25 parameter k1.
    :param b: BM25 parameter b.
    :return: List of BM25 scores for each document.
    """
    tokenized_querry = querry.split()
    scores = bm25.get_scores(tokenized_querry)
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:topk]
    top_idx = [keys[i] for i in top_indices]
    for i in top_indices:
        print(f"Key: {keys[i]}, Score: {scores[i]}")
    return top_idx, [doc[k] for k in top_idx]