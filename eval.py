import json
from openai import OpenAI
import os

def call_api_async(messages:list, client:OpenAI, model_name:str):
    try:
        chat_response = client.chat.completions.create(
            model=model_name,
            messages=messages
        )
        return chat_response.choices[0].message.content.split("</think>")[1].strip()
    except Exception as e:
        print(f"Error in API call: {e}")
        return None

def re_evaluate_score(messages:list, score:float,client:OpenAI, model_name:str):
    messages.append({"role": "user", "content": f"Please re-evaluate the score {score} is reason based on the example with similar score.\n Give me the score in the format **Score**: + your score number"})
    response = call_api_async(messages, client, model_name)
    re_score = response.split('**Score**:')[-1].split('\n')[0].strip()
    print("==================================================")
    print(f"Re-evaluate Response: {response}")
    if re_score.endswith('.'):
        re_score = re_score[:-1]
    try:
        re_score = float(re_score)
    except:
       re_score = rethink_score(response, messages,client, model_name)
    return re_score

def rethink_score(response:str, messages:list,client:OpenAI, model_name:str):
    score = response.split('**Score**:')[-1].split('\n')[0].strip()
    if score.endswith('.'):
        score = score[:-1]
    try:
        score = float(score)
    except:
        messages.append({"role": "assistant", "content": response})
        messages.append({"role": "user", "content": "Please change score form the former response into the format **Score**: + your score number"})
        response = call_api_async(messages, client, model_name)
        print("==================================================")
        print(f"Rethink Response: {response}")
        score = response.split('**Score**:')[-1].split('\n')[0].strip()
        if score.endswith('.'):
            score = score[:-1]
        try:
            score = float(score)
        except:
            print("Error in scoring after multiple attempts, assign score 0")
            return 0
    return score

def score_answer(query:str, prompt:str):
    messages = [
            {"role": "system", "content": "You are a geological expert that helps people score the generated answers."},
            {"role": "user", "content": prompt}
        ]
    response = call_api_async(messages, client, model_name)
    print("==================================================")
    print(f"Score Response: {response}")
    score = response.split('**Score**:')[-1].split('\n')[0].strip()
    if score.endswith('.'):
        score = score[:-1]
    try:
        score = float(score)
    except:
        score = rethink_score(response, messages,client, model_name)
    re_score = re_evaluate_score(messages, score,client, model_name)
    if abs(re_score - score) >= 2:
        print(f"Significant difference between initial score {score} and re-evaluated score {re_score}, assign score 0")
        print(f"Query: {query}")
        return 0
    else:
        print(f"Initial score: {score}, Re-evaluated score: {re_score}")
        return score,re_score,(re_score + score)/2


openai_api_key = "EMPTY"
openai_api_base = "http://10.126.126.209:8000/v1"
model_name = 'llm'
generated_file = r'/home/jsj201-10/user/zhoudiange/RAG/output/deepseek-7b_p3_2025-09-08 11:25_result.json'
prompt_file = r'/home/jsj201-10/user/zhoudiange/RAG/prompt/eval.txt'
result_file = r'/home/jsj201-10/user/zhoudiange/RAG/QwenScore/eval_DSBM_260327.json'
fail_folder = r'/home/jsj201-10/user/zhoudiange/RAG/eval_Qwen122'
fail_id = {}


if __name__ == "__main__":
    print(f'Loading generated answers from {generated_file}...')
    with open(generated_file, 'r') as f:
        results = json.load(f)
    f.close()
    client = OpenAI(api_key=openai_api_key, base_url=openai_api_base)
    prompt = open(prompt_file, "r").read()
    LLM_score = []
    scores = []
    # print(f"Prompt template:\n{prompt}")
    for k in range(len(results)):
        print('**********************************************************')
        print(f"Processing {k+1}...")
        question = results[k]['Querry']
        generated_answer = results[k]['Generated Answer']
        reference_answer = results[k]['Reference Documents']
        p = prompt.replace('</query>', question)
        p = p.replace('</reference answer>', reference_answer)
        p = p.replace('</generated answer>', generated_answer)
        score,re_score,fin_score = score_answer(question, p)
        LLM_score.append({'query':question,'reference answer':reference_answer,'generated answer':generated_answer,
                        'score':score,'re-evaluated score':re_score,'final score':fin_score})
        scores.append(score)
        print('**********************************************************')
        if score == 0:
            fail_id[k] = {'Question':question,'Reference Answer':reference_answer,'Generated Answer':generated_answer}
    print(f"Average score: {sum(scores)/len(scores)}")
    with open(result_file, 'w') as f:
        json.dump(LLM_score, f, indent=4)
    f.close()
    file_name = os.path.basename(result_file).split('.')[0]
    with open(fail_folder + f'/fail_id_{file_name}.json', 'w') as f:
        json.dump(fail_id, f, indent=4)
    f.close()
    
