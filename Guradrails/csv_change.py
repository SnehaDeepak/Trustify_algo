import pandas as pd
import openai 
import os
from dotenv import load_dotenv, find_dotenv

# read local .env file
_ = load_dotenv(find_dotenv()) 
openai.api_key  = os.getenv('OPENAI_API_KEY')


def get_completion(prompt, model="gpt-3.5-turbo"):
    messages = [{"role": "user", "content": prompt}]
    response = openai.ChatCompletion.create(
        model=model,
        messages=messages,
        temperature=0, # this is the degree of randomness of the model's output
    )
    return response.choices[0].message["content"]

def get_change_csv():
    df = pd.read_csv("./static/assets/reports/runs.csv")
    newdf = df[df['Status']=='FINISHED'].values.tolist()
    all=[]
    for index in range(len(newdf)-1):
        temp=[]
        path1 = f"./static/assets/reports/llm_predictions_{newdf[index][2]}.csv"
        output_csv_file1 = pd.read_csv(path1)
        path2 = f"./static/assets/reports/llm_predictions_{newdf[index+1][2]}.csv"
        output_csv_file2 = pd.read_csv(path2)
        inputs = [output_csv_file1['inputs'][0],output_csv_file2['inputs'][0]]
        prompts = [output_csv_file1['prompts'][0],output_csv_file2['prompts'][0]]
        prompt_inp = f""" You are given nestedlist containig two sublists. You need to read the list.
        and do the comparisons of content of both the sublists and tell if the two sublist is same or different.
        You need to just tell that whether two sublist is same of different. Just give one word same/different.
        nestedlist:{inputs}
        """
        prompt_prom = f""" You are given nestedlist containig two sublists. You need to read the list.
        and do the comparisons of content of both the sublists and tell if the two sublist is same or different.
        You need to just tell that whether two sublist is same of different. Just give one word same/different.
        nestedlist:{prompts}
        """
        response_inp = get_completion(prompt_inp)
        response_prom = get_completion(prompt_prom)
       

        if response_inp=='different':
            temp.append('Input')
        if response_prom=='different':
            temp.append('Prompt')
        all.append(temp)
        all.append([])
    return all


print(get_change_csv())

