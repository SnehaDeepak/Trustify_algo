import guardrails as gd
import mlflow
from rich import print
from datetime import datetime
import openai
import os
from dotenv import load_dotenv, find_dotenv

# read local .env file
_ = load_dotenv(find_dotenv()) 
openai.api_key  = os.getenv('OPENAI_API_KEY')

def guardrail_func():
    rail_str = """
    <rail version="0.1">

    <output>
        <pythoncode
            name="python_code"
            format="bug-free-python"
            on-fail-bug-free-python="reask"
        />
        <string
            name="Classification"
            description="Classify the problem given into one among given choice. "
            format="valid-choices: {['Classification','Regression','Clustering']}"
            on-fail-valid-choices="reask"
        />
        
    </output>


    <prompt>
    Given the following high level problem description, write a short Python code snippet that solves the problem.

    Problem Description:
    {{code_problem}}

    @complete_json_suffix</prompt>

    </rail>
    """

    guard = gd.Guard.from_rail_string(rail_str,num_reasks=2)

  


    leetcode_problem=""" You have been given the data of house. Based on the data write python code
    to predict the price of the house if the area is 100ft. You need write python code to read the data
    using python, apply linear regression model from sklearn on the given and do the prediction.
    Data: [['Area','Price'],['40ft',20000],['60ft',40000],['80ft',60000],['90ft',80000]]
    """


    # Wrap openai API call
    raw_llm_output, guardrail_output = guard(
        openai.ChatCompletion.create,
        prompt_params={
            "code_problem": leetcode_problem
        },
        model='gpt-3.5-turbo',
        temperature=0.4,
        top_p = 0.8,
        max_tokens=1024,
        n=1
    )

    # Original LLM Output
    print("***************** Original LLM Output ***************************")
    # print(raw_llm_output)
    print("*****************   Guardrail Output    *************************")
    # Guardrail Output
    # print(guardrail_output['python_code'])


    # Check guardrail output for any bug
    # try:
    #     exec(guardrail_output["python_code"])
    #     print("Success!")
    # except Exception as e:
    #     print("Failed!")
    print(guard.base_prompt)

    result = guard.state.most_recent_call.tree

    return result

res = guardrail_func()
print(res)
