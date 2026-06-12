from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun

search_tool = DuckDuckGoSearchRun(region='us-en')

@tool
def calculator(first_no : float,second_no : float,operation:str) -> dict:

    """
    Perform basic arithmetic operation on the given numbers and the supported operation are : add,sub,mul,div.
    """

    try:
        if operation == 'add':
            answer = first_no + second_no
        elif operation == 'sub':
            answer = first_no - second_no
        elif operation == 'mul':
            answer = first_no * second_no
        elif operation == 'div':
            if second_no == 0:
                print("Error : Number is not divisible by 0")
            else:
                answer = first_no / second_no
        else:
            print("Invalid Operation.")

        return {"first_no": first_no,"second_no":second_no,"operation":operation,"answer":answer}

    except Exception as e:
        return {"error" : str(e)}