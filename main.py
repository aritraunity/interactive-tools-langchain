from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AIMessage

# Defining the Chat Model
llm = ChatOllama(model='granite4.1:3b')

# It's really important to write clear docstrings,
# Have clear input variable type for schema validation

@tool
def add (x: int, y: int)-> int:
    """
    Add x and y
    Args:
    x (int): first integer to be added
    y (int): second integer to be added
    Return:
    int: sum of x and y
    """
    return x+y

def multiply(x: int, y: int)->int:
    """
    Multiply x times y
    Args:
    x (int): First integer to multiply
    y (int): Second integer to multiply
    Return:
    int: Multiplication of x times y
    """
    return x * y


# Manually testing the tools with arguments
tools = [add, multiply]

tool_map = {
    "add": add,
    "multiply": multiply
}
tool_args = {
    "x": 1,
    "y": 2
}

class ToolCallingAgent:

    chat_history = []

    def __init__(self, llm, tools, tool_map) -> None:
        self.llm_with_tools = llm.bind_tools(tools)
        self.tool_map = tool_map
        pass
    
    def run (self, query):
        human_message = HumanMessage(content=query)
        self.chat_history.append(human_message)
        response = self.llm_with_tools.invoke(self.chat_history)
        # Parse tool calls
        if response.tool_calls:
            tool_calls = response.tool_calls
            tool_name = tool_calls[0]['name']
            tool_args = tool_calls[0]['args']
            tool_call_id = tool_calls[0]['id']
            tool_result = self.tool_map[tool_name].invoke(tool_args)
            tool_message = ToolMessage(content=tool_result, tool_call_id=tool_call_id)
            self.chat_history.append(tool_message)
            response = self.llm_with_tools.invoke(self.chat_history)
        else:
            print("Could not find any appropriate tools to execute")
    
        return response
    
tool_agent = ToolCallingAgent(llm=llm, tools=[add, multiply], tool_map=tool_map)
print(tool_agent.run("What's 2+3?").content)


