import json
import os
import requests


from datetime import datetime
from utilities.utilities import log
from rag import search

def get_current_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def get_city_weather(city):
    url = f"https://wttr.in/{city}/format3"
    response = requests.get(url, timeout = 10)
    response.raise_for_status() # This will raise HTTPError if something goes wrong.
    return response.text

def get_user_city():
    return "Chandigarh"

def search_knowledge_base(query):
    results = search(query, 3)

    log(f"📚 Knowledge base search: {query}")
    for r in results:
        log(f"{r["score"]:.2f} - {r["source"]} - {r["chunk_id"]}")

    blocks = []
    for r in results:
        source = r["source"]
        chunk_id = r["chunk_id"]
        text = r["text"]

        header = f"{source} #{chunk_id}"
        block = f"{header}\n{text}"
        blocks.append(block)
    return "\n\n".join(blocks)

def run_tool(tool_call):
    func_name = tool_call.function.name
    func_args = {}
    
    try:
        func_args = json.loads(tool_call.function.arguments or "{}")
        log(f"🔧 {func_name}({func_args})")
        actual_func = FUNCTION_NAME_TO_FUNCTION_MAP[func_name]
        result = actual_func(**func_args)
    except Exception as e:
        result = f"Error while running {func_name}: {e}"
        
    return result

TOOLS = [
    {
        "type": "function",
        "function":{
            "name": "get_current_time",
            "description": "Returns the current date and time as a formatted string.",
            "parameters":{
                "type": "object",
                "properties":{}
            }
        },
    },
    {
        "type": "function",
        "function":{
            "name": "get_city_weather",
            "description": "Returns the current weather of a given city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city":{
                        "type": "string",
                        "description": "city to get the weather for"
                    }
                },
                "required": ["city"]
            }
        },
    },
    {
        "type": "function",
        "function":{
            "name":"get_user_city",
            "description": "Returns the user current city. Use this when the user says 'my city' or 'my location' or 'where i live' without naming the city",
            "parameters": {
                "type": "object",
                "properties":{}
            }
        }
    },
    {
        "type": "function",
        "function":{
            "name": "run_tool",
            "description": "Returns the result of ",
            "parameters": {
                "type": "object",
                "properties": {
                    "tool_call": {
                        "type": "object"
                    }
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "Searches the Zorvex Technologies company knowledge base: leave, medical, HR, hiring, tech, "
                            "incident reports and travel expense policies.Use it for any question about company policies or documents. "
                            "Returns the most relevant passages with their source.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query":{
                        "type": "string",
                        "description":"The user's question, rewritten as a short, self contained search query.",
                    }
                },
                "required": ["query"]
            }
        }
    }
]

FUNCTION_NAME_TO_FUNCTION_MAP = {
    "get_current_time": get_current_time,
    "get_city_weather": get_city_weather,
    "get_user_city": get_user_city,
    "search_knowledge_base": search_knowledge_base,
}