from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode, tools_condition
import asyncio
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_deepseek import ChatDeepSeek
from langchain_mcp_adapters.client import MultiServerMCPClient
import os
load_dotenv()

MCP_SERVER_PATH = os.getenv("MCP_SERVER_PATH")
FASTMCP_EXE_PATH = os.getenv("FASTMCP_EXE_PATH")

# 🔹 LLM
model = ChatDeepSeek(
    model="deepseek-chat",
    api_key=os.getenv('DEEPSEEK_API_KEY'),
    temperature=0
)
server_config = {
    "gas_tracker": {
        "transport": "stdio",
        "command": FASTMCP_EXE_PATH,
        "args": ["run", MCP_SERVER_PATH]
    }
}



# 🔹 Tools





# 🔹 State
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# 🔹 LLM Node


# 🔹 Run


async def build_graph():

    client = MultiServerMCPClient(server_config)
    tools = await client.get_tools()
    print(tools)
    # IMPORTANT: bind tools
    model_with_tools = model.bind_tools(tools)
    async def chat_llm(state: ChatState):
      
      response = await model_with_tools.ainvoke(state["messages"])
      return {"messages": [response]}

# 🔹 Tool Node
    tool_node = ToolNode(tools)

# 🔹 Graph
    graph = StateGraph(ChatState)

    graph.add_node("chat_llm", chat_llm)
    graph.add_node("tools", tool_node)

# 🔹 Flow
    graph.add_edge(START, "chat_llm")

    graph.add_conditional_edges(
        "chat_llm",
        tools_condition
    )

    graph.add_edge("tools", "chat_llm")

# 🔹 Compile
# checkpoint = MemorySaver()
    chatbot = graph.compile()


    return chatbot


async def main():
    chatbot=await build_graph()
    result = await chatbot.ainvoke({
    "messages": [HumanMessage(content="who is the next turn")]
     })

    print(result["messages"][-1].content)


if __name__=='__main__':
    asyncio.run(main())
