from typing import Dict, List, TypedDict
from langchain.chat_models import init_chat_model
from langchain_community.embeddings import OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_core.messages import AnyMessage,HumanMessage
from langchain_community.vectorstores import InMemoryVectorStore
from langgraph.graph import StateGraph,END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode


print("Imports Imported")

llm = init_chat_model('llama3.2:1b',model_provider='ollama')
embeddings = OllamaEmbeddings(model='mxbai-embed-large')

knowledge_base = [
    "Transformer models revolutionized NLP with self-attention.",
    "CNNs are widely used in image recognition tasks.",
    "Graph Neural Networks extend deep learning to graph-structured data.",
    "Reinforcement Learning enables agents to learn from interaction with environments.",
]

vector_store = InMemoryVectorStore.from_texts(
    texts=knowledge_base,
    embedding=embeddings
)
#passing in the model and the text ?
retriever = vector_store.as_retriever()

CLASSIFY_PROMPT = """Classify the research paper into one of:
- Theoretical
- Experimental
- Review
- Survey

Paper Text:
{paper_text}
"""

DRAFT_PROMPT = """Write a draft summary of this research paper using the retrieved context.

Context:
{context}

Paper Text:
{paper_text}
"""

EVALUATE_PROMPT = """Evaluate this draft summary for accuracy, completeness, and clarity.
Respond in JSON with keys "status" ("PASS" or "FAIL") and "feedback".

Paper:
{paper_text}

Draft:
{draft_summary}
"""

REVISE_PROMPT = """Revise the draft summary using the feedback.

Paper:
{paper_text}

Draft:
{draft_summary}

Feedback:
{feedback}
"""

REVISE_PROMPT = """Revise the draft summary using the feedback.

Paper:
{paper_text}

Draft:
{draft_summary}

Feedback:
{feedback}
"""

AGENT_SYSTEM_PROMPT = """You are a research assistant. 
Follow these steps:
1. Classify the paper.
2. Retrieve related knowledge.
3. Draft a summary.
4. Evaluate it.
5. If FAIL, revise up to 3 times.
Return the final PASS summary only.
"""

@tool 
def classify_paper(paper_text:str) -> str:
    """
    
    Classify a research paper into Theoretical, Experimental, Review or Survey.

    """
    response = llm.invoke(CLASSIFY_PROMPT.format(paper_text=paper_text))
    return response.content.strip()

@tool
def retrieve_knowledge(paper_text:str) -> List[str]:
    """
    
    Retrieve relevant knowledge snippets from the knowledge base.

    """
    docs = retriever.get_relevant_documents(paper_text)
    return [d.page_content for d in docs]

@tool 
def draft_response(paper_text:str, context:List[str]) -> str:
    """
    
    Draft a summary of the paper using retrieved content.

    """
    ctx = "\n\n".join(context)
    resp = llm.invoke(DRAFT_PROMPT.format(context=ctx,paper_text=paper_text))
    return resp.content.strip()

@tool 
def evaluate_summary(paper_text:str,draft_summary:str) -> Dict[str,str]:
    """
    
    Evaluate a draft summary. Return dict with 'status' and 'feedback'  
    
    """
    resp = llm.invoke(EVALUATE_PROMPT.format(paper_text=paper_text,draft_summary=draft_summary))
    text = resp.content.strip()
    if text.startswith("PASS"):
        return {"status":"PASS","feedback":""}
    elif text.startswith("FAIL"):
        return {"status":"FAIL","feedback":text[len("FAIL"):].strip()}
    else:
        return {"status":"UNKNOWN","feedback":text}

@tool
def revise_summary(paper_text:str,draft_summary:str,feedback:str) -> str:
    """"
    
    Revise a draft summary based on feedback.

    """
    resp = llm.invoke(REVISE_PROMPT.format(paper_text=paper_text,
                                           draft_summary=draft_summary,
                                           feedback=feedback))
    return resp.content.strip()

tools = [classify_paper,retrieve_knowledge,draft_response,evaluate_summary,revise_summary]

agent_prompt = ChatPromptTemplate.from_messages([
    ("system",AGENT_SYSTEM_PROMPT),
    ("human","{input}")
])
llm_with_tools = llm.bind_tools(tools)
agent = agent_prompt | llm_with_tools

class AgentState(TypedDict):
    messages: List[AnyMessage]

def agent_node(state: AgentState):
    """LLM agent node — decides which tool to call next."""
    resp = agent.invoke(state)
    return {"messages": [resp]}

# Tool executor
tool_node = ToolNode(tools)

# Decide whether to continue or end
def should_continue(state: AgentState):
    last_msg = state["messages"][-1]
    if last_msg.tool_calls:
        return "continue"
    return "end"

# ===============================
# (F) Build Graph
# ===============================
graph = StateGraph(AgentState)
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)
graph.set_entry_point("agent")

graph.add_conditional_edges(
    "agent",
    should_continue,
    {"continue": "tools", "end": END}
)

graph.add_edge("tools", "agent")

app = graph.compile()

paper_text = """We present a new CNN-based model for image classification 
that improves over ResNet on CIFAR-100 by 5%. 
We conduct experiments, ablations, and compare with transformers."""

initial_state = {
    "messages": [
        HumanMessage(content="This paper explores the use of transformers in remote sensing for crop monitoring.")
    ],
    "summary": "",
    "evaluation": {}
}

for step in app.stream(initial_state, stream_mode="updates"):
    for node, update in step.items():
        print(f"--- {node} ---")
        for k, v in update.items():
            print(f"{k}: {v}")