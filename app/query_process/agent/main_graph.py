import json

from langgraph.constants import END
from langgraph.graph import StateGraph

from app.query_process.agent.nodes.node_check_answer import node_check_answer
from app.query_process.agent.state import QueryGraphState

from app.query_process.agent.nodes.node_answer_output import node_answer_output
from app.query_process.agent.nodes.node_rerank import node_rerank
from app.query_process.agent.nodes.node_rrf import node_rrf
from app.query_process.agent.nodes.node_search_embedding import node_search_embedding
from app.query_process.agent.nodes.node_item_name_confirm import node_item_name_confirm
from app.query_process.agent.nodes.node_search_embedding_hyde import node_search_embedding_hyde
from app.query_process.agent.nodes.node_web_search_mcp import node_web_search_mcp

builder = StateGraph(QueryGraphState)

builder.add_node("node_item_name_confirm",node_item_name_confirm)
builder.add_node("node_search_embedding",node_search_embedding)
builder.add_node("node_search_embedding_hyde",node_search_embedding_hyde)
builder.add_node("node_web_search_mcp",node_web_search_mcp)
builder.add_node("node_rrf",node_rrf)
builder.add_node("node_rerank",node_rerank)
builder.add_node("node_answer_output",node_answer_output)
builder.add_node("node_check_answer",node_check_answer)

builder.set_entry_point("node_item_name_confirm")
def router_after_node_item_name_confirm(state):
    if state.get("answer"):
        return "node_answer_output"
    return "node_search_embedding","node_search_embedding_hyde","node_web_search_mcp"


def router_after_node_check_answer(state):
    check_answer = state.get("check_answer")
    if check_answer:
        json_answer = json.loads(check_answer)
        if json_answer["score"]>=6:
            return "end"
        else:
            return "node_answer_output"

    else:
        if state.get("answer") and state.get("final_content"):
            return "node_check_answer"
        return "end"


builder.add_conditional_edges("node_item_name_confirm",router_after_node_item_name_confirm)

builder.add_edge("node_search_embedding","node_rrf")
builder.add_edge("node_search_embedding_hyde","node_rrf")
builder.add_edge("node_web_search_mcp","node_rrf")
builder.add_edge("node_rrf","node_rerank")
builder.add_edge("node_rerank","node_answer_output")
builder.add_edge("node_answer_output","node_check_answer")
builder.add_conditional_edges("node_check_answer",router_after_node_check_answer,{
    "end":END,
    "node_answer_output":"node_answer_output",
    "node_check_answer":"node_check_answer"
})

query_app = builder.compile()