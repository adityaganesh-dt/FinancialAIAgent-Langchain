from langgraph_supervisor import create_supervisor
from langchain.chat_models import init_chat_model
from langgraph.prebuilt import create_react_agent

def supervisor_agent(news_agent: create_react_agent, fundamental_agent:create_react_agent, technical_agent:create_react_agent, humorous_news_agent:create_react_agent) -> create_supervisor:
  supervisor = create_supervisor(
      model=init_chat_model("gpt-4o-mini"),
      agents=[
          news_agent,
          fundamental_agent,
          technical_agent,
          # TODO (Lab step): Add humorous_news_agent here so the supervisor can route humorous requests
          # humorous_news_agent,
      ],
            prompt=(
          "You are a supervisor managing three agents:\n"
          "- a news agent. Assign news-related tasks to this agent.\n"
          "- a fundamental agent. Assign fundamental analysis tasks to this agent.\n"
          "- a technical agent. Assign technical analysis tasks to this agent.\n"
          # TODO (Lab step): Add a line here describing the humorous news agent and when to use it.\n"
          "- For stock analysis, use the news, fundamental, and technical agents.\n"
          "- Do not answer questions about anything else.\n"
          "Do not do any work yourself. After you get the results from the agents, send the results to the user."
      ),

      add_handoff_back_messages=True,
      output_mode="full_history",
  )
  return supervisor
