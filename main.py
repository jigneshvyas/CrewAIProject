from dotenv import load_dotenv
import os

from crewai import LLM, Agent, Task, Crew, Process
from crewai.project import CrewBase, agent, crew,task
from crewai_tools import SerperDevTool

@CrewBase
class ContentwriterCrew():
    def __init__(self):
        load_dotenv()
        self.llm = LLM(provider='openai', model='gpt-5', api_key=os.getenv("OPENAI_API_KEY"))
        ##self.llm.add_tool(SerperDevTool(api_key=os.getenv("SERPERDEV_API_KEY")))  # type: ignore[arg-type]    
        self.agents_config = 'config/agents.yaml'
        self.tasks_config = 'config/tasks.yaml'

    @agent
    def ResearchAgent(self) -> Agent:
        agent = Agent(config=self.agents_config['research_agent'], verbose=True,llm=self.llm )# type: ignore[index]
        print(agent.llm)
        return agent

    @agent
    def WriterAgent(self) -> Agent:
        return Agent(config=self.agents_config['prowriter_agent'], # type: ignore[index]
        verbose=True,
        llm=self.llm
    )

    @agent
    def EditorAgent(self) -> Agent:
        return Agent(config=self.agents_config['editor_agent'], # type: ignore[index]
        verbose=True,
        llm=self.llm
    )

    # @task
    # def ResearchTask(self) -> Task:
    #     return Task(config=self.tasks_config['research_task'],agent=self.ResearchAgent()) # type: ignore[index]
    
    # @task
    # def WriteSectionTask(self) -> Task:
    #     return Task(config=self.tasks_config['write_section_task'],agent=self.WriterAgent()) # type: ignore[index]
    
    @task
    def article_task(self) -> Task:
        return Task(config=self.tasks_config['article_task'],agent=self.WriterAgent()) # type: ignore[index]
    
    @crew
    def Contentwriter(self) -> Crew:
        crew = Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            llm=self.llm,
            verbose=True
        )
        return crew 


def main():
    topic = "RAG (Retrieval-Augmented Generation) Optimization Techniques"
    
    crew_instance = ContentwriterCrew()
    crew = crew_instance.Contentwriter()
    
    # Set dynamic variables for the crew on the crew instance
    ##crew_instance.set_variable("topic", topic)

    # Execute the crew
    crew.kickoff({"topic": topic})
    print("Content writing crew execution completed.")
if __name__ == "__main__":
    main()
