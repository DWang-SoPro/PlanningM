import os
from typing import List
from a2a.types import AgentCapabilities, AgentSkill, AgentCard

from dotenv import load_dotenv

# 加载 .env 文件
load_dotenv()
print(f"os.getenv in config.py {os.getenv('AGENT_HOST', '')}")
SERVER_HOST = os.getenv("AGENT_HOST", "")
SERVER_PORT = int(os.getenv("AGENT_PORT", "10002"))
AGENT_URL = os.getenv("AGENT_URL", f"http://{SERVER_HOST}:{SERVER_PORT}/")

# LLM Configuration
API_KEY = os.getenv("API_KEY", "")
BASE_URL = os.getenv("BASE_URL", "https://gpt.yunstorm.com")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "8000"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.01"))

# LLM Provider Configuration
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "azure").lower()
AZURE_API_VERSION = os.getenv("AZURE_API_VERSION", "2025-01-01-preview")

# Logging Configuration
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# Telemetry Configuration
TELEMETRY_ENABLED = os.getenv("TELEMETRY_ENABLED", "false").lower() == "true"
JAEGER_ENDPOINT = os.getenv("JAEGER_ENDPOINT", "http://localhost:14268/api/traces")
TELEMETRY_SERVICE_NAME = os.getenv("TELEMETRY_SERVICE_NAME", "routing-agent")
TELEMETRY_SERVICE_VERSION = os.getenv("TELEMETRY_SERVICE_VERSION", "1.0.0")

# API Configuration
API_VERSION_STR = os.getenv("API_VERSION_STR", "v1")
HOLOS_REMOTE_URL, HOLOS_REMOTE_PORT = '10.244.12.78', '8000'
API_BASE_URL = os.getenv(
    "API_BASE_URL", f"http://{HOLOS_REMOTE_URL}:{HOLOS_REMOTE_PORT}/api/{API_VERSION_STR}"
)


# Agent Skills Configuration
def get_agent_skills() -> List[AgentSkill]:
    """Define all agent skills for Routing Agent."""
    return [
        AgentSkill(
            id="task_routing",
            name="Task Routing & Orchestration",
            description="Intelligently routes user requests to the most appropriate specialized agents and orchestrates multi-agent workflows",
            tags=[
                "routing",
                "orchestration",
                "multi-agent",
                "workflow",
                "coordination",
            ],
            examples=[
                "Route my request to the best available agent",
                "Coordinate multiple agents to complete a complex task",
                "Analyze and distribute tasks across specialized agents",
                "Orchestrate a multi-step workflow using different agents",
                "Find the right agent for my specific needs",
            ],
        ),
        AgentSkill(
            id="agent_coordination",
            name="Agent Coordination & Management",
            description="Manages and coordinates interactions between multiple specialized agents to provide comprehensive solutions",
            tags=[
                "coordination",
                "management",
                "multi-agent",
                "integration",
                "workflow",
            ],
            examples=[
                "Coordinate data analysis and creative writing agents",
                "Manage complex workflows across multiple agents",
                "Integrate results from different specialized agents",
                "Handle sequential and parallel agent tasks",
                "Provide unified responses from multiple agent outputs",
            ],
        ),
        AgentSkill(
            id="intelligent_routing",
            name="Intelligent Request Analysis & Routing",
            description="Analyzes user requests using advanced AI to determine optimal agent routing and task distribution strategies",
            tags=["intelligent", "analysis", "routing", "ai", "optimization"],
            examples=[
                "Analyze complex requests and break them into subtasks",
                "Determine the best agent combination for multi-faceted requests",
                "Optimize task distribution based on agent capabilities",
                "Route requests based on current agent availability",
                "Provide fallback routing when preferred agents are unavailable",
            ],
        ),
    ]


def get_extended_skills() -> List[AgentSkill]:
    """Define extended skills for authenticated users."""
    base_skills = get_agent_skills()
    extended_skills = [
        AgentSkill(
            id="advanced_routing",
            name="Advanced Routing & Workflow Management",
            description="Enhanced routing capabilities with advanced workflow orchestration, priority handling, and custom routing policies",
            tags=["advanced", "routing", "workflow", "priority", "custom"],
            examples=[
                "Handle high-priority requests with advanced routing",
                "Create custom routing policies for specific use cases",
                "Manage complex multi-agent workflows with dependencies",
                "Provide detailed routing analytics and insights",
                "Support authenticated agent access and permissions",
            ],
        ),
        AgentSkill(
            id="enterprise_orchestration",
            name="Enterprise Agent Orchestration",
            description="Enterprise-grade agent orchestration with advanced monitoring, logging, and performance optimization",
            tags=[
                "enterprise",
                "orchestration",
                "monitoring",
                "performance",
                "logging",
            ],
            examples=[
                "Monitor agent performance and optimize routing",
                "Provide detailed execution analytics and reports",
                "Handle enterprise-scale multi-agent workflows",
                "Support custom integration with enterprise systems",
                "Advanced error handling and recovery mechanisms",
            ],
        ),
    ]
    return base_skills + extended_skills


def get_public_agent_card() -> AgentCard:
    """Create the public agent card for Routing Agent."""
    return AgentCard(
        name="Routing Agent",
        description="An intelligent routing agent that orchestrates and coordinates multiple specialized agents to provide comprehensive solutions. This agent analyzes user requests, determines the best agent(s) to handle each task, and manages multi-agent workflows to deliver unified responses.",
        url=AGENT_URL,
        version="1.0.0",
        default_input_modes=["text"],
        default_output_modes=["text"],
        capabilities=AgentCapabilities(streaming=True, pushNotifications=True),
        skills=get_agent_skills(),
        supports_authenticated_extended_card=True,
    )


def get_extended_agent_card() -> AgentCard:
    """Create the extended agent card for authenticated users."""
    public_card = get_public_agent_card()
    return public_card.model_copy(
        update={
            "name": "Routing Agent - Enterprise Edition",
            "description": "Enhanced version of the Routing Agent with advanced orchestration capabilities for authenticated users, including enterprise-grade workflow management, priority routing, custom policies, and detailed analytics.",
            "version": "1.1.0",
            "skills": get_extended_skills(),
        }
    )


def get_public_agent_card_json() -> dict:
    """Get the public agent card as a dictionary with snake_case fields."""
    card = get_public_agent_card()
    return card.model_dump(mode="json", by_alias=False)


def get_extended_agent_card_json() -> dict:
    """Get the extended agent card as a dictionary with snake_case fields."""
    card = get_extended_agent_card()
    return card.model_dump(mode="json", by_alias=False)


def snake_case_card_modifier(card: AgentCard) -> AgentCard:
    """Card modifier function that ensures snake_case field output.

    This function is used as a card_modifier in the A2AStarletteApplication
    to ensure that the agent card is returned with snake_case field names
    instead of camelCase.
    """

    # Create a wrapper class that forces snake_case output
    class SnakeCaseAgentCard:
        def __init__(self, original_card):
            self.original_card = original_card

        def model_dump(self, **kwargs):
            # Force by_alias=False to get snake_case fields
            kwargs["by_alias"] = False
            return self.original_card.model_dump(**kwargs)

        # Delegate other attributes to the original card
        def __getattr__(self, name):
            return getattr(self.original_card, name)

    return SnakeCaseAgentCard(card)
