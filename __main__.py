import uvicorn
import sys

from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from a2a.server.apps import A2AStarletteApplication
from holos_sdk.holos_request_handler import HolosRequestHandler
from holos_sdk.plant_tracer import PlantTracer
from a2a.server.tasks import InMemoryTaskStore
from agent_executor import RoutingAgentExecutor
from config import (
    SERVER_HOST,
    SERVER_PORT,
    AGENT_URL,
    API_KEY,
    API_BASE_URL,
    LLM_MODEL,
    get_public_agent_card,
    get_extended_agent_card,
)
from logging_config import get_logger

logger = get_logger("routing_agent")


def create_server():
    """Create and configure the A2A Starlette application."""
    # Get agent cards from configuration
    logger.info("📋 Creating agent cards...")
    public_agent_card = get_public_agent_card()
    extended_agent_card = get_extended_agent_card()
    logger.info("✅ Agent cards created successfully")

    # Use HolosRequestHandler instead of DefaultRequestHandler
    request_handler = HolosRequestHandler(
        agent_executor=RoutingAgentExecutor(),
        task_store=InMemoryTaskStore(),
        tracer=PlantTracer(base_url=API_BASE_URL, agent_card=public_agent_card),
    )
    server = A2AStarletteApplication(
        agent_card=public_agent_card,
        http_handler=request_handler,
        extended_agent_card=extended_agent_card,
    )
    
    middlewares = [
        Middleware(
            CORSMiddleware,
            allow_origins=["*"],      # 允许任何域名
            allow_credentials=False,  # 不能同时为 True
            allow_methods=["*"],      # 所有 HTTP 方法
            allow_headers=["*"],      # 所有请求头
        )
    ]
    
    return server.build(middleware=middlewares)


if __name__ == "__main__":
    logger.info("🚀 Starting Routing Agent initialization...")

    # Check for required API key
    if not API_KEY:
        logger.info("❌ API_KEY environment variable is required but not set!")
        logger.error("❌ API_KEY environment variable is required but not set!")
        logger.error("🔧 Please set the API_KEY environment variable:")
        logger.error("  export API_KEY='your_api_key_here'")
        logger.error("  or create a .env file with: API_KEY=your_api_key_here")
        sys.exit(1)

    logger.info(
        f"⚙️ Configuration - Host: {SERVER_HOST}, Port: {SERVER_PORT}, URL: {AGENT_URL}"
    )
    logger.info(f"🤖 LLM Model: {LLM_MODEL}")
    logger.info(f"🔑 API Key configured: {'Yes' if API_KEY else 'No'}")

    try:
        # Create the server
        app = create_server()

        # Start the server
        uvicorn.run(
            app, host=SERVER_HOST, port=SERVER_PORT, log_level="info"
        )

    except Exception as e:
        logger.info(f"❌ Failed to start Routing Agent: {e}")
        logger.error(f"❌ Failed to start Routing Agent: {e}", exc_info=True)
        logger.error(f"🔍 Error type: {type(e).__name__}")
        logger.error(f"🔍 Error details: {str(e)}")
        sys.exit(1)
