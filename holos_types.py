from typing import List, Dict, Any, Optional
from pydantic import BaseModel
from enum import Enum


class TaskStatus(str, Enum):
    """Task execution status."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskPriority(str, Enum):
    """Task priority levels."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


class TaskType(str, Enum):
    """Types of tasks that can be executed."""

    ANALYSIS = "analysis"
    GENERATION = "generation"
    TRANSFORMATION = "transformation"
    ROUTING = "routing"
    ORCHESTRATION = "orchestration"
    OTHER = "other"


class TaskPlan(BaseModel):
    """Represents a plan for executing a task."""

    task_id: str
    description: str
    task_type: TaskType
    priority: TaskPriority = TaskPriority.MEDIUM
    steps: List[str] = []
    estimated_duration: Optional[int] = None  # in seconds
    dependencies: List[str] = []  # task IDs this task depends on
    metadata: Dict[str, Any] = {}

    class Config:
        use_enum_values = True


class TaskResult(BaseModel):
    """Represents the result of a task execution."""

    task_id: str
    status: TaskStatus
    result: Optional[Any] = None
    error: Optional[str] = None
    execution_time: Optional[float] = None  # in seconds
    metadata: Dict[str, Any] = {}

    class Config:
        use_enum_values = True


class TaskExecution(BaseModel):
    """Represents a task execution context."""

    task_id: str
    plan: TaskPlan
    status: TaskStatus = TaskStatus.PENDING
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    current_step: int = 0
    context: Dict[str, Any] = {}

    class Config:
        use_enum_values = True


class AgentCapability(BaseModel):
    """Represents an agent's capability."""

    name: str
    description: str
    supported_task_types: List[TaskType] = []
    confidence_score: float = 0.0  # 0.0 to 1.0
    metadata: Dict[str, Any] = {}

    class Config:
        use_enum_values = True


class RoutingDecision(BaseModel):
    """Represents a routing decision for a task."""

    task_id: str
    target_agent: str
    confidence: float
    reasoning: str
    fallback_agents: List[str] = []
    metadata: Dict[str, Any] = {}


class WorkflowStep(BaseModel):
    """Represents a step in a workflow."""

    step_id: str
    description: str
    agent_id: Optional[str] = None
    task_type: TaskType
    dependencies: List[str] = []  # step IDs this step depends on
    parallel_execution: bool = False
    metadata: Dict[str, Any] = {}

    class Config:
        use_enum_values = True


class Workflow(BaseModel):
    """Represents a multi-step workflow."""

    workflow_id: str
    name: str
    description: str
    steps: List[WorkflowStep] = []
    metadata: Dict[str, Any] = {}
