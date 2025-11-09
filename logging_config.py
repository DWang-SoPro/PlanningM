import logging
import os
from logging.handlers import RotatingFileHandler
from datetime import datetime
from config import LOG_LEVEL

# Global flag to track if logging has been initialized
_logging_initialized = False


def init_log():
    """Initialize logging configuration with rotation."""
    global _logging_initialized

    if _logging_initialized:
        return

    # Create logs directory if it doesn't exist
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.INFO))

    # Clear any existing handlers
    root_logger.handlers.clear()

    # Create formatter
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.INFO))
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # File handler with rotation
    log_file = os.path.join(log_dir, "routing_agent.log")
    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=10 * 1024 * 1024,  # 10MB
        backupCount=5,
    )
    file_handler.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.INFO))
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    _logging_initialized = True


def get_logger(name: str = "routing_agent") -> logging.Logger:
    """Get a logger instance with the specified name."""
    # Ensure logging is initialized
    if not _logging_initialized:
        init_log()

    return logging.getLogger(name)


def get_date_logger(name: str = "routing_agent") -> logging.Logger:
    """Get a logger instance with date-based naming (for backward compatibility)."""
    # Ensure logging is initialized
    if not _logging_initialized:
        init_log()

    # Create a date-based logger name
    date_str = datetime.now().strftime("%Y-%m-%d")
    logger_name = f"{name}_{date_str}"

    return logging.getLogger(logger_name)
