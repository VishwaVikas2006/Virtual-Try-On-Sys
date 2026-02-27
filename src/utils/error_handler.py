"""
Error handling utilities
"""

import traceback
from typing import Optional, Callable
from functools import wraps
from .logger import logger


def handle_error(
    error: Exception,
    message: str = "An error occurred",
    raise_error: bool = False
) -> None:
    """
    Handle errors with logging and optional re-raising
    
    Args:
        error: The exception that occurred
        message: Custom error message
        raise_error: Whether to re-raise the exception
    """
    error_details = f"{message}: {str(error)}"
    logger.error(error_details)
    logger.debug(traceback.format_exc())
    
    if raise_error:
        raise error


def safe_execute(
    default_return=None,
    error_message: str = "Operation failed"
):
    """
    Decorator for safe function execution with error handling
    
    Args:
        default_return: Value to return if function fails
        error_message: Custom error message
    
    Returns:
        Decorated function
    """
    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                handle_error(e, f"{error_message} in {func.__name__}")
                return default_return
        return wrapper
    return decorator


class CameraError(Exception):
    """Exception raised for camera-related errors"""
    pass


class PoseDetectionError(Exception):
    """Exception raised for pose detection errors"""
    pass


class GarmentLoadError(Exception):
    """Exception raised for garment loading errors"""
    pass


class OverlayError(Exception):
    """Exception raised for overlay processing errors"""
    pass
