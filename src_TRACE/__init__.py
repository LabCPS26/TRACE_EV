"""TRACE: EV charging-slot allocation minimizing time until charging starts."""
from .model import Allocation, Scenario
from .trace import trace

__all__ = ['Allocation', 'Scenario', 'trace']
