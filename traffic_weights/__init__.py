"""Small application-event compiler and weight-identity monitor."""

from .compare import compare
from .core import Readout, Receiver, Schema, load_model, paired_event
from .text import text_features, text_record, text_schema

__all__ = [
    "compare",
    "Readout",
    "Receiver",
    "Schema",
    "load_model",
    "paired_event",
    "text_features",
    "text_schema",
    "text_record",
]
__version__ = "0.1.0"
