from pydantic import BaseModel
from typing import List


class FeatureRequestItem(BaseModel):
    """A single feature request returned by the list endpoint."""
    ticket_id: str
    title: str
    description: str
    language: str
    priority: str
