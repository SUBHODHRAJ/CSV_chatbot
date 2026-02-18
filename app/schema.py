from pydantic import BaseModel
from typing import Any, Dict, List

class AskRequest(BaseModel):
    question: str

class AskResponse(BaseModel):
    response: str
    metadata: List[Dict[str, Any]]
