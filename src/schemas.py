from typing import List, Optional
from pydantic import BaseModel, Field

class SourceReference(BaseModel):
    source_file: str = Field(
        description="The name or path of the policy used as a source."
    )
    page: Optional[int] = Field(
        default=None,
        description="The page number if available. Use null if not available."
    )
    excerpt: str = Field(
        description="A short excerpt from the source that supports the answer."
    )
    
class PolicyAnswer(BaseModel):
    answer_found: bool = Field(
        description="Whether the answer was clearly found in the provided policy context."
    )
    answer: str = Field(
        description="A complete but concise answer to the user's question."
    )
    sources: List[SourceReference] = Field(
        description="Sources that support the answer."
    )
    limitations: str | None = Field(
        default=None,
        description="Any ambiguity, missing information, or reason to contact HR/Payroll."
    )