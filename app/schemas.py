"""Pydantic schemas for strict tool input validation and API contracts."""

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class SearchCatalogInput(BaseModel):
    query: str = Field(default="", description="Search keywords for product lookup")
    category: Optional[str] = Field(default=None, description="Product category filter")
    max_price: Optional[float] = Field(default=None, gt=0, description="Maximum price in INR")
    tag: Optional[str] = Field(default=None, description="Optional product tag")

    @field_validator("query", "category", "tag", mode="before")
    @classmethod
    def strip_text(cls, value: Optional[str]) -> Optional[str]:
        if isinstance(value, str):
            return value.strip()
        return value


class CheckInventoryInput(BaseModel):
    product_id: str = Field(..., min_length=2, description="Shopify product ID (e.g., PROD-101)")
    size: Optional[str] = Field(default=None, description="Variant size (S, M, L, XL, or standard)")

    @field_validator("size", mode="before")
    @classmethod
    def normalize_size(cls, value: Optional[str]) -> Optional[str]:
        if not value:
            return None
        mapping = {
            "small": "S",
            "s": "S",
            "medium": "M",
            "med": "M",
            "m": "M",
            "large": "L",
            "l": "L",
            "xl": "XL",
            "extra large": "XL",
        }
        cleaned = value.strip().lower()
        return mapping.get(cleaned, value.strip().upper())


class LookupOrderInput(BaseModel):
    order_id: str = Field(..., min_length=4, description="Order ID (e.g., ORD-5001)")
    email: Optional[str] = Field(default=None, description="Customer email for verification")

    @field_validator("order_id")
    @classmethod
    def normalize_order_id(cls, value: str) -> str:
        return value.strip().upper()


class GetStorePolicyInput(BaseModel):
    topic: Literal["shipping", "returns", "refund", "warranty", "payment", "general"] = Field(
        default="general",
        description="Policy topic to retrieve",
    )


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, description="Unique session identifier")
    message: str = Field(..., min_length=1, description="Customer message")


class ToolTrace(BaseModel):
    step: int
    tool_name: str
    arguments: dict[str, Any]
    cached: bool = False
    status: str


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    steps_used: int
    tool_traces: list[ToolTrace]
    handoff_required: bool = False
    grounded_product_ids: list[str] = Field(default_factory=list)
