"""E-commerce tool functions with Pydantic validation and Shopify-ready structure."""

import json
from pathlib import Path
from typing import Any
from pydantic import ValidationError

from app.schemas import (
    CheckInventoryInput,
    GetStorePolicyInput,
    LookupOrderInput,
    SearchCatalogInput,
)

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "store_data.json"


class StoreToolkit:
    """Wraps store catalog, inventory, order lookup, and policy retrieval tools."""

    def __init__(self, data_path: Path = DATA_PATH) -> None:
        with open(data_path, "r", encoding="utf-8") as f:
            self._data = json.load(f)

    @property
    def products_by_id(self) -> dict[str, dict[str, Any]]:
        return {p["id"]: p for p in self._data["products"]}

    def execute(self, tool_name: str, raw_args: dict[str, Any]) -> dict[str, Any]:
        dispatch = {
            "search_catalog": (SearchCatalogInput, self.search_catalog),
            "check_inventory": (CheckInventoryInput, self.check_inventory),
            "lookup_order": (LookupOrderInput, self.lookup_order),
            "get_store_policy": (GetStorePolicyInput, self.get_store_policy),
        }
        if tool_name not in dispatch:
            return {"status": "error", "error": f"Unknown tool: {tool_name}"}

        schema_cls, fn = dispatch[tool_name]
        try:
            validated = schema_cls(**raw_args)
        except ValidationError as exc:
            first_err = exc.errors()[0]
            field = ".".join(str(x) for x in first_err.get("loc", []))
            return {
                "status": "validation_error",
                "error": f"Invalid argument '{field}': {first_err.get('msg')}",
            }
        return fn(validated)

    def search_catalog(self, params: SearchCatalogInput) -> dict[str, Any]:
        matches = []
        query_tokens = [t for t in params.query.lower().split() if len(t) > 1]
        for product in self._data["products"]:
            if params.category and product["category"].lower() != params.category.lower():
                continue
            if params.max_price is not None and product["price_inr"] > params.max_price:
                continue
            if params.tag and params.tag.lower() not in [t.lower() for t in product["tags"]]:
                continue
            if query_tokens:
                searchable = " ".join(
                    [
                        product["title"],
                        product["category"],
                        " ".join(product["tags"]),
                    ]
                ).lower()
                if not any(self._fuzzy_token_match(tok, searchable) for tok in query_tokens):
                    continue
            matches.append(
                {
                    "id": product["id"],
                    "title": product["title"],
                    "category": product["category"],
                    "price_inr": product["price_inr"],
                    "in_stock": any(qty > 0 for qty in product["inventory"].values()),
                    "available_sizes": [s for s, qty in product["inventory"].items() if qty > 0],
                }
            )

        if not matches:
            return {"status": "no_matches_found", "products": []}
        return {"status": "ok", "products": matches[:5]}

    def check_inventory(self, params: CheckInventoryInput) -> dict[str, Any]:
        product = self.products_by_id.get(params.product_id.upper())
        if not product:
            return {
                "status": "not_found",
                "error": f"Product {params.product_id} does not exist in the catalog.",
            }
        inventory = product["inventory"]
        if params.size:
            qty = inventory.get(params.size, 0)
            return {
                "status": "ok" if qty > 0 else "out_of_stock",
                "product_id": product["id"],
                "title": product["title"],
                "price_inr": product["price_inr"],
                "size": params.size,
                "quantity": qty,
                "available_sizes": [s for s, q in inventory.items() if q > 0],
            }
        available = {s: q for s, q in inventory.items() if q > 0}
        return {
            "status": "ok" if available else "out_of_stock",
            "product_id": product["id"],
            "title": product["title"],
            "price_inr": product["price_inr"],
            "inventory": inventory,
            "available_sizes": list(available.keys()),
        }

    def lookup_order(self, params: LookupOrderInput) -> dict[str, Any]:
        order = self._data["orders"].get(params.order_id)
        if not order:
            return {
                "status": "not_found",
                "order_id": params.order_id,
                "error": f"Order {params.order_id} was not found.",
            }
        if params.email and params.email.lower() != order["email"].lower():
            return {
                "status": "verification_failed",
                "order_id": params.order_id,
                "error": "Email does not match our records for this order.",
            }
        return {"status": "ok", "order": order}

    def get_store_policy(self, params: GetStorePolicyInput) -> dict[str, Any]:
        policies = self._data["policies"]
        key = "returns" if params.topic == "refund" else params.topic
        text = policies.get(key, policies["general"])
        return {"status": "ok", "topic": key, "policy": text}

    @staticmethod
    def _fuzzy_token_match(token: str, haystack: str) -> bool:
        """Handles minor spelling typos on product queries without false positives."""
        from difflib import SequenceMatcher
        words = [w.strip(",.-") for w in haystack.split()]
        if token in words or (len(token) >= 4 and token in haystack):
            return True
        if len(token) < 5:
            return False
        for word in words:
            if len(word) < 4:
                continue
            if SequenceMatcher(None, token, word).ratio() >= 0.72:
                return True
        return False
