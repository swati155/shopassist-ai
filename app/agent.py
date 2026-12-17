"""Core ShopAssist AI agent with bounded 3-step ReAct loop, caching, and grounding."""

import json
import os
import re
from typing import Any, Optional

from app.memory import SessionStore
from app.schemas import ChatResponse, ToolTrace
from app.tools import StoreToolkit

MAX_STEPS = 3


class ShopAssistAgent:
    """Lightweight e-commerce agent with deterministic fallback and optional LLM mode."""

    def __init__(
        self,
        toolkit: Optional[StoreToolkit] = None,
        memory: Optional[SessionStore] = None,
    ) -> None:
        self.toolkit = toolkit or StoreToolkit()
        self.memory = memory or SessionStore(
            os.getenv("SHOPASSIST_DB_PATH", "shopassist_sessions.db")
        )

    def handle_message(self, session_id: str, message: str) -> ChatResponse:
        history, state = self.memory.get_session(session_id)
        traces: list[ToolTrace] = []
        grounded_ids: list[str] = []
        handoff_required = False

        plan = self._plan_action(message, state)
        steps = 0
        final_reply = ""

        for action in plan[:MAX_STEPS]:
            steps += 1
            tool_name = action["tool"]
            args = action["args"]
            cache_key = f"{tool_name}:{json.dumps(args, sort_keys=True)}"

            cached_res = self.memory.get_cached_tool_result(state, cache_key)
            if cached_res is not None:
                result = cached_res
                was_cached = True
            else:
                result = self.toolkit.execute(tool_name, args)
                was_cached = False
                if result.get("status") in {"ok", "out_of_stock", "no_matches_found"}:
                    self.memory.set_cached_tool_result(state, cache_key, result)

            traces.append(
                ToolTrace(
                    step=steps,
                    tool_name=tool_name,
                    arguments=args,
                    cached=was_cached,
                    status=str(result.get("status", "unknown")),
                )
            )

            # Update structured session state (checkpointing compact fields only)
            self._update_state(state, tool_name, args, result)
            final_reply, handoff_required, grounded_ids = self._synthesize_grounded_reply(
                tool_name, result, state
            )

            # Stop early once we have a decisive result
            if result.get("status") in {"ok", "out_of_stock", "no_matches_found", "not_found", "verification_failed"}:
                break

        if not traces:
            final_reply = (
                "I can help you search our product catalog, check size/stock availability, "
                "track an order (e.g., ORD-5001), or answer shipping and return questions."
            )

        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": final_reply})
        self.memory.save_session(session_id, history, state)

        return ChatResponse(
            session_id=session_id,
            reply=final_reply,
            steps_used=steps,
            tool_traces=traces,
            handoff_required=handoff_required,
            grounded_product_ids=grounded_ids,
        )

    def _plan_action(self, message: str, state: dict[str, Any]) -> list[dict[str, Any]]:
        """Routes user intent into structured tool calls using message + session state."""
        text = message.lower().strip()

        # 1. Order tracking intent
        order_match = re.search(r"\bord[-_\s]?\d{3,6}\b", text, re.IGNORECASE)
        if order_match or any(k in text for k in ["track order", "order status", "where is my order", "my order"]):
            raw_id = order_match.group(0).upper().replace(" ", "-").replace("_", "-") if order_match else ""
            if raw_id and not raw_id.startswith("ORD-"):
                raw_id = "ORD-" + re.sub(r"[^0-9]", "", raw_id)
            order_id = raw_id or state.get("verified_order_id") or "ORD-UNKNOWN"
            email_match = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", message)
            args: dict[str, Any] = {"order_id": order_id}
            if email_match:
                args["email"] = email_match.group(0)
            return [{"tool": "lookup_order", "args": args}]

        # 2. Store policy / FAQ intent
        policy_map = {
            "cash on delivery": "payment",
            "cod": "payment",
            "payment": "payment",
            "return": "returns",
            "exchange": "returns",
            "refund": "refund",
            "ship": "shipping",
            "delivery": "shipping",
            "warranty": "warranty",
        }
        for kw, topic in policy_map.items():
            if kw in text and not any(p in text for p in ["hoodie", "tee", "shirt", "serum", "ring", "bottle", "yoga", "mat", "jacket"]):
                return [{"tool": "get_store_policy", "args": {"topic": topic}}]

        # 3. Follow-up inventory check (e.g., "do you have the second one in medium?", "check stock for PROD-102")
        prod_id_match = re.search(r"\bprod-\d{3}\b", text, re.IGNORECASE)
        size_match = re.search(r"\b(small|medium|med|large|xl|extra large|\bs\b|\bm\b|\bl\b)\b", text, re.IGNORECASE)
        ordinal_map = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2}
        chosen_idx = next((idx for word, idx in ordinal_map.items() if word in text), None)

        if prod_id_match or (
            any(k in text for k in ["in stock", "stock", "available", "size", "do you have"])
            and (chosen_idx is not None or state.get("recent_products"))
        ):
            target_id = prod_id_match.group(0).upper() if prod_id_match else None
            if not target_id:
                recent = state.get("recent_products", [])
                if chosen_idx is not None and chosen_idx < len(recent):
                    target_id = recent[chosen_idx]["id"]
                elif recent and any(k in text for k in ["that one", "it", "this", "size", "medium", "large", "small", "xl"]):
                    target_id = recent[0]["id"]
            if target_id:
                args = {"product_id": target_id}
                if size_match:
                    args["size"] = size_match.group(1)
                return [{"tool": "check_inventory", "args": args}]

        # 4. Product catalog search (with price/category extraction)
        max_price = None
        price_match = re.search(r"(?:under|below|less than|max|<=?)\s*(?:rs\.?|inr|₹)?\s*(\d[\d,]*)", text)
        if price_match:
            max_price = float(price_match.group(1).replace(",", ""))

        category = None
        for cat in ["apparel", "wellness", "jewelry", "accessories"]:
            if cat in text:
                category = cat
                break

        # Clean filler words so catalog search focuses on product terms
        stop_words = {
            "show", "me", "find", "search", "looking", "for", "a", "an", "the",
            "under", "below", "less", "than", "rs", "inr", "please", "any",
            "do", "you", "have", "in", "your", "store", "want", "buy", "sell", "need",
            "some", "good", "best", "cheap", "budget", "products", "items",
        }
        cleaned_tokens = [
            re.sub(r"[^a-z0-9]", "", w)
            for w in text.split()
            if re.sub(r"[^a-z0-9]", "", w) not in stop_words and not re.fullmatch(r"\d+", w.replace(",", ""))
        ]
        query = " ".join(t for t in cleaned_tokens if t)

        if query or category or max_price is not None:
            args = {"query": query}
            if category:
                args["category"] = category
            if max_price is not None:
                args["max_price"] = max_price
            return [{"tool": "search_catalog", "args": args}]

        return []

    @staticmethod
    def _update_state(
        state: dict[str, Any],
        tool_name: str,
        args: dict[str, Any],
        result: dict[str, Any],
    ) -> None:
        if tool_name == "search_catalog":
            if state.get("last_topic") != "catalog":
                state["active_filters"] = {}
            state["last_topic"] = "catalog"
            state["active_filters"] = {k: v for k, v in args.items() if v is not None}
            if result.get("status") == "ok":
                state["recent_products"] = [
                    {"id": p["id"], "title": p["title"], "price_inr": p["price_inr"]}
                    for p in result["products"]
                ]
        elif tool_name == "lookup_order":
            state["last_topic"] = "order"
            if result.get("status") == "ok":
                state["verified_order_id"] = result["order"]["order_id"]
        elif tool_name == "get_store_policy":
            state["last_topic"] = "policy"

    @staticmethod
    def _synthesize_grounded_reply(
        tool_name: str,
        result: dict[str, Any],
        state: dict[str, Any],
    ) -> tuple[str, bool, list[str]]:
        """Builds strictly grounded replies from verified tool payloads only."""
        del state
        status = result.get("status")

        if tool_name == "search_catalog":
            if status == "ok":
                products = result["products"]
                lines = ["Here are the matching products from our catalog:"]
                ids = []
                for idx, p in enumerate(products, start=1):
                    stock_label = (
                        f"In stock ({', '.join(p['available_sizes'])})"
                        if p["in_stock"]
                        else "Currently out of stock"
                    )
                    lines.append(
                        f"{idx}. {p['title']} [{p['id']}] - INR {p['price_inr']} ({stock_label})"
                    )
                    ids.append(p["id"])
                return "\n".join(lines), False, ids
            return (
                "I couldn't find any matching products in our current catalog for that request. "
                "Would you like me to connect you with our support team or try a different filter?",
                True,
                [],
            )

        if tool_name == "check_inventory":
            if status == "ok":
                pid = result["product_id"]
                if "size" in result:
                    return (
                        f"{result['title']} [{pid}] (INR {result['price_inr']}) is in stock "
                        f"in size {result['size']} ({result['quantity']} unit(s) available).",
                        False,
                        [pid],
                    )
                sizes = ", ".join(result["available_sizes"])
                return (
                    f"{result['title']} [{pid}] (INR {result['price_inr']}) is currently available "
                    f"in sizes: {sizes}.",
                    False,
                    [pid],
                )
            if status == "out_of_stock":
                pid = result["product_id"]
                alt_sizes = result.get("available_sizes", [])
                alt_note = (
                    f" Available sizes for this item are: {', '.join(alt_sizes)}."
                    if alt_sizes
                    else " All sizes are currently sold out."
                )
                return (
                    f"{result['title']} [{pid}] is currently out of stock for that selection."
                    f"{alt_note} I can connect you with our support team to notify you when it restocks.",
                    True,
                    [pid],
                )
            return (
                "I couldn't find that product ID in our store catalog. "
                "Please double-check the product name or let me connect you to human support.",
                True,
                [],
            )

        if tool_name == "lookup_order":
            if status == "ok":
                o = result["order"]
                return (
                    f"Order {o['order_id']} ({o['item_summary']}) is currently '{o['status']}'. "
                    f"Estimated delivery: {o['eta']}.",
                    False,
                    [],
                )
            return (
                f"{result.get('error', 'Order lookup failed.')} "
                "Please check your order ID and email, or I can hand this off to a support agent.",
                True,
                [],
            )

        if tool_name == "get_store_policy":
            return f"Store policy ({result['topic']}): {result['policy']}", False, []

        return (
            "I ran into an issue completing that request. Let me connect you with human support.",
            True,
            [],
        )
