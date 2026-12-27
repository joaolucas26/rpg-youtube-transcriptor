import threading
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from agentic.config import estimate_cost_usd


class AgentCostCallbackHandler(BaseCallbackHandler):
    """Callback do LangChain que intercepta on_llm_end e contabiliza tokens por agente."""

    def __init__(self, tracker: "SessionCostTracker", agent_name: str, model_name: str) -> None:
        super().__init__()
        self._tracker = tracker
        self._agent_name = agent_name
        self._model_name = model_name

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        input_tokens = 0
        output_tokens = 0
        thinking_tokens = 0

        for gen_list in response.generations:
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                usage = getattr(msg, "usage_metadata", None) if msg is not None else None
                if isinstance(usage, dict):
                    input_tokens += int(usage.get("input_tokens") or 0)
                    output_tokens += int(usage.get("output_tokens") or 0)
                    out_details = usage.get("output_token_details") or {}
                    if isinstance(out_details, dict):
                        thinking_tokens += int(out_details.get("reasoning") or 0)

        if input_tokens == 0 and output_tokens == 0 and isinstance(response.llm_output, dict):
            token_usage = response.llm_output.get("token_usage") or response.llm_output.get("usage_metadata") or {}
            if isinstance(token_usage, dict):
                input_tokens = int(
                    token_usage.get("input_tokens")
                    or token_usage.get("prompt_token_count")
                    or 0
                )
                output_tokens = int(
                    token_usage.get("output_tokens")
                    or token_usage.get("candidates_token_count")
                    or 0
                )

        self._tracker.record(
            agent_name=self._agent_name,
            model_name=self._model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            thinking_tokens=thinking_tokens,
        )


class SessionCostTracker:
    """Acumulador thread-safe de tokens e custos estimados por agente durante uma sessao."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._agents: dict[str, dict[str, Any]] = {}

    def reset(self) -> None:
        with self._lock:
            self._agents = {}

    def has_records(self) -> bool:
        with self._lock:
            return bool(self._agents)

    def make_callback(self, agent_name: str, model_name: str) -> AgentCostCallbackHandler:
        return AgentCostCallbackHandler(self, agent_name=agent_name, model_name=model_name)

    def record(
        self,
        agent_name: str,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
        thinking_tokens: int = 0,
    ) -> None:
        call_cost = estimate_cost_usd(model_name, input_tokens, output_tokens)
        with self._lock:
            bucket = self._agents.setdefault(
                agent_name,
                {
                    "model": model_name,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "thinking_tokens": 0,
                    "total_tokens": 0,
                    "cost_usd": 0.0,
                },
            )
            bucket["model"] = model_name
            bucket["calls"] += 1
            bucket["input_tokens"] += input_tokens
            bucket["output_tokens"] += output_tokens
            bucket["thinking_tokens"] += thinking_tokens
            bucket["total_tokens"] += input_tokens + output_tokens
            bucket["cost_usd"] += call_cost

    def get_report(self, session_id: str = "") -> dict[str, Any]:
        with self._lock:
            by_agent: dict[str, dict[str, Any]] = {}
            total_calls = 0
            total_input = 0
            total_output = 0
            total_thinking = 0
            total_cost = 0.0

            for name, data in self._agents.items():
                by_agent[name] = {
                    **data,
                    "cost_usd": round(data["cost_usd"], 6),
                }
                total_calls += data["calls"]
                total_input += data["input_tokens"]
                total_output += data["output_tokens"]
                total_thinking += data["thinking_tokens"]
                total_cost += data["cost_usd"]

            return {
                "session_id": session_id,
                "by_agent": by_agent,
                "totals": {
                    "calls": total_calls,
                    "input_tokens": total_input,
                    "output_tokens": total_output,
                    "thinking_tokens": total_thinking,
                    "total_tokens": total_input + total_output,
                    "cost_usd": round(total_cost, 6),
                },
            }

    def format_markdown(self, session_id: str = "") -> str:
        report = self.get_report(session_id=session_id)
        title = f"# Relatorio de Tokens e Custos — {session_id}" if session_id else "# Relatorio de Tokens e Custos"
        lines = [
            title,
            "",
            "| Agente | Modelo | Chamadas | Input Tokens | Output Tokens | Thinking Tokens | Custo Estimado (USD) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for agent_name, data in report["by_agent"].items():
            lines.append(
                f"| {agent_name} | `{data['model']}` | {data['calls']} | "
                f"{data['input_tokens']:,} | {data['output_tokens']:,} | "
                f"{data['thinking_tokens']:,} | ${data['cost_usd']:.6f} |"
            )

        totals = report["totals"]
        lines.append(
            f"| **TOTAL** | — | **{totals['calls']}** | "
            f"**{totals['input_tokens']:,}** | **{totals['output_tokens']:,}** | "
            f"**{totals['thinking_tokens']:,}** | **${totals['cost_usd']:.6f}** |"
        )
        return "\n".join(lines) + "\n"


cost_tracker = SessionCostTracker()
