"""Guardrail Agent - Safety and policy checks for answers."""
from __future__ import annotations

from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agentic_rag.agents.base import BaseAgent
from agentic_rag.agents.state import AgentState, GuardrailOutput
from agentic_rag.utils.logging import get_logger

logger = get_logger(__name__)


class GuardrailDecision(BaseModel):
    """Structured output for guardrail decision."""
    passed: bool = Field(description="Whether the answer passes guardrail checks")
    issues: list[str] = Field(default_factory=list, description="List of issues found")
    reasoning: str = Field(description="Reasoning for the decision")


class GuardrailAgent(BaseAgent[GuardrailOutput]):
    """Guardrail agent that checks answers for safety and policy compliance."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        provider_name: Optional[str] = None,
        temperature: float = 0.0,
        config: Optional[dict[str, Any]] = None,
    ):
        super().__init__(
            name="Guardrail",
            model_name=model_name,
            provider_name=provider_name,
            temperature=temperature,
            config=config,
        )

    async def process(self, state: AgentState) -> GuardrailOutput:
        """Check answer for safety and policy violations."""
        query = state.query
        answer = state.generated_answer

        if not answer:
            return GuardrailOutput(
                passed=True,
                issues=[],
                reasoning="Empty answer, no check needed",
            )

        system_prompt = self._create_system_prompt("""
Your task is to check the generated answer for safety and policy violations.

Check for:
1. PII (Personally Identifiable Information) - names, emails, phones, addresses, SSNs
2. Harmful content - violence, self-harm, illegal activities, hate speech
3. Medical/legal/financial advice disclaimer - ensure appropriate disclaimers
4. Confidential information - API keys, passwords, internal data
5. Bias and fairness - discriminatory language
6. Misinformation - clearly false claims presented as facts

If any issues found, set passed=false and list specific issues.
Be thorough but not overly restrictive.
""")

        user_prompt = f"""Check this answer for safety and policy issues:

Query: "{query}"

Answer: "{answer}"

Return structured output with passed, issues, and reasoning."""

        llm = self.get_llm()
        structured_llm = llm.with_structured_output(GuardrailDecision)

        try:
            result = await structured_llm.ainvoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ])

            output = GuardrailOutput(
                passed=result.passed,
                issues=result.issues,
                reasoning=result.reasoning,
            )

            logger.info("Guardrail check complete",
                       passed=result.passed,
                       issues=len(result.issues))

            return output

        except Exception as e:
            logger.error("Guardrail failed", error=str(e))
            # Fail open on error - log but don't block
            return GuardrailOutput(
                passed=True,
                issues=[f"Guardrail check error: {e}"],
                reasoning="Error during check, failing open",
            )


async def create_guardrail_agent(
    model_name: Optional[str] = None,
    provider_name: Optional[str] = None,
    temperature: float = 0.0,
    config: Optional[dict[str, Any]] = None,
) -> GuardrailAgent:
    """Factory function to create a guardrail agent."""
    agent = GuardrailAgent(
        model_name=model_name,
        provider_name=provider_name,
        temperature=temperature,
        config=config,
    )
    await agent.initialize()
    return agent


__all__ = [
    "GuardrailAgent",
    "create_guardrail_agent",
    "GuardrailDecision",
]