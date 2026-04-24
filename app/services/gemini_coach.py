"""Gemini-powered coaching service with robust local fallback."""

from __future__ import annotations

import json
import re
from typing import Any, Dict

from loguru import logger

from app.config import settings
from app.schemas.predict import BehavioralReport

try:
    from google import genai
except Exception:  # pragma: no cover - defensive for optional runtime deps
    genai = None


class GeminiCoach:
    """Generates plain-English spending advice from behavioral reports."""

    def __init__(self):
        self.api_key = settings.GEMINI_API_KEY.strip()
        configured_model = (settings.GEMINI_MODEL or "gemini-1.5-flash").strip()

        # Guardrail: if a costly Pro model is configured, force flash immediately.
        if configured_model.lower() in {"gemini-1.5-pro", "models/gemini-1.5-pro"}:
            logger.warning(
                "GEMINI_MODEL={} switched to gemini-1.5-flash for higher free-tier availability.",
                configured_model,
            )
            configured_model = "gemini-1.5-flash"

        self.model_name = configured_model
        self.runtime_model = self._resolve_runtime_model(configured_model)
        self.enabled = bool(self.api_key) and genai is not None
        self.client = None

        if self.enabled:
            try:
                self.client = genai.Client(api_key=self.api_key)
            except Exception as exc:
                self.enabled = False
                logger.warning(f"Gemini client initialization failed: {exc}")

        logger.info(
            "Gemini coach initialized: enabled={} configured_model={} runtime_model={} api_key={}",
            self.enabled,
            self.model_name,
            self.runtime_model,
            self._mask_api_key(self.api_key),
        )

    @staticmethod
    def _mask_api_key(api_key: str) -> str:
        key = (api_key or "").strip()
        if not key:
            return "(empty)"
        if len(key) <= 8:
            return f"{key[:2]}...{key[-2:]}"
        return f"{key[:4]}...{key[-4:]}"

    @staticmethod
    def _resolve_runtime_model(configured_model: str) -> str:
        model = (configured_model or "").strip()
        normalized = model.lower()

        # Keep requested 1.5-flash intent but route to currently available flash alias.
        if normalized in {"gemini-1.5-flash", "models/gemini-1.5-flash"}:
            return "models/gemini-flash-latest"

        return model

    @staticmethod
    def _extract_google_error_details(exc: Exception) -> Dict[str, Any]:
        raw = str(exc).strip()
        status_code = None
        status = None
        error_json = None

        # Expected format from google.genai ClientError:
        # "429 RESOURCE_EXHAUSTED. {...json...}"
        match = re.match(r"^(\d{3})\s+([A-Z_]+)\.\s*(\{.*\})$", raw, re.S)
        if match:
            status_code = int(match.group(1))
            status = match.group(2)
            json_block = match.group(3)
            try:
                error_json = json.loads(json_block)
            except Exception:
                error_json = {"raw": json_block}
            return {
                "status_code": status_code,
                "status": status,
                "error_json": error_json,
                "raw": raw,
            }

        match = re.match(r"^(\d{3})\s+([A-Z_]+)\.\s*(.*)$", raw, re.S)
        if match:
            status_code = int(match.group(1))
            status = match.group(2)

        return {
            "status_code": status_code,
            "status": status,
            "error_json": None,
            "raw": raw,
        }

    def _log_gemini_error(self, action: str, model: str, exc: Exception) -> None:
        details = self._extract_google_error_details(exc)
        status_code = details.get("status_code")
        status = details.get("status")
        error_json = details.get("error_json")

        if error_json is not None:
            logger.warning(
                "Gemini {} failed with model={} status_code={} status={} error_json={}",
                action,
                model,
                status_code,
                status,
                json.dumps(error_json, ensure_ascii=True),
            )
            return

        logger.warning(
            "Gemini {} failed with model={} status_code={} status={} raw_error={}",
            action,
            model,
            status_code,
            status,
            details.get("raw"),
        )

    def _generate_text_once(self, prompt: str, action: str) -> str | None:
        if not self.enabled or self.client is None:
            return None

        try:
            response = self.client.models.generate_content(
                model=self.runtime_model,
                contents=prompt,
            )
            text = (getattr(response, "text", "") or "").strip()
            if text:
                return text

            logger.warning(
                "Gemini {} returned empty text. model={}",
                action,
                self.runtime_model,
            )
            return None
        except Exception as exc:  # pragma: no cover - network/runtime dependent
            self._log_gemini_error(action, self.runtime_model, exc)
            return None

    @staticmethod
    def _tone(report: BehavioralReport, raw_ml_data: Dict[str, Any]) -> str:
        specialist = raw_ml_data.get("specialist", {})
        bias_probability = float(specialist.get("bias_probability", 0.0) or 0.0)
        discipline_improving = bool(specialist.get("discipline_improving", False))
        bias_detected = report.primary_bias != "balanced" or bias_probability >= 0.40

        # Tone A: The Guardian
        if report.risk_score > 0.50 and report.momentum > 0.0:
            return "guardian"

        # Tone C: The Cheerleader
        if discipline_improving:
            return "cheerleader"

        # Tone B: The Strategist
        if bias_detected and report.risk_score <= 0.50:
            return "strategist"

        return "coach"

    @staticmethod
    def _tone_label(tone: str) -> str:
        mapping = {
            "guardian": "The Guardian",
            "strategist": "The Strategist",
            "cheerleader": "The Cheerleader",
            "coach": "The Coach",
        }
        return mapping.get(tone, "The Coach")

    @staticmethod
    def _simple_bias_label(bias_key: str) -> str:
        key = (bias_key or "balanced").strip().lower()
        mapping = {
            "present_bias": "Right-Now Temptation",
            "mental_accounting": "The Bucket Trap",
            "anchoring_bias": "Price Anchor Pull",
            "loss_aversion": "Safety Fear",
            "confirmation_bias": "Comfort-Seek Loop",
            "balanced": "No behavioral triggers detected",
        }
        return mapping.get(key, key.replace("_", " "))

    @staticmethod
    def _simple_style_label(style_key: str) -> str:
        key = (style_key or "unknown").strip().lower()
        mapping = {
            "cautious_saver": "careful saver",
            "balanced_spender": "balanced spender",
            "impulsive_spender": "impulsive spender",
            "risk_averse": "low-risk spender",
            "risk_taker": "high-risk spender",
        }
        return mapping.get(key, key.replace("_", " "))

    @staticmethod
    def _health_meter_drop_points(report: BehavioralReport, raw_ml_data: Dict[str, Any]) -> int:
        specialist = raw_ml_data.get("specialist", {})
        discipline_delta = float(specialist.get("discipline_delta", 0.0) or 0.0)
        if discipline_delta < 0:
            return int(min(12, max(5, round(abs(discipline_delta) * 100))))
        return int(min(10, max(4, round(max(report.risk_score, 0.1) * 10))))

    @staticmethod
    def _fallback_message(report: BehavioralReport, tone: str) -> str:
        simple_pattern = GeminiCoach._simple_bias_label(report.primary_bias)
        simple_style = GeminiCoach._simple_style_label(report.persona)
        persona_title = simple_style.title()

        if report.risk_score <= 0.50:
            return "Your spending is currently aligned with your goals. No behavioral triggers detected."

        history = {}
        drop_points = GeminiCoach._health_meter_drop_points(report, {"history": history, "specialist": {}})

        if tone == "guardian":
            return (
                f"Hey, as a {persona_title}, your '{simple_pattern}' signal is flaring up. "
                f"Your Health Meter can drop about {drop_points} points if you continue this purchase now. "
                "Pause for 10 minutes, then accept the 24-hour challenge before buying."
            )

        if tone == "strategist":
            return (
                f"Hey, as a {persona_title}, your '{simple_pattern}' trigger is active. "
                f"If you wait, you protect your Health Meter from a possible {drop_points}-point dip. "
                "Challenge: accept the 24-hour wait and review this in the morning."
            )

        if tone == "cheerleader":
            return (
                f"Great progress. As a {persona_title}, your discipline trend is improving. "
                "Keep this streak alive: hold one clear cap for optional spending and delay impulse buys until tomorrow."
            )

        return (
            f"As a {persona_title}, your current trigger is '{simple_pattern}'. "
            f"Risk is elevated at {report.risk_score:.2f}, so slow down and protect your Health Meter. "
            "Take the 24-hour challenge before making this purchase."
        )

    def build_prompt(self, report: BehavioralReport, raw_ml_data: Dict[str, Any]) -> str:
        tone = self._tone(report, raw_ml_data)
        specialist = raw_ml_data.get("specialist", {})
        history = raw_ml_data.get("history", {})
        simple_pattern = self._simple_bias_label(report.primary_bias)
        simple_style = self._simple_style_label(report.persona)
        persona_title = simple_style.title()
        tone_label = self._tone_label(tone)
        drop_points = self._health_meter_drop_points(report, raw_ml_data)
        similar_count = int(history.get("similar_purchases_24h", 0) or 0)

        prompt = f"""
You are PsyFi, a behavioral finance coach.

    Write one contextual intervention message (80-140 words).
Rules:
- Use this voice tone: {tone_label}.
    - Use very simple English for general users.
    - Persona-aware coaching is required. Explicitly reference this persona: {persona_title}.
    - Use this human trigger label exactly as written when relevant: {simple_pattern}.
    - Do not use jargon like anomaly, momentum, main pattern, no strong risky pattern.
    - If risk score <= 0.50, include this exact sentence once: "Your spending is currently aligned with your goals. No behavioral triggers detected."
    - If risk score > 0.50, include a cognitive-friction intervention with this exact challenge text: "Accept 24-Hour Challenge".
    - If risk score > 0.50, mention Health Meter impact using this estimate: {drop_points} points.
    - Mention recent repetition if similar purchases > 0.
    - Keep tone supportive, direct, and behavior-focused.

Context:
- Risk score: {report.risk_score:.4f}
- Momentum: {report.momentum:.4f}
    - Persona: {persona_title}
    - Trigger label: {simple_pattern}
    - Similar purchases in last 24h: {similar_count}
    - Estimated Health Meter drop if user proceeds now: {drop_points}
- Overspending probability: {specialist.get('overspending_probability')}
- Discipline score norm: {specialist.get('discipline_score_norm')}
- Discipline improving: {specialist.get('discipline_improving')}
""".strip()
        return prompt

    def generate_nudge(self, report: BehavioralReport, raw_ml_data: Dict[str, Any]) -> Dict[str, Any]:
        tone = self._tone(report, raw_ml_data)
        prompt = self.build_prompt(report, raw_ml_data)
        friction_required = bool(report.risk_score > 0.50)
        friction_cta = "Accept 24-Hour Challenge" if friction_required else None

        if not self.enabled:
            return {
                "tone": tone,
                "nudge": self._fallback_message(report, tone),
                "friction_required": friction_required,
                "friction_cta": friction_cta,
                "used_fallback": True,
            }

        text = self._generate_text_once(prompt, "nudge generation")
        if text:
            return {
                "tone": tone,
                "nudge": text,
                "friction_required": friction_required,
                "friction_cta": friction_cta,
                "used_fallback": False,
            }

        return {
            "tone": tone,
            "nudge": self._fallback_message(report, tone),
            "friction_required": friction_required,
            "friction_cta": friction_cta,
            "used_fallback": True,
        }

    def build_insight_prompt(
        self,
        report: BehavioralReport,
        raw_ml_data: Dict[str, Any],
        transaction_context: Dict[str, Any],
    ) -> str:
        specialist = raw_ml_data.get("specialist", {})
        history = raw_ml_data.get("history", {})
        simple_pattern = self._simple_bias_label(report.primary_bias)
        simple_style = self._simple_style_label(report.persona)

        overspend_pct = int(round(float(specialist.get("overspending_probability", 0.0) or 0.0) * 100))
        merchant = transaction_context.get("merchant") or "this merchant"
        category = transaction_context.get("category") or "this category"
        hour = transaction_context.get("hour", "unknown")
        similar_count = int(history.get("similar_purchases_24h", 0) or 0)

        return f"""
You are PsyFi, a behavioral finance coach.

Write a short psychological insight (2-3 sentences) in plain English.

Rules:
- Start with this structure: "You are {overspend_pct}% likely to overspend ... because ..."
- Explain WHY this might happen using the user's pattern and context.
- Mention the biggest psychological hurdle in plain words.
- Keep it simple and practical. No bullet points.

Context:
- Risk score: {report.risk_score:.4f}
- Main pattern (plain): {simple_pattern}
- Spending style (plain): {simple_style}
- Merchant: {merchant}
- Category: {category}
- Hour: {hour}
- Similar purchases in last 24h: {similar_count}
""".strip()

    def generate_psychological_insight(
        self,
        report: BehavioralReport,
        raw_ml_data: Dict[str, Any],
        transaction_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        specialist = raw_ml_data.get("specialist", {})
        overspend_pct = int(round(float(specialist.get("overspending_probability", 0.0) or 0.0) * 100))
        simple_pattern = self._simple_bias_label(report.primary_bias)
        simple_style = self._simple_style_label(report.persona)
        merchant = transaction_context.get("merchant") or "this merchant"

        fallback = (
            f"You are {overspend_pct}% likely to overspend this week because purchases like this at {merchant} "
            f"often happen when your main pattern ({simple_pattern}) is active. "
            f"Your biggest hurdle right now is this pattern repeating inside your {simple_style} spending style."
        )

        if not self.enabled:
            return {"insight": fallback, "used_fallback": True}

        prompt = self.build_insight_prompt(report, raw_ml_data, transaction_context)
        text = self._generate_text_once(prompt, "insight generation")
        if text:
            return {"insight": text, "used_fallback": False}

        return {"insight": fallback, "used_fallback": True}

    @staticmethod
    def _fallback_general_nudge(summary: Dict[str, Any]) -> str:
        dominant_bias = GeminiCoach._simple_bias_label(str(summary.get("dominant_bias", "balanced")))
        risk_trend = str(summary.get("risk_trend", "stable"))
        avg_risk = float(summary.get("average_risk_last10", 0.0) or 0.0)
        top_categories = summary.get("top_categories", []) or []
        top_category = str(top_categories[0]).replace("_", " ") if top_categories else "your top category"

        if risk_trend == "improving":
            return (
                f"You are improving. Keep this rhythm, especially in {top_category}. "
                f"Your main pattern is {dominant_bias}. "
                "For the next week, do two things: pause before non-essential purchases, and review one daily spending cap each evening."
            )

        if avg_risk >= 0.70:
            return (
                f"Your risk score is high ({avg_risk:.2f}) and your summary shows repeated {dominant_bias} patterns. "
                f"In {top_category}, use this rule: wait 10 minutes, then check if it is a need or a want. "
                "Keep only one optional purchase per day until risk comes down."
            )

        return (
            "You are in a stable range. Keep checking each transaction and keep category spending caps to stay on track."
        )

    def build_general_prompt(self, summary: Dict[str, Any]) -> str:
        prompt = f"""
You are PsyFi, a behavioral finance coach.

Generate one concise weekly spending advice message (90-140 words) using only user summary metrics.

Rules:
- Must include one clear weekly strategy and two concrete actions.
- Use simple English for the general public.
- Avoid technical words like bias, persona, spiral, anomaly, or momentum.
- If a technical term is unavoidable, explain it in plain words.
- Must reference main pattern: {self._simple_bias_label(str(summary.get('dominant_bias', 'balanced')))}.
- Must adapt to risk trend: {summary.get('risk_trend')} and average risk {summary.get('average_risk_last10')}.
- Include these bold metric labels exactly once: **Risk direction:** and **Main pattern:**.
- Tone: practical and supportive, not generic.

User summary:
{summary}
""".strip()
        return prompt

    def generate_general_nudge(self, summary: Dict[str, Any]) -> Dict[str, Any]:
        prompt = self.build_general_prompt(summary)

        if not self.enabled:
            return {
                "nudge": self._fallback_general_nudge(summary),
                "used_fallback": True,
            }

        text = self._generate_text_once(prompt, "general nudge generation")
        if text:
            return {
                "nudge": text,
                "used_fallback": False,
            }

        return {
            "nudge": self._fallback_general_nudge(summary),
            "used_fallback": True,
        }
