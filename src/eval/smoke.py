"""Deterministic offline services for the bundled DeepResearch-9K L3 case."""

import json

from src.schemas import AgentAction, PromotionAgentAction, StepLLMResult

SAMPLE_ID = "deepresearch-9k-104"

_PAGES = {
    "https://www.dc.com/movies/the-dark-knight-2008": (
        "The Dark Knight stars Heath Ledger as the Joker. Christopher Nolan directs the action "
        "film set in Gotham City. Warner Bros. released the film in 2008. Christian Bale plays Batman."
    ),
    "https://m.koreanfilm.or.kr/eng/films/index/filmsView.jsp?movieCd=20010017": (
        "Musa: The Warrior is a 2001 South Korean historical epic directed by Kim Sung-soo. "
        "Zhang Ziyi plays Princess Bu-yong in the story of Goryeo envoys in Ming China."
    ),
    "https://www.sonypictures.com/movies/crouchingtigerhiddendragon": (
        "Ang Lee directs Crouching Tiger, Hidden Dragon, a wuxia film starring Zhang Ziyi, "
        "Chow Yun-fat, and Michelle Yeoh."
    ),
    "https://www.focusfeatures.com/brokeback_mountain": (
        "Ang Lee directed Brokeback Mountain, a love story about Wyoming ranch workers starring "
        "Heath Ledger and Jake Gyllenhaal."
    ),
    "https://www.bfi.org.uk/film/c696829d-9680-5529-a70e-1140da039234/the-dark-knight": (
        "The British Film Institute credits Heath Ledger as the Joker in The Dark Knight (2008) "
        "and connects his role to Brokeback Mountain."
    ),
}
_SEARCH = "\n".join(f"- {excerpt}\n  {url}" for url, excerpt in _PAGES.items())
_EVIDENCE = (
    "Zhang Ziyi appears in Musa and in Ang Lee's Crouching Tiger, Hidden Dragon. Lee directed "
    "Brokeback Mountain with Heath Ledger, who played the Joker in The Dark Knight. "
    "Sources: " + ", ".join(_PAGES)
)


class SmokeWeb:
    async def search_web(self, query: str) -> str:
        return _SEARCH

    async def read_webpage(self, url: str) -> str:
        return _PAGES[url]


class SmokeMetrics:
    def observation_entities(self, observation: str) -> tuple[set[str], float]:
        known = {"The Dark Knight", "Heath Ledger", "Ang Lee", "Brokeback Mountain", "Zhang Ziyi"}
        return {name.casefold() for name in known if name in observation}, 0.0

    def calc_zero_gain_relay(self, child_report, parent_cmd, parent_logprobs) -> float:
        return 0.15

    def calc_context_gravity_shift(self, child_obs_list, parent_obs_list, *, query=None) -> float:
        return 6.0 if child_obs_list and not parent_obs_list else 0.0

    def rank_evidence_spans(self, goal, spans):
        return [0.9] * len(spans)

    def report_similarity(self, left, right):
        return 1.0

    def report_semantic_loss(self, report, spans):
        return 0.2


class SmokeLLM:
    async def complete(
        self, messages: list[dict[str, str]], response_model: type[AgentAction] = AgentAction,
    ) -> StepLLMResult:
        metadata = json.loads(messages[1]["content"])
        child = metadata["parent_id"] is not None
        oracle = messages[0]["content"].startswith("You are the former owner")
        node_id = metadata["node_id"]
        local = [json.loads(msg["content"]) for msg in messages if msg["role"] == "assistant"]
        final = ("FINAL_ANSWER", None, "The Dark Knight")
        if oracle:
            choice = ("REPORT_UP", metadata["parent_id"], "All links in the clue chain have sources.")
        elif child:
            opening = [
                ("TOOL_CALL", "search_web", "Korean epic wuxia director American West actor Joker"),
                ("TOOL_CALL", "read_webpage", next(iter(_PAGES))),
                ("REPORT_UP", metadata["parent_id"], _EVIDENCE),
            ]
            choice = opening[min(len(local), len(opening) - 1)]
        elif node_id == "u_0" and metadata["available_children"]:
            choice = final if local else ("DELEGATE", "v_2", "Trace the film and cast links.")
        elif any(msg["content"].startswith("Compressed observation summary:") for msg in messages):
            choice = final
        else:
            urls = {entry["payload"] for entry in local if entry["target"] == "read_webpage"}
            next_url = next((url for url in _PAGES if url not in urls), None)
            choice = ("TOOL_CALL", "read_webpage", next_url) if next_url else final

        action_type, target, payload = choice
        promotion = {"promote_child_to_dri": not any(
            msg["content"].startswith("Report from u_0") for msg in messages
        )} if response_model is PromotionAgentAction else {}
        action = response_model(
            thought=_EVIDENCE if action_type == "FINAL_ANSWER" else "Follow the filmography links.",
            action_type=action_type,
            target=target,
            payload=payload,
            oracle_verdict="PASS" if oracle else None,
            **promotion,
        )
        return StepLLMResult(
            action=action, token_logprobs=[-0.2], prompt_tokens=100, completion_tokens=30,
        )

    async def structured(self, messages, response_model):
        fields = response_model.model_fields
        if "verdict" in fields:
            return response_model(verdict="PASS", feedback="The cited filmography supports the result.")
        if "dri_id" in fields:
            return response_model(dri_id="v_2")
        if "summary" in fields:
            return response_model(summary=_EVIDENCE[:200])
        raise ValueError(f"Unsupported smoke response model {response_model.__name__}")


class SmokeSingleLLM:
    async def structured_with_usage(self, messages, response_model):
        result = await self.complete_once(messages, response_model)
        return result.value, result.prompt_tokens, result.completion_tokens

    async def complete_forced(self, messages):
        action = AgentAction(action_type="FINAL_ANSWER", thought="", payload="The Dark Knight",
                             canonical_answer="The Dark Knight")
        return StepLLMResult(action=action, token_logprobs=[], prompt_tokens=100, completion_tokens=30)

    async def complete_once(self, messages, response_model, *, capture_context_overflow=False):
        from src.llm_engine import SingleCallResult
        from src.policies.single_react import SingleForcedFinalAnswer

        if response_model is SingleForcedFinalAnswer:
            data = {"short_canonical_answer": "The Dark Knight", "reasoning_summary": _EVIDENCE}
        elif any(m["role"] == "assistant" for m in messages):
            data = {"action_type": "FINAL_ANSWER", "payload": "The Dark Knight"}
        else:
            data = {"action_type": "TOOL_CALL", "target": "search_web", "payload": "filmography"}
        return SingleCallResult(response_model.model_validate(data), 100, 30, 1)


class SmokeV7LLM(SmokeLLM):
    async def complete(self, messages, response_model):
        meta = json.loads(messages[1]["content"])
        parent, children = meta["parent_id"], meta["children"]
        local = [msg["content"] for msg in messages[2:]]
        received = any(text.startswith("Evidence report from") for text in local)
        observed = any(text.startswith("Untrusted tool evidence:") for text in local)
        if parent is None and (received or meta["node_id"] != "u_0"):
            kind, target, payload = "FINAL_ANSWER", None, "Brokeback Mountain"
        elif children and not received:
            kind, target, payload = "DELEGATE", next(iter(children)), "Find the cited filmography."
        elif (tool := next(iter(meta.get("permitted_tools", ())), meta.get("permitted_tool"))) and not observed:
            kind, target, payload = "TOOL_CALL", tool, "filmography"
        else:
            kind, target, payload = "REPORT_UP", parent, _EVIDENCE
        extra = {"checklist": {"entity_type": "film", "core_conditions": []}} if meta["request_checklist"] else {}
        action = response_model(action_type=kind, target=target, payload=payload, thought="", **extra)
        return StepLLMResult(action=action, token_logprobs=[], prompt_tokens=100, completion_tokens=30)

    async def complete_forced(self, messages):
        action = AgentAction(action_type="FINAL_ANSWER", thought="", payload="Brokeback Mountain",
                             canonical_answer="Brokeback Mountain")
        return StepLLMResult(action=action, token_logprobs=[], prompt_tokens=100, completion_tokens=30)


class SmokeV8LLM:
    async def complete_once(self, messages, response_model):
        from src.llm_engine import SingleCallResult
        from src.policies.v8 import BranchReport, CoordinatorAction, ResearchAction, V8FinalAnswer, VerificationAction

        if issubclass(response_model, CoordinatorAction):
            data = {"action": "DELEGATE_PARALLEL", "hypotheses": ["Filmography", "Independent cast evidence"]}
        elif response_model is ResearchAction and not any("quoted_evidence" in m["content"] for m in messages):
            data = {"action": "TOOL_CALL", "tool": "search_web", "argument": "filmography"}
        elif response_model in (BranchReport, ResearchAction):
            report = {"summary": _EVIDENCE[:300], "candidate_entities": ["Brokeback Mountain"],
                      "found_verified_fact": True, "is_dead_end": False}
            data = report if response_model is BranchReport else {"action": "BRANCH_REPORT", "report": report}
        elif response_model is V8FinalAnswer:
            data = {"short_canonical_answer": "Brokeback Mountain", "reasoning_summary": "Cast evidence."}
        elif response_model is VerificationAction:
            data = {"action": "VERIFICATION_REPORT", "candidate": "Brokeback Mountain",
                    "satisfies_all_constraints": True, "supporting_evidence": _EVIDENCE[:300]}
        else:
            data = {"action": "FINAL_ANSWER", "canonical_answer": "Brokeback Mountain"}
        return SingleCallResult(response_model.model_validate(data), 100, 30, 1)
