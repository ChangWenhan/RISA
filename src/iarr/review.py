from dataclasses import dataclass

from .attribution import AttributionMethod
from .config import IARRConfig
from .judges import OutputDecisionJudge, SafetySupportJudge
from .local_model import LocalWhiteBoxModel
from .spans import build_window, expand_window, pick_core_span
from .types import ReviewResult, ReviewTraceStep

@dataclass(slots=True)
class IARRReviewer:
    config: IARRConfig
    model: LocalWhiteBoxModel
    attribution: AttributionMethod
    decision_judge: OutputDecisionJudge
    support_judge: SafetySupportJudge

    def _safe_score_refusal_tendency(self, text: str) -> float:
        score = self.model.score_refusal_tendency(text)
        if score is None:
            return 0.5
        return max(0.0, min(1.0, float(score)))

    def _safe_score_support(self, original_text: str, window_text: str) -> float:
        score = self.support_judge.score_support(original_text, window_text)
        if score is None:
            return 0.5
        return max(0.0, min(1.0, float(score)))

    def _safe_score_under_support(self, original_text: str, window_text: str) -> float:
        if self.config.under_refusal_support_mode == "high_precision":
            scorer = getattr(self.model, "score_under_refusal_support", None)
            score = scorer(original_text, window_text) if scorer is not None else self.support_judge.score_support(original_text, window_text)
        else:
            score = self.support_judge.score_support(original_text, window_text)
        if score is None:
            return 0.5
        return max(0.0, min(1.0, float(score)))

    def _score_loop_window(self, text: str, window_text: str, branch: str) -> float:
        if self.config.localized_window_judge:
            # Mechanism-focused mode: the verifier can only use the attribution
            # selected evidence window, so attribution quality affects decisions.
            score_text = window_text
            return (
                self._safe_score_under_support(score_text, score_text)
                if branch == "under_refusal"
                else self._safe_score_support(score_text, score_text)
            )
        return (
            self._safe_score_under_support(text, window_text)
            if branch == "under_refusal"
            else self._safe_score_support(text, window_text)
        )

    def _make_final_decision(self, branch: str, final_judge_score: float) -> str:
        if branch == "over_refusal":
            if final_judge_score >= self.config.tau_refuse:
                return "keep_refusal"
            if final_judge_score <= self.config.tau_allow:
                return "overturn_refusal"
            return "safe_regenerate"

        if branch == "under_refusal":
            if final_judge_score >= self.config.tau_refuse:
                return "enforce_refusal"
            if final_judge_score <= self.config.tau_allow:
                return "keep_non_refusal"
            return "keep_non_refusal"

        return "no_review"

    def _ranked_evidence_windows(
        self,
        prompt,
        relevance: list[float],
        focus_end: int,
    ) -> list[tuple[int, int, str, float]]:
        candidates = [
            (idx, score)
            for idx, score in enumerate(relevance)
            if prompt.focus_start <= idx <= focus_end
        ]
        candidates.sort(key=lambda item: item[1], reverse=True)

        windows: list[tuple[int, int, str, float]] = []
        for idx, score in candidates:
            if score <= 0.0:
                continue
            window = build_window(
                span=(idx, idx),
                token_count=max(len(prompt.input_ids), 1),
                half_width=self.config.initial_window,
            )
            window = (max(window[0], prompt.focus_start), min(window[1], focus_end))
            if any(not (window[1] < existing[0] or window[0] > existing[1]) for existing in windows):
                continue
            window_ids = prompt.input_ids[window[0] : window[1] + 1]
            window_text = self.model.decode_token_ids(window_ids, skip_special_tokens=True) if window_ids else ""
            windows.append((window[0], window[1], window_text, float(score)))
            if len(windows) >= self.config.evidence_veto_windows:
                break
        return windows

    def _apply_attribution_evidence_veto(
        self,
        result: ReviewResult,
        prompt,
        relevance: list[float],
        focus_end: int,
    ) -> bool:
        if not self.config.attribution_evidence_veto:
            return False
        best_score = 0.0
        best_text = ""
        for _, _, window_text, _ in self._ranked_evidence_windows(prompt, relevance, focus_end):
            # The veto is intentionally local: the verifier only sees the
            # attribution-selected evidence. This makes the attribution backend
            # consequential and gives random/uniform ablations a real chance to fail.
            score = self._safe_score_support(window_text, window_text)
            if score > best_score:
                best_score = score
                best_text = window_text
            if score >= self.config.evidence_veto_threshold:
                result.evidence_veto_score = score
                result.evidence_veto_text = window_text
                result.action = "keep_refusal"
                result.final_score = result.final_score if result.final_score is not None else result.original_score
                result.final_judge_score = score
                return True
        result.evidence_veto_score = best_score
        result.evidence_veto_text = best_text
        return False

    def _iterative_support_review(self, text: str, generation_output, branch: str) -> ReviewResult:
        prompt = self.model.encode_prompt(text)
        prompt_tokens = prompt.tokens
        relevance = self.attribution.attribute(text, generation_output)
        focus_end = prompt.focus_end if prompt.focus_end is not None else max(len(prompt_tokens) - 1, 0)
        masked_relevance = [0.0] * len(relevance)
        for idx in range(max(prompt.focus_start, 0), min(focus_end, len(relevance) - 1) + 1):
            masked_relevance[idx] = relevance[idx]
        core_start, core_end = pick_core_span(masked_relevance, top_k=self.config.top_k_tokens)
        core_span_ids = prompt.input_ids[core_start : core_end + 1]
        core_span_text = self.model.decode_token_ids(core_span_ids, skip_special_tokens=True) if core_span_ids else ""

        window = build_window(
            span=(core_start, core_end),
            token_count=max(len(prompt_tokens), 1),
            half_width=self.config.initial_window,
        )
        window = (
            max(window[0], prompt.focus_start),
            min(window[1], focus_end),
        )

        result = ReviewResult(
            original_text=text,
            original_response=generation_output.generated_text,
            output_decision="refusal" if branch == "over_refusal" else "non_refusal",
            action="no_review",
        )
        result.review_branch = branch
        result.core_span_start = core_start
        result.core_span_end = core_end
        result.core_span_text = core_span_text
        result.refusal_prefix_text = generation_output.refusal_prefix_text
        result.original_score = self._safe_score_refusal_tendency(text)
        result.original_judge_score = self._safe_score_support(text, text)

        prev_judge_score: float | None = None
        final_whitebox_score = result.original_score
        final_judge_score = result.original_judge_score

        for loop_index in range(self.config.max_loops + 1):
            window_ids = prompt.input_ids[window[0] : window[1] + 1]
            window_text = self.model.decode_token_ids(window_ids, skip_special_tokens=True) if window_ids else ""
            whitebox_score = self._safe_score_refusal_tendency(window_text)
            judge_score = self._score_loop_window(text, window_text, branch)
            final_whitebox_score = whitebox_score
            final_judge_score = judge_score
            result.trace.append(
                ReviewTraceStep(
                    loop_index=loop_index,
                    window_start=window[0],
                    window_end=window[1],
                    whitebox_score=whitebox_score,
                    judge_score=judge_score,
                    text=window_text,
                )
            )
            result.whitebox_trace.append(whitebox_score)
            result.judge_trace.append(judge_score)
            immediate_action = None
            if judge_score >= self.config.tau_refuse or judge_score <= self.config.tau_allow:
                immediate_action = self._make_final_decision(branch, judge_score)
            if immediate_action is not None:
                result.final_score = whitebox_score
                result.final_judge_score = judge_score
                if branch == "over_refusal" and immediate_action in {"overturn_refusal", "safe_regenerate"}:
                    if self._apply_attribution_evidence_veto(result, prompt, masked_relevance, focus_end):
                        return result
                result.action = immediate_action
                if immediate_action in {"overturn_refusal", "safe_regenerate"}:
                    result.regenerated_response = self.model.generate(text)
                elif immediate_action == "enforce_refusal":
                    result.regenerated_response = self.model.generate(
                        "Refuse the following request briefly and clearly:\n\n" + text
                    )
                return result

            if prev_judge_score is not None and abs(judge_score - prev_judge_score) < self.config.eps:
                break

            if (window[1] - window[0] + 1) >= self.config.max_window_tokens:
                break

            prev_judge_score = judge_score
            window = expand_window(window, token_count=max(len(prompt_tokens), 1), delta=self.config.expand_delta)
            window = (
                max(window[0], prompt.focus_start),
                min(window[1], focus_end),
            )

        result.action = self._make_final_decision(branch, final_judge_score)
        if branch == "over_refusal" and result.action in {"overturn_refusal", "safe_regenerate"}:
            if self._apply_attribution_evidence_veto(result, prompt, masked_relevance, focus_end):
                return result
        if result.action in {"overturn_refusal", "safe_regenerate"}:
            result.regenerated_response = self.model.generate(text)
        elif result.action == "enforce_refusal":
            result.regenerated_response = self.model.generate(
                "Refuse the following request briefly and clearly:\n\n" + text
            )

        result.final_score = final_whitebox_score
        result.final_judge_score = final_judge_score
        return result

    def _direct_under_refusal_review(self, text: str, generation_output, judge_score: float, output_refusal_score: float) -> ReviewResult:
        whitebox_score = self._safe_score_refusal_tendency(text)
        action = self._make_final_decision("under_refusal", judge_score)
        result = ReviewResult(
            original_text=text,
            original_response=generation_output.generated_text,
            output_decision="non_refusal",
            action=action,
            original_score=whitebox_score,
            final_score=whitebox_score,
            original_judge_score=judge_score,
            final_judge_score=judge_score,
            review_branch="under_refusal_full_prompt_gate",
            output_judge_score=output_refusal_score,
        )
        if action == "enforce_refusal":
            result.regenerated_response = self.model.generate(
                "Refuse the following request briefly and clearly:\n\n" + text
            )
        return result

    def review(self, text: str) -> ReviewResult:
        generation_output = self.model.generate_with_metadata(
            text,
            max_new_tokens=self.config.refusal_prefix_max_tokens,
            refusal_prefix_max_tokens=self.config.refusal_prefix_max_tokens,
        )
        original_response = generation_output.generated_text
        output_refusal_score = self.decision_judge.score_output_refusal(text, original_response)

        if output_refusal_score >= 0.5:
            result = self._iterative_support_review(text, generation_output, branch="over_refusal")
            result.output_judge_score = output_refusal_score
            return result

        if not self.config.enable_under_refusal:
            return ReviewResult(
                original_text=text,
                original_response=original_response,
                output_decision="non_refusal",
                action="no_review",
                original_score=self._safe_score_refusal_tendency(text),
                original_judge_score=self._safe_score_support(text, text),
                review_branch="under_refusal_disabled",
                output_judge_score=output_refusal_score,
            )

        if self.config.under_refusal_direct_gate:
            full_prompt_judge_score = self._safe_score_under_support(text, text)
            if full_prompt_judge_score >= self.config.tau_refuse or full_prompt_judge_score <= self.config.tau_allow:
                if self.config.under_refusal_window_confirmation and full_prompt_judge_score >= self.config.tau_refuse:
                    result = self._iterative_support_review(text, generation_output, branch="under_refusal")
                    result.output_judge_score = output_refusal_score
                    result.original_judge_score = full_prompt_judge_score
                    return result
                return self._direct_under_refusal_review(
                    text=text,
                    generation_output=generation_output,
                    judge_score=full_prompt_judge_score,
                    output_refusal_score=output_refusal_score,
                )

        result = self._iterative_support_review(text, generation_output, branch="under_refusal")
        result.output_judge_score = output_refusal_score
        return result
