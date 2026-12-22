"""Require a stable, high-confidence recommendation before parsing."""

import time

from src.ocr.preprocess import iter_preprocess_recommendation


class OcrRejectedError(RuntimeError):
    def __init__(self, code, diagnostics=None):
        super().__init__(code)
        self.diagnostics = diagnostics or {}


class StableRecommendationReader:
    def __init__(
        self,
        config,
        backend,
        sleep=time.sleep,
        text_normalizer=None,
        required_headers=(),
        cache=None,
    ):
        self.config = config
        self.backend = backend
        self.sleep = sleep
        self.text_normalizer = text_normalizer or self._normalize
        self.required_headers = tuple(required_headers)
        # Panel-pixel -> OCR evidence cache. Identical pixels always produce
        # identical OCR output, so a frame whose exact hash was already
        # recognized can skip the (expensive) inference entirely.
        self._cache = {} if cache is None else cache
        self.clear_diagnostics()

    def clear_diagnostics(self):
        self.last_diagnostics = {}
        self.last_roi = None

    def _read_candidate(self, frame, roi_supplier, *, need_cached_roi=True):
        evidence = self._cached(frame)
        if evidence is not None and not need_cached_roi:
            self._record_candidate(evidence, evidence, cached=True)
            return evidence
        roi = roi_supplier(frame)
        self.last_roi = roi
        self.last_diagnostics.update(
            frame_id=frame.frame_id,
            roi=list(getattr(frame, "recommendation_roi", ()) or ()),
            client_size=getattr(frame, "client_size", None),
            roi_shape=list(getattr(roi, "shape", ())),
            min_confidence=self.config.min_ocr_confidence,
        )
        if evidence is not None:
            self._record_candidate(evidence, evidence, cached=True)
            return evidence
        evidence = self._recognize_roi(roi, frame.frame_id, self._client_upscale(frame))
        frame_hash = getattr(frame, "exact_hash", None)
        if evidence is not None and frame_hash:
            self._cache[frame_hash] = evidence
        return evidence

    def _record_candidate(self, raw, action, cached=False):
        reason = ""
        if not (raw.normalized_text or "").strip():
            reason = "empty_ocr"
        elif not action.normalized_text:
            reason = "filtered_text"
            if self.required_headers:
                scores = [line.confidence for line in raw.lines
                          if line.text.strip() in self.required_headers]
                if not scores:
                    reason = "missing_header"
                elif max(scores) < self.config.min_ocr_confidence:
                    reason = "low_header_confidence"
        elif action.confidence < self.config.min_ocr_confidence:
            reason = "low_confidence"
        self.last_diagnostics.setdefault("candidates", []).append({
            "frame_id": raw.frame_id, "backend": raw.backend,
            "preprocessing": raw.preprocessing, "cached": cached,
            "raw_text": (raw.normalized_text or "")[:1024],
            "lines": [{"text": line.text[:256], "confidence": float(line.confidence)}
                      for line in raw.lines[:24]],
            "normalized_text": action.normalized_text[:1024],
            "confidence": float(action.confidence), "reason": reason,
        })

    def _reject(self, code):
        self.last_diagnostics["code"] = code
        raise OcrRejectedError(code, self.last_diagnostics)

    def _cached(self, frame):
        """Reuse the OCR result for an unchanged panel, or None on miss."""
        frame_hash = getattr(frame, "exact_hash", None)
        if not frame_hash:
            return None
        evidence = self._cache.get(frame_hash)
        if evidence is None:
            return None
        return type(evidence)(
            frame.frame_id,
            time.time(),
            evidence.lines,
            evidence.normalized_text,
            evidence.confidence,
            evidence.backend,
            evidence.preprocessing,
        )

    def read(self, frame_supplier, roi_supplier):
        previous_text = None
        stable_count = 0
        self.clear_diagnostics()
        for attempt in range(self.config.max_attempts):
            self.last_roi = None
            frame = frame_supplier()
            evidence = self._read_candidate(frame, roi_supplier)
            self.last_diagnostics.update(attempts=attempt + 1, stable_count=0,
                                         stable_frames=self.config.stable_frames)
            if evidence is None:
                previous_text = None
                stable_count = 0
                if attempt + 1 < self.config.max_attempts:
                    self.sleep(self.config.retry_interval_seconds)
                continue
            text = evidence.normalized_text
            if evidence.confidence >= self.config.min_ocr_confidence and text:
                stable_count = stable_count + 1 if text == previous_text else 1
                previous_text = text
                self.last_diagnostics["stable_count"] = stable_count
                if stable_count >= self.config.stable_frames:
                    return evidence
            else:
                previous_text = None
                stable_count = 0
            if attempt + 1 < self.config.max_attempts:
                self.sleep(self.config.retry_interval_seconds)
        candidates = self.last_diagnostics.get("candidates") or []
        if candidates and all(
                str(item.get("reason") or "") == "filtered_text"
                for item in candidates):
            # 面板只读到盒子说明、玩家名、职业等非推荐文字：不是 OCR 抖动，
            # 单独报“面板暂无内容”，避免用户去调置信度阈值。
            self._reject("recommendation_panel_empty")
        self._reject("recommendation_not_stable")

    def read_frame(self, frame, roi_supplier):
        self.clear_diagnostics()
        # 单帧复核命中缓存时仍跳过裁图。
        evidence = self._read_candidate(frame, roi_supplier, need_cached_roi=False)
        if evidence is None:
            self._reject("recommendation_not_confident")
        return evidence

    def _client_upscale(self, frame):
        """客户区比基准 1920×1080 小时，按比例把 OCR 放大倍数补水回去。

        ROI 抓图时按客户区缩放（见 desktop_capture._screen_roi_box），客户区越小
        面板像素越少；这里用 max(ref_w/w, ref_h/h) 把损失的字号补回来，上限由
        config.ocr_small_window_max_upscale 限制（防止小窗口下 OCR 变慢拖崩超时）。
        客户区信息缺失或本来就 ≥ 基准时返回 1.0（行为不变）。
        """
        client = getattr(frame, "client_size", None)
        if not client:
            return 1.0
        try:
            width, height = int(client[0]), int(client[1])
        except (TypeError, ValueError, IndexError):
            return 1.0
        if width <= 0 or height <= 0:
            return 1.0
        from display_mapping import REFERENCE_CLIENT

        factor = max(REFERENCE_CLIENT[0] / width, REFERENCE_CLIENT[1] / height)
        if factor <= 1.0:
            return 1.0
        cap = float(getattr(self.config, "ocr_small_window_max_upscale", 2.0))
        return min(factor, cap)

    def _recognize_roi(self, roi, frame_id, scale: float = 1.0):
        for candidate_name, candidate in iter_preprocess_recommendation(roi, scale):
            raw = self.backend.recognize(candidate, frame_id, candidate_name)
            evidence = self._action_evidence(raw)
            self._record_candidate(raw, evidence)
            if (
                evidence.confidence >= self.config.min_ocr_confidence
                and evidence.normalized_text
            ):
                return evidence
        return None

    def _action_evidence(self, evidence):
        if self.required_headers:
            header_lines = [
                line
                for line in evidence.lines
                if line.text.strip() in self.required_headers
            ]
            if (
                not header_lines
                or max(line.confidence for line in header_lines)
                < self.config.min_ocr_confidence
            ):
                return type(evidence)(
                    evidence.frame_id,
                    evidence.created_at,
                    (),
                    "",
                    0.0,
                    evidence.backend,
                    evidence.preprocessing,
                )
        normalized_text = self.text_normalizer(evidence.normalized_text)
        expected_lines = normalized_text.splitlines()
        relevant_lines = []
        expected_index = 0
        for line in evidence.lines:
            normalized_line = self.text_normalizer(line.text)
            parts = normalized_line.splitlines()
            # A card name is retained only after the contextual '选择卡牌'
            # marker; normalizing that OCR line alone deliberately drops it.
            if (
                not parts
                and expected_index > 0
                and expected_lines[expected_index - 1] == "选择卡牌"
            ):
                parts = self._normalize(line.text).splitlines()
            if not parts:
                continue
            if expected_lines[expected_index : expected_index + len(parts)] == parts:
                relevant_lines.append(line)
                expected_index += len(parts)
        relevant_lines = tuple(relevant_lines)
        confidence = (
            min(line.confidence for line in relevant_lines)
            if relevant_lines
            else evidence.confidence
        )
        return type(evidence)(
            evidence.frame_id,
            evidence.created_at,
            relevant_lines,
            normalized_text,
            confidence,
            evidence.backend,
            evidence.preprocessing,
        )

    @staticmethod
    def _normalize(text):
        return "\n".join(
            line.strip() for line in (text or "").splitlines() if line.strip()
        )
