"""Native AstrLink Guard ONNX token-classification detector.

Runs ``QuantumNous/astrlink-guard`` (~35 MB INT8 ONNX, Apache-2.0) completely
locally on CPU via ``onnxruntime`` + ``tokenizers`` — no PyTorch and no
external LLM server required.

Implements the ``astrlink-model.json`` contract:
- ``window = 512``, ``stride = 128`` sliding-window tokenization
- BIO span decoding with character offsets & softmax confidence threshold
- Non-blocking execution via ``asyncio.to_thread`` + text-hash LRU cache
- Graceful ``fail_open`` fallback if optional ONNX deps or model files are absent
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections import OrderedDict
from pathlib import Path
from typing import Any

try:
    from .config import AstrLinkGuardConfig, PrivacyGuardConfig
    from .detectors import PLACEHOLDER_PATTERN, DetectionMatch, resolve_overlaps
except ImportError:  # pragma: no cover - direct import in standalone tests
    from config import AstrLinkGuardConfig, PrivacyGuardConfig  # type: ignore[no-redef]
    from detectors import (  # type: ignore[no-redef]
        PLACEHOLDER_PATTERN,
        DetectionMatch,
        resolve_overlaps,
    )

logger = logging.getLogger("octop.plugins.privacy_guard")

_MAX_CACHE_ENTRIES = 512

# Map AstrLink Guard's 10 canonical entity names into Privacy Guard categories.
ASTRLINK_LABEL_TO_CATEGORY: dict[str, str] = {
    "email": "email",
    "phone": "phone",
    "account": "account",
    "payment_card": "credit_card",
    "ip_address": "ip_address",
    "url": "url",
    "common_secret": "api_key",
    "private_address": "address",
    "private_date": "private_date",
    "private_person": "person_name",
}


class AstrLinkGuardError(RuntimeError):
    """Raised when AstrLink Guard fails and ``fail_open`` is False."""


def _softmax_max(logits_row: Any) -> tuple[int, float]:
    """Return ``(argmax_id, max_prob)`` for one 1-D logits vector (numpy array or list)."""
    import numpy as np

    arr = np.asarray(logits_row, dtype=np.float32)
    max_val = float(np.max(arr))
    exps = np.exp(arr - max_val)
    probs = exps / float(np.sum(exps))
    idx = int(np.argmax(probs))
    return idx, float(probs[idx])


def decode_bio_spans(
    text: str,
    offsets: list[tuple[int, int]],
    predictions: list[tuple[str, float]],
    *,
    min_confidence: float = 0.65,
) -> list[tuple[str, int, int, float]]:
    """Decode BIO token predictions with character offsets into ``(entity, start, end, score)``."""
    spans: list[tuple[str, int, int, float]] = []
    cur_entity: str | None = None
    cur_start = -1
    cur_end = -1
    cur_scores: list[float] = []

    def _flush() -> None:
        nonlocal cur_entity, cur_start, cur_end, cur_scores
        if cur_entity is not None and 0 <= cur_start < cur_end <= len(text):
            avg_score = sum(cur_scores) / len(cur_scores)
            if avg_score >= min_confidence:
                # Trim leading/trailing whitespace inside the predicted span.
                s, e = cur_start, cur_end
                while s < e and text[s].isspace():
                    s += 1
                while e > s and text[e - 1].isspace():
                    e -= 1
                if e > s:
                    spans.append((cur_entity, s, e, avg_score))
        cur_entity = None
        cur_start = -1
        cur_end = -1
        cur_scores = []

    for (start, end), (label, score) in zip(offsets, predictions, strict=False):
        # Skip special tokens ([CLS], [SEP], [PAD]) that have empty (0, 0) offsets.
        if start == end:
            _flush()
            continue

        if label == "O" or "-" not in label:
            _flush()
            continue

        prefix, entity = label.split("-", 1)
        if prefix == "B":
            _flush()
            cur_entity = entity
            cur_start = start
            cur_end = end
            cur_scores = [score]
        elif prefix == "I":
            if cur_entity == entity and start >= cur_end:
                cur_end = end
                cur_scores.append(score)
            else:
                # Orphan I-tag starts a fresh span (standard BIO tolerance).
                _flush()
                cur_entity = entity
                cur_start = start
                cur_end = end
                cur_scores = [score]
        else:
            _flush()

    _flush()
    return spans


def _resolve_model_dir(cfg: AstrLinkGuardConfig) -> Path:
    if cfg.model_dir:
        candidate = Path(cfg.model_dir).expanduser()
        if (candidate / cfg.variant).is_dir() and not list(candidate.glob("*.onnx")):
            candidate = candidate / cfg.variant
        if not candidate.is_dir():
            raise FileNotFoundError(f"astrlink_guard model_dir not found: {candidate}")
        return candidate

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required to auto-download QuantumNous/astrlink-guard "
            "(or set astrlink_guard.model_dir to a local directory)"
        ) from exc

    snap = Path(
        snapshot_download(
            cfg.repo_id,
            allow_patterns=[f"{cfg.variant}/*"],
            local_files_only=cfg.local_files_only,
        )
    )
    variant_dir = snap / cfg.variant
    return variant_dir if variant_dir.is_dir() else snap


class _LoadedOnnxRuntime:
    """Holds one loaded ONNX session, tokenizer, and id2label mapping."""

    def __init__(self, model_dir: Path) -> None:
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ImportError(
                "AstrLink Guard ONNX backend requires `onnxruntime` and `tokenizers` "
                "(e.g. `uv pip install onnxruntime tokenizers huggingface_hub`)"
            ) from exc

        manifest_path = model_dir / "astrlink-model.json"
        manifest: dict[str, Any] = {}
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        model_filename = manifest.get("model_path")
        if model_filename and (model_dir / model_filename).is_file():
            onnx_path = model_dir / model_filename
        else:
            candidates = sorted(model_dir.glob("*.onnx"))
            if not candidates:
                raise FileNotFoundError(f"No .onnx file found in {model_dir}")
            onnx_path = candidates[0]

        tok_path = model_dir / str(manifest.get("tokenizer_path") or "tokenizer.json")
        if not tok_path.is_file():
            raise FileNotFoundError(f"tokenizer.json not found in {model_dir}")

        labels_path = model_dir / "labels.json"
        config_path = model_dir / "config.json"
        if labels_path.is_file():
            raw_id2label = json.loads(labels_path.read_text(encoding="utf-8")).get("id2label", {})
        elif config_path.is_file():
            raw_id2label = json.loads(config_path.read_text(encoding="utf-8")).get("id2label", {})
        else:
            raise FileNotFoundError(f"Neither labels.json nor config.json found in {model_dir}")

        self.id2label: dict[int, str] = {int(k): str(v) for k, v in raw_id2label.items()}
        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.input_names: set[str] = set()
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_names = {inp.name for inp in self.session.get_inputs()}
        self.output_name: str = str(
            manifest.get("output_name") or self.session.get_outputs()[0].name
        )
        self.default_window: int = int(manifest.get("window") or 512)
        self.default_stride: int = int(manifest.get("stride") or 128)

    def infer(
        self,
        text: str,
        *,
        window: int,
        stride: int,
        min_confidence: float,
    ) -> list[tuple[str, int, int, float]]:
        import numpy as np

        eff_window = max(64, min(window, self.default_window))
        eff_stride = max(0, min(stride, eff_window // 2))

        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=eff_window, stride=eff_stride)
        encoding = self.tokenizer.encode(text)
        encodings = [encoding, *encoding.overflowing]

        all_spans: list[tuple[str, int, int, float]] = []
        for enc in encodings:
            seq_len = len(enc.ids)
            if seq_len == 0:
                continue
            feeds: dict[str, Any] = {
                "input_ids": np.asarray([enc.ids], dtype=np.int64),
                "attention_mask": np.asarray([enc.attention_mask], dtype=np.int64),
            }
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.asarray([enc.type_ids], dtype=np.int64)

            logits = self.session.run([self.output_name], feeds)[0][0]
            preds: list[tuple[str, float]] = []
            for row in logits:
                label_id, score = _softmax_max(row)
                preds.append((self.id2label.get(label_id, "O"), score))

            all_spans.extend(
                decode_bio_spans(
                    text,
                    list(enc.offsets),
                    preds,
                    min_confidence=min_confidence,
                )
            )
        return all_spans


class AstrLinkGuardDetector:
    """Async wrapper around ``QuantumNous/astrlink-guard`` ONNX inference."""

    def __init__(self) -> None:
        self._runtime: _LoadedOnnxRuntime | None = None
        self._runtime_key: tuple[str, str, str, bool] | None = None
        self._cache: OrderedDict[str, list[tuple[str, int, int, float]]] = OrderedDict()

    def _get_runtime(self, cfg: AstrLinkGuardConfig) -> _LoadedOnnxRuntime:
        key = (cfg.model_dir or "", cfg.repo_id, cfg.variant, cfg.local_files_only)
        if self._runtime is not None and self._runtime_key == key:
            return self._runtime
        model_dir = _resolve_model_dir(cfg)
        runtime = _LoadedOnnxRuntime(model_dir)
        self._runtime = runtime
        self._runtime_key = key
        return runtime

    def _cache_key(self, text: str, cfg: AstrLinkGuardConfig) -> str:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return f"{cfg.model_dir}|{cfg.repo_id}|{cfg.variant}|{cfg.min_confidence}|{digest}"

    def _run_sync(self, text: str, cfg: AstrLinkGuardConfig) -> list[tuple[str, int, int, float]]:
        runtime = self._get_runtime(cfg)
        return runtime.infer(
            text,
            window=cfg.window,
            stride=cfg.stride,
            min_confidence=cfg.min_confidence,
        )

    async def detect(self, text: str, config: PrivacyGuardConfig) -> list[DetectionMatch]:
        """Run AstrLink Guard ONNX inference on ``text`` if enabled."""
        ag = config.astrlink_guard
        if not ag.enabled or not text or not text.strip():
            return []

        cache_key = self._cache_key(text, ag)
        spans = self._cache.get(cache_key)
        if spans is not None:
            self._cache.move_to_end(cache_key)
        else:
            try:
                spans = await asyncio.to_thread(self._run_sync, text, ag)
            except Exception as exc:
                logger.warning("privacy-guard astrlink_guard error: %s", exc)
                if not ag.fail_open:
                    raise AstrLinkGuardError(f"astrlink_guard unavailable: {exc}") from exc
                return []
            self._cache[cache_key] = spans
            self._cache.move_to_end(cache_key)
            while len(self._cache) > _MAX_CACHE_ENTRIES:
                self._cache.popitem(last=False)

        allowed_entities = set(ag.entities) if ag.entities else None
        placeholder_spans = [(m.start(), m.end()) for m in PLACEHOLDER_PATTERN.finditer(text)]
        matches: list[DetectionMatch] = []
        for entity, start, end, _score in spans:
            if allowed_entities is not None and entity not in allowed_entities:
                continue
            category = ASTRLINK_LABEL_TO_CATEGORY.get(entity, entity)
            if config.policy_for(category) == "ignore":
                continue
            if any(start < pe and end > ps for ps, pe in placeholder_spans):
                continue
            value = text[start:end]
            if not value or config.is_allowlisted(value):
                continue
            matches.append(
                DetectionMatch(
                    category=category,
                    value=value,
                    start=start,
                    end=end,
                    rule_name=f"astrlink_guard:{entity}",
                    source="local_model",
                    rule_policy=None,
                    priority=65,  # Higher than generic LLM NER (70), lower than deterministic L1 rules
                )
            )
        return resolve_overlaps(matches)
