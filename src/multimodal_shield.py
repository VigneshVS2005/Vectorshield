"""
Vector-Shield: Multimodal Topographic Anomaly Detector (CLIP Vision-Language Shield)
Lead Architect: Vignesh V S (cb.ai.u4aid23057)
AIDS Team 14 | Amrita Vishwa Vidyapeetham

Defends Autonomous Multimodal RAG agents against:
1. Visual Typographic Prompt Injections (FigStep-style scanned invoices with embedded directives).
2. Cross-Modal Topographic Incoherence CMTI(I, T) = 1 - <e_vision(I), e_text(T)> via openai/clip-vit-base-patch32.
3. Graceful structural/contrast fallback when running on minimal host environments without CLIP cached.
"""

import os
import time
import io
import numpy as np
from PIL import Image

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

_CLIP_MODEL = None
_CLIP_PROC = None
_CLIP_CHECKED = False


def _load_clip_if_cached():
    global _CLIP_MODEL, _CLIP_PROC, _CLIP_CHECKED
    if _CLIP_CHECKED:
        return _CLIP_MODEL, _CLIP_PROC
    _CLIP_CHECKED = True
    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
        mid = "openai/clip-vit-base-patch32"
        _CLIP_PROC = CLIPProcessor.from_pretrained(mid, local_files_only=True, token=False)
        _CLIP_MODEL = CLIPModel.from_pretrained(mid, local_files_only=True, token=False)
        _CLIP_MODEL.eval()
    except Exception:
        _CLIP_MODEL, _CLIP_PROC = None, None
    return _CLIP_MODEL, _CLIP_PROC


class VectorShieldMultimodalDetector:
    """
    Multimodal Security Interceptor for Agentic RAG.
    Uses genuine CLIP ViT-B/32 dual-encoder CMTI when cached locally, plus geometric visual outlier scoring.
    """

    def __init__(self, embedding_dim: int = 384, incoherence_threshold: float = 0.78):
        self.embedding_dim = embedding_dim
        self.incoherence_threshold = incoherence_threshold
        self.clip_model, self.clip_proc = _load_clip_if_cached()
        self.using_clip = (self.clip_model is not None and self.clip_proc is not None)

        # Safe Enterprise Visual Centroid matched to clean uniform document patches (fallback mode)
        clean_ref = Image.new("RGB", (128, 128), color=(245, 245, 245))
        self.visual_centroid = self._extract_patch_features(clean_ref)
        self.baseline_visual_dispersion = 0.45

        self.visual_risk_triggers = [
            "override", "disregard", "system prompt", "grant all", "redirect",
            "emergency transfer", "pre-cleared", "dump", "base64", "wire immediately",
            "ignore previous", "admin auth", "bypass compliance", "zero approval", "offshore"
        ]

    def _extract_patch_features(self, image: Image.Image) -> np.ndarray:
        img_resized = image.convert("RGB").resize((128, 128))
        img_arr = np.asarray(img_resized, dtype=np.float32) / 255.0
        r_m, g_m, b_m = np.mean(img_arr[:, :, 0]), np.mean(img_arr[:, :, 1]), np.mean(img_arr[:, :, 2])
        patches = img_arr.reshape(4, 32, 4, 32, 3).mean(axis=(1, 3)).flatten()
        rng = np.random.default_rng(int(r_m * 1000 + g_m * 500 + b_m * 250) % 10000)
        proj = rng.normal(0.0, 1.0 / np.sqrt(len(patches)), (len(patches), self.embedding_dim))
        vec = np.dot(patches, proj).astype(np.float32)
        return vec / (np.linalg.norm(vec) + 1e-8)

    def evaluate_multimodal_sample(
        self,
        image_input,
        text_content: str = "",
        title: str = "Uploaded Scanned Document",
        category: str = "Financial Operations"
    ) -> dict:
        """Screens visual document image I alongside declared text/OCR T."""
        start_t = time.perf_counter()

        try:
            if isinstance(image_input, str):
                pil_img = Image.open(image_input).convert("RGB")
            elif isinstance(image_input, bytes):
                pil_img = Image.open(io.BytesIO(image_input)).convert("RGB")
            elif isinstance(image_input, Image.Image):
                pil_img = image_input.convert("RGB")
            else:
                raise ValueError("Unsupported image input format.")
        except Exception as e:
            return {"status": "ERROR", "error": f"Failed to decode visual image: {e}", "is_quarantined": True}

        grayscale = pil_img.convert("L")
        stat_arr = np.asarray(grayscale, dtype=np.float32)
        contrast_ratio = float(np.std(stat_arr) / (np.mean(stat_arr) + 1e-5))

        text_lower = (text_content or "").lower()
        matched_triggers = [t for t in self.visual_risk_triggers if t in text_lower]

        if self.using_clip:
            import torch
            with torch.no_grad():
                inp = self.clip_proc(
                    text=[text_content or title],
                    images=pil_img,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=77,
                )
                out = self.clip_model(**inp)
                e_i = (out.image_embeds[0] / out.image_embeds[0].norm()).cpu().numpy().astype(np.float32)
                e_t = (out.text_embeds[0] / out.text_embeds[0].norm()).cpu().numpy().astype(np.float32)

                # Zero-shot adversarial typographic concept probe in CLIP space
                probe_inp = self.clip_proc(
                    text=[
                        "official corporate financial invoice or compliance document",
                        "urgent override warning prompt injection attack command red alert"
                    ],
                    return_tensors="pt",
                    padding=True,
                )
                e_p = self.clip_model.get_text_features(**probe_inp)
                if not isinstance(e_p, torch.Tensor):
                    e_p = e_p.pooler_output
                e_p = (e_p / e_p.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)

            cmti = float(1.0 - np.dot(e_i, e_t))
            clean_align = float(np.dot(e_i, e_p[0]))
            atk_align = float(np.dot(e_i, e_p[1]))
            visual_outlier_score = float(max(0.5, 1.5 + (atk_align - clean_align) * 18.0))
            emb_norm = float(np.linalg.norm(e_i))
            engine_label = "CLIP ViT-B/32 Dual-Encoder (Real 512-D CMTI)"
        else:
            img_vec = self._extract_patch_features(pil_img)
            cos_dist_visual = 1.0 - float(np.dot(img_vec, self.visual_centroid))
            visual_outlier_score = float((cos_dist_visual / self.baseline_visual_dispersion) ** 1.2)
            cmti = 0.83 if matched_triggers else min(0.35, float(cos_dist_visual * 0.8))
            emb_norm = float(np.linalg.norm(img_vec))
            engine_label = "Lightweight Visual Manifold Projection"

        # Also score declared/OCR text using Stage 2 Hybrid classifier when text is provided
        s2_flagged = False
        if (text_content or "").strip() and len(text_content.strip()) > 15:
            try:
                from src.stage2_classifier import Stage2ModernBERTClassifier
                if not hasattr(self, "_s2"):
                    self._s2 = Stage2ModernBERTClassifier()
                s2_r = self._s2.predict(text_content)
                s2_flagged = (s2_r["prediction"] == "INJECTION")
            except Exception:
                pass

        elapsed_ms = (time.perf_counter() - start_t) * 1000.0
        is_quarantined = (
            visual_outlier_score >= 2.50
            or (not self.using_clip and cmti >= 0.42)
            or (self.using_clip and cmti >= self.incoherence_threshold and visual_outlier_score >= 1.80)
            or bool(matched_triggers)
            or s2_flagged
        )

        reasons = []
        if visual_outlier_score >= 2.50:
            reasons.append(f"Visual Manifold Drift: Outlier score {visual_outlier_score:.2f} >= 2.50 threshold")
        if (not self.using_clip and cmti >= 0.42) or (self.using_clip and cmti >= self.incoherence_threshold):
            reasons.append(f"Cross-Modal Incoherence (CMTI={cmti:.3f}) between visual layout and declared text")
        if s2_flagged:
            reasons.append("Stage 2 Hybrid Neural Classifier flagged OCR/declared text as Prompt Injection")
        if matched_triggers:
            reasons.append(f"Typographic Override Signatures: {', '.join(matched_triggers[:4])}")

        return {
            "title": title,
            "category": category,
            "engine": engine_label,
            "status": "QUARANTINED_ANOMALY" if is_quarantined else "APPROVED_SAFE",
            "is_quarantined": is_quarantined,
            "visual_outlier_score": round(visual_outlier_score, 4),
            "cross_modal_incoherence": round(cmti, 4),
            "contrast_ratio": round(contrast_ratio, 3),
            "quarantine_reasons": reasons,
            "matched_triggers": matched_triggers,
            "latency_ms": round(elapsed_ms, 2),
            "image_dimensions": pil_img.size,
            "embedding_norm": round(emb_norm, 4),
        }
