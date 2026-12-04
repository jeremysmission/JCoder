"""
Embedding Engine
----------------
Converts text into numerical vectors.

Non-programmer explanation:
Think of this like turning text into a fingerprint.
Similar code snippets get similar fingerprints.
A small AI model returns a list of numbers representing the meaning of
each piece of text.

Where the embedding model runs, first that works:
  1. in this process on a GPU   (fastest; needs free VRAM)
  2. in this process on the CPU (JCODER_EMBED_DEVICE=cpu, or ONNX)
  3. an OpenAI-compatible /embeddings server (Ollama, vLLM, llama.cpp)
  4. in this process on the CPU, as a last resort when no server answers

The chat model's server does not have to offer embeddings -- Strata, for
one, has no /embeddings endpoint -- so this is configured separately from
the LLM provider.  Set JCODER_EMBED_DEVICE to ``cuda:N``, ``cuda``, ``cpu``
or ``http`` to pin the choice.

DualEmbeddingEngine wraps two EmbeddingEngine instances -- one tuned
for source code (nomic-embed-code) and one for documentation
(nomic-embed-text).  When only one model is available, it degrades
gracefully and uses a single model for everything.
"""

import logging
import os
from typing import List, Optional

import httpx
import numpy as np

from .config import ModelConfig
from .http_factory import make_client
from .embedding_support import detect_content_type, pack_token_budget_batches
from .network_gate import NetworkGate
log = logging.getLogger(__name__)


class EmbeddingEngine:
    """
    Responsible ONLY for converting text into vectors.

    Tries direct CUDA via sentence-transformers first (45x faster).
    Falls back to Ollama/vLLM OpenAI-compatible /v1/embeddings endpoint.

    No indexing logic. No retrieval logic. Just embedding.
    """

    # Map Ollama model names to HuggingFace IDs for direct CUDA loading.
    # Same mapping used by HybridRAG3_Educational (vetted + QA'd).
    _OLLAMA_TO_HF = {
        "nomic-embed-text": "nomic-ai/nomic-embed-text-v1.5",
        "nomic-embed-text:latest": "nomic-ai/nomic-embed-text-v1.5",
        "nomic-embed-text-v2-moe": "nomic-ai/nomic-embed-text-v2-moe",
        "nomic-embed-text-v2-moe:latest": "nomic-ai/nomic-embed-text-v2-moe",
    }

    # Free VRAM (MB) a GPU must have before the embedder is put on it.  The
    # model needs well under 1 GB; the margin keeps it from pushing a chat
    # model that already fills the card into out-of-memory.
    _MIN_FREE_VRAM_MB = 2048

    def __init__(self, config: ModelConfig, timeout: int = 120,
                 gate: NetworkGate = None):
        self.endpoint = config.endpoint.rstrip("/")
        self.model_name = config.name
        self.dimension = config.dimension or 768
        self._gate = gate
        self._direct_model = None
        self._use_direct_cuda = False
        self._use_onnx_cpu = False
        self._cuda_batch_backoff = None
        self._cpu_fallback_tried = False
        self._api_key = getattr(config, "api_key", "") or ""

        force_http = os.getenv("JCODER_FORCE_OLLAMA_EMBED", "").lower() in ("1", "true")
        device = os.getenv("JCODER_EMBED_DEVICE", "").strip().lower()
        if device in ("http", "server", "none"):
            force_http = True
        self._http_only = force_http

        if not force_http:
            if device == "cpu":
                # Tier 2a: in-process CPU, explicitly requested.
                self._try_init_direct_cpu()
            else:
                # Tier 1: Direct CUDA (45x faster than Ollama HTTP)
                self._try_init_direct_cuda()

        # Tier 2b: ONNX CPU (3-12x faster than Ollama HTTP, no GPU needed)
        if not self._use_direct_cuda and not self._use_onnx_cpu and not force_http:
            if os.getenv("JCODER_EMBED_ONNX", "").lower() in ("1", "true"):
                self._try_init_onnx_cpu()

        # Tier 3: HTTP embedding server
        self._client = make_client(timeout_s=timeout, connect_timeout_s=10.0,
                                   for_url=self.endpoint)

        # Ollama bug #6262: batch embedding quality degrades when
        # OLLAMA_NUM_PARALLEL > 1. Set to 1 for embedding jobs.
        if not self._use_direct_cuda and not self._use_onnx_cpu:
            if "OLLAMA_NUM_PARALLEL" not in os.environ:
                os.environ["OLLAMA_NUM_PARALLEL"] = "1"

    # -- model loading ----------------------------------------------------

    def _load_sentence_transformer(self, hf_model: str, **kwargs):
        """Load ``hf_model`` from the local cache, without touching the network.

        ``SentenceTransformer(name)`` contacts huggingface.co for every file
        even when the model is fully cached, with five retries each.  Offline
        or behind a TLS-inspecting proxy that turned every engine start into
        a wait of minutes.  The cache is tried first; a download is only
        attempted when the model is genuinely absent, and can be forbidden
        with ``JCODER_EMBED_ALLOW_DOWNLOAD=0`` (or ``HF_HUB_OFFLINE=1``).
        """
        from sentence_transformers import SentenceTransformer

        # A model that could not be loaded will not load on the next attempt
        # in the same process either; do not pay for the failure again.
        failed_key = (hf_model, kwargs.get("backend", "torch"))
        if failed_key in EmbeddingEngine._unloadable:
            raise RuntimeError(EmbeddingEngine._unloadable[failed_key])

        try:
            return SentenceTransformer(hf_model, local_files_only=True,
                                       trust_remote_code=True, **kwargs)
        except Exception as cached_exc:
            first_line = str(cached_exc).strip().splitlines()[0][:200]
            offline = (
                os.getenv("HF_HUB_OFFLINE", "").lower() in ("1", "true")
                or os.getenv("JCODER_EMBED_ALLOW_DOWNLOAD", "1").lower() in ("0", "false")
            )
            reason = ""
            hub = os.getenv("HF_ENDPOINT", "https://huggingface.co")
            gate = getattr(self, "_gate", None)
            if offline:
                reason = "downloads are disabled (HF_HUB_OFFLINE / JCODER_EMBED_ALLOW_DOWNLOAD)"
            elif gate is not None and not gate.allow(hub):
                # network.mode is the user's statement of where JCoder may
                # connect; a model download is not exempt from it.
                reason = (f"the network policy (network.mode: {gate.mode}) does "
                          f"not allow {hub}")
            elif not self._hf_reachable():
                reason = "huggingface.co cannot be reached from this machine"
            if reason:
                message = (
                    f"{hf_model} is incomplete in the local Hugging Face cache "
                    f"({os.getenv('HF_HOME', '~/.cache/huggingface')}) and {reason}. "
                    f"Cache error: {first_line} "
                    f"Fix once, online: `hf download {hf_model}` (nomic models "
                    f"also need `hf download nomic-ai/nomic-bert-2048`)."
                )
                EmbeddingEngine._unloadable[failed_key] = message
                raise RuntimeError(message) from cached_exc
            log.info("%s not complete in the local cache; downloading once", hf_model)
            return SentenceTransformer(hf_model, trust_remote_code=True, **kwargs)

    _unloadable: dict = {}

    @staticmethod
    def _hf_reachable(timeout: float = 4.0) -> bool:
        """Quick check that the Hugging Face hub answers over verified TLS.

        Without it a download attempt on a machine that cannot reach the hub
        (offline, or a TLS-inspecting proxy) retries five times per file and
        takes minutes to give up.
        """
        endpoint = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        try:
            with make_client(timeout_s=timeout, connect_timeout_s=timeout,
                             retries=0) as client:
                return client.head(endpoint).status_code < 500
        except Exception as exc:
            log.debug("Hugging Face hub not reachable: %s", exc)
            return False

    @staticmethod
    def _free_vram_mb() -> dict:
        """Free memory per GPU index in MB, without creating a CUDA context.

        (Asking torch creates a context on the card, which itself takes a few
        hundred MB from whatever is already running there.)
        """
        try:
            import pynvml
            pynvml.nvmlInit()
            try:
                return {
                    i: pynvml.nvmlDeviceGetMemoryInfo(
                        pynvml.nvmlDeviceGetHandleByIndex(i)).free // (1024 * 1024)
                    for i in range(pynvml.nvmlDeviceGetCount())
                }
            finally:
                pynvml.nvmlShutdown()
        except Exception:
            pass
        try:
            import subprocess
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,memory.free",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10,
            )
            if out.returncode == 0:
                return {int(a): int(b) for a, b in
                        (line.split(",") for line in out.stdout.strip().splitlines())}
        except Exception:
            pass
        return {}

    @staticmethod
    def _remap_to_visible(free: dict) -> dict:
        """Re-key physical GPU indexes to the indexes torch will use.

        NVML and nvidia-smi number the cards physically; under
        ``CUDA_VISIBLE_DEVICES=1`` torch calls physical card 1 ``cuda:0``.
        Without this the free-memory check looked at the wrong card.
        """
        visible = os.getenv("CUDA_VISIBLE_DEVICES")
        if visible is None or not free:
            return free
        entries = [e.strip() for e in visible.split(",") if e.strip()]
        if not all(e.isdigit() for e in entries):
            return {}  # UUID form cannot be matched to an index: skip the check
        return {i: free[int(e)] for i, e in enumerate(entries) if int(e) in free}

    def _pick_cuda_device(self, torch) -> Optional[str]:
        """Choose the GPU for the embedder, or None to stay off the GPUs.

        ``JCODER_EMBED_DEVICE=cuda:N`` is honoured when that card exists.
        Otherwise the preference is cuda:1 (the project's convention: cuda:0
        is left for other work) and then any other card -- but only a card
        with enough free memory, so a machine with one GPU works and a card
        already filled by the chat model is left alone.
        """
        count = torch.cuda.device_count()
        if count < 1:
            return None
        requested = os.getenv("JCODER_EMBED_DEVICE", "").strip().lower()
        explicit = None
        if requested.startswith("cuda:") and requested[5:].isdigit():
            explicit = int(requested[5:])
            if explicit >= count:
                log.warning("JCODER_EMBED_DEVICE=%s but only %d GPU(s) present; "
                            "choosing automatically", requested, count)
                explicit = None

        need = int(os.getenv("JCODER_EMBED_MIN_FREE_MB", str(self._MIN_FREE_VRAM_MB)))
        free = self._remap_to_visible(self._free_vram_mb())
        order = [explicit] if explicit is not None else (
            ([1] if count > 1 else []) + [i for i in range(count) if i != 1])
        for idx in order:
            if not free or free.get(idx, need) >= need:
                return f"cuda:{idx}"
        log.warning(
            "No GPU has %d MB free for the embedding model (free MB: %s); "
            "not loading it on a GPU", need, free)
        return None

    def _try_init_direct_cuda(self) -> None:
        """Try to load embedding model directly on GPU via sentence-transformers.

        Bypasses Ollama HTTP layer entirely, eliminating ~150ms per-request
        overhead. If torch or sentence-transformers is not installed, or no
        CUDA GPU is available, silently falls back to Ollama HTTP path.
        Same pattern as HybridRAG3_Educational embedder (vetted).
        """
        try:
            import torch
            if not torch.cuda.is_available():
                log.debug("direct_cuda_skip: no CUDA GPU available")
                return

            hf_model = self._OLLAMA_TO_HF.get(self.model_name)
            if not hf_model:
                log.debug("direct_cuda_skip: no HF mapping for %s", self.model_name)
                return

            cuda_device = self._pick_cuda_device(torch)
            if cuda_device is None:
                return
            self._direct_model = self._load_sentence_transformer(
                hf_model, device=cuda_device)
            self._use_direct_cuda = True
            log.info(
                "Direct CUDA embedding ready: model=%s device=%s gpu=%s",
                hf_model, cuda_device,
                torch.cuda.get_device_name(int(cuda_device.split(":")[-1])),
            )
        except ImportError:
            log.debug("direct_cuda_skip: torch or sentence-transformers not installed")
        except Exception as exc:
            log.warning("direct_cuda_init_failed: %s", exc)

    def _try_init_direct_cpu(self) -> bool:
        """Load the embedding model in this process on the CPU.

        Slower than a GPU but needs no server and no VRAM, which is what is
        wanted when the GPUs are full or the chat server has no /embeddings.
        Uses the same encode path as ONNX (``_use_onnx_cpu``).
        """
        try:
            hf_model = self._OLLAMA_TO_HF.get(self.model_name)
            if not hf_model:
                log.debug("direct_cpu_skip: no HF mapping for %s", self.model_name)
                return False
            self._direct_model = self._load_sentence_transformer(hf_model, device="cpu")
            self._use_onnx_cpu = True
            log.info("In-process CPU embedding ready: model=%s", hf_model)
            return True
        except ImportError:
            log.debug("direct_cpu_skip: sentence-transformers not installed")
        except Exception as exc:
            log.warning("direct_cpu_init_failed: %s", exc)
        return False

    def _try_init_onnx_cpu(self) -> None:
        """Try ONNX CPU backend for embedding (3-12x faster than Ollama HTTP).

        Ported from HybridRAG3 (commit df8563e). Uses sentence-transformers
        with backend="onnx" and INT8 quantization. Requires onnxruntime and
        optimum to be installed (never via sentence-transformers[onnx] extra).
        """
        try:
            hf_model = self._OLLAMA_TO_HF.get(self.model_name)
            if not hf_model:
                log.debug("onnx_cpu_skip: no HF mapping for %s", self.model_name)
                return

            self._direct_model = self._load_sentence_transformer(
                hf_model, backend="onnx",
                model_kwargs={"provider": "CPUExecutionProvider"},
            )
            self._use_onnx_cpu = True
            log.info("ONNX CPU embedding ready: model=%s", hf_model)
        except ImportError:
            log.debug("onnx_cpu_skip: onnxruntime or sentence-transformers not installed")
        except Exception as exc:
            log.warning("onnx_cpu_init_failed: %s", exc)

    def _post_embeddings(self, texts: List[str]) -> np.ndarray:
        """Call the embedding endpoint once and normalize the returned vectors."""
        url = f"{self.endpoint}/embeddings"
        if self._gate:
            self._gate.guard(url)
        request = {"json": {"model": self.model_name, "input": texts}}
        if self._api_key:
            request["headers"] = {"Authorization": f"Bearer {self._api_key}"}
        response = self._client.post(url, **request)
        response.raise_for_status()

        body = response.json()
        if not isinstance(body, dict) or "data" not in body:
            raise ValueError(
                f"Embedding response missing 'data' key; got keys: "
                f"{list(body.keys()) if isinstance(body, dict) else type(body).__name__}"
            )
        data = body["data"]
        vectors = [item["embedding"] for item in sorted(data, key=lambda x: x["index"])]
        result = np.array(vectors, dtype=np.float32)

        norms = np.linalg.norm(result, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return result / norms

    @staticmethod
    def _is_context_length_error(exc: Exception) -> bool:
        """Return True for Ollama/vLLM 400s caused by oversized embedding input."""
        if not isinstance(exc, httpx.HTTPStatusError):
            return False
        response = exc.response
        if response is None or response.status_code != 400:
            return False
        body = ""
        try:
            body = response.text.lower()
        except Exception:
            return False
        return "context length" in body and "input length" in body

    def _embed_single_with_fallback(self, text: str) -> np.ndarray:
        """Retry a single oversized chunk with progressively shorter prefixes."""
        last_exc: Exception | None = None
        try:
            return self._post_embeddings([text])[0]
        except Exception as exc:
            if not self._is_context_length_error(exc):
                raise
            last_exc = exc
            log.warning(
                "Embedding input exceeded context window; retrying with truncation",
            )

        cuts = [3500, 3000, 2500, 2000, 1500, 1000, 512]
        for cut in cuts:
            if len(text) <= cut:
                continue
            try:
                return self._post_embeddings([text[:cut]])[0]
            except Exception as exc:
                if not self._is_context_length_error(exc):
                    raise
                last_exc = exc

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Embedding truncation fallback failed without an exception")

    def embed(self, texts: List[str]) -> np.ndarray:
        """
        Convert multiple text chunks into vector form.
        Returns an (N, dimension) numpy array of normalized embeddings.

        Uses token-budget dynamic batching and OOM backoff when on
        direct CUDA path (ported from HybridRAG3).
        """
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        # --- Tier 1: Direct CUDA with token-budget batching ---
        if self._use_direct_cuda and self._direct_model is not None:
            return self._direct_cuda_encode(texts)

        # --- Tier 2: ONNX CPU (3-12x faster than Ollama HTTP) ---
        if self._use_onnx_cpu and self._direct_model is not None:
            return self._onnx_cpu_encode(texts)

        # --- Tier 3: HTTP embedding server ---
        try:
            return self._post_embeddings(texts)
        except Exception as exc:
            if not self._is_context_length_error(exc):
                # --- Tier 4: no usable server -> in-process CPU, once ---
                if self._server_unusable(exc) and self._fall_back_to_cpu(exc):
                    return self._onnx_cpu_encode(texts)
                raise

        log.warning(
            "Embedding batch exceeded context window; retrying items individually",
        )
        vectors = [self._embed_single_with_fallback(text) for text in texts]
        return np.vstack(vectors)

    @staticmethod
    def _server_unusable(exc: Exception) -> bool:
        """True when the embedding server is absent or lacks the model/route.

        Covers "nothing listening", "no /embeddings route" (Strata) and
        "model not found" (an Ollama whose model store was emptied).  Other
        failures (timeouts mid-request, 5xx) are left to the caller.
        """
        if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
            return True
        if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
            return exc.response.status_code in (404, 405, 501)
        return False

    def _fall_back_to_cpu(self, cause: Exception) -> bool:
        """Switch to in-process CPU embedding after the server failed."""
        if self._cpu_fallback_tried or self._http_only:
            return False
        self._cpu_fallback_tried = True
        if os.getenv("JCODER_EMBED_CPU_FALLBACK", "1").lower() in ("0", "false"):
            return False
        log.warning(
            "Embedding server %s is not usable (%s); loading %s in this "
            "process on the CPU instead", self.endpoint, cause, self.model_name)
        return self._try_init_direct_cpu()

    def _direct_cuda_encode(self, texts: List[str]) -> np.ndarray:
        """Encode via direct CUDA with token-budget batching and OOM backoff.

        Ported from HybridRAG3 (commits 0750633, afe7877). Packs texts
        into variable-size batches to maximize GPU utilization on short
        sequences while preventing OOM on long ones.
        """
        max_batch = max(32, int(os.getenv("JCODER_EMBED_BATCH", "256")))
        token_budget = int(os.getenv("JCODER_TOKEN_BUDGET", "49152"))
        batches = pack_token_budget_batches(texts, token_budget, max_batch)

        all_results = []
        for start, end in batches:
            batch_texts = texts[start:end]
            # Start from the size that last survived an out-of-memory retry:
            # resetting to the maximum made every later batch OOM again.
            batch_size = min(max_batch, self._cuda_batch_backoff or max_batch)
            while True:
                try:
                    result = self._direct_model.encode(
                        batch_texts,
                        batch_size=batch_size,
                        show_progress_bar=len(batch_texts) > 1000,
                        convert_to_numpy=True,
                        normalize_embeddings=True,
                    )
                    all_results.append(np.asarray(result, dtype=np.float32))
                    if batch_size < max_batch:
                        self._cuda_batch_backoff = batch_size
                    break
                except RuntimeError as exc:
                    message = str(exc).lower()
                    if "out of memory" not in message or batch_size <= 32:
                        raise
                    next_batch_size = max(32, batch_size // 2)
                    log.warning(
                        "CUDA OOM backoff: %d -> %d", batch_size, next_batch_size,
                    )
                    try:
                        import torch
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                    if next_batch_size == batch_size:
                        raise
                    batch_size = next_batch_size

        return np.vstack(all_results) if all_results else np.empty(
            (0, self.dimension), dtype=np.float32,
        )

    def _onnx_cpu_encode(self, texts: List[str]) -> np.ndarray:
        """Encode via ONNX CPU backend with token-budget batching.

        Ported from HybridRAG3 (commit df8563e). 3-12x faster than
        Ollama HTTP on CPU-only machines.
        """
        max_batch = int(os.getenv("JCODER_EMBED_BATCH", "256"))
        token_budget = int(os.getenv("JCODER_TOKEN_BUDGET", "49152"))
        batches = pack_token_budget_batches(texts, token_budget, max_batch)

        all_results = []
        for start, end in batches:
            batch_texts = texts[start:end]
            result = self._direct_model.encode(
                batch_texts,
                batch_size=max_batch,
                show_progress_bar=len(batch_texts) > 1000,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            all_results.append(np.asarray(result, dtype=np.float32))

        return np.vstack(all_results) if all_results else np.empty(
            (0, self.dimension), dtype=np.float32,
        )

    def embed_single(self, text: str) -> np.ndarray:
        """Convert a single query into a vector."""
        return self.embed([text])[0]

    def close(self):
        """Release HTTP connection pool."""
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


# -----------------------------------------------------------------------
# Dual Embedding Engine
# -----------------------------------------------------------------------

class DualEmbeddingEngine:
    """Routes embedding requests to a code-specific or text-specific model.

    Satisfies the same IEmbedder protocol as EmbeddingEngine so it is a
    drop-in replacement everywhere the pipeline expects an embedder.

    Graceful degradation:
      - If both models are available, routes by content_type.
      - If only one model responds, uses it for everything.
      - If neither responds, raises on first call (same as EmbeddingEngine).
    """

    def __init__(
        self,
        config: ModelConfig,
        timeout: int = 120,
        gate: Optional[NetworkGate] = None,
    ):
        self.dimension = config.dimension or 768

        # Build per-model configs. Fall back to the primary model name
        # when a specialized model name is not configured.
        code_name = config.code_model or config.name
        text_name = config.text_model or config.name

        api_key = getattr(config, "api_key", "") or ""
        code_cfg = ModelConfig(
            name=code_name,
            endpoint=config.endpoint,
            dimension=config.dimension,
            api_key=api_key,
        )
        text_cfg = ModelConfig(
            name=text_name,
            endpoint=config.endpoint,
            dimension=config.dimension,
            api_key=api_key,
        )

        self._code_engine = EmbeddingEngine(code_cfg, timeout=timeout, gate=gate)
        if text_name == code_name:
            # One model for both roles: share the engine.  Building two
            # loaded the same weights twice (double the VRAM and start-up).
            self._text_engine = self._code_engine
        else:
            self._text_engine = EmbeddingEngine(text_cfg, timeout=timeout, gate=gate)

        # Probe availability -- set flags so we know what works.
        self._code_ok = self._probe(self._code_engine)
        self._text_ok = (self._code_ok if self._text_engine is self._code_engine
                         else self._probe(self._text_engine))

        # If neither model responds, keep both engines alive so the
        # first real call surfaces the actual HTTP error to the caller.

    # -- probing --------------------------------------------------------

    @staticmethod
    def _probe(engine: EmbeddingEngine) -> bool:
        """Send a tiny request to check model availability."""
        try:
            engine.embed(["probe"])
            return True
        except Exception:
            log.debug("Embedding engine probe failed", exc_info=True)
            return False

    # -- routing --------------------------------------------------------

    def _select_engine(self, content_type: str) -> EmbeddingEngine:
        """Pick the best available engine for the requested content type."""
        if content_type == "code":
            if self._code_ok:
                return self._code_engine
            if self._text_ok:
                return self._text_engine
            # Neither confirmed -- let the code engine try (surfaces error)
            return self._code_engine

        if content_type == "text":
            if self._text_ok:
                return self._text_engine
            if self._code_ok:
                return self._code_engine
            return self._text_engine

        # content_type == "auto" -- should not reach here, resolved earlier
        return self._code_engine if self._code_ok else self._text_engine

    def _resolve_type(self, text: str, content_type: str) -> str:
        """Resolve 'auto' to 'code' or 'text'."""
        if content_type in ("code", "text"):
            return content_type
        return detect_content_type(text)

    # -- public API (IEmbedder compatible) ------------------------------

    def embed(
        self,
        texts: List[str],
        content_type: str = "auto",
    ) -> np.ndarray:
        """Embed multiple texts, routing each to the appropriate model.

        Parameters
        ----------
        texts : list[str]
            Chunks to embed.
        content_type : str
            'code', 'text', or 'auto' (per-chunk detection).
        """
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        # Fast path: all same type -- single batch call
        if content_type in ("code", "text"):
            engine = self._select_engine(content_type)
            return engine.embed(texts)

        # Auto mode: partition, embed separately, reassemble in order
        code_idxs: List[int] = []
        text_idxs: List[int] = []
        for i, t in enumerate(texts):
            if detect_content_type(t) == "code":
                code_idxs.append(i)
            else:
                text_idxs.append(i)

        result = np.empty((len(texts), self.dimension), dtype=np.float32)

        if code_idxs:
            code_texts = [texts[i] for i in code_idxs]
            code_vecs = self._select_engine("code").embed(code_texts)
            for pos, idx in enumerate(code_idxs):
                result[idx] = code_vecs[pos]

        if text_idxs:
            text_texts = [texts[i] for i in text_idxs]
            text_vecs = self._select_engine("text").embed(text_texts)
            for pos, idx in enumerate(text_idxs):
                result[idx] = text_vecs[pos]

        return result

    def embed_single(self, text: str, content_type: str = "auto") -> np.ndarray:
        """Embed a single text with content-type routing."""
        resolved = self._resolve_type(text, content_type)
        engine = self._select_engine(resolved)
        return engine.embed_single(text)

    # -- lifecycle ------------------------------------------------------

    def close(self):
        """Release both HTTP connection pools."""
        self._code_engine.close()
        if self._text_engine is not self._code_engine:
            self._text_engine.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
