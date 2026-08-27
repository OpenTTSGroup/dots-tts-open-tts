from __future__ import annotations

import asyncio
import logging
import os
import sys
import threading
from typing import Any, AsyncIterator, Optional

import numpy as np

from app.config import Settings

log = logging.getLogger(__name__)


# dots.tts exposes its language table only inside the (non-installed) ``apps``
# package, so mirror it here. ``key`` is the engine-accepted language tag passed
# verbatim into ``runtime.generate(language=...)``; ``name`` is the display label.
SUPPORTED_LANGUAGE_CODE_BY_NAME: dict[str, str] = {
    "普通话": "ZH",
    "粤语": "口音:粤语",
    "北京话": "口音:北京官话",
    "东北话": "口音:东北话",
    "四川话": "口音:四川话",
    "闽南话": "口音:闽南话",
    "吴语": "口音:吴语",
    "英语": "EN",
    "西班牙语": "ES",
    "印地语": "HI",
    "阿拉伯语": "AR",
    "孟加拉语": "BN",
    "葡萄牙语": "PT",
    "俄语": "RU",
    "日语": "JA",
    "法语": "FR",
    "德语": "DE",
    "韩语": "KO",
    "意大利语": "IT",
    "土耳其语": "TR",
    "越南语": "VI",
    "印尼语": "ID",
    "乌尔都语": "UR",
    "波斯语": "FA",
    "泰米尔语": "TA",
    "泰卢固语": "TE",
    "菲律宾语": "FIL",
    "马来语": "MS",
    "旁遮普语": "PA",
    "马拉地语": "MR",
    "古吉拉特语": "GU",
    "马拉雅拉姆语": "ML",
    "卡纳达语": "KN",
    "波兰语": "PL",
    "乌克兰语": "UK",
    "荷兰语": "NL",
    "泰语": "TH",
    "罗马尼亚语": "RO",
    "斯瓦希里语": "SW",
    "希伯来语": "HE",
    "捷克语": "CS",
    "希腊语": "EL",
    "匈牙利语": "HU",
    "瑞典语": "SV",
    "丹麦语": "DA",
    "芬兰语": "FI",
    "书面挪威语": "NB",
    "斯洛伐克语": "SK",
    "斯洛文尼亚语": "SL",
    "塞尔维亚语": "SR",
    "波斯尼亚语": "BS",
    "克罗地亚语": "HR",
    "保加利亚语": "BG",
    "马其顿语": "MK",
    "立陶宛语": "LT",
    "拉脱维亚语": "LV",
    "爱沙尼亚语": "ET",
    "冰岛语": "IS",
    "爱尔兰语": "GA",
    "威尔士语": "CY",
    "加泰罗尼亚语": "CA",
    "加利西亚语": "GL",
    "奥克语": "OC",
    "阿斯图里亚斯语": "AST",
    "尼泊尔语": "NE",
    "信德语": "SD",
    "奥里亚语": "OR",
    "阿萨姆语": "AS",
    "普什图语": "PS",
    "缅甸语": "MY",
    "高棉语": "KM",
    "老挝语": "LO",
    "哈萨克语": "KK",
    "乌兹别克语": "UZ",
    "吉尔吉斯语": "KY",
    "塔吉克语": "TG",
    "阿塞拜疆语": "AZ",
    "格鲁吉亚语": "KA",
    "亚美尼亚语": "HY",
    "白俄罗斯语": "BE",
    "卢森堡语": "LB",
    "马耳他语": "MT",
    "毛利语": "MI",
    "南非荷兰语": "AF",
    "祖鲁语": "ZU",
    "科萨语": "XH",
    "约鲁巴语": "YO",
    "豪萨语": "HA",
    "伊博语": "IG",
    "阿姆哈拉语": "AM",
    "奥罗莫语": "OM",
    "北索托语": "NSO",
    "尼扬贾语": "NY",
    "修纳语": "SN",
    "索马里语": "SO",
    "卢干达语": "LG",
    "林加拉语": "LN",
    "卢奥语": "LUO",
    "坎巴语": "KAM",
    "翁本杜语": "UMB",
    "富拉语": "FF",
    "沃洛夫语": "WO",
    "中库尔德语": "CKB",
    "宿务语": "CEB",
    "佛得角克里奥尔语": "KEA",
    "蒙古语": "MN",
    "爪哇语": "JV",
}


def _prep_sys_path() -> None:
    """Make ``dots_tts`` importable when running from a source checkout.

    In the Docker image the engine is ``pip install``-ed so this is a no-op;
    for local development we add ``engine/src`` (and ``engine``) to sys.path.
    """
    engine_root = os.environ.get("DOTS_ROOT")
    candidates: list[str] = []
    if engine_root:
        candidates = [os.path.join(engine_root, "src"), engine_root]
    else:
        here = os.path.abspath(os.path.dirname(__file__))
        base = os.path.abspath(os.path.join(here, "..", "engine"))
        candidates = [os.path.join(base, "src"), base]
    for path in candidates:
        if os.path.isdir(path) and path not in sys.path:
            sys.path.insert(0, path)


def _pin_visible_devices(settings: Settings) -> None:
    """dots.tts' runtime auto-selects CUDA when available with no device arg.

    Honour ``DOTS_DEVICE`` / ``DOTS_CUDA_INDEX`` by constraining the visible
    devices *before* torch is imported by the engine.
    """
    if settings.dots_device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif settings.dots_device == "cuda":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(settings.dots_cuda_index)
    # "auto": leave the environment untouched.


class TTSEngine:
    """Thin async wrapper around dots.tts' ``DotsTtsRuntime``."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model_id = settings.effective_model

        _pin_visible_devices(settings)
        _prep_sys_path()

        from dots_tts.runtime import DotsTtsRuntime

        log.info(
            "loading dots.tts model=%s precision=%s optimize=%s max_generate_length=%d",
            self._model_id,
            settings.dots_dtype,
            settings.dots_optimize,
            settings.dots_max_generate_length,
        )
        self._runtime = DotsTtsRuntime.from_pretrained(
            self._model_id,
            precision=settings.dots_dtype,
            optimize=settings.dots_optimize,
            max_generate_length=settings.dots_max_generate_length,
        )
        self._sample_rate = int(self._runtime.sample_rate)
        self._device = str(self._runtime.device)

    # --- Introspection --------------------------------------------------------

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def device(self) -> str:
        return self._device

    @property
    def dtype_str(self) -> str:
        return self._settings.dots_dtype

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def builtin_voices_list(self) -> list[str]:
        # dots.tts ships no built-in speakers; it is a clone-only engine.
        return []

    def list_languages(self) -> list[tuple[str, str]]:
        items: list[tuple[str, str]] = [
            ("auto_detect", "Auto-detect (infer from text)")
        ]
        items.extend(
            (code, name) for name, code in SUPPORTED_LANGUAGE_CODE_BY_NAME.items()
        )
        return items

    # --- Generation kwargs ----------------------------------------------------

    def _gen_kwargs(
        self,
        *,
        num_steps: Optional[int],
        guidance_scale: Optional[float],
        speaker_scale: Optional[float],
        ode_method: Optional[str],
    ) -> dict[str, Any]:
        s = self._settings
        return {
            "num_steps": num_steps if num_steps is not None else s.dots_num_steps,
            "guidance_scale": (
                guidance_scale
                if guidance_scale is not None
                else s.dots_guidance_scale
            ),
            "speaker_scale": (
                speaker_scale if speaker_scale is not None else s.dots_speaker_scale
            ),
            "ode_method": (
                ode_method if ode_method is not None else s.dots_ode_method
            ),
        }

    @staticmethod
    def _to_mono_f32(audio: Any) -> np.ndarray:
        arr = audio.detach().float().cpu().squeeze().numpy()
        if arr.ndim > 1:
            arr = arr.reshape(-1)
        return arr.astype(np.float32, copy=False)

    # --- Non-streaming synthesis ---------------------------------------------

    async def synthesize_clone(
        self,
        text: str,
        *,
        ref_audio: str,
        ref_text: str,
        ref_mtime: Optional[float] = None,  # noqa: ARG002 - runtime has no prompt cache
        instructions: Optional[str] = None,
        speed: float = 1.0,
        language: Optional[str] = None,
        num_steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        speaker_scale: Optional[float] = None,
        ode_method: Optional[str] = None,
        normalize_text: Optional[bool] = None,
        template_name: Optional[str] = None,
        **_: object,
    ) -> np.ndarray:
        if instructions:
            log.warning("instructions ignored: dots.tts has no instruct conditioning")
        if speed != 1.0:
            log.warning("speed ignored: dots.tts has no speed control")

        kwargs = self._gen_kwargs(
            num_steps=num_steps,
            guidance_scale=guidance_scale,
            speaker_scale=speaker_scale,
            ode_method=ode_method,
        )

        def _run() -> np.ndarray:
            result = self._runtime.generate(
                text=text,
                prompt_audio_path=ref_audio,
                prompt_text=ref_text or "",
                language=language,
                template_name=template_name,
                normalize_text=bool(normalize_text),
                **kwargs,
            )
            return self._to_mono_f32(result["audio"])

        return await asyncio.to_thread(_run)

    # --- Streaming synthesis --------------------------------------------------

    async def synthesize_realtime(
        self,
        text: str,
        *,
        ref_audio: str,
        ref_text: str,
        ref_mtime: Optional[float] = None,  # noqa: ARG002 - runtime has no prompt cache
        instructions: Optional[str] = None,
        speed: float = 1.0,
        language: Optional[str] = None,
        num_steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        speaker_scale: Optional[float] = None,
        ode_method: Optional[str] = None,
        normalize_text: Optional[bool] = None,
        template_name: Optional[str] = None,
        **_: object,
    ) -> AsyncIterator[np.ndarray]:
        if instructions:
            log.warning("instructions ignored in stream: dots.tts has no instruct conditioning")
        if speed != 1.0:
            log.warning("speed ignored in stream: dots.tts has no speed control")

        kwargs = self._gen_kwargs(
            num_steps=num_steps,
            guidance_scale=guidance_scale,
            speaker_scale=speaker_scale,
            ode_method=ode_method,
        )

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue(maxsize=4)
        sentinel = object()

        def _producer() -> None:
            try:
                stream = self._runtime.generate_stream(
                    text=text,
                    prompt_audio_path=ref_audio,
                    prompt_text=ref_text or "",
                    language=language,
                    template_name=template_name,
                    normalize_text=bool(normalize_text),
                    **kwargs,
                )
                for chunk in stream:
                    arr = self._to_mono_f32(chunk)
                    asyncio.run_coroutine_threadsafe(queue.put(arr), loop).result()
            except Exception as exc:  # pragma: no cover - surfaced via stream
                log.exception("streaming producer failed")
                try:
                    asyncio.run_coroutine_threadsafe(queue.put(exc), loop).result()
                except Exception:
                    pass
            finally:
                try:
                    asyncio.run_coroutine_threadsafe(
                        queue.put(sentinel), loop
                    ).result()
                except Exception:
                    pass

        thread = threading.Thread(target=_producer, name="dots-tts-stream", daemon=True)
        thread.start()

        try:
            while True:
                item = await queue.get()
                if item is sentinel:
                    return
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            while not queue.empty():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
