"""Shared pieces of the serving package: decode guard, text post-processing, the OpenAI-compatible request body, and
the async client call used by both the load generator and the long-form transcriber.

The request is exactly the model card's chat.completions request (the chat template renders the recommended prompt:
<nodigits><nofiller><verbatim> controls, forced 'language Bengali<asr_text>' prefix), greedy, with the per-piece
token budget of the card's decoding guard and the card's repeat collapse applied to each piece's text."""
import base64
import io
import json
import math
import re
import time

import numpy as np

SR = 16000
SPECIAL = re.compile(r"<\|[a-z_]+\|>")
# per-model tokens-per-word of the decoding guard: cap = ceil(TPW * (4 + 5.025 * seconds))
TPW = {"rumble": 1.313}
CHAT_KW = {"language": "Bengali", "digits": False, "filler": False, "verbatim": True}


def cap(seconds, tpw=1.313):
    return math.ceil(tpw * (4.0 + 5.025 * seconds))


def collapse_repeats(text):
    """Keep one copy of any 1-4 word sequence repeated 4 or more times in a row (the model card's guard)."""
    words, out, i = text.split(), [], 0
    while i < len(words):
        for n in range(1, 5):
            if i + n > len(words):
                out.append(words[i]); i += 1
                break
            k = 1
            while words[i + k * n:i + (k + 1) * n] == words[i:i + n]:
                k += 1
            if k >= 4:
                out += words[i:i + n]; i += k * n
                break
        else:
            out.append(words[i]); i += 1
    return " ".join(out)


def clean(text):
    return SPECIAL.sub("", (text or "").split("<asr_text>")[-1]).strip()


def wav16_bytes(x):
    """float32 mono 16 kHz -> PCM16 WAV bytes. Scale 32768 with clipping, so int16 sources read as i / 32768 round-trip
    bit-exactly (no re-quantisation of audio that was PCM16 already)."""
    pcm = (np.clip(np.round(x * 32768.0), -32768, 32767)).astype("<i2") if x.dtype != np.int16 else x.astype("<i2")
    buf = io.BytesIO()
    n = pcm.size * 2
    buf.write(b"RIFF" + (36 + n).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little"))
    buf.write((1).to_bytes(2, "little") + (1).to_bytes(2, "little") + SR.to_bytes(4, "little"))
    buf.write((SR * 2).to_bytes(4, "little") + (2).to_bytes(2, "little") + (16).to_bytes(2, "little"))
    buf.write(b"data" + n.to_bytes(4, "little") + pcm.tobytes())
    return buf.getvalue()


def body_for(b64_wav, seconds, model="rumble", tpw=1.313, stream=False):
    b = {"model": model, "temperature": 0, "max_tokens": cap(seconds, tpw),
         "messages": [{"role": "user", "content": [
             {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64," + b64_wav}}]}],
         "chat_template_kwargs": CHAT_KW}
    if stream:
        b["stream"] = True
        b["stream_options"] = {"include_usage": True}
    return b


async def post_piece(session, url, body, stream=False, timeout=900):
    """One request. Returns dict(text, ntok, finish, ttft_s, lat_s, ok, err). Times use time.monotonic (system-wide
    on Linux, so they are comparable across load-generator processes)."""
    import aiohttp
    t0 = time.monotonic(); ttft = None; text = ""; ntok = None; fin = None
    try:
        async with session.post(url + "/v1/chat/completions", json=body,
                                timeout=aiohttp.ClientTimeout(total=timeout)) as r:
            if r.status != 200:
                return {"ok": False, "err": f"HTTP {r.status}: {(await r.text())[:300]}", "lat_s": time.monotonic() - t0}
            if not stream:
                j = await r.json()
                ch = j["choices"][0]
                text = ch["message"]["content"] or ""; fin = ch["finish_reason"]
                ntok = int(j["usage"]["completion_tokens"])
            else:
                parts = []
                async for raw in r.content:
                    line = raw.strip()
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    j = json.loads(data)
                    if j.get("usage"):
                        ntok = int(j["usage"]["completion_tokens"])
                    for ch in j.get("choices") or []:
                        d = (ch.get("delta") or {}).get("content")
                        if d:
                            if ttft is None:
                                ttft = time.monotonic() - t0
                            parts.append(d)
                        if ch.get("finish_reason"):
                            fin = ch["finish_reason"]
                text = "".join(parts)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "err": f"{type(e).__name__}: {e}", "lat_s": time.monotonic() - t0}
    return {"ok": True, "text": clean(text), "ntok": ntok, "finish": fin, "ttft_s": ttft,
            "lat_s": time.monotonic() - t0, "t_start": t0}


def b64(b):
    return base64.b64encode(b).decode()
