"""HTTP client pieces shared by loadgen.py and longform_run.py.

Two request kinds, each model's own documented OpenAI-compatible path on vLLM 0.34:
  rumble     POST /v1/chat/completions: the Rumble model card's chat request (rumble_common.body_for: WAV bytes as a base64
             data URI, greedy, token budget ceil(1.313 * (4 + 5.025 s)), chat_template_kwargs language/digits/filler/verbatim)
  transcribe POST /v1/audio/transcriptions (multipart: the WAV file, language=bn, temperature=0,
             max_completion_tokens = the model's accuracy-decode cap: 500 Voxtral, 444 Whisper). vLLM builds the same
             prompt the offline accuracy decoders use (Voxtral: mistral_common encode_transcription(language="bn");
             Whisper: <|startoftranscript|><|bn|><|transcribe|><|notimestamps|>).
Every request streams (SSE) so time-to-first-token, finish reason and completion tokens are known for every kind. A request
counts as successful only with HTTP 200, no SSE error object and a terminal finish_reason.
Bodies are bytes built before timing starts (load test) or when a piece's request starts (long-form)."""
import json
import os
import time
import uuid

CAPS = {"voxtral": 500, "whisper": 444}


def transcribe_body(wav_bytes, max_tokens, model="rumble", stream=True):
    b = "bnd" + uuid.uuid4().hex
    while b.encode() in wav_bytes:
        b = "bnd" + uuid.uuid4().hex
    fields = {"model": model, "language": "bn", "temperature": "0", "max_completion_tokens": str(max_tokens),
              "response_format": "json"}
    if stream:
        fields.update(stream="true", stream_include_usage="true")
    parts = [f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields.items()]
    parts.append(f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
                 f'Content-Type: audio/wav\r\n\r\n'.encode() + wav_bytes + b"\r\n")
    parts.append(f"--{b}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={b}"


def rumble_body(wav_bytes, seconds, tpw=1.313, model="rumble", stream=True):
    import rumble_common as RC
    return json.dumps(RC.body_for(RC.b64(wav_bytes), seconds, model=model, tpw=tpw, stream=stream)).encode(), \
        "application/json"


async def post(sess, server, kind, body, ctype, stream=True, timeout=1200):
    """One request -> dict(ok, text, ntok, finish, ttft_s, lat_s, t_start[, err]) (rumble_common.post_piece's fields).
    Times are time.monotonic (system-wide on Linux, comparable across load-generator processes)."""
    import aiohttp
    import rumble_common as RC
    path = "/v1/chat/completions" if kind == "rumble" else "/v1/audio/transcriptions"
    t0 = time.monotonic(); ttft = None; text = ""; ntok = None; fin = None
    try:
        async with sess.post(server + path, data=body, headers={"Content-Type": ctype},
                             timeout=aiohttp.ClientTimeout(total=timeout)) as r:
            if r.status != 200:
                return {"ok": False, "err": f"HTTP {r.status}: {(await r.text())[:300]}", "t_start": t0,
                        "lat_s": time.monotonic() - t0}
            if not stream:
                j = await r.json()
                if kind == "rumble":
                    ch = j["choices"][0]; text = ch["message"]["content"] or ""; fin = ch["finish_reason"]
                    ntok = int(j["usage"]["completion_tokens"])
                else:
                    text = j.get("text") or ""
            else:
                parts, done, serr = [], False, None
                async for raw in r.content:
                    line = raw.strip()
                    if not line.startswith(b"data:"):
                        continue
                    d = line[5:].strip()
                    if d == b"[DONE]":
                        done = True
                        break
                    try:
                        j = json.loads(d)
                    except ValueError:
                        serr = f"undecodable SSE data: {d[:120]!r}"; break
                    if j.get("error") is not None or j.get("object") == "error":
                        serr = f"SSE error: {str(j.get('error') or j)[:300]}"; break
                    if j.get("usage") and j["usage"].get("completion_tokens") is not None:
                        ntok = int(j["usage"]["completion_tokens"])
                    for ch in j.get("choices") or []:
                        t = (ch.get("delta") or {}).get("content")
                        if t:
                            if ttft is None:
                                ttft = time.monotonic() - t0
                            parts.append(t)
                        if ch.get("finish_reason"):
                            fin = ch["finish_reason"]
                text = "".join(parts)
                # success needs the terminal event: a finish_reason (vLLM sends it on the last choice chunk) and no
                # error object; a clean EOF or [DONE] without a finish_reason is a failed request, not a transcript
                if serr or fin is None:
                    return {"ok": False, "err": serr or f"stream ended without a finish_reason (done={done})",
                            "t_start": t0, "lat_s": time.monotonic() - t0, "text": text}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "err": f"{type(e).__name__}: {e}", "t_start": t0, "lat_s": time.monotonic() - t0}
    text = RC.clean(text) if kind == "rumble" else text.strip()
    return {"ok": True, "text": text, "ntok": ntok, "finish": fin, "ttft_s": ttft, "lat_s": time.monotonic() - t0,
            "t_start": t0}
