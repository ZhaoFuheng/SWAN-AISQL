"""Cache-key canonicalization of the recording proxy: a request the engine split for provider prompt caching
must key exactly like the unsplit body the cache recorded. Run: .venv/bin/python -m pytest serve/test_cache_key.py
(or python serve/test_cache_key.py). The server module opens its database on import, so the functions under
test are loaded from the source text instead."""
import hashlib, json, os, re

SRC = open(os.path.join(os.path.dirname(__file__), "ai_cache_server.py")).read()
NS = {"hashlib": hashlib, "json": json}
for name in ("_hash_data_url", "_merge_text_parts", "_carries_cache_fields", "_canon_user", "canon_for", "responses_to_chat", "chat_to_responses", "redact_responses", "redact_images", "key_for", "sse_data", "usage_tokens"):
    exec(re.search(r"^def %s\(.*?(?=^def |^[A-Z_]+ *=|^class )" % re.escape(name), SRC, re.S | re.M).group(0), NS)
key = lambda b: NS["key_for"](NS["redact_images"](b))
IMG = "data:image/jpeg;base64," + "QUJD" * 50
BP = {"prompt_cache_breakpoint": {"mode": "explicit"}}


def chat(content, **extra):
    return {"model": "m", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": content}], **extra}


def responses(content, **extra):
    return {"model": "m", "instructions": "s", "input": [{"role": "user", "content": content}], **extra}


def test_chat_text_split_keys_like_plain():
    plain = chat("The image fits the description: Colorbar nail lacquer")
    split = chat([{"type": "text", "text": "The image fits the description: ", **BP},
                  {"type": "text", "text": "Colorbar nail lacquer"}], prompt_cache_options={"mode": "explicit"})
    assert key(split) == key(plain)


def test_chat_image_prefix_with_text_cut_keys_like_plain():
    # the factor graph's span runs through the first side's operands: text | image | text, cut before the title
    plain = chat([{"type": "text", "text": "The image "}, {"type": "image_url", "image_url": {"url": IMG}},
                  {"type": "text", "text": " fits the description: Colorbar nail lacquer"}])
    split = chat([{"type": "text", "text": "The image "}, {"type": "image_url", "image_url": {"url": IMG}},
                  {"type": "text", "text": " fits the description: "}, {"type": "text", "text": "\n", **BP},
                  {"type": "text", "text": "Colorbar nail lacquer"}], prompt_cache_options={"mode": "explicit"})
    assert key(split) == key(plain)


def test_chat_image_ending_prefix_keys_like_plain():
    plain = chat([{"type": "text", "text": "The image "}, {"type": "image_url", "image_url": {"url": IMG}},
                  {"type": "text", "text": " depicts white socks"}])
    split = chat([{"type": "text", "text": "The image "}, {"type": "image_url", "image_url": {"url": IMG}},
                  {"type": "text", "text": "\n", **BP}, {"type": "text", "text": " depicts white socks"}])
    assert key(split) == key(plain)


def test_responses_split_keys_like_plain():
    plain = responses("Judge the report below. Is it specific? " + "lorem " * 10)
    split = responses([{"type": "input_text", "text": "Judge the report below. Is it specific? ", **BP},
                       {"type": "input_text", "text": "lorem " * 10}], prompt_cache_options={"mode": "explicit"})
    assert key(split) == key(plain)


def test_responses_image_with_text_cut_keys_like_plain():
    plain = responses([{"type": "input_text", "text": "The image "}, {"type": "input_image", "image_url": IMG},
                       {"type": "input_text", "text": " fits the description: Colorbar"}])
    split = responses([{"type": "input_text", "text": "The image "}, {"type": "input_image", "image_url": IMG},
                       {"type": "input_text", "text": " fits the description: ", **BP},
                       {"type": "input_text", "text": "Colorbar"}])
    assert key(split) == key(plain)


def test_plain_body_keeps_adjacent_text_parts():
    # a request WITHOUT cache fields (the other systems' bodies) keys on its exact part structure: LOTUS sends
    # [text, text, image, text], and its recordings are keyed on that shape
    lotus = chat([{"type": "text", "text": "Context:\n[name]: «x»"}, {"type": "text", "text": "[Images]: \n"},
                  {"type": "image_url", "image_url": {"url": IMG}}, {"type": "text", "text": "\n\nClaim: y"}])
    red = NS["redact_images"](lotus)
    assert [p.get("type") for p in red["messages"][1]["content"]] == ["text", "text", "image_url", "text"]
    assert key(lotus) != NS["key_for"](NS["redact_images"](lotus, merge=True))


def test_canon_key_is_envelope_independent():
    # the same request through chat and through the Responses API shares one canon key (exact keys differ)
    sch = {"type": "object", "properties": {"result": {"type": "boolean"}}, "required": ["result"]}
    c = {"model": "m", "temperature": 0, "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "Is it?"}],
         "response_format": {"type": "json_schema", "json_schema": {"name": "ai_filter", "strict": True, "schema": sch}}}
    r = {"model": "m", "store": False, "temperature": 0, "instructions": "S", "input": [{"role": "user", "content": "Is it?"}],
         "prompt_cache_options": {"mode": "explicit"}, "text": {"format": {"type": "json_schema", "name": "ai_filter", "strict": True, "schema": sch}}}
    assert key(c) != key(r)
    assert NS["canon_for"](NS["redact_images"](c)) == NS["canon_for"](NS["redact_images"](r))
    # with an image and a split: chat's carrier block and both split shapes fold to the same canon
    ci = chat([{"type": "text", "text": "The image "}, {"type": "image_url", "image_url": {"url": IMG}},
               {"type": "text", "text": "\n", **BP}, {"type": "text", "text": " depicts socks"}])
    ri = responses([{"type": "input_text", "text": "The image "}, {"type": "input_image", "image_url": IMG, **BP},
                    {"type": "input_text", "text": " depicts socks"}])
    ci["response_format"] = c["response_format"]; ri["text"] = r["text"]
    assert NS["canon_for"](NS["redact_images"](ci)) == NS["canon_for"](NS["redact_images"](ri))
    # a different system prompt or schema name is another request
    c2 = json.loads(json.dumps(c)); c2["messages"][0]["content"] = "T"
    assert NS["canon_for"](NS["redact_images"](c2)) != NS["canon_for"](NS["redact_images"](c))


def test_envelope_conversions_round_trip():
    resp = json.dumps({"model": "m", "output": [{"type": "reasoning", "summary": []}, {"type": "message", "role": "assistant",
                       "content": [{"type": "output_text", "text": "{\"result\": true}"}]}],
                       "usage": {"input_tokens": 8, "output_tokens": 2, "total_tokens": 10, "input_tokens_details": {"cached_tokens": 7}}})
    chat_body = json.loads(NS["responses_to_chat"](resp))
    assert chat_body["choices"][0]["message"]["content"] == "{\"result\": true}" and chat_body["usage"]["prompt_tokens"] == 8
    assert chat_body["usage"]["prompt_tokens_details"]["cached_tokens"] == 7
    back = json.loads(NS["chat_to_responses"](json.dumps(chat_body)))
    assert back["output"][0]["content"][0]["text"] == "{\"result\": true}" and back["usage"]["input_tokens"] == 8


def test_tokens_are_counted_by_price_class():
    """/cache/stats sums the answers' tokens in four counts (prompt, cached, cache-write, completion): what a
    runner prices a query from. Cached and cache-write tokens are part of the prompt tokens."""
    count = NS["usage_tokens"]
    chat_usage = {"prompt_tokens": 1047, "completion_tokens": 37, "total_tokens": 1084,
                  "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 1044, "cached_tokens": 0}}
    assert count(json.dumps({"id": "chatcmpl-1", "choices": [], "usage": chat_usage})) == (1047, 0, 1044, 37)
    assert count(json.dumps({"usage": {"prompt_tokens": 10347, "completion_tokens": 12,
                                       "prompt_tokens_details": {"cached_tokens": 3840}}})) == (10347, 3840, 0, 12)
    assert count(json.dumps({"usage": {"prompt_tokens": 3, "completion_tokens": 1}})) == (3, 0, 0, 1)
    # the Responses API names them input and output tokens
    responses_usage = {"input_tokens": 152, "output_tokens": 95, "total_tokens": 247,
                       "input_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 100, "text_tokens": None}}
    assert count(json.dumps({"object": "response", "usage": responses_usage})) == (152, 40, 100, 95)
    # a streamed answer: the usage of the last event that carries one
    streamed = ('data: {"choices":[{"delta":{"content":"x"}}],"usage":null}\n\n'
                'data: ' + json.dumps({"choices": [], "usage": chat_usage}) + '\n\ndata: [DONE]\n\n')
    assert count(streamed) == (1047, 0, 1044, 37)
    completed = ('event: response.completed\ndata: ' + json.dumps({"type": "response.completed",
                                                                  "response": {"usage": responses_usage}}) + '\n\n')
    assert count(completed) == (152, 40, 100, 95)
    # no usage, nothing to count
    assert count(json.dumps({"choices": []})) is None and count("not json") is None
    assert count('data: {"choices":[{"delta":{"content":"x"}}]}\n\ndata: [DONE]\n\n') is None


def test_a_stream_is_read_whatever_it_begins_with():
    """Server-sent events: a comment, an `id:` or a `retry:` field may come before the first `data:`; lines end
    with CR LF, LF or CR; an event's data may span lines. The same answer counts the same tokens in all of them."""
    count = NS["usage_tokens"]
    usage = {"prompt_tokens": 1000, "completion_tokens": 40, "prompt_tokens_details": {"cached_tokens": 200, "cache_write_tokens": 300}}
    first = 'data: ' + json.dumps({"choices": [{"delta": {"content": "yes"}}], "usage": None}) + "\n\n"
    last = 'data: ' + json.dumps({"choices": [], "usage": usage}) + "\n\ndata: [DONE]\n\n"
    plain = first + last
    assert count(plain) == (1000, 200, 300, 40)
    streams = {"a keep-alive comment first": ": keep-alive\n\n" + plain, "an id first": "id: 1\n" + plain,
               "a retry first": "retry: 3000\n\n" + plain, "an event name first": "event: message\n" + plain,
               "a byte order mark first": "\ufeff" + plain, "blank lines first": "\n\n" + plain,
               "no space after the colon": plain.replace("data: ", "data:"),
               "CR LF line ends": plain.replace("\n", "\r\n"), "CR line ends": plain.replace("\n", "\r"),
               "comments between the events": first + ": ping\n\n" + last,
               "no blank line between the events": plain.replace("\n\n", "\n"),
               "data over several lines": first + "data: " + json.dumps({"choices": [], "usage": usage}, indent=1).replace("\n", "\ndata: ") + "\n\n"}
    for name, stream in streams.items():
        assert count(stream) == (1000, 200, 300, 40), name
    # a line separator inside a JSON string is no line end of the stream (the text of a Responses answer)
    completed = {"type": "response.completed",
                 "response": {"output_text": "one\u2028two\x85three", "usage": {"input_tokens": 152, "output_tokens": 95}}}
    assert count(": ok\n\nevent: response.completed\ndata: " + json.dumps(completed, ensure_ascii=False) + "\n\n") == (152, 0, 0, 95)
    # no usage with a token count anywhere: not known, which is not (0, 0, 0, 0)
    for body in (first + "data: [DONE]\n\n", ": keep-alive\n\n", "", "[1, 2]", json.dumps({"usage": {}}),
                 json.dumps({"usage": {"total_tokens": 7}}), json.dumps({"usage": {"prompt_tokens": "many"}}),
                 'data: {"error": {"message": "the connection was reset"}}\n\n'):
        assert count(body) is None, body


def test_different_text_still_differs():
    assert key(chat("a b")) != key(chat("a c"))
    assert key(chat([{"type": "text", "text": "a "}, {"type": "image_url", "image_url": {"url": IMG}}])) != \
        key(chat([{"type": "text", "text": "b "}, {"type": "image_url", "image_url": {"url": IMG}}]))


def test_image_bytes_never_stored():
    red = NS["redact_images"](chat([{"type": "text", "text": "x"}, {"type": "image_url", "image_url": {"url": IMG}}]))
    assert "QUJD" not in json.dumps(red) and "sha256:" in json.dumps(red)


if __name__ == "__main__":
    for n, f in sorted(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n)
