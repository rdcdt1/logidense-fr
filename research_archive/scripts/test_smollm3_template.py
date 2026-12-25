from transformers import AutoTokenizer
import os

tok = AutoTokenizer.from_pretrained(os.path.expanduser("~/models/SmolLM3-3B"))
msgs = [{"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "4"}]
for kw in [{}, {"enable_thinking": True}, {"enable_thinking": False}]:
    try:
        t = tok.apply_chat_template(msgs, tokenize=False,
                                    add_generation_prompt=True, **kw)
        print("KW", kw, "OK len", len(t))
        print(repr(t[:250]))
    except Exception as e:
        print("KW", kw, "ERR", type(e).__name__, str(e)[:150])