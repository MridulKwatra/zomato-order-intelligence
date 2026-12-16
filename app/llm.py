"""Local instruction-tuned model (Qwen 2.5, 0.5B) through Hugging Face transformers, greedy decoding."""
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
_cache = {}


def _load():
    if "model" not in _cache:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.manual_seed(42)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device)
        model.eval()
        _cache.update(tok=tok, model=model, torch=torch, device=device)
    return _cache["tok"], _cache["model"], _cache["torch"], _cache["device"]


def available():
    """True if the local model can be loaded (used to choose between the model and the stub)."""
    try:
        _load()
        return True
    except Exception:
        return False


def generate(prompt, max_new_tokens=32):
    """Deterministic greedy decoding (do_sample=False; no temperature is passed)."""
    tok, model, torch, device = _load()
    messages = [{"role": "user", "content": prompt}]
    # transformers 5.x: apply_chat_template returns a BatchEncoding, so ask for a dict and pass it as **inputs
    inputs = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                     return_dict=True, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    new = out[0][inputs["input_ids"].shape[1]:]
    return tok.decode(new, skip_special_tokens=True).strip()
