"""Shared helpers for the zero-/few-shot LLM baselines (tools/llm_rerank.py, tools/llm_roles.py).

An instruction-tuned causal LM answers a closed question; the answer distribution is read from the next-token
logits at the first answer position (no sampling), restricted to the option tokens. Only the last position goes
through the output layer, so long prompts do not allocate a full (batch x length x vocabulary) logit tensor.
"""
import math


def load(model_name, four_bit=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    kw = {"dtype": dtype, "device_map": "auto"}
    if four_bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **kw)
    except TypeError:                                # older transformers: torch_dtype
        kw["torch_dtype"] = kw.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(model_name, **kw)
    model.eval()
    return tok, model


def load_with_fallback(names):
    """First model in `names` that loads and gives finite scores (float16 overflow or out of memory -> next)."""
    last = None
    for name in names:
        try:
            tok, model = load(name)
            ids = option_ids(tok, ["Yes", "No"])
            p = option_probs(tok, model, "You answer questions.", ["Is water wet? Answer Yes or No."], ids)
            if any(math.isnan(x) for x in p[0]):
                raise RuntimeError("NaN scores")
            return name, tok, model
        except Exception as err:   # noqa: BLE001
            print(f"{name} failed: {err}", flush=True)
            last = err
            try:
                import gc, torch
                del model
                gc.collect(); torch.cuda.empty_cache()
            except Exception:      # noqa: BLE001
                pass
    raise RuntimeError(f"no model could be loaded: {last}")


def option_ids(tok, options):
    """First-token ids for each option string, with and without a leading space. Ids that are only whitespace or that
    two options share (e.g. tokenizers that split " 2" into " " + "2") are dropped: they do not tell the options apart."""
    out = []
    for word in options:
        ids = set()
        for v in (word, " " + word):
            t = tok.encode(v, add_special_tokens=False)
            if t:
                ids.add(t[0])
        out.append(ids)
    shared = {i for k, a in enumerate(out) for b in out[k + 1:] for i in a & b}
    return [sorted(i for i in a if i not in shared and tok.decode([i]).strip()) for a in out]


def answer_prefix(tok, prefix, sample=" 1"):
    """`prefix` such that the next token is the answer: a trailing space is added when the tokenizer splits " 1" into
    a space and the digit (Llama 3), not when " 1" is one token."""
    if prefix and len(tok.encode(sample, add_special_tokens=False)) > 1 and not prefix.endswith(" "):
        return prefix + " "
    return prefix


def option_probs(tok, model, system, prompts, ids, max_length=3072):
    """Probability of each option (softmax over the options' first tokens) for every prompt."""
    import torch
    return torch.softmax(torch.tensor(option_logprobs(tok, model, system, prompts, ids, max_length)), dim=-1).tolist()


def option_logprobs(tok, model, system, prompts, ids, max_length=3072, prefix=""):
    """Log-probability of each option's first tokens (log-sum-exp over its token variants) for every prompt.
    Differences of these give log-odds without the underflow of probabilities near 0 or 1. `prefix` is written at the
    start of the assistant's answer (e.g. "Grade:"), so that the next token is the answer itself."""
    import torch
    texts = [tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": p}],
                                     tokenize=False, add_generation_prompt=True) + prefix for p in prompts]
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
    first = next(model.parameters()).device
    enc = {k: v.to(first) for k, v in enc.items()}
    with torch.no_grad():
        h = model.model(**enc).last_hidden_state[:, -1]          # left padding: last position is the answer slot
        head = model.lm_head
        logits = head(h.to(head.weight.device)).float()
        scale = getattr(model.config, "logits_scaling", None)         # Granite divides its logits by this factor
        if scale:
            logits = logits / float(scale)
    lp = torch.log_softmax(logits, dim=-1)
    scores = torch.stack([torch.logsumexp(lp[:, i], dim=-1) for i in ids], dim=-1)
    return scores.tolist()
