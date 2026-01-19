from utils import label_to_id

def infer_text_columns(ds):
    cols = set(ds.column_names)
    has_pair = ("premise" in cols and "hypothesis" in cols)
    has_claim = ("claim" in cols)
    return has_pair, has_claim

def extract_display_text(ex, swap_pair, claim_only_from_pair):
    """Used in main loop to fill the CSV text column."""
    # Prefer a short "claim" display when possible
    if "claim" in ex:
        return ex["claim"]
    if "premise" in ex and "hypothesis" in ex:
        # after swapping, hypothesis_text is the short claim
        if swap_pair:
            short_claim = ex["premise"]
            long_ctx = ex["hypothesis"]
        else:
            short_claim = ex["hypothesis"]
            long_ctx = ex["premise"]
        return short_claim if claim_only_from_pair == "premise" else long_ctx
    if "text" in ex:
        return ex["text"]
    return ""

def preprocess(examples, tokenizer, max_len, use_pair, swap_pair, claim_only_from_pair):
    """
    - If use_pair and premise+hypothesis exist: tokenize as sentence pair.
    - Else: tokenize single text.
    swap_pair=1 means: treat `hypothesis` column as premise (long evidence) and `premise` as hypothesis (short claim).
    """
    cols = examples.keys()

    def get_pair():
        if "premise" not in cols or "hypothesis" not in cols:
            raise KeyError("Expected premise/hypothesis columns but they were not found.")
        if swap_pair:
            # Correct swapped naming
            premise_text = examples["hypothesis"]
            hypothesis_text = examples["premise"]
        else:
            premise_text = examples["premise"]
            hypothesis_text = examples["hypothesis"]
        return premise_text, hypothesis_text

    # Build tokenization
    if use_pair and ("premise" in cols and "hypothesis" in cols):
        p, h = get_pair()
        toks = tokenizer(p, h, truncation=True, max_length=max_len)
    else:
        if "claim" in cols:
            text = examples["claim"]
        elif "premise" in cols and "hypothesis" in cols:
            # single-seq fallback: use one side of the pair
            p, h = get_pair()
            if claim_only_from_pair == "premise":
                text = h  # the short claim after swap (hypothesis_text)
            else:
                text = p  # the long evidence after swap (premise_text)
        elif "text" in cols:
            text = examples["text"]
        else:
            raise KeyError(f"Could not find suitable text columns. Available: {list(cols)}")
        toks = tokenizer(text, truncation=True, max_length=max_len)

    # Labels
    if "label" in cols:
        y = [label_to_id(v) for v in examples["label"]]
        toks["labels"] = y
    elif "gold_label" in cols:
        y = [label_to_id(v) for v in examples["gold_label"]]
        toks["labels"] = y
    else:
        # unlabeled split
        toks["labels"] = [-1] * len(next(iter(examples.values())))

    return toks
