"""A short recursive character splitter (no overlap): split on the coarsest separator that works, then merge pieces."""


def recursive_split(text, chunk_size=300, separators=("\n\n", "\n", ". ", " ", "")):
    if len(text) <= chunk_size:
        return [text]
    sep = next((s for s in separators if s == "" or s in text), "")
    parts = text.split(sep) if sep else list(text)
    chunks, cur = [], ""
    for part in parts:
        piece = part if not cur else cur + sep + part
        if len(piece) <= chunk_size:
            cur = piece
            continue
        if cur:
            chunks.append(cur)
        if len(part) > chunk_size:
            chunks.extend(recursive_split(part, chunk_size, separators[separators.index(sep) + 1:] if sep in separators else ("",)))
            cur = ""
        else:
            cur = part
    if cur:
        chunks.append(cur)
    return chunks
