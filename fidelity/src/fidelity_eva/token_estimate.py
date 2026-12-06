"""Provider-neutral input estimate; reported usage settles actual run costs."""


def estimate_llm_input_tokens(text: str) -> int:
    cjk_count = sum(1 for char in text if "\u3400" <= char <= "\u4dbf"
                    or "\u4e00" <= char <= "\u9fff" or "\uf900" <= char <= "\ufaff"
                    or "\u3040" <= char <= "\u30ff" or "\uac00" <= char <= "\ud7af")
    return max(1, cjk_count + (len(text) - cjk_count + 3) // 4)
