"""Keep explicitly behavioral observations separate from presence questions."""
import re


def split_presence_questions(questions):
    """Unknown or mixed questions remain blockers; only clear detail notes move.

    This classifies review notes, never source correspondence or call evidence.
    """
    unresolved, observations = [], []
    essential = re.compile(
        r"\b(definition|defined|invoked|called|registration|register(?:ed)?|entry|route|"
        r"correspond(?:ence|ing|s)?|responsibility|responsible|ownership|subsystem|identity)\b|"
        r"\b(?:which|where|whether).*\b(?:function|caller|call)\b|"
        r"\bcaller.*\b(?:unknown|unread|unconfirmed|unclear)|"
        r"\b(?:unknown|unread|unconfirmed|unclear).*\b(?:caller|call)\b|"
        r"\u662f\u5426.*(?:\u8c03\u7528|\u6ce8\u518c|\u5b9a\u4e49|\u5bf9\u5e94)|(?:\u54ea\u4e2a|\u4f55\u5904|\u54ea\u91cc).*(?:\u51fd\u6570|\u8c03\u7528)|"
        r"\u8c03\u7528\u8005|\u8c03\u7528\u5173\u7cfb|\u8c03\u7528\u76ee\u6807|\u8c03\u7528\u8bc1\u636e|\u8d23\u4efb|\u51fd\u6570\u5b9a\u4e49|\u51fd\u6570\u7528\u9014|\u529f\u80fd\u5bf9\u5e94|\u5f52\u5c5e|\u5165\u53e3|\u8def\u7531",
        re.I,
    )
    detail = re.compile(
        r"consum(?:e[ds]?|ption|ing)|producer.to.consumer|data.flow|numerical|precision|"
        r"threshold|formula|parameter.use|input.use|ignored.input|constant.return|"
        r"output.*(?:used|usable|correct)|result.*(?:used|correct)|"
        r"\u7ed3\u679c\u6d88\u8d39|\u8f93\u51fa\u6d88\u8d39|\u6d88\u8d39\u7ed3\u679c|\u7ed3\u679c.*(?:\u4f7f\u7528|\u6b63\u786e|\u6d88\u8d39)|\u8f93\u51fa.*(?:\u4f7f\u7528|\u6b63\u786e|\u6d88\u8d39)|"
        r"\u6570\u636e\u6d41|\u6570\u503c|\u7cbe\u5ea6|\u9608\u503c|\u516c\u5f0f|\u53c2\u6570.*\u4f7f\u7528|\u8f93\u5165.*\u4f7f\u7528|\u5e38\u91cf\u8fd4\u56de",
        re.I,
    )
    detail_kinds = {"behavior", "behavioral_correctness", "numerical_correctness",
                    "result_consumption", "output_use", "data_flow", "precision"}
    for question in questions:
        text = question if isinstance(question, str) else question.get("text", "") if isinstance(question, dict) else ""
        kind = question.get("kind", "") if isinstance(question, dict) else ""
        if isinstance(text, str) and text.strip() and not essential.search(text) and (kind in detail_kinds or detail.search(text)):
            observations.append(text)
        else:
            unresolved.append(question)
    return unresolved, observations
