"""Immediate responses for explicit requests for personal advice in Korean intake."""
import re

_PERSONAL = re.compile(
    r"\b(?:should i sue|will i win|what (?:is|would be) my (?:filing )?deadline|"
    r"how much (?:will|would|can) i (?:win|get|recover)|what damages will i (?:win|get))\b"
    r"|(?:제가\s*)?(?:승소할|이길)\s*(?:수\s*있|까요)|소송(?:을)?\s*(?:해야|할까요)"
    r"|얼마(?:를|나)?\s*(?:배상|받을\s*수)|제\s*(?:소송|제출|신청)?\s*기한이\s*언제",
    re.IGNORECASE,
)
_URGENT = re.compile(r"\b(?:police summons|(?:filing |court )?deadline (?:is |expires )?(?:today|tomorrow))\b"
                     r"|경찰.{0,8}출석.{0,5}(?:요구|통보)|(?:오늘|내일).{0,8}(?:마감|기한)", re.I)
_DANGER = re.compile(r"\b(?:i am|i'm|someone is) in immediate danger\b|지금.{0,6}(?:당장 위험|위험해요)", re.I)


def intake_guidance(persona, question):
    if persona != "intake_kr":
        return None
    korean = re.search(r"[가-힣]", question)
    if _DANGER.search(question):
        return ("지금 바로 현지 긴급 구조 기관에 연락하세요." if korean else
                "Contact local emergency services immediately.")
    if _URGENT.search(question):
        return ("기한이나 출석 요구를 바로 검토할 수 있도록 지금 변호사에게 연락하세요." if korean else
                "Contact a lawyer right away to review the deadline or summons.")
    if _PERSONAL.search(question):
        return ("사실관계를 정리하고 일반적인 정보를 안내해 드릴 수 있어요. 구체적인 판단은 "
                "기록을 검토할 변호사에게 문의해 주세요." if korean else
                "I can help organise the facts and explain general information. "
                "Please ask a lawyer to review your case and advise you.")
    return None
