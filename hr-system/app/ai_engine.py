"""
AI-движок. Строгие веса: Этап 1 (резюме) и Этап 2 (интервью — HR заполняет вручную).
OpenRouter для обхода geo-ограничений.
"""
import os
import json
import re
from pathlib import Path

from openai import OpenAI
from pypdf import PdfReader

_env_path = Path(__file__).resolve().parent.parent / ".env"
try:
    from dotenv import load_dotenv
    load_dotenv(_env_path)
except Exception:
    pass
if _env_path.exists():
    with open(_env_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

_or_key = os.getenv("OPENROUTER_API_KEY", "")
_openai_key = os.getenv("OPENAI_API_KEY", "")
try:
    import streamlit
    if not _or_key and hasattr(streamlit, "secrets"):
        _or_key = getattr(streamlit.secrets, "get", lambda k, d="": d)("OPENROUTER_API_KEY", "") or ""
    if not _openai_key and hasattr(streamlit, "secrets"):
        _openai_key = getattr(streamlit.secrets, "get", lambda k, d="": d)("OPENAI_API_KEY", "") or ""
except Exception:
    pass

if _or_key or ("sk-or-" in str(_openai_key)):
    _base_url = "https://openrouter.ai/api/v1"
    _api_key = _or_key or _openai_key
else:
    _base_url = None
    _api_key = _openai_key

client = OpenAI(api_key=_api_key, base_url=_base_url) if _api_key else None
GPT_MODEL = "openai/gpt-4o" if _base_url else "gpt-4o"
FALLBACK_MODEL = "openrouter/free"


def _parse_json_response(raw: str) -> dict:
    if not raw or not raw.strip():
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r'\{[\s\S]*\}', raw)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass
    return {}


def _merge_system_into_user(messages: list) -> list:
    """Для моделей без поддержки system: объединить system в первый user message."""
    out = []
    sys_parts = []
    for m in messages:
        role = (m.get("role") or "").lower()
        content = m.get("content") or ""
        if role == "system":
            sys_parts.append(content)
        elif role == "user":
            if sys_parts:
                content = "Инструкция:\n" + "\n\n".join(sys_parts) + "\n\n---\n\nЗапрос:\n" + content
                sys_parts = []
            out.append({"role": "user", "content": content})
        else:
            out.append(m)
    return out if out else [{"role": "user", "content": "\n\n".join(sys_parts)}]


def _chat(messages: list, json_mode: bool = True):
    c = client
    if not c:
        raise RuntimeError("API ключ не задан. OPENROUTER_API_KEY или OPENAI_API_KEY")

    def _do_request(msgs: list, model: str):
        kw = {"model": model, "messages": msgs}
        if json_mode:
            kw["response_format"] = {"type": "json_object"}
        return c.chat.completions.create(**kw)

    try:
        return _do_request(messages, GPT_MODEL)
    except Exception as e:
        err_str = str(e).lower()
        # Fallback при 403/404/402
        if ("403" in err_str or "404" in err_str or "402" in err_str or "permission" in err_str) and _base_url:
            try:
                return _do_request(messages, FALLBACK_MODEL)
            except Exception as e2:
                e = e2
                err_str = str(e).lower()
        # Gemma и др.: "Developer instruction is not enabled" — объединить system в user
        if "developer instruction" in err_str or "instruction is not enabled" in err_str:
            merged = _merge_system_into_user(messages)
            model = FALLBACK_MODEL if _base_url else GPT_MODEL
            return _do_request(merged, model)
        raise


def extract_text_from_pdf(uploaded_file) -> str:
    try:
        reader = PdfReader(uploaded_file)
        return "".join(p.extract_text() or "" for p in reader.pages)
    except Exception as e:
        raise ValueError(f"Ошибка чтения PDF: {e}") from e


def analyze_resume_strict(resume_text: str) -> dict:
    """
    Этап 1 — автоматический анализ резюме.
    tenure_score (0/1), career_promotions_count (int), career_score (1 если повышений > 0),
    salary_score (0/1), education_score (0/2), top_company_score (0 или 2 — только сильная компания).
    """
    if not client:
        raise RuntimeError("API ключ не задан")

    system_prompt = """Ты HR-аналитик. Оцени резюме по критериям.

1. tenure_score (0 или 1): Работа >3 лет на одном месте? Да=1, Нет=0.
2. career_promotions_count (ОБЯЗАТЕЛЬНО целое число!): Посчитай точное количество повышений в должности внутри одной компании. Каждое повышение (Junior→Middle, Middle→Senior, рост в должности) = +1. Верни ТОЛЬКО целое число: 0, 1, 2, 3... Никогда не возвращай true/false или строку — только число.
3. salary_score (0 или 1): Указана зарплата в резюме? Да=1, Нет=0.
4. education_score (0 или 2): Высшее образование? Да=2, Нет=0.
5. top_company_score (0 или 2): Компания из опыта известная/сильная (топовый бренд, крупный рынок)? Да=2, Нет=0. Если неизвестная — всегда 0.
6. hr_comment: Краткий комментарий (1-2 предложения).

Верни ТОЛЬКО JSON:
{"tenure_score": 0, "career_promotions_count": 0, "salary_score": 0, "education_score": 0, "top_company_score": 0, "hr_comment": "..."}"""

    response = _chat([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Резюме:\n{resume_text}"}
    ])
    raw = response.choices[0].message.content or ""
    r = _parse_json_response(raw)

    promotions = r.get("career_promotions_count", 0)
    if isinstance(promotions, bool):
        promotions = 1 if promotions else 0
    try:
        promotions = max(0, int(promotions))
    except (TypeError, ValueError):
        promotions = 0

    try:
        top_score = 2 if int(r.get("top_company_score", 0)) == 2 else 0
    except (TypeError, ValueError):
        top_score = 0

    return {
        "tenure_score": 1 if r.get("tenure_score") else 0,
        "career_promotions_count": promotions,
        "career_score": 1 if promotions > 0 else 0,  # для обратной совместимости с матрицей
        "salary_score": 1 if r.get("salary_score") else 0,
        "education_score": 2 if r.get("education_score") else 0,
        "top_company_score": top_score,
        "hr_comment": str(r.get("hr_comment", "")),
    }


def analyze_profile_match(resume_text: str, profile_criteria: dict | str) -> dict:
    """Сравнение с профилем должности: score 0-100, details (не менее 200 слов), red_flags, interview_questions.
    profile_criteria — dict (JSON) или строка (неструктурированный текст); ИИ понимает оба формата."""
    if not client:
        raise RuntimeError("API ключ не задан")

    if isinstance(profile_criteria, str):
        criteria_str = profile_criteria.strip() or "Критерии не заданы."
    else:
        criteria_str = json.dumps(profile_criteria, ensure_ascii=False, indent=2)
    system_prompt = f"""Сравни резюме с профилем должности. Анализ должен быть ЖЁСТКИМ и КРИТИЧНЫМ.
ЗАПРЕЩЕНО давать краткие ответы. Текст в поле details — не менее 200 слов.

ПРОФИЛЬ ДОЛЖНОСТИ:
{criteria_str}

Структура поля details (соблюдай точно):
**Сильные стороны:** (развёрнуто, с примерами из резюме)
**Риски:** (что может помешать, пробелы, несоответствия — будь критичен)
**Вывод:** (итоговая оценка, рекомендация)

ОБЯЗАТЕЛЬНО: Сгенерируй 3-5 конкретных вопросов для собеседования в поле interview_questions, чтобы проверить слабые места кандидата. Без вопросов ответ неполный.

Верни JSON:
{{
  "score": 0-100,
  "details": "текст объёмом НЕ МЕНЕЕ 200 слов со структурой Сильные стороны / Риски / Вывод",
  "red_flags": ["список стоп-факторов"],
  "interview_questions": ["вопрос 1", "вопрос 2", "вопрос 3", "вопрос 4", "вопрос 5"]
}}
Поле interview_questions — массив строк, минимум 3 вопроса. Обязательно."""

    response = _chat([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Резюме:\n{resume_text}"}
    ])
    raw = response.choices[0].message.content or ""
    r = _parse_json_response(raw)
    score = r.get("score", 0)
    if not isinstance(score, (int, float)):
        score = 0
    score = max(0, min(100, int(score)))

    iq = r.get("interview_questions")
    if not isinstance(iq, list):
        iq = []
    iq = [str(q).strip() for q in iq if q][:10]
    if not iq:
        iq = [
            "Опишите конкретный пример результата, которого вы достигли на прошлой работе.",
            "Какие метрики вы использовали для оценки своей работы? Приведите пример.",
            "Что вы знаете о нашей компании и почему хотите работать у нас?",
        ]

    return {
        "score": score,
        "details": str(r.get("details", "")),
        "red_flags": r.get("red_flags", []) if isinstance(r.get("red_flags"), list) else [],
        "interview_questions": [str(q) for q in iq[:10]],  # до 10 вопросов
    }


def parse_job_profile(text: str) -> dict:
    """Парсинг профиля должности в JSON."""
    if not client:
        raise RuntimeError("API ключ не задан")

    system_prompt = """Структурируй "Профиль должности" в JSON.
Извлеки: job_goal, key_accountabilities, formal_requirements, hard_skills, soft_skills, kpis, red_flags. Верни валидный JSON."""

    response = _chat([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Текст:\n{text}"}
    ])
    raw = response.choices[0].message.content or ""
    return _parse_json_response(raw or "{}")
