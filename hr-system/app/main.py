# Корень проекта в PYTHONPATH (для from app.xxx)
import sys
from pathlib import Path
_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

# Загрузка .env до импортов
import os
import hashlib
import io
import re
import secrets
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime
from typing import cast, Any

_env = Path(__file__).resolve().parent.parent / ".env"
if _env.exists():
    with open(_env, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

import streamlit as st
import pandas as pd
from sqlalchemy import text
from app.database import engine, SessionLocal
from app import models, ai_engine

st.set_page_config(page_title="HR ATS System", layout="wide")


def _init_db():
    with engine.connect() as conn:
        conn.execute(text("CREATE SCHEMA IF NOT EXISTS hr_schema"))
        conn.commit()
    models.Base.metadata.create_all(bind=engine)


# Инициализация БД (с таймаутом 10 сек — иначе страница зависает)
try:
    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(_init_db)
        fut.result(timeout=10.0)
except FuturesTimeoutError:
    st.error(
        "**Подключение к БД превысило 10 сек.** С вашего ПК PostgreSQL 192.168.90.10 недоступен.\n\n"
        "1. Выполните миграцию в DBeaver (подключены к этой БД): см. файл DBEAVER_INSTRUCTIONS.txt\n"
        "2. Проверьте VPN/сеть.\n"
        "3. Перезапустите приложение."
    )
    st.stop()
except Exception as e:
    st.error(f"Ошибка БД: {e}")
    st.stop()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def check_login(username: str, password: str, db=None) -> models.User | None:
    """Проверка логина по таблице User."""
    _db = db or next(get_db())
    try:
        user = _db.query(models.User).filter(models.User.username == username).first()
        if user is None:
            return None
        expected_hash = hash_password(password)
        if str(user.password_hash) != expected_hash:
            return None
        return user
    finally:
        if db is None:
            _db.close()


def get_user_by_token(token: str, db=None) -> models.User | None:
    """Получить пользователя по auth_token (для «Запомнить меня»)."""
    if not token or not token.strip():
        return None
    _db = db or next(get_db())
    try:
        return _db.query(models.User).filter(models.User.auth_token == token.strip()).first()
    finally:
        if db is None:
            _db.close()


def create_auth_token(user: models.User, db) -> str:
    """Сгенерировать токен и сохранить в User.auth_token."""
    token = secrets.token_urlsafe(32)
    user.auth_token = token  # type: ignore[assignment]
    db.commit()
    return token


def get_vacancies_for_user(db, user_id: int, role: str):
    """Admin — все вакансии; HR — только свои."""
    q = db.query(models.Vacancy)
    if role == models.UserRole.HR.value:
        q = q.filter(models.Vacancy.owner_id == user_id)
    return q.all()


def _stage1_sum(s1: dict, career_promotions: int = 0) -> float:
    """Этап 1: Опыт 1, Карьера 1*N повышений, ЗП 1, ВУЗ 2, ТопКомп 2."""
    promotions_score = min(10, max(0, int(career_promotions)))  # 1 балл за каждое повышение, макс 10
    return (
        (1 if s1.get("tenure_score") else 0)
        + promotions_score
        + (1 if s1.get("salary_score") else 0)
        + (2 if s1.get("education_score") else 0)
        + (2 if s1.get("top_company_score") == 2 else 0)
    )


def _stage2_sum(s2: dict, metrics_examples: int = 0, metrics_complexity: int = 0) -> float:
    """Этап 2: Дети 1, Машина 1, Языки 0/1/2, Boss 2, Помнит 2, Знает 2. Метрики: examples 0-1 + complexity 0-2 = max 3."""
    lang = s2.get("languages", 0)
    try:
        lang = 2 if int(lang) == 2 else (1 if int(lang) == 1 else 0)
    except (TypeError, ValueError):
        lang = 0
    met_ex = metrics_examples if metrics_examples in (0, 1) else 0
    met_cx = metrics_complexity if metrics_complexity in (0, 2) else 0
    metrics_total = met_ex + met_cx
    return (
        (1 if s2.get("has_children") else 0)
        + (1 if s2.get("has_car") else 0)
        + lang
        + (2 if s2.get("boss_knows") == 2 else 0)
        + (2 if s2.get("remembers_vacancy") == 2 else 0)
        + (2 if s2.get("knows_company") == 2 else 0)
        + metrics_total
    )


def _norm(val: Any, allowed: tuple) -> int:
    """Привести значение к int из допустимого множества. pd.NA/NaN → allowed[0]."""
    try:
        if val is None:
            return allowed[0]
        if isinstance(val, float) and val != val:  # NaN
            return allowed[0]
        v = int(float(val))
        return v if v in allowed else allowed[0]
    except (TypeError, ValueError):
        return allowed[0]


def _to_int(val: Any, lo: int = 0, hi: int = 10) -> int:
    """Безопасно преобразовать в целое число в диапазоне [lo, hi]."""
    try:
        if val is None:
            return lo
        if isinstance(val, float) and val != val:
            return lo
        return max(lo, min(hi, int(float(val))))
    except (TypeError, ValueError):
        return lo


def _safe_sheet_name(name: str, max_len: int = 31) -> str:
    return re.sub(r'[\\/*?:\[\]]', '', str(name).strip())[:max_len] or "Лист"


def _kpis_to_readable(kpis: Any) -> str:
    """Преобразовать kpis (JSON list/dict) в читаемый текст. Формат: Категория:\n- Метрика 1\n- Метрика 2\n\n"""
    if kpis is None:
        return ""
    if isinstance(kpis, str):
        return kpis.strip()
    if isinstance(kpis, list):
        lines: list[str] = []
        for item in kpis:
            if isinstance(item, dict):
                cat = str(item.get("category") or item.get("name") or "KPI").strip()
                m = item.get("metrics") or item.get("items") or item.get("metric")
                if isinstance(m, list):
                    if cat:
                        lines.append(f"{cat}:")
                    for x in m:
                        lines.append(f"- {str(x).strip()}")
                    if lines:
                        lines.append("")
                elif m is not None:
                    lines.append(f"{cat}:\n- {str(m).strip()}\n")
                else:
                    lines.append(f"{cat}:\n")
            elif isinstance(item, str):
                lines.append(f"- {item.strip()}")
            else:
                lines.append(f"- {str(item).strip()}")
        return "\n".join(lines).strip()
    if isinstance(kpis, dict):
        lines = []
        for k, v in kpis.items():
            lines.append(f"{str(k).strip()}:")
            if isinstance(v, list):
                for x in v:
                    lines.append(f"- {str(x).strip()}")
            else:
                lines.append(f"- {str(v).strip()}")
            lines.append("")
        return "\n".join(lines).strip()
    return str(kpis)


def _criteria_to_text(criteria: dict) -> tuple[str, str, str, str]:
    """Извлечь поля из profile_criteria_json для отображения в форме."""
    if not isinstance(criteria, dict):
        return "", "", "", ""
    job_goal = criteria.get("job_goal") or ""
    hard = criteria.get("hard_skills") or []
    soft = criteria.get("soft_skills") or []
    kpis = criteria.get("kpis")
    if isinstance(job_goal, list):
        job_goal = "\n".join(str(x) for x in job_goal)
    job_goal = str(job_goal).strip()
    hard_str = ", ".join(str(x).strip() for x in (hard if isinstance(hard, list) else [hard])) if hard else ""
    soft_str = ", ".join(str(x).strip() for x in (soft if isinstance(soft, list) else [soft])) if soft else ""
    kpis_str = _kpis_to_readable(kpis) if kpis is not None else ""
    return job_goal, hard_str, soft_str, kpis_str


def _text_to_criteria(job_goal: str, hard_str: str, soft_str: str, kpis_str: str, base: dict) -> dict:
    """Собрать profile_criteria_json из текстов формы. KPIs сохраняем как текст (ИИ понимает неструктурированный ввод)."""
    out = dict(base) if isinstance(base, dict) else {}
    out["job_goal"] = job_goal.strip() or out.get("job_goal", "")
    out["hard_skills"] = [x.strip() for x in hard_str.split(",") if x.strip()]
    out["soft_skills"] = [x.strip() for x in soft_str.split(",") if x.strip()]
    out["kpis"] = kpis_str.strip()
    return out


def _compute_row_total(row: pd.Series, profile_score_val: float) -> float:
    """Пересчёт ОБЩЕГО БАЛЛА по строгой формуле из значений строки."""
    exp = _norm(row.get("Опыт"), (0, 1))
    career = min(10, max(0, int(row.get("Карьера_кол", 0) or 0)))
    sal = _norm(row.get("ЗП"), (0, 1))
    edu = _norm(row.get("ВУЗ"), (0, 2))
    top = _norm(row.get("ТопКомп"), (0, 2))
    stage1 = exp + career + sal + edu + top
    children = _norm(row.get("Дети"), (0, 1))
    car = _norm(row.get("Машина"), (0, 1))
    lang = _norm(row.get("Языки"), (0, 1, 2))
    boss = _norm(row.get("Boss"), (0, 2))
    rem = _norm(row.get("Помнит"), (0, 2))
    know = _norm(row.get("Знает"), (0, 2))
    met_ex = _norm(row.get("Метр_назвал"), (0, 1))
    met_cx = _norm(row.get("Метр_опис"), (0, 2))
    stage2 = children + car + lang + boss + rem + know + met_ex + met_cx
    return round(stage1 + stage2 + profile_score_val, 1)


def export_to_excel(df_summary: pd.DataFrame, candidates: list) -> bytes:
    """Excel: лист Сводная (посчитанные баллы) + лист Детали (тексты + анализ ИИ)."""
    buf = io.BytesIO()
    exp_df = df_summary.copy()
    if "ОБЩИЙ БАЛЛ" in exp_df.columns and len(candidates) == len(exp_df):
        new_totals = [_compute_row_total(exp_df.iloc[i], _profile_score(candidates[i])) for i in range(len(exp_df))]
        exp_df["ОБЩИЙ БАЛЛ"] = new_totals

    with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:  # type: ignore[arg-type]
        wb = writer.book
        fmt_h = wb.add_format({"bold": True, "text_wrap": True})
        fmt_w = wb.add_format({"text_wrap": True})

        exp_df.to_excel(writer, sheet_name="Сводная", index=False)
        ws = writer.sheets["Сводная"]
        ws.set_row(0, None, fmt_h)
        for i, col in enumerate(df_summary.columns):
            ws.set_column(i, i, min(18, max(10, len(str(col)) + 2)))

        # Детали: тексты + AI
        cols = ["Кандидат", "Результаты", "Метрики", "Руководитель", "Успешный кейс", "Факап", "Книги", "ЗП", "Вопросы", "Вывод HR", "AI балл", "AI детали", "Стоп-факторы"]
        rows = [cols]
        for c in candidates:
            pm = cast(dict, c.profile_match_json or {})
            red = pm.get("red_flags", []) if isinstance(pm.get("red_flags"), list) else []
            rows.append([
                c.fullname or "",
                c.text_results or "",
                c.text_metrics or "",
                c.text_supervisor or "",
                c.text_success_case or "",
                c.text_fail_case or "",
                c.text_books or "",
                c.text_salary or "",
                c.text_questions or "",
                c.text_hr_conclusion or "",
                pm.get("score", "-"),
                pm.get("details", "") or "-",
                "\n".join(red) if red else "-",
            ])
        det_df = pd.DataFrame(rows[1:], columns=rows[0])  # type: ignore[arg-type]
        det_df.to_excel(writer, sheet_name="Детали", index=False)
        ws = writer.sheets["Детали"]
        ws.set_row(0, None, fmt_h)
        for i in range(1, len(rows)):
            for j in [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12]:
                ws.write(i, j, str(rows[i][j]) if rows[i][j] else "", fmt_w)

    buf.seek(0)
    return buf.getvalue()


def _profile_score(c: Any) -> float:
    """Балл из profile_match_json (0-100), нормализуем в шкалу ~0-10."""
    pm = cast(dict, getattr(c, "profile_match_json", None) or {})
    s = pm.get("score", 0)
    if not isinstance(s, (int, float)):
        return 0.0
    return max(0, min(100, float(s))) / 10.0  # 0-100 -> 0-10


def build_matrix_df(candidates: list) -> pd.DataFrame:
    """Матрица: career_promotions_count 0-10, metrics_named 0-1, metrics_complexity 0-2. TOTAL = sum + profile/10."""
    rows = []
    for c in candidates:
        s1 = cast(dict, c.stage1_json or {})
        s2 = cast(dict, c.stage2_json or {})
        promos = getattr(c, "career_promotions_count", None) or s1.get("career_promotions_count", 0)
        promos = min(10, max(0, int(promos) if promos is not None else 0))
        met_named = _norm(s2.get("metrics_named") or s2.get("metrics_examples"), (0, 1))
        met_complex = _norm(getattr(c, "metrics_complexity_score", 0), (0, 2))
        stage1 = _stage1_sum(s1, promos)
        stage2 = _stage2_sum(s2, met_named, met_complex)
        prof = _profile_score(c)
        total = stage1 + stage2 + prof
        rows.append({
            "id": c.id,
            "ФИО": c.fullname,
            "Опыт": _norm(s1.get("tenure_score"), (0, 1)),
            "Карьера_кол": promos,
            "ЗП": _norm(s1.get("salary_score"), (0, 1)),
            "ВУЗ": _norm(s1.get("education_score"), (0, 2)),
            "ТопКомп": _norm(s1.get("top_company_score"), (0, 2)),
            "Дети": _norm(s2.get("has_children"), (0, 1)),
            "Машина": _norm(s2.get("has_car"), (0, 1)),
            "Языки": _norm(s2.get("languages"), (0, 1, 2)),
            "Boss": _norm(s2.get("boss_knows"), (0, 2)),
            "Помнит": _norm(s2.get("remembers_vacancy"), (0, 2)),
            "Знает": _norm(s2.get("knows_company"), (0, 2)),
            "Метр_назвал": met_named,
            "Метр_опис": met_complex,
            "ОБЩИЙ БАЛЛ": round(total, 1),
        })
    return pd.DataFrame(rows)


# --- ЭКРАН ВХОДА / ПРОВЕРКА ТОКЕНА ---
# Только если ещё не залогинен — проверяем токен или показываем форму
if "user_id" not in st.session_state:
    db_auth = next(get_db())
    token_from_url = st.query_params.get("token", "")
    if token_from_url:
        user_by_token = get_user_by_token(token_from_url, db_auth)
        if user_by_token:
            st.session_state["user_id"] = user_by_token.id
            st.session_state["role"] = user_by_token.role
            st.session_state["username"] = user_by_token.username
            st.rerun()

    st.title("HR ATS System")
    st.subheader("Вход в систему")
    with st.form("login_form"):
        login = st.text_input("Логин")
        pwd = st.text_input("Пароль", type="password")
        remember_me = st.checkbox("Запомнить меня")
        if st.form_submit_button("Войти"):
            user = check_login(login, pwd, db_auth)
            if user:
                st.session_state["user_id"] = user.id
                st.session_state["role"] = user.role
                st.session_state["username"] = user.username
                if remember_me:
                    t = create_auth_token(user, db_auth)
                    st.query_params["token"] = t
                st.rerun()
            else:
                st.error("Неверный логин или пароль.")
    st.stop()

# --- ПРОВЕРКА ТОКЕНА (если в URL) — разлогинить при невалидном ---
token_in_url = st.query_params.get("token", "")
if token_in_url:
    db_check = next(get_db())
    try:
        user_by_token = get_user_by_token(token_in_url, db_check)
        if user_by_token is None:
            for k in ["user_id", "role", "username"]:
                st.session_state.pop(k, None)
            qp = dict(st.query_params)
            qp.pop("token", None)
            st.query_params.update(qp)
            st.rerun()
    finally:
        db_check.close()

# --- ОСНОВНОЙ ИНТЕРФЕЙС ---
db = next(get_db())
uid = st.session_state["user_id"]
role = st.session_state["role"]
username = st.session_state["username"]

vacancies = get_vacancies_for_user(db, uid, role)

st.sidebar.title("HR ATS System")
st.sidebar.caption(f"{username} ({role})")


def _do_logout():
    st.session_state.clear()
    st.query_params.clear()
    time.sleep(0.1)
    st.rerun()


if st.sidebar.button("Выход", key="btn_logout"):
    _do_logout()

page = st.sidebar.radio("Меню", ["Сравнительная таблица", "Вакансии", "Добавить кандидатов"])

# --- Вакансии ---
if page == "Вакансии":
    st.header("Управление Вакансиями")
    with st.expander("➕ Создать вакансию"):
        title = st.text_input("Название должности")
        uploaded_profile = st.file_uploader("Профиль должности (PDF)", type="pdf")
        if st.button("Создать и Распарсить"):
            if title and uploaded_profile:
                with st.spinner("ИИ анализирует профиль..."):
                    txt = ai_engine.extract_text_from_pdf(uploaded_profile)
                    criteria = ai_engine.parse_job_profile(txt)
                    v = models.Vacancy(title=title, profile_criteria_json=criteria, owner_id=uid)
                    db.add(v)
                    db.commit()
                    st.success(f"Вакансия '{title}' создана!")
                    st.rerun()

    # Таблица вакансий: ID, Название
    vac_data = []
    for v in vacancies:
        vac_data.append({"id": v.id, "Название": v.title})
    if vac_data:
        vac_df = pd.DataFrame(vac_data)
        vac_config = {
            "id": st.column_config.NumberColumn("ID", format="%.0f", disabled=True),
            "Название": st.column_config.TextColumn("Название", disabled=False),
        }
        edited_vac = st.data_editor(vac_df, column_config=vac_config, key="vac_editor")
        if st.button("💾 Сохранить изменения в таблице", key="save_vac"):
            for _, row in edited_vac.iterrows():
                vid = int(row["id"])
                new_title = str(row["Название"]).strip()
                if new_title:
                    v = db.query(models.Vacancy).filter(models.Vacancy.id == vid).first()
                    if v:
                        v.title = new_title  # type: ignore[assignment]
            db.commit()
            st.success("Названия сохранены.")
            st.rerun()

        with st.expander("⚙️ Управление вакансиями"):
            vac_ids_for_del = [v.id for v in vacancies]
            vac_titles = {v.id: v.title for v in vacancies}
            def _fmt_del(x):
                return "— выберите —" if x == 0 else str(vac_titles.get(x, x))
            del_vac_id = st.selectbox("Вакансия для удаления", [0] + vac_ids_for_del, format_func=_fmt_del, key="del_vac_sel")
            want_del = isinstance(del_vac_id, int) and del_vac_id > 0
            if want_del and st.button("🗑️ Удалить вакансию", type="secondary", key="del_vac_btn"):
                if "confirm_del_vac" not in st.session_state:
                    st.session_state["confirm_del_vac"] = None
                if st.session_state.get("confirm_del_vac") != del_vac_id:
                    st.session_state["confirm_del_vac"] = del_vac_id
                    st.warning("Нажмите ещё раз для подтверждения. Кандидаты будут удалены.")
                else:
                    v = db.query(models.Vacancy).filter(models.Vacancy.id == del_vac_id).first()
                    if v:
                        for cand in v.candidates:
                            db.delete(cand)
                        db.delete(v)
                        db.commit()
                        st.session_state.pop("confirm_del_vac", None)
                        st.success("Вакансия и кандидаты удалены.")
                        st.rerun()
            if want_del:
                st.markdown(":red[⚠️ Кнопка удаления вакансии и всех её кандидатов.]")

        # Выбор вакансии для редактирования критериев
        vac_ids = [v.id for v in vacancies]
        vac_names = [v.title for v in vacancies]
        sel_idx = st.selectbox("Выберите вакансию для редактирования критериев", range(len(vacancies)), format_func=lambda i: vac_names[i], key="vac_sel")
        sel_vac_id = vac_ids[sel_idx]

        # Форма редактирования критериев выбранной вакансии
        if sel_vac_id is not None:
            sel_v = db.query(models.Vacancy).filter(models.Vacancy.id == sel_vac_id).first()
            if sel_v:
                st.divider()
                st.subheader(f"Критерии: {sel_v.title}")
                criteria = cast(dict, sel_v.profile_criteria_json or {})
                job_goal, hard_str, soft_str, kpis_str = _criteria_to_text(criteria)

                with st.form("criteria_form"):
                    job_goal_new = st.text_area("Job Goal", value=job_goal, height=120, key=f"goal_{sel_v.id}")
                    hard_new = st.text_area("Hard Skills (через запятую)", value=hard_str, height=80, key=f"hard_{sel_v.id}")
                    soft_new = st.text_area("Soft Skills (через запятую)", value=soft_str, height=80, key=f"soft_{sel_v.id}")
                    kpis_new = st.text_area("KPIs (через запятую)", value=kpis_str, height=80, key=f"kpis_{sel_v.id}")
                    if st.form_submit_button("Обновить критерии"):
                        new_criteria = _text_to_criteria(job_goal_new, hard_new, soft_new, kpis_new, criteria)
                        sel_v.profile_criteria_json = new_criteria  # type: ignore[assignment]
                        db.commit()
                        st.toast("✅ Критерии вакансии сохранены")
                        time.sleep(0.7)
                        st.rerun()

# --- Добавить кандидатов ---
elif page == "Добавить кандидатов":
    st.header("Добавить кандидатов")
    if not vacancies:
        st.warning("Сначала создайте вакансию.")
        st.stop()
    vopts = {v.title: v.id for v in vacancies}
    sel_title = st.selectbox("Вакансия", list(vopts.keys()))
    vid = vopts[sel_title]
    uploaded = st.file_uploader("Резюме (PDF)", type="pdf", accept_multiple_files=True)
    if st.button("Загрузить и проанализировать") and uploaded:
        v = db.query(models.Vacancy).filter(models.Vacancy.id == vid).first()
        pj = getattr(v, "profile_criteria_json", None) if v else None
        criteria = pj if isinstance(pj, dict) else {}
        if not isinstance(criteria, dict):
            criteria = {}
        pb = st.progress(0)
        for i, f in enumerate(uploaded):
            with st.spinner(f"Анализ {f.name}..."):
                txt = ai_engine.extract_text_from_pdf(f)
                s1 = ai_engine.analyze_resume_strict(txt)
                pm = ai_engine.analyze_profile_match(txt, criteria)
                promos = _to_int(s1.get("career_promotions_count", 0), 0, 10)
                stage1 = _stage1_sum(s1, promos)
                stage2 = _stage2_sum({}, 0, 0)
                prof = pm.get("score", 0)
                if not isinstance(prof, (int, float)):
                    prof = 0
                prof = max(0, min(100, float(prof))) / 10.0
                total = round(stage1 + stage2 + prof, 1)
                ai_questions = pm.get("interview_questions", []) if isinstance(pm.get("interview_questions"), list) else []
                db.add(models.Candidate(
                    vacancy_id=vid,
                    fullname=f.name.replace(".pdf", ""),
                    resume_text=txt,
                    stage1_json=s1,
                    stage2_json={},
                    profile_match_json=pm,
                    ai_interview_questions=ai_questions,
                    career_promotions_count=promos,
                    total_score=total,
                ))
                db.commit()
            pb.progress((i + 1) / len(uploaded))
        st.success("Готово!")
        st.rerun()

# --- Сравнительная таблица ---
else:
    st.header("Сравнительная таблица")
    if not vacancies:
        st.warning("Сначала создайте вакансию.")
        st.stop()

    vopts = {v.title: v.id for v in vacancies}
    sel_title = st.selectbox("Выберите вакансию", list(vopts.keys()))
    vid = vopts[sel_title]
    candidates = db.query(models.Candidate).filter(models.Candidate.vacancy_id == vid).all()

    if not candidates:
        st.info("Нет кандидатов. Добавьте через «Добавить кандидатов».")
        st.stop()

    st.subheader("Оценка")
    df = build_matrix_df(candidates)

    column_config = {
        "id": st.column_config.NumberColumn("ID", format="%.0f", disabled=True, width="small"),
        "ФИО": st.column_config.TextColumn("ФИО", disabled=True, width="small"),
        "Опыт": st.column_config.NumberColumn("⏳ Опыт >3 лет (1б)", min_value=0, max_value=1, step=1, format="%.0f", width="small"),
        "Карьера_кол": st.column_config.NumberColumn("📈 Карьерный рост (кол-во)", min_value=0, max_value=10, step=1, format="%.0f", width="small", help="Множитель: 1 балл за каждое повышение"),
        "ЗП": st.column_config.NumberColumn("💰 ЗП указана (1б)", min_value=0, max_value=1, step=1, format="%.0f", width="small"),
        "ВУЗ": st.column_config.NumberColumn("🎓 Образование (2б)", min_value=0, max_value=2, step=2, format="%.0f", width="small"),
        "ТопКомп": st.column_config.NumberColumn("🏢 Сильная компания (2б)", min_value=0, max_value=2, step=2, format="%.0f", width="small"),
        "Дети": st.column_config.NumberColumn("👶 Дети (1б)", min_value=0, max_value=1, step=1, format="%.0f", width="small"),
        "Машина": st.column_config.NumberColumn("🚗 Машина (1б)", min_value=0, max_value=1, step=1, format="%.0f", width="small"),
        "Языки": st.column_config.NumberColumn("🇬🇧 Знание языков (0-2б)", min_value=0, max_value=2, step=1, format="%.0f", width="small"),
        "Boss": st.column_config.NumberColumn("👀 Руководитель знает о поиске (2б)", min_value=0, max_value=2, step=2, format="%.0f", width="small"),
        "Помнит": st.column_config.NumberColumn("🧠 Помнит вакансию (2б)", min_value=0, max_value=2, step=2, format="%.0f", width="small"),
        "Знает": st.column_config.NumberColumn("🏛 Знает о компании (2б)", min_value=0, max_value=2, step=2, format="%.0f", width="small"),
        "Метр_назвал": st.column_config.NumberColumn("📊 Назвал 3 метрики (1б)", min_value=0, max_value=1, step=1, format="%.0f", width="small"),
        "Метр_опис": st.column_config.NumberColumn("📈 Описал Точка А->Б (2б)", min_value=0, max_value=2, step=2, format="%.0f", width="small"),
        "ОБЩИЙ БАЛЛ": st.column_config.NumberColumn("⭐ ОБЩИЙ БАЛЛ", format="%.1f", disabled=True, width="small", help="Формула: Сумма Этап 1 + Сумма Этап 2 + (Балл ИИ по профилю / 10)"),
    }

    display_df = df.drop(columns=["id"], errors="ignore")
    edited_df = st.data_editor(display_df, column_config={k: v for k, v in column_config.items() if k in display_df.columns}, key="matrix_editor")

    col1, col2, _ = st.columns([1, 1, 4])
    with col1:
        if st.button("💾 Сохранить"):
            for i, rid in enumerate(df["id"].tolist()):
                if i >= len(edited_df):
                    continue
                row = edited_df.iloc[i]
                cand = db.query(models.Candidate).filter(models.Candidate.id == rid).first()
                if cand:
                    s1 = cast(dict, cand.stage1_json or {})
                    s2 = cast(dict, cand.stage2_json or {})
                    # Этап 1 — сохраняем как числа
                    promos = _to_int(row.get("Карьера_кол"), 0, 10)
                    s1.update({
                        "tenure_score": _norm(row.get("Опыт"), (0, 1)),
                        "salary_score": _norm(row.get("ЗП"), (0, 1)),
                        "education_score": _norm(row.get("ВУЗ"), (0, 2)),
                        "top_company_score": _norm(row.get("ТопКомп"), (0, 2)),
                        "career_promotions_count": promos,
                    })
                    cand.career_promotions_count = promos  # type: ignore[assignment]
                    # Этап 2 — сохраняем как числа
                    met_ex = _norm(row.get("Метр_назвал"), (0, 1))
                    met_cx = _norm(row.get("Метр_опис"), (0, 2))
                    s2.update({
                        "has_children": _norm(row.get("Дети"), (0, 1)),
                        "has_car": _norm(row.get("Машина"), (0, 1)),
                        "languages": _norm(row.get("Языки"), (0, 1, 2)),
                        "boss_knows": _norm(row.get("Boss"), (0, 2)),
                        "remembers_vacancy": _norm(row.get("Помнит"), (0, 2)),
                        "knows_company": _norm(row.get("Знает"), (0, 2)),
                        "metrics_named": met_ex,
                        "metrics_examples": met_ex,
                    })
                    cand.metrics_complexity_score = met_cx  # type: ignore[assignment]
                    cand.stage1_json = s1  # type: ignore[assignment]
                    cand.stage2_json = s2  # type: ignore[assignment]
                    stage1_sum = _stage1_sum(s1, promos)
                    stage2_sum = _stage2_sum(s2, met_ex, met_cx)
                    profile_sum = _profile_score(cand)
                    cand.total_score = round(stage1_sum + stage2_sum + profile_sum, 1)  # type: ignore[assignment]
            db.commit()
            st.toast("✅ Баллы обновлены!")
            time.sleep(0.7)
            st.rerun()

    with col2:
        excel_bytes = export_to_excel(edited_df, candidates)
        safe_title = re.sub(r'[\\/:*?"<>|\[\]]', '_', str(sel_title))[:25].strip('_') or "Vacancy"
        st.download_button("📥 Скачать Excel", data=excel_bytes, file_name=f"HR_Report_{safe_title}.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="dl_excel")

    with st.expander("🗑️ Управление кандидатами"):
        cand_del_opts = {f"{c.fullname} (ID: {c.id})": getattr(c, "id") for c in candidates}
        del_sel = st.selectbox("Выберите кандидата для удаления", ["— выберите —"] + list(cand_del_opts.keys()), key="del_cand_sel")
        del_cand_id = cand_del_opts.get(del_sel) if del_sel and del_sel != "— выберите —" else None
        want_del_cand = del_cand_id is not None and st.button(
            "Удалить выбранного кандидата навсегда", type="secondary", key="del_cand_btn", disabled=(del_cand_id is None)
        )
        if want_del_cand:
            if st.session_state.get("confirm_del_cand") != del_cand_id:
                st.session_state["confirm_del_cand"] = del_cand_id
                st.warning("Нажмите ещё раз для подтверждения удаления.")
            else:
                cand_to_del = db.query(models.Candidate).filter(models.Candidate.id == del_cand_id).first()
                if cand_to_del:
                    db.delete(cand_to_del)
                    db.commit()
                    st.session_state.pop("confirm_del_cand", None)
                    st.success("Кандидат удалён.")
                    st.rerun()

    st.divider()
    st.subheader("Детальный просмотр кандидата")
    cand_opts = {f"{c.fullname} (ID: {c.id})": c.id for c in candidates}
    sel_cand_id = cand_opts[st.selectbox("Выберите кандидата", list(cand_opts.keys()))]
    cand = db.query(models.Candidate).filter(models.Candidate.id == sel_cand_id).first()

    if cand:
        # Вопросы для собеседования от ИИ (до формы ввода)
        ai_q = getattr(cand, "ai_interview_questions", None) or []
        pm = cast(dict, cand.profile_match_json or {})
        if not ai_q and isinstance(pm.get("interview_questions"), list):
            ai_q = pm["interview_questions"]
        if ai_q:
            st.markdown("**Вопросы для собеседования (от ИИ):**")
            for i, q in enumerate(ai_q[:10], 1):
                st.markdown(f"{i}. {q}")
            st.divider()

        TEXT_FIELDS = [
            ("text_results", "Результаты на прошлой работе"),
            ("text_metrics", "Используемые метрики"),
            ("text_supervisor", "Описание руководителя"),
            ("text_success_case", "Успешный кейс"),
            ("text_fail_case", "Факап / провальный кейс"),
            ("text_books", "Книги / обучение"),
            ("text_salary", "Ожидания по ЗП"),
            ("text_questions", "Вопросы к компании"),
            ("text_hr_conclusion", "Вывод HR"),
        ]

        with st.form("text_form"):
            new_texts = {}
            for col, label in TEXT_FIELDS:
                val = getattr(cand, col, "") or ""
                new_texts[col] = st.text_area(label, value=val, key=f"txt_{cand.id}_{col}", height=100)
            if st.form_submit_button("Сохранить тексты"):
                for col, _ in TEXT_FIELDS:
                    setattr(cand, col, new_texts[col])
                db.commit()
                st.success("Тексты сохранены.")
                st.rerun()

        with st.expander("📋 Отчет ИИ по профилю должности", expanded=True):
            pm = cast(dict, cand.profile_match_json or {})
            st.metric("Балл соответствия", pm.get("score", "-"))
            if pm.get("details"):
                st.write("**Детали:**")
                st.write(pm["details"])
            if pm.get("red_flags"):
                st.write("**Стоп-факторы:**")
                for f in pm["red_flags"]:
                    st.markdown(f"- {f}")
