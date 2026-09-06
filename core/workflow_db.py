"""
main2.py 전용 워크플로 DB (SQLite)
지자체 지표셋 업로드 -> 정합성 검사 -> 부서 매칭 -> 부서 제출/AI분류 -> 검토/승인 -> 기관 보고서
"""
from __future__ import annotations

import json
import random
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

DDL = """
CREATE TABLE IF NOT EXISTS departments (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL UNIQUE,
    description TEXT,
    manager_name TEXT,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS indicator_sets (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    org_name        TEXT NOT NULL,
    uploaded_by     TEXT,
    filename        TEXT,
    embedding_model TEXT,
    reference_set   TEXT NOT NULL DEFAULT 'UN_SDGs',
    status          TEXT NOT NULL DEFAULT 'evaluated',
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS indicators (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    set_id         INTEGER NOT NULL,
    goal_no        INTEGER,
    goal_name      TEXT,
    target_no      TEXT,
    target_name    TEXT,
    indicator_no   TEXT,
    indicator      TEXT,
    ref_target     TEXT,
    ref_indicator_no TEXT,
    ref_indicator  TEXT,
    similarity     REAL,
    match_status   TEXT,
    p1 INTEGER, p2 INTEGER, p3 INTEGER, p4 INTEGER, p5 INTEGER,
    dept_id        INTEGER,
    FOREIGN KEY (set_id) REFERENCES indicator_sets(id),
    FOREIGN KEY (dept_id) REFERENCES departments(id)
);
CREATE INDEX IF NOT EXISTS idx_indicators_set ON indicators(set_id);
CREATE INDEX IF NOT EXISTS idx_indicators_dept ON indicators(dept_id);

-- 지표 1건을 최대 MAX_DEPTS_PER_INDICATOR개 부서가 공동 담당할 수 있도록 하는 다대다 매핑.
-- indicators.dept_id(단일)는 레거시 호환용으로 남겨두되, 실제 배정은 이 테이블을 사용한다.
CREATE TABLE IF NOT EXISTS indicator_dept_assignments (
    indicator_id   INTEGER NOT NULL,
    dept_id        INTEGER NOT NULL,
    assigned_at    TEXT NOT NULL,
    PRIMARY KEY (indicator_id, dept_id),
    FOREIGN KEY (indicator_id) REFERENCES indicators(id),
    FOREIGN KEY (dept_id) REFERENCES departments(id)
);
CREATE INDEX IF NOT EXISTS idx_ida_indicator ON indicator_dept_assignments(indicator_id);
CREATE INDEX IF NOT EXISTS idx_ida_dept ON indicator_dept_assignments(dept_id);

CREATE TABLE IF NOT EXISTS submissions (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    indicator_id        INTEGER,
    dept_id             INTEGER NOT NULL,
    set_id              INTEGER,
    kind                TEXT NOT NULL,      -- 'document' | 'quant'
    title               TEXT,
    raw_text            TEXT,
    quant_value         REAL,
    quant_unit          TEXT,
    file_path           TEXT,
    submitted_by        TEXT,
    submitted_at        TEXT NOT NULL,
    ai_matched_indicator_id INTEGER,
    ai_similarity       REAL,
    ai_summary          TEXT,
    ai_match_level      TEXT,   -- 'goal' | 'target' | 'indicator'
    ai_matched_goal_no  INTEGER,
    ai_matched_target_no TEXT,
    ai_classify_method  TEXT NOT NULL DEFAULT 'embedding',  -- 'embedding' | 'claude'
    reviewed_text        TEXT,
    reviewed_value       REAL,
    status              TEXT NOT NULL DEFAULT 'ai_classified',
        -- ai_classified -> staff_reviewed -> dept_approved
    reviewed_by         TEXT,
    reviewed_at         TEXT,
    approved_by         TEXT,
    approved_at         TEXT,
    FOREIGN KEY (dept_id) REFERENCES departments(id),
    FOREIGN KEY (set_id) REFERENCES indicator_sets(id),
    FOREIGN KEY (indicator_id) REFERENCES indicators(id),
    FOREIGN KEY (ai_matched_indicator_id) REFERENCES indicators(id)
);
CREATE INDEX IF NOT EXISTS idx_submissions_dept ON submissions(dept_id);
CREATE INDEX IF NOT EXISTS idx_submissions_status ON submissions(status);

CREATE TABLE IF NOT EXISTS org_reports (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    title               TEXT NOT NULL,
    content_md          TEXT NOT NULL,
    submission_ids_json TEXT,
    created_by          TEXT,
    created_at          TEXT NOT NULL
);
"""

SYNTHETIC_DEPARTMENTS = [
    ("복지부", "보건복지부"),
    ("농식품부", "농림축산식품부"),
    ("농진청", "농촌진흥청"),
    ("국토부", "국토교통부"),
    ("질병청", "질병관리청"),
    ("환경부", "환경부"),
    ("교육부", "교육부"),
    ("외교부", "외교부"),
    ("여가부", "여성가족부"),
    ("고용부", "고용노동부"),
    ("과기부", "과학기술정보통신부"),
    ("행안부", "행정안전부"),
    ("국가유산청", "국가유산청"),
    ("산업부", "산업통상자원부"),
    ("해수부", "해양수산부"),
    ("기재부", "기획재정부"),
    ("중기부", "중소벤처기업부"),
    ("법무부", "법무부"),
    ("통계청", "통계청"),
    ("금융위", "금융위원회"),
    ("국조실", "국무조정실"),
    ("지속위", "지속가능발전위원회"),
    ("경찰청", "경찰청"),
    ("인권위", "국가인권위원회"),
    ("국정원", "국가정보원"),
    ("권익위", "국민권익위원회"),
    ("전부처", "전 부처 공통"),
    ("산림청", "산림청"),
    ("문체부", "문화체육관광부"),
    ("기상청", "기상청"),
]


def get_conn(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=60.0)
    conn.execute("PRAGMA busy_timeout = 60000")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    """기존 DB에 신규 컬럼을 안전하게 추가 (이미 있으면 스킵)."""
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(indicators)").fetchall()}
    if "ref_indicator_no" not in cols:
        conn.execute("ALTER TABLE indicators ADD COLUMN ref_indicator_no TEXT")

    sub_cols = {r["name"] for r in conn.execute("PRAGMA table_info(submissions)").fetchall()}
    if "set_id" not in sub_cols:
        conn.execute("ALTER TABLE submissions ADD COLUMN set_id INTEGER")
    if "ai_match_level" not in sub_cols:
        conn.execute("ALTER TABLE submissions ADD COLUMN ai_match_level TEXT")
    if "ai_matched_goal_no" not in sub_cols:
        conn.execute("ALTER TABLE submissions ADD COLUMN ai_matched_goal_no INTEGER")
    if "ai_matched_target_no" not in sub_cols:
        conn.execute("ALTER TABLE submissions ADD COLUMN ai_matched_target_no TEXT")
    if "ai_classify_method" not in sub_cols:
        conn.execute("ALTER TABLE submissions ADD COLUMN ai_classify_method TEXT NOT NULL DEFAULT 'embedding'")

    # SYNTHETIC_DEPARTMENTS 목록에 있지만 DB에 없는 부서를 안전하게 추가한다.
    # (기존 제출물·지표 배정을 보존 - 삭제하지 않음)
    dept_table_exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='departments' LIMIT 1"
    ).fetchone()
    if dept_table_exists:
        existing_names = {r["name"] for r in conn.execute("SELECT name FROM departments").fetchall()}
        missing = [(name, desc) for name, desc in SYNTHETIC_DEPARTMENTS if name not in existing_names]
        if missing and existing_names:
            now = datetime.now().isoformat(timespec="seconds")
            conn.executemany(
                "INSERT INTO departments (name, description, manager_name, created_at) VALUES (?,?,?,?)",
                [(name, desc, f"{name} 관리자", now) for name, desc in missing],
            )

    # 기존 단일 dept_id 배정을 다대다 매핑 테이블로 1회 백필 (이미 매핑이 있으면 스킵).
    has_any_assignment = conn.execute("SELECT 1 FROM indicator_dept_assignments LIMIT 1").fetchone()
    if not has_any_assignment:
        now = datetime.now().isoformat(timespec="seconds")
        legacy_rows = conn.execute(
            "SELECT id, dept_id FROM indicators WHERE dept_id IS NOT NULL"
        ).fetchall()
        if legacy_rows:
            conn.executemany(
                "INSERT OR IGNORE INTO indicator_dept_assignments (indicator_id, dept_id, assigned_at) VALUES (?,?,?)",
                [(r["id"], r["dept_id"], now) for r in legacy_rows],
            )


def init_db(db_path: Path) -> None:
    conn = get_conn(db_path)
    try:
        conn.executescript(DDL)
        _migrate(conn)
        cur = conn.execute("SELECT COUNT(*) FROM departments")
        if cur.fetchone()[0] == 0:
            now = datetime.now().isoformat(timespec="seconds")
            conn.executemany(
                "INSERT INTO departments (name, description, manager_name, created_at) "
                "VALUES (?,?,?,?)",
                [
                    (name, desc, f"{name} 관리자", now)
                    for name, desc in SYNTHETIC_DEPARTMENTS
                ],
            )
        conn.commit()
    finally:
        conn.close()


# ── 조직/부서 ──────────────────────────────────────────────────────────
ALL_DEPARTMENTS_NAME = "전부처"  # 이 이름의 부서에 배정된 지표는 모든 부서 조회에 함께 표시한다.


def list_departments(db_path: Path) -> list[dict]:
    conn = get_conn(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM departments ORDER BY id"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _get_all_departments_dept_id(conn: sqlite3.Connection) -> Optional[int]:
    row = conn.execute(
        "SELECT id FROM departments WHERE name=?", (ALL_DEPARTMENTS_NAME,)
    ).fetchone()
    return row["id"] if row else None


# ── 지표셋 업로드 결과 저장 ─────────────────────────────────────────────
def save_indicator_set(
    db_path: Path,
    org_name: str,
    uploaded_by: str,
    filename: str,
    embedding_model: str,
    reference_set: str,
    eval_rows: list[dict],
) -> int:
    """eval_rows: 지자체 지표 1건당 1행. 원본 컬럼(목표번호/목표명/세부목표번호/세부목표/지표번호/지표)과
    평가 결과(UN_세부목표/UN_지표/유사도/매칭여부/P1~P5)를 함께 담은 딕셔너리 리스트."""
    conn = get_conn(db_path)
    try:
        now = datetime.now().isoformat(timespec="seconds")
        cur = conn.execute(
            "INSERT INTO indicator_sets "
            "(org_name, uploaded_by, filename, embedding_model, reference_set, status, created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            (org_name, uploaded_by, filename, embedding_model, reference_set, "evaluated", now),
        )
        set_id = cur.lastrowid
        rows = []
        for r in eval_rows:
            goal_no = r.get("목표번호")
            try:
                goal_no = int(float(goal_no)) if goal_no not in (None, "", "N/A") else None
            except (ValueError, TypeError):
                goal_no = None
            rows.append(
                (
                    set_id,
                    goal_no,
                    r.get("목표명"),
                    r.get("세부목표번호"),
                    r.get("세부목표"),
                    r.get("지표번호"),
                    r.get("지표"),
                    r.get("UN_세부목표"),
                    r.get("UN_지표번호"),
                    r.get("UN_지표"),
                    r.get("유사도"),
                    r.get("매칭여부"),
                    r.get("P1"), r.get("P2"), r.get("P3"), r.get("P4"), r.get("P5"),
                )
            )
        conn.executemany(
            "INSERT INTO indicators "
            "(set_id, goal_no, goal_name, target_no, target_name, indicator_no, indicator, "
            "ref_target, ref_indicator_no, ref_indicator, similarity, match_status, p1, p2, p3, p4, p5) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
        conn.commit()
        return set_id
    finally:
        conn.close()


def list_indicator_sets(db_path: Path) -> list[dict]:
    conn = get_conn(db_path)
    try:
        rows = conn.execute(
            "SELECT s.*, "
            "(SELECT COUNT(*) FROM indicators i WHERE i.set_id = s.id) AS indicator_count, "
            "(SELECT COUNT(DISTINCT ida.indicator_id) FROM indicators i "
            " JOIN indicator_dept_assignments ida ON ida.indicator_id = i.id "
            " WHERE i.set_id = s.id) AS matched_count, "
            "(SELECT AVG(i.similarity) FROM indicators i WHERE i.set_id = s.id AND i.similarity IS NOT NULL) AS avg_similarity "
            "FROM indicator_sets s ORDER BY s.id DESC"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def delete_indicator_set(db_path: Path, set_id: int) -> bool:
    """지표셋과 그에 딸린 지표/부서배정/제출내역을 모두 삭제한다."""
    conn = get_conn(db_path)
    try:
        existing = conn.execute("SELECT id FROM indicator_sets WHERE id=?", (set_id,)).fetchone()
        if not existing:
            return False
        conn.execute(
            "DELETE FROM submissions WHERE set_id=? OR indicator_id IN "
            "(SELECT id FROM indicators WHERE set_id=?)",
            (set_id, set_id),
        )
        conn.execute(
            "DELETE FROM indicator_dept_assignments WHERE indicator_id IN "
            "(SELECT id FROM indicators WHERE set_id=?)",
            (set_id,),
        )
        conn.execute("DELETE FROM indicators WHERE set_id=?", (set_id,))
        conn.execute("DELETE FROM indicator_sets WHERE id=?", (set_id,))
        conn.commit()
        return True
    finally:
        conn.close()


def get_indicator_set(db_path: Path, set_id: int) -> Optional[dict]:
    conn = get_conn(db_path)
    try:
        row = conn.execute("SELECT * FROM indicator_sets WHERE id=?", (set_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def list_indicators(db_path: Path, set_id: int, dept_id: Optional[int] = None) -> list[dict]:
    """지표셋의 지표 목록. 각 지표에 담당 부서 목록(dept_ids/dept_names, 최대 MAX_DEPTS_PER_INDICATOR개)을 함께 채워 반환한다.
    dept_id 조회 시 '전부처'(ALL_DEPARTMENTS_NAME)에 배정된 지표는 어느 부서를 선택하든 함께 포함한다."""
    conn = get_conn(db_path)
    try:
        if dept_id is not None:
            all_depts_id = _get_all_departments_dept_id(conn)
            dept_ids_filter = {dept_id}
            if all_depts_id is not None:
                dept_ids_filter.add(all_depts_id)
            placeholders = ",".join("?" for _ in dept_ids_filter)
            rows = conn.execute(
                "SELECT DISTINCT i.* FROM indicators i "
                "JOIN indicator_dept_assignments ida ON ida.indicator_id = i.id "
                f"WHERE i.set_id=? AND ida.dept_id IN ({placeholders}) ORDER BY i.goal_no, i.id",
                (set_id, *dept_ids_filter),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM indicators WHERE set_id=? ORDER BY goal_no, id", (set_id,)
            ).fetchall()
        indicators = [dict(r) for r in rows]
        dept_map = get_departments_for_indicators(db_path, [ind["id"] for ind in indicators])
        for ind in indicators:
            depts = dept_map.get(ind["id"], [])
            ind["dept_ids"] = [d["id"] for d in depts]
            ind["dept_names"] = [d["name"] for d in depts]
        return indicators
    finally:
        conn.close()


def get_indicator(db_path: Path, indicator_id: int) -> Optional[dict]:
    conn = get_conn(db_path)
    try:
        row = conn.execute("SELECT * FROM indicators WHERE id=?", (indicator_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


# ── 지표-부서 매칭 (2번 기능) ────────────────────────────────────────────
MAX_DEPTS_PER_INDICATOR = 10


def auto_assign_departments(db_path: Path, set_id: int, seed: Optional[int] = None, overwrite: bool = False) -> int:
    """지표셋의 지표를 부서에 무작위 배정. 별도 지정이 없는 한 지표 1건당 담당부서1(1개)만 배정한다.
    담당부서2/3은 조직관리자가 지표-부서 매칭 화면에서 필요할 때 직접 추가한다.

    overwrite=False(기본): 이미 담당부서가 지정된 지표는 건드리지 않고, 아직 미배정인 지표에만 새로 배정한다
    (한 번 지정한 담당부서1은 명시적 수정 전까지 계속 재활용됨).
    overwrite=True: 기존 배정을 모두 지우고 전부 새로 랜덤 배정한다.

    반환: 이번 호출로 새로 배정된 지표 수."""
    rng = random.Random(seed)
    conn = get_conn(db_path)
    try:
        dept_ids = [r[0] for r in conn.execute("SELECT id FROM departments").fetchall()]
        if not dept_ids:
            return 0
        indicator_ids = [
            r[0] for r in conn.execute(
                "SELECT id FROM indicators WHERE set_id=?", (set_id,)
            ).fetchall()
        ]
        if not indicator_ids:
            return 0

        now = datetime.now().isoformat(timespec="seconds")
        if overwrite:
            conn.executemany(
                "DELETE FROM indicator_dept_assignments WHERE indicator_id=?",
                [(ind_id,) for ind_id in indicator_ids],
            )
            target_ids = indicator_ids
        else:
            placeholders = ",".join("?" * len(indicator_ids))
            already_assigned = {
                r[0] for r in conn.execute(
                    f"SELECT DISTINCT indicator_id FROM indicator_dept_assignments "
                    f"WHERE indicator_id IN ({placeholders})",
                    indicator_ids,
                ).fetchall()
            }
            target_ids = [i for i in indicator_ids if i not in already_assigned]

        rows = []
        chosen_dept: dict[int, int] = {}
        for ind_id in target_ids:
            dept_id = rng.choice(dept_ids)
            chosen_dept[ind_id] = dept_id
            rows.append((ind_id, dept_id, now))
        conn.executemany(
            "INSERT OR IGNORE INTO indicator_dept_assignments (indicator_id, dept_id, assigned_at) VALUES (?,?,?)",
            rows,
        )
        # 레거시 단일 컬럼도 함께 갱신해 기존 조회 호환성 유지.
        for ind_id in target_ids:
            conn.execute("UPDATE indicators SET dept_id=? WHERE id=?", (chosen_dept[ind_id], ind_id))
        conn.commit()
        return len(target_ids)
    finally:
        conn.close()


def get_indicator_departments(db_path: Path, indicator_id: int) -> list[dict]:
    """지표 1건에 배정된 부서 목록."""
    conn = get_conn(db_path)
    try:
        rows = conn.execute(
            "SELECT d.id, d.name FROM indicator_dept_assignments ida "
            "JOIN departments d ON d.id = ida.dept_id "
            "WHERE ida.indicator_id=? ORDER BY d.id",
            (indicator_id,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_departments_for_indicators(db_path: Path, indicator_ids: list[int]) -> dict[int, list[dict]]:
    """여러 지표에 대해 {indicator_id: [부서, ...]} 매핑을 한 번에 조회."""
    if not indicator_ids:
        return {}
    conn = get_conn(db_path)
    try:
        placeholders = ",".join("?" * len(indicator_ids))
        rows = conn.execute(
            f"SELECT ida.indicator_id, d.id, d.name FROM indicator_dept_assignments ida "
            f"JOIN departments d ON d.id = ida.dept_id "
            f"WHERE ida.indicator_id IN ({placeholders}) ORDER BY d.id",
            indicator_ids,
        ).fetchall()
        result: dict[int, list[dict]] = {ind_id: [] for ind_id in indicator_ids}
        for r in rows:
            result[r["indicator_id"]].append({"id": r["id"], "name": r["name"]})
        return result
    finally:
        conn.close()


def set_indicator_departments(db_path: Path, indicator_id: int, dept_ids: list[int]) -> None:
    """지표 1건의 담당 부서 목록을 통째로 교체 (최대 MAX_DEPTS_PER_INDICATOR개까지만 반영)."""
    dept_ids = list(dict.fromkeys(dept_ids))[:MAX_DEPTS_PER_INDICATOR]  # 중복 제거 + 상한
    conn = get_conn(db_path)
    try:
        now = datetime.now().isoformat(timespec="seconds")
        conn.execute("DELETE FROM indicator_dept_assignments WHERE indicator_id=?", (indicator_id,))
        conn.executemany(
            "INSERT OR IGNORE INTO indicator_dept_assignments (indicator_id, dept_id, assigned_at) VALUES (?,?,?)",
            [(indicator_id, d, now) for d in dept_ids],
        )
        conn.execute("UPDATE indicators SET dept_id=? WHERE id=?", (dept_ids[0] if dept_ids else None, indicator_id))
        conn.commit()
    finally:
        conn.close()


def assign_department(db_path: Path, indicator_id: int, dept_id: Optional[int]) -> None:
    """(레거시 호환) 지표 1건을 단일 부서에 배정 - set_indicator_departments([dept_id])와 동일."""
    set_indicator_departments(db_path, indicator_id, [dept_id] if dept_id is not None else [])


# ── 부서 제출물 (3번 기능) ───────────────────────────────────────────────
def create_submission(
    db_path: Path,
    dept_id: int,
    set_id: Optional[int],
    kind: str,
    title: str,
    raw_text: Optional[str],
    quant_value: Optional[float],
    quant_unit: Optional[str],
    file_path: Optional[str],
    submitted_by: str,
    ai_matched_indicator_id: Optional[int],
    ai_similarity: Optional[float],
    ai_summary: Optional[str],
    ai_match_level: Optional[str] = None,
    ai_matched_goal_no: Optional[int] = None,
    ai_matched_target_no: Optional[str] = None,
    ai_classify_method: str = "embedding",
) -> int:
    conn = get_conn(db_path)
    try:
        now = datetime.now().isoformat(timespec="seconds")
        cur = conn.execute(
            "INSERT INTO submissions "
            "(indicator_id, dept_id, set_id, kind, title, raw_text, quant_value, quant_unit, file_path, "
            "submitted_by, submitted_at, ai_matched_indicator_id, ai_similarity, ai_summary, "
            "ai_match_level, ai_matched_goal_no, ai_matched_target_no, ai_classify_method, "
            "reviewed_text, status) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                ai_matched_indicator_id, dept_id, set_id, kind, title, raw_text, quant_value, quant_unit,
                file_path, submitted_by, now, ai_matched_indicator_id, ai_similarity, ai_summary,
                ai_match_level, ai_matched_goal_no, ai_matched_target_no, ai_classify_method,
                ai_summary, "ai_classified",
            ),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def update_submission_ai_classification(
    db_path: Path,
    submission_id: int,
    ai_matched_indicator_id: Optional[int],
    ai_similarity: Optional[float],
    ai_match_level: str,
    ai_matched_goal_no: Optional[int] = None,
    ai_matched_target_no: Optional[str] = None,
) -> None:
    """세분류 요청 시 AI 재분류 결과로 기존 제출물의 분류 정보를 갱신 (검토 전 단계에서만 사용)."""
    conn = get_conn(db_path)
    try:
        conn.execute(
            "UPDATE submissions SET ai_matched_indicator_id=?, ai_similarity=?, ai_match_level=?, "
            "ai_matched_goal_no=?, ai_matched_target_no=? WHERE id=?",
            (ai_matched_indicator_id, ai_similarity, ai_match_level,
             ai_matched_goal_no, ai_matched_target_no, submission_id),
        )
        conn.commit()
    finally:
        conn.close()


def list_submissions(
    db_path: Path, dept_id: Optional[int] = None, status: Optional[str] = None
) -> list[dict]:
    conn = get_conn(db_path)
    try:
        q = "SELECT * FROM submissions WHERE 1=1"
        params: list[Any] = []
        if dept_id is not None:
            q += " AND dept_id=?"
            params.append(dept_id)
        if status is not None:
            q += " AND status=?"
            params.append(status)
        q += " ORDER BY id DESC"
        rows = conn.execute(q, params).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_submission(db_path: Path, submission_id: int) -> Optional[dict]:
    conn = get_conn(db_path)
    try:
        row = conn.execute("SELECT * FROM submissions WHERE id=?", (submission_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def review_submission(
    db_path: Path, submission_id: int, reviewed_text: str,
    reviewed_value: Optional[float], reviewed_by: str,
) -> None:
    conn = get_conn(db_path)
    try:
        now = datetime.now().isoformat(timespec="seconds")
        conn.execute(
            "UPDATE submissions SET reviewed_text=?, reviewed_value=?, reviewed_by=?, "
            "reviewed_at=?, status='staff_reviewed' WHERE id=?",
            (reviewed_text, reviewed_value, reviewed_by, now, submission_id),
        )
        conn.commit()
    finally:
        conn.close()


def approve_submission(db_path: Path, submission_id: int, approved_by: str) -> None:
    conn = get_conn(db_path)
    try:
        now = datetime.now().isoformat(timespec="seconds")
        conn.execute(
            "UPDATE submissions SET approved_by=?, approved_at=?, status='dept_approved' WHERE id=?",
            (approved_by, now, submission_id),
        )
        conn.commit()
    finally:
        conn.close()


# ── 기관 보고서 (5번 기능) ───────────────────────────────────────────────
def create_org_report(
    db_path: Path, title: str, content_md: str, submission_ids: list[int], created_by: str
) -> int:
    conn = get_conn(db_path)
    try:
        now = datetime.now().isoformat(timespec="seconds")
        cur = conn.execute(
            "INSERT INTO org_reports (title, content_md, submission_ids_json, created_by, created_at) "
            "VALUES (?,?,?,?,?)",
            (title, content_md, json.dumps(submission_ids), created_by, now),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def list_org_reports(db_path: Path) -> list[dict]:
    conn = get_conn(db_path)
    try:
        rows = conn.execute("SELECT * FROM org_reports ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_org_report(db_path: Path, report_id: int) -> Optional[dict]:
    conn = get_conn(db_path)
    try:
        row = conn.execute("SELECT * FROM org_reports WHERE id=?", (report_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()
