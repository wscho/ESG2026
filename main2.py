"""
지자체 SDG 보고서 작성 워크플로 (main2)
1. 지자체 지표셋 업로드 -> UN-SDG/K-SDG 정합성 자동 검사
2. 관리자가 지표 <-> 부서 매칭 (부서는 합성 데이터, 자동 랜덤 배정 가능)
3. 부서가 담당 지표에 문서/정량값 제출 -> 임베딩 유사도로 관련 지표 자동 분류 + 요약
4. 부서 담당자가 AI 분류 결과를 검토/수정/확정 -> 부서 관리자 승인
5. 조직 전체 관리자가 부서별 승인 제출물을 모아 기관 보고서 작성
"""
from __future__ import annotations

import json
import re
import sqlite3
import uuid
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

load_dotenv()

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None  # type: ignore

try:
    from PIL import Image
    import pytesseract
except ImportError:
    Image = None  # type: ignore
    pytesseract = None  # type: ignore

from core.utils import normalize_columns, read_csv_auto_encoding
from core.sdg_evaluator import SDGEvaluator
from core import workflow_db as wdb

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static2"
TEMPLATES_DIR = BASE_DIR / "templates2"
UPLOAD_DIR = BASE_DIR / "uploads2"
WORKFLOW_DB = BASE_DIR / "main2.db"
PORTAL_DB = BASE_DIR / "sdg_portal.db"  # 기존 포털의 UN/K-SDG 기준 데이터 재사용

for d in (STATIC_DIR, TEMPLATES_DIR, UPLOAD_DIR):
    d.mkdir(exist_ok=True)
(STATIC_DIR / "css").mkdir(exist_ok=True)
(STATIC_DIR / "js").mkdir(exist_ok=True)

DEFAULT_EMBEDDING_MODEL = "bge-m3"
REFERENCE_SHEETS = {
    "UN_SDGs": "UN_SDG",
    "통계청(UN)": "UN_통계청",
    "K_SDGs": "K_SDGs",
}
DEFAULT_INDICATOR_EXCEL = BASE_DIR / "sdg지표관리" / "SDGs지표통합2.xlsx"
# 지표셋 선택 UI에서 숨길 기준 데이터 시트 (기관 지표셋이 아님)
_REFERENCE_SHEET_NAMES = {"UN_SDG", "UN_통계청", "K_SDGs"}

# 부서 담당자 전용 임시 업로드 캐시 (DB 미저장, 조직관리자의 ③업로드·④매칭과 완전히 무관하게 동작).
# {upload_token: {"filename": str, "content": bytes}}
_dept_upload_cache: dict[str, dict] = {}

# 부서 담당자가 제출용으로 올린 원본 문서(PDF 등) 임시 캐시 - '저장' 버튼 클릭 시 uploads2/에 복사할 원본.
# {doc_token: {"filename": str, "content": bytes}}
_dept_doc_cache: dict[str, dict] = {}

app = FastAPI(
    title="SDGs보고서 작성 PoC 시스템",
    description="지표셋 업로드 -> 정합성 검사 -> 부서 매칭 -> 제출/AI분류 -> 검토/승인 -> 기관 보고서",
    version="1.0.0",
)
app.mount("/static2", StaticFiles(directory=str(STATIC_DIR)), name="static2")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

wdb.init_db(WORKFLOW_DB)

_evaluator_cache: dict[str, SDGEvaluator] = {}
_reference_df_cache: dict[str, pd.DataFrame] = {}


# ── 기준 데이터(UN/K-SDG) 로드 ───────────────────────────────────────────
def _load_reference_df(reference_set: str) -> pd.DataFrame:
    """기존 sdg_portal.db(sdg_indicators)에서 UN_SDGs/통계청(UN)/K_SDGs 기준 지표를 읽는다."""
    if reference_set in _reference_df_cache:
        return _reference_df_cache[reference_set]
    if not PORTAL_DB.exists():
        raise HTTPException(status_code=503, detail="기준 데이터(sdg_portal.db)가 없습니다. 먼저 포털을 실행해 DB를 빌드하세요.")

    conn = sqlite3.connect(str(PORTAL_DB))
    conn.row_factory = sqlite3.Row
    try:
        target_display = reference_set
        row = conn.execute(
            "SELECT sheet_id FROM sdg_sheets WHERE display_name = ? LIMIT 1", (target_display,)
        ).fetchone()
        if row is None:
            # 정규화 전 표기(UN_SDG 등)도 시도
            alt = REFERENCE_SHEETS.get(reference_set)
            if alt:
                row = conn.execute(
                    "SELECT sheet_id FROM sdg_sheets WHERE display_name = ? LIMIT 1", (alt,)
                ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail=f"기준 시트 '{reference_set}'를 찾을 수 없습니다.")
        sheet_id = row["sheet_id"]
        data_rows = conn.execute(
            "SELECT goal_no, goal_name, target_no, target_name, indicator_no, indicator "
            "FROM sdg_indicators WHERE sheet_id=? ORDER BY id",
            (sheet_id,),
        ).fetchall()
    finally:
        conn.close()

    df = pd.DataFrame(
        [
            {
                "목표번호": r["goal_no"],
                "목표명": r["goal_name"],
                "세부목표번호": r["target_no"],
                "세부목표": r["target_name"],
                "지표번호": r["indicator_no"],
                "지표": r["indicator"],
            }
            for r in data_rows
        ]
    )
    df = normalize_columns(df)
    _reference_df_cache[reference_set] = df
    return df


def _get_evaluator(embedding_model: str) -> SDGEvaluator:
    if embedding_model not in _evaluator_cache:
        _evaluator_cache[embedding_model] = SDGEvaluator(embedding_model)
    return _evaluator_cache[embedding_model]


def _find_matching_sheet(sheet_names: list[str], org_name: str) -> Optional[str]:
    """기관명과 가장 잘 맞는 시트명을 찾는다.
    1) 공백 제거 후 완전 일치, 2) 시트명이 기관명을 포함, 3) 기관명이 시트명을 포함 순으로 탐색."""
    target = re.sub(r"\s+", "", org_name or "").lower()
    if not target:
        return None

    normalized = {re.sub(r"\s+", "", s or "").lower(): s for s in sheet_names}
    if target in normalized:
        return normalized[target]

    for norm_name, original in normalized.items():
        if target and target in norm_name:
            return original
    for norm_name, original in normalized.items():
        if norm_name and norm_name in target:
            return original
    return None


def _list_default_excel_org_sheets() -> list[str]:
    """SDGs지표통합.xlsx에서 기준 데이터(UN/K-SDG)를 제외한 기관 지표셋 시트 목록."""
    if not DEFAULT_INDICATOR_EXCEL.exists():
        return []
    xl = pd.ExcelFile(str(DEFAULT_INDICATOR_EXCEL))
    return [s for s in xl.sheet_names if s not in _REFERENCE_SHEET_NAMES]


def _read_df_from_excel_bytes(content: bytes, org_name: str, source_label: str) -> tuple[pd.DataFrame, str]:
    xl = pd.ExcelFile(BytesIO(content))
    sheet_names = xl.sheet_names
    if len(sheet_names) > 1:
        matched_sheet = _find_matching_sheet(sheet_names, org_name)
        if matched_sheet is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"입력한 기관명 '{org_name}'과(와) 일치하는 시트를 {source_label}에서 찾지 못했습니다. "
                    f"시트 목록: {', '.join(sheet_names)}"
                ),
            )
    else:
        matched_sheet = sheet_names[0]
    df = xl.parse(matched_sheet)
    return df, matched_sheet


def _read_upload_df(filename: str, content: bytes, org_name: str = "") -> pd.DataFrame:
    ext = Path(filename).suffix.lower()
    matched_sheet = None
    if ext in (".xlsx", ".xls"):
        df, matched_sheet = _read_df_from_excel_bytes(content, org_name, "업로드 파일")
    elif ext == ".csv":
        df = read_csv_auto_encoding(BytesIO(content))
    else:
        raise HTTPException(status_code=400, detail="CSV 또는 Excel(.xlsx) 파일만 지원합니다.")
    if df is None or df.empty:
        raise HTTPException(status_code=400, detail="파일에서 데이터를 읽지 못했습니다.")
    df = normalize_columns(df)
    if "지표" not in df.columns:
        detail = "'지표' 컬럼을 찾을 수 없습니다. (목표번호/목표명/세부목표번호/세부목표/지표번호/지표)"
        if matched_sheet:
            detail = f"시트 '{matched_sheet}'에서 " + detail
        raise HTTPException(status_code=400, detail=detail)
    return df


def _list_excel_sheet_names(filename: str, content: bytes) -> list[str]:
    ext = Path(filename).suffix.lower()
    if ext not in (".xlsx", ".xls"):
        raise HTTPException(status_code=400, detail="시트 목록 조회는 Excel(.xlsx) 파일만 지원합니다.")
    try:
        xl = pd.ExcelFile(BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"엑셀 파일을 읽지 못했습니다: {e}")
    return list(xl.sheet_names)


def _read_sheet_df_by_name(content: bytes, sheet_name: str, label: str) -> pd.DataFrame:
    """업로드 파일에서 지정한 시트명을 그대로 읽어 표준 컬럼으로 정규화."""
    try:
        xl = pd.ExcelFile(BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"엑셀 파일을 읽지 못했습니다: {e}")
    if sheet_name not in xl.sheet_names:
        raise HTTPException(
            status_code=400,
            detail=f"{label} 시트 '{sheet_name}'를 파일에서 찾을 수 없습니다. 시트 목록: {', '.join(xl.sheet_names)}",
        )
    df = xl.parse(sheet_name)
    df = normalize_columns(df)
    if "지표" not in df.columns:
        raise HTTPException(status_code=400, detail=f"{label} 시트 '{sheet_name}'에서 '지표' 컬럼을 찾을 수 없습니다.")
    return df


# ═══════════════════════════════════════════════════════════════════════
# 페이지
# ═══════════════════════════════════════════════════════════════════════
@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse(
        "index2.html",
        {"request": request, "title": "SDGs보고서 작성 PoC 시스템"},
    )


# ═══════════════════════════════════════════════════════════════════════
# 1) 지자체 지표셋 업로드 -> 정합성 검사
# ═══════════════════════════════════════════════════════════════════════
@app.get("/api/w/default-excel-orgs")
async def api_list_default_excel_orgs():
    """기본 제공 SDGs지표통합.xlsx의 기관 지표셋 시트 목록 (UN/K-SDG 기준 데이터 시트 제외)."""
    return {
        "filename": DEFAULT_INDICATOR_EXCEL.name,
        "exists": DEFAULT_INDICATOR_EXCEL.exists(),
        "orgs": _list_default_excel_org_sheets(),
    }


@app.get("/api/w/default-excel-file")
async def api_download_default_excel_file():
    """기본 제공 SDGs지표통합.xlsx 파일 자체를 반환 (③단계 파일 입력창에 미리 채우는 용도)."""
    if not DEFAULT_INDICATOR_EXCEL.exists():
        raise HTTPException(status_code=404, detail=f"기본 파일 '{DEFAULT_INDICATOR_EXCEL.name}'을 찾을 수 없습니다.")
    return FileResponse(
        str(DEFAULT_INDICATOR_EXCEL),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=DEFAULT_INDICATOR_EXCEL.name,
    )


@app.post("/api/w/sheet-names")
async def api_list_uploaded_sheet_names(file: UploadFile = File(...)):
    """업로드한 Excel 파일의 시트명 목록만 반환 (기관명·기준 데이터 드롭다운 채우기용)."""
    content = await file.read()
    sheet_names = _list_excel_sheet_names(file.filename, content)
    return {"filename": file.filename, "sheets": sheet_names}


@app.post("/api/w/indicator-sets")
async def upload_indicator_set(
    org_name: str = Form(...),
    uploaded_by: str = Form("조직 담당자"),
    embedding_model: str = Form(DEFAULT_EMBEDDING_MODEL),
    reference_set: str = Form("UN_SDGs"),
    file: UploadFile = File(...),
):
    content = await file.read()
    source_filename = file.filename
    sheet_names = _list_excel_sheet_names(file.filename, content)

    # 기관명 시트: 파일 내 시트명과 정확히 일치하면 그대로, 아니면 근사 매칭 시도(기존 동작 호환)
    if org_name in sheet_names:
        local_df = _read_sheet_df_by_name(content, org_name, "기관명")
    else:
        local_df = _read_upload_df(file.filename, content, org_name)

    # 기준 데이터: 업로드 파일 내 시트명이면 그 시트를 사용, 아니면 기존 포털 DB(sdg_portal.db) 기준 데이터 사용
    if reference_set in sheet_names:
        ref_df = _read_sheet_df_by_name(content, reference_set, "기준 데이터")
    else:
        ref_df = _load_reference_df(reference_set)

    evaluator = _get_evaluator(embedding_model)
    evaluator.set_un_sdg(ref_df.copy())
    evaluator.set_local_sdg(local_df.copy())

    result_df = evaluator.evaluate(direction="local_to_un", goal_filter=True)
    # 업로드 원본 행(지자체 지표 기준)만 사용 - outer join으로 붙은 미매칭(UN) 행은 제외
    local_rows = result_df[result_df["매칭여부"] != "미매칭(UN)"].copy()

    # 매칭된 기준지표(UN/K-SDG)의 지표번호 역조회: (세부목표번호, 지표텍스트) -> 지표번호
    ref_lookup: dict[tuple[str, str], str] = {}
    for _, rr in ref_df.iterrows():
        key = (str(rr.get("세부목표번호", "") or ""), str(rr.get("지표", "") or ""))
        ref_lookup.setdefault(key, str(rr.get("지표번호", "") or ""))
    # 텍스트만으로도 찾을 수 있도록 보조 맵 (세부목표번호 불일치 시 대비)
    ref_lookup_text_only: dict[str, str] = {}
    for _, rr in ref_df.iterrows():
        text_key = str(rr.get("지표", "") or "")
        ref_lookup_text_only.setdefault(text_key, str(rr.get("지표번호", "") or ""))

    def _lookup_ref_indicator_no(target_no: str, indicator_text: str) -> Optional[str]:
        key = (str(target_no or ""), str(indicator_text or ""))
        if key in ref_lookup:
            return ref_lookup[key]
        return ref_lookup_text_only.get(str(indicator_text or ""))

    # 원본 df와 순서 매칭이 보장되지 않으므로, 지표 텍스트 기준으로 원본 메타(목표명 등) 보강
    local_df_idx = local_df.reset_index(drop=True)
    merged_rows: list[dict] = []
    used_orig_idx: set[int] = set()
    for _, r in local_rows.iterrows():
        indicator_text = str(r.get("지자체_지표", "") or "")
        match_idx = None
        for oi, orow in local_df_idx.iterrows():
            if oi in used_orig_idx:
                continue
            if str(orow.get("지표", "") or "") == indicator_text:
                match_idx = oi
                break
        orig = local_df_idx.loc[match_idx] if match_idx is not None else {}
        if match_idx is not None:
            used_orig_idx.add(match_idx)
        merged_rows.append(
            {
                "목표번호": orig.get("목표번호") if match_idx is not None else r.get("지자체_목표"),
                "목표명": orig.get("목표명") if match_idx is not None else None,
                "세부목표번호": orig.get("세부목표번호") if match_idx is not None else None,
                "세부목표": orig.get("세부목표") if match_idx is not None else None,
                "지표번호": orig.get("지표번호") if match_idx is not None else None,
                "지표": indicator_text,
                "UN_세부목표": r.get("UN_세부목표"),
                "UN_지표번호": _lookup_ref_indicator_no(r.get("UN_세부목표"), r.get("UN_지표")),
                "UN_지표": r.get("UN_지표"),
                "유사도": r.get("유사도"),
                "매칭여부": r.get("매칭여부"),
                "P1": r.get("P1"), "P2": r.get("P2"), "P3": r.get("P3"),
                "P4": r.get("P4"), "P5": r.get("P5"),
            }
        )

    set_id = wdb.save_indicator_set(
        WORKFLOW_DB, org_name, uploaded_by, source_filename, embedding_model, reference_set, merged_rows
    )
    return {"set_id": set_id, "indicator_count": len(merged_rows)}


@app.get("/api/w/indicator-sets")
async def api_list_indicator_sets():
    return {"sets": wdb.list_indicator_sets(WORKFLOW_DB)}


@app.get("/api/w/indicator-sets/{set_id}")
async def api_get_indicator_set(set_id: int, dept_id: Optional[int] = None):
    """지표셋 상세. dept_id를 주면 해당 부서가 담당하는 지표(목표/세부목표/지표번호)만 반환한다."""
    s = wdb.get_indicator_set(WORKFLOW_DB, set_id)
    if not s:
        raise HTTPException(status_code=404, detail="지표셋을 찾을 수 없습니다.")
    indicators = wdb.list_indicators(WORKFLOW_DB, set_id, dept_id=dept_id)
    return {"set": s, "indicators": indicators}


@app.delete("/api/w/indicator-sets/{set_id}")
async def api_delete_indicator_set(set_id: int):
    """지표셋과 딸린 지표/부서배정/제출내역을 함께 삭제한다."""
    ok = wdb.delete_indicator_set(WORKFLOW_DB, set_id)
    if not ok:
        raise HTTPException(status_code=404, detail="지표셋을 찾을 수 없습니다.")
    return {"deleted": set_id}


# ═══════════════════════════════════════════════════════════════════════
# 2) 지표 <-> 부서 매칭
# ═══════════════════════════════════════════════════════════════════════
@app.get("/api/w/departments")
async def api_list_departments():
    return {"departments": wdb.list_departments(WORKFLOW_DB)}


@app.get("/api/w/departments/{dept_id}/indicator-sets")
async def api_list_dept_indicator_sets(dept_id: int):
    """해당 부서에 지표가 1건 이상 배정된 기관(지표셋) 목록 - 제출 시 소속 기관 선택용.
    '전부처'에 배정된 지표는 어느 부서를 선택하든 함께 포함한다."""
    conn = sqlite3.connect(str(WORKFLOW_DB))
    conn.row_factory = sqlite3.Row
    try:
        all_depts_row = conn.execute(
            "SELECT id FROM departments WHERE name=?", (wdb.ALL_DEPARTMENTS_NAME,)
        ).fetchone()
        dept_ids_filter = {dept_id}
        if all_depts_row:
            dept_ids_filter.add(all_depts_row["id"])
        placeholders = ",".join("?" for _ in dept_ids_filter)
        rows = conn.execute(
            "SELECT s.id, s.org_name, s.reference_set, COUNT(DISTINCT i.id) AS indicator_count "
            "FROM indicator_sets s "
            "JOIN indicators i ON i.set_id = s.id "
            "JOIN indicator_dept_assignments ida ON ida.indicator_id = i.id "
            f"WHERE ida.dept_id IN ({placeholders}) GROUP BY s.id ORDER BY s.id DESC",
            tuple(dept_ids_filter),
        ).fetchall()
        return {"sets": [dict(r) for r in rows]}
    finally:
        conn.close()


@app.post("/api/w/indicator-sets/{set_id}/auto-assign")
async def api_auto_assign(set_id: int, seed: Optional[int] = None, overwrite: bool = False):
    """지표를 부서에 자동 배정. overwrite=False(기본)면 이미 담당부서가 지정된 지표는 건드리지 않고
    미배정 지표에만 새로 배정한다 - 한 번 지정한 담당부서1은 명시적 수정 전까지 계속 재활용된다."""
    if not wdb.get_indicator_set(WORKFLOW_DB, set_id):
        raise HTTPException(status_code=404, detail="지표셋을 찾을 수 없습니다.")
    count = wdb.auto_assign_departments(WORKFLOW_DB, set_id, seed=seed, overwrite=overwrite)
    return {"assigned": count, "overwrite": overwrite}


@app.post("/api/w/indicators/{indicator_id}/assign")
async def api_assign_department(indicator_id: int, dept_ids: list[int] = Form(default=[])):
    """지표 1건의 담당 부서를 통째로 교체 (최대 MAX_DEPTS_PER_INDICATOR개까지 공동 담당 가능)."""
    if not wdb.get_indicator(WORKFLOW_DB, indicator_id):
        raise HTTPException(status_code=404, detail="지표를 찾을 수 없습니다.")
    if len(dept_ids) > wdb.MAX_DEPTS_PER_INDICATOR:
        raise HTTPException(
            status_code=400,
            detail=f"한 지표는 최대 {wdb.MAX_DEPTS_PER_INDICATOR}개 부서까지만 담당할 수 있습니다.",
        )
    wdb.set_indicator_departments(WORKFLOW_DB, indicator_id, dept_ids)
    return {"ok": True, "dept_ids": dept_ids}


# ═══════════════════════════════════════════════════════════════════════
# 3) 부서 제출 (문서/정량지표) -> AI 분류·요약
# ═══════════════════════════════════════════════════════════════════════
_TEXT_FILE_EXTS = {".txt", ".md", ".csv", ".json"}


def _extract_text_from_file(filename: str, content: bytes) -> str:
    """첨부 파일에서 텍스트를 추출. PDF는 PyMuPDF로 본문 추출, 텍스트류는 UTF-8 디코딩,
    그 외 바이너리(이미지/워드/엑셀 등)는 내용을 텍스트로 취급하지 않는다."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        if fitz is None:
            return ""
        try:
            doc = fitz.open(stream=content, filetype="pdf")
            try:
                pages = [page.get_text() or "" for page in doc]
            finally:
                doc.close()
            return re.sub(r"\s+", " ", "".join(pages)).strip()
        except Exception:
            return ""
    if ext in _TEXT_FILE_EXTS:
        try:
            return content.decode("utf-8", errors="ignore")
        except Exception:
            return ""
    if ext in {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tif", ".tiff"}:
        if Image is None or pytesseract is None:
            return ""
        try:
            with Image.open(BytesIO(content)) as image:
                return pytesseract.image_to_string(image, lang="kor+eng").strip()
        except Exception:
            return ""
    # 워드/엑셀/이미지 등 미지원 바이너리 - 원문을 텍스트로 취급하지 않음
    return ""


def _summarize_text(text: str, max_len: int = 220) -> str:
    """LLM 미사용 - 문서 앞부분 요약(첫 문장들 발췌)."""
    t = re.sub(r"\s+", " ", text or "").strip()
    if len(t) <= max_len:
        return t
    cut = t[:max_len]
    last_period = max(cut.rfind("."), cut.rfind("다."), cut.rfind("요."))
    if last_period > max_len * 0.4:
        cut = cut[: last_period + 1]
    return cut + " …"


def _cosine_sim(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    return float(np.dot(vec_a.flatten(), vec_b.flatten()) /
                 (np.linalg.norm(vec_a) * np.linalg.norm(vec_b) + 1e-9))


# ── Claude 기반 AI 분류 (임베딩 유사도 방식의 대안) ──────────────────────
_anthropic_client = None


def _get_anthropic_client():
    global _anthropic_client
    if _anthropic_client is None:
        import os
        api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            raise HTTPException(
                status_code=503,
                detail="ANTHROPIC_API_KEY가 설정되지 않았습니다. .env에 키를 추가하세요.",
            )
        import anthropic
        _anthropic_client = anthropic.Anthropic(api_key=api_key)
    return _anthropic_client


_CLAUDE_CLASSIFY_TOOL = {
    "name": "select_indicator",
    "description": "제출된 문서/정량값 내용과 가장 관련이 깊은 지표 하나를 후보 목록에서 선택한다.",
    "input_schema": {
        "type": "object",
        "properties": {
            "indicator_id": {
                "type": "integer",
                "description": "선택한 지표의 id (후보 목록의 id 값 중 하나). 적절한 후보가 전혀 없으면 null.",
            },
            "reason": {
                "type": "string",
                "description": "이 지표를 선택한 이유 (한 문장, 한국어)",
            },
            "relevance": {
                "type": "string",
                "enum": ["매우 밀접", "관련성 상당", "관련성 적음"],
                "description": "문서가 해당 지표 산정에 직접 쓰일 수 있는 정도",
            },
        },
            "required": ["indicator_id", "reason", "relevance"],
    },
}


def _ai_classify_claude(
    candidates: list[dict],
    text: str,
    match_level: str = "goal",
    goal_no: Optional[int] = None,
    target_no: Optional[str] = None,
    model: Optional[str] = None,
) -> dict:
    """주어진 후보 지표 목록(candidates) 중 Claude(Anthropic API)로 텍스트와 가장 관련 깊은 지표를 선택.
    candidates: [{id, indicator, indicator_no, goal_no, goal_name, target_no, target_name}, ...]
    _ai_classify(임베딩 유사도 방식)와 동일한 반환 형식을 사용한다."""
    import os

    rows = candidates
    summary = _summarize_text(text)
    result = {
        "matched_indicator_id": None, "matched_indicator_no": None, "matched_indicator_text": None,
        "similarity": None, "summary": summary, "matches": None,
        "relevance": "관련성 상당",
        "match_level": match_level, "matched_goal_no": goal_no, "matched_target_no": target_no,
    }
    if not rows or not text.strip():
        return result

    # match_level에 따라 후보군을 좁힌다 (임베딩 방식과 동일한 계층 규칙).
    if match_level in ("target", "indicator") and goal_no is not None:
        rows = [r for r in rows if r["goal_no"] == goal_no]
    if match_level == "indicator" and target_no is not None:
        rows = [r for r in rows if str(r["target_no"] or "") == str(target_no)]
    if not rows:
        return result

    level_desc = {
        "goal": "아래 후보는 여러 SDG 목표(1~17)에 걸쳐 있다.",
        "target": f"아래 후보는 모두 목표 {goal_no}에 속하며, 서로 다른 세부목표로 나뉘어 있다.",
        "indicator": f"아래 후보는 모두 목표 {goal_no} · 세부목표 {target_no}에 속한다.",
    }.get(match_level, "")

    candidate_lines = []
    for r in rows:
        candidate_lines.append(
            f"- id={r['id']} | 목표{r['goal_no']} | 세부목표 {r['target_no']} | "
            f"지표번호 {r['indicator_no']} | {r['indicator']}"
        )
    candidates_text = "\n".join(candidate_lines)

    prompt = (
        f"다음은 부서가 제출한 문서/정량지표 내용이다:\n\n\"\"\"\n{text.strip()[:4000]}\n\"\"\"\n\n"
        f"아래는 이 부서가 담당하는 SDG 지표 후보 목록이다. {level_desc}\n\n{candidates_text}\n\n"
        "이 후보 목록 중에서 제출 내용과 가장 관련이 깊은 지표 하나를 select_indicator 도구로 선택하라. "
        "완벽히 일치하는 후보가 없더라도, 후보들 중 상대적으로 가장 관련 깊은 것을 반드시 골라라. "
        "indicator_id를 비워두는 것은 제출 내용이 이 부서 업무와 전혀 무관한 경우로 한정한다."
    )

    client = _get_anthropic_client()
    model_id = model or os.getenv("ANTHROPIC_CLASSIFY_MODEL", "claude-sonnet-5").strip() or "claude-sonnet-5"

    try:
        response = client.messages.create(
            model=model_id,
            max_tokens=1024,
            tools=[_CLAUDE_CLASSIFY_TOOL],
            tool_choice={"type": "tool", "name": "select_indicator"},
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Claude 호출 실패: {e}")

    tool_input = None
    for block in response.content:
        if block.type == "tool_use" and block.name == "select_indicator":
            tool_input = block.input
            break
    if tool_input is None:
        return result

    matched_id = tool_input.get("indicator_id")
    try:
        matched_id = int(matched_id) if matched_id is not None else None
    except (TypeError, ValueError):
        matched_id = None
    reason = tool_input.get("reason") or ""
    relevance = tool_input.get("relevance") or "관련성 상당"
    if relevance not in {"매우 밀접", "관련성 상당", "관련성 적음"}:
        relevance = "관련성 상당"
    if matched_id is None:
        # Claude가 필수 필드를 누락하거나 null로 반환해도 문서를 미분류로 버리지 않는다.
        # 후보 지표명과 원문 사이의 단순 토큰 겹침을 최후의 결정 기준으로 사용한다.
        text_tokens = set(re.findall(r"[가-힣A-Za-z0-9]{2,}", text.lower()))
        ranked = sorted(
            rows,
            key=lambda row: len(text_tokens & set(re.findall(r"[가-힣A-Za-z0-9]{2,}", str(row.get("indicator") or "").lower()))),
            reverse=True,
        )
        matched_row = ranked[0] if ranked else None
    else:
        matched_row = next((r for r in rows if r["id"] == matched_id), None)

    if matched_row is None:
        result["summary"] = (reason + " " + summary).strip() if reason else summary
        return result

    result["matched_indicator_id"] = matched_row["id"]
    result["matched_indicator_no"] = matched_row["indicator_no"]
    result["matched_indicator_text"] = matched_row["indicator"]
    result["matched_goal_no"] = matched_row["goal_no"]
    result["matched_target_no"] = matched_row["target_no"]
    result["similarity"] = None  # Claude 방식은 코사인 유사도를 산출하지 않음
    result["relevance"] = relevance
    if reason:
        result["summary"] = reason + " — " + summary
    return result


def _fetch_candidate_indicators(dept_id: int, set_id: Optional[int]) -> list[dict]:
    """부서에 배정된 지표 중, set_id가 주어지면 해당 기관(지표셋) 소속 지표만 후보로 좁힌다.
    지표 1건을 최대 MAX_DEPTS_PER_INDICATOR개 부서가 공동 담당할 수 있으므로 다대다 매핑 테이블을 기준으로 조회한다."""
    conn = sqlite3.connect(str(WORKFLOW_DB))
    conn.row_factory = sqlite3.Row
    try:
        if set_id is not None:
            rows = conn.execute(
                "SELECT DISTINCT i.id, i.indicator, i.indicator_no, i.goal_no, i.goal_name, "
                "i.target_no, i.target_name "
                "FROM indicators i JOIN indicator_dept_assignments ida ON ida.indicator_id = i.id "
                "WHERE ida.dept_id=? AND i.set_id=?",
                (dept_id, set_id),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT DISTINCT i.id, i.indicator, i.indicator_no, i.goal_no, i.goal_name, "
                "i.target_no, i.target_name "
                "FROM indicators i JOIN indicator_dept_assignments ida ON ida.indicator_id = i.id "
                "WHERE ida.dept_id=?",
                (dept_id,),
            ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _candidates_from_sheet_df(df: pd.DataFrame) -> list[dict]:
    """업로드된 시트 DataFrame(정규화됨)을 _ai_classify* 후보 형식(list[dict])으로 변환.
    DB에 저장하지 않으며, id는 이 요청 내에서만 유효한 행 인덱스(0-based)를 사용한다."""
    candidates = []
    for idx, row in df.reset_index(drop=True).iterrows():
        indicator_text = str(row.get("지표", "") or "")
        if not indicator_text.strip():
            continue
        goal_no = row.get("목표번호")
        try:
            goal_no = int(float(goal_no)) if goal_no not in (None, "", "N/A") else None
        except (ValueError, TypeError):
            goal_no = None
        candidates.append({
            "id": idx,
            "indicator": indicator_text,
            "indicator_no": row.get("지표번호"),
            "goal_no": goal_no,
            "goal_name": row.get("목표명"),
            "target_no": row.get("세부목표번호"),
            "target_name": row.get("세부목표"),
        })
    return candidates


def _best_by_text(evaluator: SDGEvaluator, query_vec: np.ndarray, candidates: list[tuple[Any, str]]) -> tuple[Optional[Any], float]:
    """(키, 텍스트) 후보 목록 중 query_vec과 가장 유사한 키를 반환."""
    best_key, best_sim = None, -1.0
    for key, cand_text in candidates:
        if not cand_text or not str(cand_text).strip():
            continue
        try:
            cand_vec = evaluator.embed(str(cand_text))
        except Exception:
            continue
        sim = _cosine_sim(query_vec, cand_vec)
        if sim > best_sim:
            best_sim, best_key = sim, key
    return best_key, best_sim


def _all_sims_by_text(evaluator: SDGEvaluator, query_vec: np.ndarray, candidates: list[tuple[Any, str]]) -> list[tuple[Any, float]]:
    """(키, 텍스트) 후보 전체에 대해 (키, 유사도)를 유사도 내림차순으로 반환."""
    scored = []
    for key, cand_text in candidates:
        if not cand_text or not str(cand_text).strip():
            continue
        try:
            cand_vec = evaluator.embed(str(cand_text))
        except Exception:
            continue
        scored.append((key, _cosine_sim(query_vec, cand_vec)))
    scored.sort(key=lambda t: t[1], reverse=True)
    return scored


MULTI_MATCH_SIMILARITY_THRESHOLD = 0.8


def _relevance_label(similarity: Optional[float]) -> str:
    if similarity is None:
        return "관련성 상당"
    if similarity >= 0.8:
        return "매우 밀접"
    if similarity >= 0.6:
        return "관련성 상당"
    return "관련성 적음"


def _ai_classify(
    candidates: list[dict],
    text: str,
    embedding_model: str,
    match_level: str = "goal",
    goal_no: Optional[int] = None,
    target_no: Optional[str] = None,
) -> dict:
    """주어진 후보 지표 목록(candidates) 중 텍스트와 가장 유사한 항목을 계층적으로 추천.
    candidates: [{id, indicator, indicator_no, goal_no, goal_name, target_no, target_name}, ...]
    match_level: 'goal' -> 목표 단위로 먼저 추론 후 그 안에서 지표 top-1
                 'target' -> 이미 정해진 목표 안에서 세부목표 단위로 추론 후 그 안에서 지표 top-1
                 'indicator' -> 이미 정해진 세부목표 안에서 지표 전체 top-1
    반환: dict(matched_indicator_id, matched_indicator_no, matched_indicator_text,
              similarity, summary, match_level, matched_goal_no, matched_target_no)
    """
    rows = candidates
    summary = _summarize_text(text)
    result = {
        "matched_indicator_id": None, "matched_indicator_no": None, "matched_indicator_text": None,
        "similarity": None, "summary": summary, "matches": None,
        "relevance": "관련성 상당",
        "match_level": match_level, "matched_goal_no": goal_no, "matched_target_no": target_no,
    }
    if not rows or not text.strip():
        return result

    evaluator = _get_evaluator(embedding_model)
    try:
        query_vec = evaluator.embed(text)
    except Exception:
        return result

    # match_level에 따라 후보군을 좁힌다.
    if match_level in ("target", "indicator") and goal_no is not None:
        rows = [r for r in rows if r["goal_no"] == goal_no]
    if match_level == "indicator" and target_no is not None:
        rows = [r for r in rows if str(r["target_no"] or "") == str(target_no)]
    if not rows:
        return result

    if match_level == "goal":
        # 1) 후보를 목표번호별로 그룹화하고, 그룹 대표 텍스트(지표명 연결)로 가장 유사한 목표를 찾는다.
        groups: dict[Optional[int], list[str]] = {}
        for r in rows:
            groups.setdefault(r["goal_no"], []).append(str(r["indicator"] or ""))
        group_candidates = [(g, " ".join(texts)) for g, texts in groups.items()]
        best_goal, best_goal_sim = _best_by_text(evaluator, query_vec, group_candidates)
        if best_goal is None:
            return result
        goal_no = best_goal
        rows = [r for r in rows if r["goal_no"] == goal_no]
        result["matched_goal_no"] = goal_no

    elif match_level == "target":
        groups = {}
        for r in rows:
            groups.setdefault(r["target_no"], []).append(str(r["indicator"] or ""))
        group_candidates = [(t, " ".join(texts)) for t, texts in groups.items()]
        best_target, _ = _best_by_text(evaluator, query_vec, group_candidates)
        if best_target is None:
            return result
        target_no = best_target
        rows = [r for r in rows if str(r["target_no"] or "") == str(target_no)]
        result["matched_target_no"] = target_no

    # 최종: 좁혀진 후보 지표 전체의 유사도를 계산해 top-1(+동점) 및 임계값 이상 복수 추천을 함께 구성.
    # match_level == 'indicator'(최종 지표번호 단계)에서만 임계값 이상 후보가 2개 이상이면 모두 추천한다.
    indicator_candidates = [(r["id"], str(r["indicator"] or "")) for r in rows]
    scored = _all_sims_by_text(evaluator, query_vec, indicator_candidates)
    if scored:
        best_id, best_sim = scored[0]
        result["matched_indicator_id"] = best_id
        result["similarity"] = round(best_sim, 3)
        result["relevance"] = _relevance_label(result["similarity"])
        matched_row = next((r for r in rows if r["id"] == best_id), None)
        if matched_row is not None:
            result["matched_goal_no"] = matched_row["goal_no"]
            result["matched_target_no"] = matched_row["target_no"]
            result["matched_indicator_no"] = matched_row["indicator_no"]
            result["matched_indicator_text"] = matched_row["indicator"]

        if match_level == "indicator":
            above_threshold = [(k, s) for k, s in scored if s >= MULTI_MATCH_SIMILARITY_THRESHOLD]
            if len(above_threshold) >= 2:
                matches = []
                for cand_id, sim in above_threshold:
                    cand_row = next((r for r in rows if r["id"] == cand_id), None)
                    if cand_row is None:
                        continue
                    matches.append({
                        "indicator_id": cand_id,
                        "indicator_no": cand_row["indicator_no"],
                        "indicator_text": cand_row["indicator"],
                        "goal_no": cand_row["goal_no"],
                        "target_no": cand_row["target_no"],
                        "similarity": round(sim, 3),
                        "relevance": _relevance_label(sim),
                    })
                result["matches"] = matches
    return result


# ═══════════════════════════════════════════════════════════════════════
# 부서 담당자 전용: 직접 엑셀 업로드 → 시트 선택 → 즉석 단계적 분류
# 조직관리자의 ③업로드·④매칭 및 DB(indicator_sets/indicators/제출물)와 완전히 무관하게 동작.
# 업로드 파일은 DB에 저장하지 않고 프로세스 메모리에만 임시 보관한다.
# ═══════════════════════════════════════════════════════════════════════
@app.post("/api/w/dept-upload/sheet-names")
async def api_dept_upload_sheet_names(file: UploadFile = File(...)):
    content = await file.read()
    sheet_names = _list_excel_sheet_names(file.filename, content)
    token = uuid.uuid4().hex
    _dept_upload_cache[token] = {"filename": file.filename, "content": content}
    return {"upload_token": token, "filename": file.filename, "sheets": sheet_names}


@app.post("/api/w/dept-upload/extract-text")
async def api_dept_upload_extract_text(file: UploadFile = File(...)):
    """제출용 문서 파일(PDF/텍스트류)에서 본문 텍스트를 추출해 반환. DB 미저장.
    원본 파일은 '저장' 버튼(분류 완료 후)을 위해 메모리에 임시 보관하고 doc_token으로 반환한다."""
    content = await file.read()
    text = _extract_text_from_file(file.filename, content)
    if not text.strip():
        raise HTTPException(
            status_code=400,
            detail="파일에서 텍스트를 추출하지 못했습니다. PDF/텍스트 파일 또는 OCR 가능한 이미지인지 확인하세요.",
        )
    doc_token = uuid.uuid4().hex
    _dept_doc_cache[doc_token] = {"filename": file.filename, "content": content}
    return {"filename": file.filename, "text": text, "doc_token": doc_token}


@app.post("/api/w/dept-upload/save-file")
async def api_dept_upload_save_file(
    doc_token: str = Form(...),
    indicator_matches: str = Form(...),
    classify_method: str = Form(""),
    document_text: str = Form(""),
    summary: str = Form(""),
):
    """다중 분류된 지표마다 문서 요약과 원문을 별도의 Markdown 파일로 저장한다."""
    cached = _dept_doc_cache.get(doc_token)
    if cached is None:
        raise HTTPException(status_code=404, detail="원본 문서를 찾을 수 없습니다. 문서를 다시 업로드하세요.")

    try:
        matches = json.loads(indicator_matches)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="indicator_matches 형식이 올바르지 않습니다.") from exc
    if not isinstance(matches, list) or not matches:
        raise HTTPException(status_code=400, detail="저장할 분류 지표가 없습니다.")

    safe_filename = re.sub(r'[\\/:*?"<>|]', "_", Path(cached["filename"]).stem)
    method_label = "Claude" if classify_method == "claude" else "임베딩 유사도" if classify_method else "—"

    def _saved_path(path: Path) -> str:
        try:
            return str(path.relative_to(BASE_DIR))
        except ValueError:
            return str(path)

    saved = []
    for match in matches:
        indicator_no = str(match.get("indicator_no") or "미분류")
        safe_indicator_no = re.sub(r'[\\/:*?"<>|]', "_", indicator_no.strip()) or "미분류"
        base_name = f"{safe_indicator_no}_{safe_filename}"
        pdf_path = UPLOAD_DIR / f"{base_name}.pdf"
        md_path = UPLOAD_DIR / f"{base_name}.md"
        counter = 1
        while pdf_path.exists() or md_path.exists():
            base_name = f"{safe_indicator_no}_{safe_filename}({counter})"
            pdf_path = UPLOAD_DIR / f"{base_name}.pdf"
            md_path = UPLOAD_DIR / f"{base_name}.md"
            counter += 1

        goal_no = match.get("goal_no")
        target_no = str(match.get("target_no") or "")
        indicator_text = str(match.get("indicator_text") or "")
        lines = [
            f"# {indicator_no} {indicator_text}".rstrip(),
            "",
            "## 분류 정보",
            "",
            f"- 원본 파일: {cached['filename']}",
            f"- 목표: {goal_no if goal_no is not None else '—'}",
            f"- 세부목표: {target_no or '—'}",
            f"- 지표번호: {indicator_no}",
            f"- 지표명: {indicator_text or '—'}",
            f"- 분류 방식: {method_label}",
            f"- 유사도: {match.get('similarity', '—')}",
            f"- 정리 일시: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## 문서 요약",
            "",
            summary.strip() or _summarize_text(document_text),
            "",
            "## 문서 내용",
            "",
            document_text.strip() or "_(원문 텍스트 없음)_",
            "",
        ]
        pdf_path.write_bytes(cached["content"])
        md_path.write_text("\n".join(lines), encoding="utf-8")
        saved.append({
            "indicator_no": indicator_no,
            "pdf_filename": pdf_path.name,
            "pdf_path": _saved_path(pdf_path),
            "md_filename": md_path.name,
            "md_path": _saved_path(md_path),
        })

    return {
        "saved": saved,
        "saved_filenames": [
            filename
            for item in saved
            for filename in (item["pdf_filename"], item["md_filename"])
        ],
    }


@app.post("/api/w/dept-upload/classify")
async def api_dept_upload_classify(
    dept_id: int = Form(...),
    set_id: int = Form(...),
    kind: str = Form(...),  # "document" | "quant"
    raw_text: str = Form(""),
    classify_method: str = Form("embedding"),  # "embedding" | "claude"
    embedding_model: str = Form(DEFAULT_EMBEDDING_MODEL),
    match_level: str = Form("goal"),  # "goal" | "target" | "indicator"
    goal_no: Optional[int] = Form(None),
    target_no: Optional[str] = Form(None),
):
    """업로드된 엑셀의 선택 시트를 즉석에서 후보 지표로 파싱해 목표→세부목표→지표번호 순으로 분류.
    DB에 아무것도 저장하지 않으며, 다른 역할의 화면·데이터와 전혀 얽히지 않는다."""
    if classify_method not in ("embedding", "claude"):
        raise HTTPException(status_code=400, detail="classify_method는 embedding 또는 claude 여야 합니다.")
    if match_level not in ("goal", "target", "indicator"):
        raise HTTPException(status_code=400, detail="match_level은 goal/target/indicator 중 하나여야 합니다.")

    candidates = _fetch_candidate_indicators(dept_id, set_id)
    if not candidates:
        raise HTTPException(status_code=400, detail="선택한 지표셋에서 이 부서에 배정된 지표가 없습니다.")

    ai_text = raw_text.strip()
    if classify_method == "claude":
        result = _ai_classify_claude(
            candidates, ai_text, match_level="indicator", goal_no=goal_no, target_no=target_no,
        )
    else:
        result = _ai_classify(
            candidates, ai_text, embedding_model, match_level="indicator", goal_no=goal_no, target_no=target_no,
        )

    matches = result.get("matches") or []
    if result.get("matched_indicator_id") is not None and not matches:
        matches = [{
            "indicator_id": result["matched_indicator_id"],
            "indicator_no": result["matched_indicator_no"],
            "indicator_text": result["matched_indicator_text"],
            "goal_no": result["matched_goal_no"],
            "target_no": result["matched_target_no"],
            "similarity": result["similarity"],
            "relevance": result.get("relevance", _relevance_label(result["similarity"])),
        }]

    return {
        "ai_matched_indicator_id": result["matched_indicator_id"],
        "ai_matched_indicator_no": result["matched_indicator_no"],
        "ai_matched_indicator_text": result["matched_indicator_text"],
        "ai_similarity": result["similarity"],
        "ai_relevance": result.get("relevance", _relevance_label(result["similarity"])),
        "ai_summary": result["summary"],
        "ai_match_level": "indicator",
        "ai_matched_goal_no": result["matched_goal_no"],
        "ai_matched_target_no": result["matched_target_no"],
        "ai_classify_method": classify_method,
        "ai_matches": matches,
    }


def _synthetic_data_path(dept_id: int, set_id: int) -> Path:
    return UPLOAD_DIR / f"synthetic_goal1_2_dept{dept_id}_set{set_id}.json"


def _synthetic_result_path(dept_id: int, set_id: int) -> Path:
    return UPLOAD_DIR / f"synthetic_goal1_2_evaluation_dept{dept_id}_set{set_id}.json"


SYNTHETIC_DOCUMENT_COUNT = 20


def _clean_synthetic_term(value: Any) -> str:
    """합성문에 사용할 명칭에서 번호와 분류용 라벨을 제거한다."""
    text = str(value or "").strip()
    text = re.sub(r"\d+(?:\.\d+)*", "", text)
    text = re.sub(r"(목표|세부목표|지표번호|지표)\s*", "", text)
    text = re.sub(r"\s*[-–—/]\s*", " ", text)
    return re.sub(r"\s+", " ", text).strip(" .,;:·")


def _build_pure_synthetic_text(row: dict, relevance: str) -> str:
    """정답 번호를 노출하지 않고 지표와의 관련성 단계별 문서 본문을 만든다."""
    indicator = _clean_synthetic_term(row.get("indicator")) or "관련 사업"
    goal = _clean_synthetic_term(row.get("goal_name")) or "지속가능한 발전"
    target = _clean_synthetic_term(row.get("target_name")) or "정책 추진"
    if relevance == "very_close":
        return (
            f"사업 담당 부서는 {indicator}을 산정하기 위해 필요한 원자료를 수집하였다. "
            f"{indicator}의 산정 대상과 산정 기간을 정하고, 관련 실적과 분모·분자 자료를 확인하였다. "
            "자료의 출처와 집계 기준을 점검한 뒤 산정 결과를 보고서에 반영하였다."
        )
    if relevance == "related":
        return (
            f"우리 기관은 {goal}을 실현하기 위해 {target}과 관련된 정책과 사업을 추진하였다. "
            f"사업 대상과 추진 현황을 점검하고 {indicator}와 연관된 성과를 정성적으로 정리하였다. "
            "향후 사업 개선 방향과 협력 과제를 관계 부서와 논의하였다."
        )
    return (
        "기관은 내부 업무환경 개선과 구성원 소통을 위한 활동을 진행하였다. "
        "회의 운영과 교육 일정을 점검하고 연간 업무계획의 진행 상황을 공유하였다. "
        "추진 과정에서 확인된 일반적인 운영 과제를 다음 회의에서 검토하기로 하였다."
    )


@app.post("/api/w/dept-synthetic/generate")
async def api_generate_dept_synthetic_data(dept_id: int = Form(...), set_id: int = Form(...)):
    """선택된 부서·지표셋의 목표 1~17 지표에서 합성 문서 20건을 목표별로 고르게 생성한다."""
    assigned_candidates = _fetch_candidate_indicators(dept_id, set_id)
    candidates_by_goal: dict[int, list[dict]] = {}
    for row in assigned_candidates:
        try:
            goal_no = int(row.get("goal_no"))
        except (TypeError, ValueError):
            goal_no = None
        if goal_no is not None and 1 <= goal_no <= 17:
            candidates_by_goal.setdefault(goal_no, []).append(row)
    available_goals = sorted(candidates_by_goal)
    if not available_goals:
        raise HTTPException(
            status_code=400,
            detail=(
                "선택한 부서·지표셋에 목표 1~17 담당 지표가 없습니다. "
                f"현재 담당 지표는 {len(assigned_candidates)}건입니다."
            ),
        )

    records = []
    relevance_levels = ["very_close", "related", "low"]
    relevance_labels = {
        "very_close": "매우 밀접",
        "related": "관련성 상당",
        "low": "관련성 적음",
    }
    relevance_distribution = {label: 0 for label in relevance_labels.values()}
    goal_distribution = {goal_no: 0 for goal_no in available_goals}
    for sample_no in range(1, SYNTHETIC_DOCUMENT_COUNT + 1):
        goal_no = available_goals[(sample_no - 1) % len(available_goals)]
        goal_rows = candidates_by_goal[goal_no]
        row = goal_rows[((sample_no - 1) // len(available_goals)) % len(goal_rows)]
        relevance = relevance_levels[(sample_no - 1) % len(relevance_levels)]
        relevance_label = relevance_labels[relevance]
        goal_distribution[goal_no] += 1
        relevance_distribution[relevance_label] += 1
        records.append({
            "sample_no": sample_no,
            "relevance": relevance_label,
            "expected_indicator_id": row["id"],
            "expected_indicator_no": row["indicator_no"],
            "goal_no": row["goal_no"],
            "target_no": row["target_no"],
            "indicator_text": row["indicator"],
                "synthetic_text": _build_pure_synthetic_text(row, relevance),
        })

    path = _synthetic_data_path(dept_id, set_id)
    path.write_text(json.dumps({
        "dept_id": dept_id,
        "set_id": set_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "document_count": SYNTHETIC_DOCUMENT_COUNT,
        "available_goals": available_goals,
        "goal_distribution": goal_distribution,
        "relevance_distribution": relevance_distribution,
        "records": records,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "count": len(records),
        "document_count": SYNTHETIC_DOCUMENT_COUNT,
        "available_goals": available_goals,
        "goal_distribution": goal_distribution,
        "relevance_distribution": relevance_distribution,
        "filename": path.name,
        "records": records,
    }


@app.post("/api/w/dept-synthetic/evaluate")
async def api_evaluate_dept_synthetic_data(dept_id: int = Form(...), set_id: int = Form(...)):
    """목표 1·2 합성 문서를 Claude로 분류하고 정답 지표번호와 비교한다."""
    data_path = _synthetic_data_path(dept_id, set_id)
    if data_path.exists():
        try:
            existing_data = json.loads(data_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing_data = {}
        records = existing_data.get("records", []) if isinstance(existing_data, dict) else []
        if not records or any("relevance" not in record for record in records):
            await api_generate_dept_synthetic_data(dept_id, set_id)
    else:
        await api_generate_dept_synthetic_data(dept_id, set_id)
    data = json.loads(data_path.read_text(encoding="utf-8"))
    candidates = _fetch_candidate_indicators(dept_id, set_id)
    results = []
    fallback_used = False
    fallback_reason = ""
    use_claude = True
    for record in data.get("records", []):
        if use_claude:
            try:
                classified = _ai_classify_claude(
                    candidates,
                    record["synthetic_text"],
                    match_level="indicator",
                )
            except HTTPException as exc:
                # Anthropic 크레딧 부족 등 외부 API 오류가 전체 평가를 중단하지 않도록 로컬 모델로 대체한다.
                fallback_used = True
                use_claude = False
                fallback_reason = str(exc.detail)
                classified = _ai_classify(
                    candidates,
                    record["synthetic_text"],
                    DEFAULT_EMBEDDING_MODEL,
                    match_level="indicator",
                )
        else:
            classified = _ai_classify(
                candidates,
                record["synthetic_text"],
                DEFAULT_EMBEDDING_MODEL,
                match_level="indicator",
            )
        predicted = classified.get("matched_indicator_no")
        expected = record.get("expected_indicator_no")
        expected_relevance = record.get("relevance", "관련성 상당")
        predicted_relevance = classified.get("relevance", _relevance_label(classified.get("similarity")))
        indicator_match = str(predicted) == str(expected)
        relevance_match = predicted_relevance == expected_relevance
        correct = indicator_match or (
            expected_relevance == "관련성 적음" and relevance_match
        )
        results.append({
            "expected_indicator_no": expected,
            "predicted_indicator_no": predicted,
            "expected_relevance": expected_relevance,
            "predicted_relevance": predicted_relevance,
            "indicator_match": indicator_match,
            "relevance_match": relevance_match,
            "correct": correct,
            "similarity": classified.get("similarity"),
            "summary": classified.get("summary", ""),
            "synthetic_text": record["synthetic_text"],
        })

    correct_count = sum(1 for row in results if row["correct"])
    result = {
        "dept_id": dept_id,
        "set_id": set_id,
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "total_count": len(results),
        "correct_count": correct_count,
        "accuracy": round(correct_count / len(results), 4) if results else 0,
        "summary": (
            f"전체 {len(results)}건 중 {correct_count}건 정답, 정확도 {correct_count / len(results) * 100:.1f}% "
            "(지표번호 일치 또는 관련성 적음 판정 일치)"
            if results else "평가할 데이터가 없습니다."
        ),
        "evaluation_method": "embedding_fallback" if fallback_used else "claude",
        "warning": (
            "Claude API를 사용할 수 없어 로컬 임베딩으로 평가했습니다: " + fallback_reason
            if fallback_used else ""
        ),
        "results": results,
    }
    result_path = _synthetic_result_path(dept_id, set_id)
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


@app.get("/api/w/dept-synthetic/data")
async def api_get_dept_synthetic_data(dept_id: int, set_id: int):
    path = _synthetic_data_path(dept_id, set_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="생성된 합성데이터가 없습니다.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/w/dept-synthetic/result")
async def api_get_dept_synthetic_result(dept_id: int, set_id: int):
    path = _synthetic_result_path(dept_id, set_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="생성된 평가결과가 없습니다.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/api/w/submissions")
async def api_create_submission(
    dept_id: int = Form(...),
    set_id: int = Form(...),
    kind: str = Form(...),  # "document" | "quant"
    title: str = Form(...),
    raw_text: str = Form(""),
    quant_value: Optional[float] = Form(None),
    quant_unit: str = Form(""),
    submitted_by: str = Form("부서 담당자"),
    embedding_model: str = Form(DEFAULT_EMBEDDING_MODEL),
    classify_method: str = Form("embedding"),  # "embedding" | "claude"
    file: Optional[UploadFile] = File(None),
):
    if kind not in ("document", "quant"):
        raise HTTPException(status_code=400, detail="kind는 document 또는 quant 여야 합니다.")
    if classify_method not in ("embedding", "claude"):
        raise HTTPException(status_code=400, detail="classify_method는 embedding 또는 claude 여야 합니다.")

    file_path = None
    text_for_ai = raw_text
    if file is not None and file.filename:
        content = await file.read()
        safe_name = f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{Path(file.filename).name}"
        dest = UPLOAD_DIR / safe_name
        dest.write_bytes(content)
        file_path = str(dest.relative_to(BASE_DIR))
        if not text_for_ai.strip():
            text_for_ai = _extract_text_from_file(file.filename, content)

    ai_text = text_for_ai if kind == "document" else f"{title} {raw_text}".strip()
    # 기본 분류: 목표(1~17) 단위로 먼저 추론한 뒤 그 안에서 지표 top-1
    candidates = _fetch_candidate_indicators(dept_id, set_id)
    if classify_method == "claude":
        result = _ai_classify_claude(candidates, ai_text, match_level="goal")
    else:
        result = _ai_classify(candidates, ai_text, embedding_model, match_level="goal")

    submission_id = wdb.create_submission(
        WORKFLOW_DB, dept_id, set_id, kind, title,
        raw_text if kind == "document" else None,
        quant_value if kind == "quant" else None,
        quant_unit if kind == "quant" else None,
        file_path, submitted_by,
        result["matched_indicator_id"], result["similarity"], result["summary"],
        result["match_level"], result["matched_goal_no"], result["matched_target_no"],
        classify_method,
    )
    return {
        "submission_id": submission_id,
        "ai_matched_indicator_id": result["matched_indicator_id"],
        "ai_matched_indicator_no": result["matched_indicator_no"],
        "ai_matched_indicator_text": result["matched_indicator_text"],
        "ai_similarity": result["similarity"],
        "ai_summary": result["summary"],
        "ai_match_level": result["match_level"],
        "ai_matched_goal_no": result["matched_goal_no"],
        "ai_matched_target_no": result["matched_target_no"],
        "ai_classify_method": classify_method,
        "ai_matches": result.get("matches"),
    }


@app.post("/api/w/submissions/{submission_id}/refine-classification")
async def api_refine_submission_classification(
    submission_id: int,
    embedding_model: str = Form(DEFAULT_EMBEDDING_MODEL),
):
    """세분류 요청: goal -> target -> indicator 순으로 한 단계 더 좁혀 AI 재분류.
    최초 제출 시 사용한 분류 방식(embedding/claude)을 그대로 이어서 사용한다.
    이미 최종(indicator) 단계이거나 검토가 시작된 제출물은 재분류하지 않는다."""
    s = wdb.get_submission(WORKFLOW_DB, submission_id)
    if not s:
        raise HTTPException(status_code=404, detail="제출물을 찾을 수 없습니다.")
    if s["status"] != "ai_classified":
        raise HTTPException(status_code=409, detail="검토가 시작된 제출물은 세분류를 다시 실행할 수 없습니다.")

    current_level = s.get("ai_match_level") or "goal"
    next_level = {"goal": "target", "target": "indicator"}.get(current_level)
    if next_level is None:
        raise HTTPException(status_code=409, detail="이미 가장 세부적인 단계(지표번호)까지 분류되었습니다.")

    ai_text = s["raw_text"] if s["kind"] == "document" else f"{s['title']} {s['raw_text'] or ''}".strip()
    if not ai_text or not str(ai_text).strip():
        raise HTTPException(status_code=400, detail="세분류할 텍스트 내용이 없습니다.")

    classify_method = s.get("ai_classify_method") or "embedding"
    candidates = _fetch_candidate_indicators(s["dept_id"], s["set_id"])
    if classify_method == "claude":
        result = _ai_classify_claude(
            candidates, ai_text,
            match_level=next_level,
            goal_no=s.get("ai_matched_goal_no"),
            target_no=s.get("ai_matched_target_no"),
        )
    else:
        result = _ai_classify(
            candidates, ai_text, embedding_model,
            match_level=next_level,
            goal_no=s.get("ai_matched_goal_no"),
            target_no=s.get("ai_matched_target_no"),
        )
    wdb.update_submission_ai_classification(
        WORKFLOW_DB, submission_id,
        result["matched_indicator_id"], result["similarity"], result["match_level"],
        result["matched_goal_no"], result["matched_target_no"],
    )
    return {
        "ai_matched_indicator_id": result["matched_indicator_id"],
        "ai_matched_indicator_no": result["matched_indicator_no"],
        "ai_matched_indicator_text": result["matched_indicator_text"],
        "ai_similarity": result["similarity"],
        "ai_match_level": result["match_level"],
        "ai_matched_goal_no": result["matched_goal_no"],
        "ai_matched_target_no": result["matched_target_no"],
        "ai_classify_method": classify_method,
        "ai_matches": result.get("matches"),
    }


@app.get("/api/w/submissions")
async def api_list_submissions(dept_id: Optional[int] = None, status: Optional[str] = None):
    return {"submissions": wdb.list_submissions(WORKFLOW_DB, dept_id, status)}


@app.get("/api/w/submissions/{submission_id}")
async def api_get_submission(submission_id: int):
    s = wdb.get_submission(WORKFLOW_DB, submission_id)
    if not s:
        raise HTTPException(status_code=404, detail="제출물을 찾을 수 없습니다.")
    return {"submission": s}


# ═══════════════════════════════════════════════════════════════════════
# 4) 부서 담당자 검토/수정/확정 -> 부서 관리자 승인
# ═══════════════════════════════════════════════════════════════════════
@app.post("/api/w/submissions/{submission_id}/review")
async def api_review_submission(
    submission_id: int,
    reviewed_text: str = Form(...),
    reviewed_value: Optional[float] = Form(None),
    reviewed_by: str = Form("부서 담당자"),
):
    if not wdb.get_submission(WORKFLOW_DB, submission_id):
        raise HTTPException(status_code=404, detail="제출물을 찾을 수 없습니다.")
    wdb.review_submission(WORKFLOW_DB, submission_id, reviewed_text, reviewed_value, reviewed_by)
    return {"ok": True}


@app.post("/api/w/submissions/{submission_id}/approve")
async def api_approve_submission(submission_id: int, approved_by: str = Form("부서 관리자")):
    s = wdb.get_submission(WORKFLOW_DB, submission_id)
    if not s:
        raise HTTPException(status_code=404, detail="제출물을 찾을 수 없습니다.")
    if s["status"] != "staff_reviewed":
        raise HTTPException(status_code=409, detail="담당자 검토가 완료된 제출물만 승인할 수 있습니다.")
    wdb.approve_submission(WORKFLOW_DB, submission_id, approved_by)
    return {"ok": True}


# ═══════════════════════════════════════════════════════════════════════
# 5) 조직 전체 관리자 -> 기관 보고서 작성
# ═══════════════════════════════════════════════════════════════════════
@app.post("/api/w/org-reports")
async def api_create_org_report(
    title: str = Form(...),
    submission_ids: str = Form(...),  # JSON 배열 문자열, 예: "[1,2,3]"
    created_by: str = Form("조직관리자"),
):
    try:
        ids = json.loads(submission_ids)
        assert isinstance(ids, list)
    except Exception:
        raise HTTPException(status_code=400, detail="submission_ids는 JSON 배열이어야 합니다.")

    depts = {d["id"]: d for d in wdb.list_departments(WORKFLOW_DB)}
    sections: list[str] = [f"# {title}", "", f"작성일: {datetime.now().strftime('%Y-%m-%d')}", ""]
    by_dept: dict[int, list[dict]] = {}
    for sid in ids:
        s = wdb.get_submission(WORKFLOW_DB, sid)
        if not s or s["status"] != "dept_approved":
            continue
        by_dept.setdefault(s["dept_id"], []).append(s)

    for dept_id, subs in by_dept.items():
        dept_name = depts.get(dept_id, {}).get("name", f"부서#{dept_id}")
        sections.append(f"## {dept_name}")
        sections.append("")
        for s in subs:
            ind = wdb.get_indicator(WORKFLOW_DB, s["indicator_id"]) if s["indicator_id"] else None
            ind_label = ind["indicator"] if ind else (s["title"] or "")
            sections.append(f"### {s['title']} ({ind_label})")
            if s["kind"] == "quant":
                sections.append(f"- 정량값: {s['reviewed_value'] if s['reviewed_value'] is not None else s['quant_value']} {s['quant_unit'] or ''}")
            body = s["reviewed_text"] or s["ai_summary"] or ""
            if body:
                sections.append("")
                sections.append(body)
            sections.append("")
            sections.append(f"_승인: {s['approved_by']} ({s['approved_at']})_")
            sections.append("")

    content_md = "\n".join(sections)
    report_id = wdb.create_org_report(WORKFLOW_DB, title, content_md, ids, created_by)
    return {"report_id": report_id, "content_md": content_md}


@app.get("/api/w/org-reports")
async def api_list_org_reports():
    return {"reports": wdb.list_org_reports(WORKFLOW_DB)}


@app.get("/api/w/org-reports/{report_id}")
async def api_get_org_report(report_id: int):
    r = wdb.get_org_report(WORKFLOW_DB, report_id)
    if not r:
        raise HTTPException(status_code=404, detail="보고서를 찾을 수 없습니다.")
    return {"report": r}


if __name__ == "__main__":
    import os
    import uvicorn
    uvicorn.run(
        "main2:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8503")),
        reload=os.getenv("RAILWAY_ENVIRONMENT") is None,
    )
