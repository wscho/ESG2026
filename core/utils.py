"""
유틸리티 함수 모음
"""
from __future__ import annotations

import re
import pandas as pd
import pickle
import hashlib
from pathlib import Path
from io import BytesIO

CACHE_DIR = Path("embedding_cache")
CACHE_DIR.mkdir(exist_ok=True)

def get_cache_filepath(model_name: str) -> Path:
    """모델별 캐시 파일 경로 반환"""
    safe_name = hashlib.md5(model_name.encode()).hexdigest()[:16]
    return CACHE_DIR / f"cache_{safe_name}.pkl"

def load_embedding_cache(model_name: str) -> dict:
    """파일에서 임베딩 캐시 로드"""
    cache_file = get_cache_filepath(model_name)
    
    if not cache_file.exists():
        return {}
    
    try:
        file_size = cache_file.stat().st_size
        if file_size == 0:
            cache_file.unlink()
            return {}
        
        with open(cache_file, 'rb') as f:
            cache = pickle.load(f)
        
        if not isinstance(cache, dict):
            cache_file.unlink()
            return {}
        
        return cache
        
    except (pickle.UnpicklingError, EOFError):
        try:
            cache_file.unlink()
        except:
            pass
        return {}
    except Exception:
        return {}

def save_embedding_cache(model_name: str, cache: dict):
    """임베딩 캐시를 파일에 저장"""
    if not cache or not isinstance(cache, dict) or len(cache) == 0:
        return
    
    cache_file = get_cache_filepath(model_name)
    temp_file = cache_file.with_suffix('.tmp')
    
    try:
        with open(temp_file, 'wb') as f:
            pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        if temp_file.exists():
            import shutil
            shutil.move(str(temp_file), str(cache_file))
    except Exception:
        if temp_file.exists():
            try:
                temp_file.unlink()
            except:
                pass

def read_csv_auto_encoding(file_obj, **kwargs):
    """다양한 인코딩을 자동으로 시도하여 CSV 파일을 읽습니다"""
    if file_obj is None:
        return None
    
    encodings = ['cp949', 'euc-kr', 'utf-8', 'utf-8-sig', 'cp1252', 'latin-1', 'iso-8859-1', 'utf-16']
    
    for encoding in encodings:
        try:
            file_obj.seek(0)
            df = pd.read_csv(file_obj, encoding=encoding, **kwargs)
            
            if df is None or len(df) == 0 or len(df.columns) == 0:
                continue
            
            column_text = ' '.join(str(col) for col in df.columns.tolist())
            
            if column_text and any(ord(c) > 127 and ord(c) < 256 for c in column_text):
                if encoding in ['utf-8', 'cp1252', 'latin-1', 'iso-8859-1']:
                    continue
            
            return df
            
        except (UnicodeDecodeError, UnicodeError):
            continue
        except pd.errors.EmptyDataError:
            return None
        except pd.errors.ParserError:
            return None
        except Exception as e:
            if "codec" not in str(e).lower() and "decode" not in str(e).lower():
                return None
            continue
    
    return None

def normalize_columns(df):
    """다양한 컬럼명 변형을 표준 컬럼명으로 매핑"""
    if df is None or len(df) == 0:
        return df
    
    column_mapping = {
        'goal_no': '목표번호', 'goal_number': '목표번호', '목표 번호': '목표번호',
        'sdg_goal': '목표번호',
        'goal_name': '목표명', 'goal': '목표명', '목표 명': '목표명',
        'target_no': '세부목표번호', 'target_number': '세부목표번호',
        'target_id': '세부목표번호',
        '세부목표 번호': '세부목표번호', '세부 목표 번호': '세부목표번호',
        'target_name': '세부목표', 'target': '세부목표', '세부 목표': '세부목표',
        'indicator_no': '지표번호', 'indicator_number': '지표번호', '지표 번호': '지표번호',
        'indicator': '지표', '지표명': '지표', '지표 명': '지표',
        'indicator_name': '지표',
    }
    
    new_columns = {}
    for col in df.columns:
        col_stripped = col.strip().replace('\t', '')
        if col_stripped in column_mapping:
            new_columns[col] = column_mapping[col_stripped]
        elif col_stripped.lower() in column_mapping:
            new_columns[col] = column_mapping[col_stripped.lower()]
        else:
            new_columns[col] = col_stripped
    
    df = df.rename(columns=new_columns)
    
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()]
    
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].astype(str).str.replace('\t', '', regex=False)
    
    return df

def indicator_plain_for_embedding(text: str | None, indicator_no: str | None = None) -> str:
    """UN 추천 임베딩 전용: 괄호 안 소수(평가 유사도 표기) 제거, 선행 지표번호(와 대괄호 표기) 제거 후 순수 명칭만."""
    if text is None:
        return ""
    t = str(text).strip()
    if not t:
        return ""
    # ' (0.435)', '(0.12)' 등 유사도 괄호 제거
    t = re.sub(r"\s*\(\s*\d+\.\d+\s*\)", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    no = str(indicator_no).strip() if indicator_no is not None and str(indicator_no).strip() else ""
    if no:
        t = re.sub(r"^\s*\[\s*" + re.escape(no) + r"\s*\]\s*", "", t, count=1)
        t = re.sub(
            r"^\s*" + re.escape(no) + r"\s*[:\-–—]?\s*",
            "",
            t,
            count=1,
        )
    t = re.sub(r"\s+", " ", t).strip()
    return t

def preprocess_text(text: str, skip_preprocessing: bool = False) -> str:
    """임베딩 전 텍스트 정규화 및 전처리"""
    if not text or not isinstance(text, str):
        return ""

    text = text.strip()
    
    if skip_preprocessing:
        return text
    
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s가-힣a-zA-Z0-9().,%/:\-\'\"&]', '', text)
    text = re.sub(r'\.{2,}', '.', text)
    text = re.sub(r',{2,}', ',', text)
    text = text.strip(' .,;')
    
    return text
