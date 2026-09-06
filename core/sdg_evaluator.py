"""
SDG 정합성 평가 엔진
- direction: "local_to_un" (지자체→UN, 기본) / "un_to_local" (UN→지자체)
- goal_filter: True(기본, 같은 SDG 목표번호끼리만) / False(전체 비교)
- Outer join: 매칭되지 않은 쪽 원소도 결과에 포함
"""
from collections import Counter
import re
import threading
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import os
from typing import Any, Dict, List, Optional, Tuple
from .utils import preprocess_text, indicator_plain_for_embedding

# 임베딩 차원 정의
EMBEDDING_DIMENSIONS = {
    "bge-m3": 1024,
    "bge-m3-ko": 1024,
    "e5-large": 1024,
    "qwen3": 1536,
    "openai-small": 1536,
    "openai-large": 3072,
}

# BGE-M3 계열: Hugging Face 리포 (각 id당 전역 1회 로드)
BGE_VARIANT_IDS = frozenset({"bge-m3", "bge-m3-ko"})
BGE_HF_NAME = {
    "bge-m3": "BAAI/bge-m3",
    "bge-m3-ko": "dragonkue/BGE-m3-ko",
}

# BGE 변형별 SentenceTransformer 인스턴스 (앱 전역에서 변형당 1회만 로드·재사용)
_shared_bge_lock = threading.Lock()
_shared_bge_models: Dict[str, Any] = {}


def _load_bge_sentence_transformer(hf_name: str):
    """단일 Hugging Face 모델 id로 SentenceTransformer 로드."""
    from sentence_transformers import SentenceTransformer
    import torch
    import sys
    from pathlib import Path

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if sys.platform == "win32":
        hf_cache = Path.home() / ".cache" / "huggingface"
        hf_cache.mkdir(parents=True, exist_ok=True)
        for k, v in (
            ("HF_HOME", str(hf_cache)),
            ("TRANSFORMERS_CACHE", str(hf_cache)),
            ("HF_DATASETS_CACHE", str(hf_cache)),
        ):
            os.environ.setdefault(k, v)
    model = None
    errors = []
    for kwargs in [{"trust_remote_code": True}, {}]:
        try:
            model = SentenceTransformer(hf_name, device=device, **kwargs)
            break
        except Exception as e:
            errors.append(f"{hf_name}: {e}")
    if model is None:
        raise ValueError(f"BGE 모델 로딩 실패\n" + "\n".join(errors))
    test = model.encode("test", convert_to_numpy=True)
    if test is None or len(test) == 0:
        raise ValueError("BGE 모델 테스트 인코딩 실패")
    return model


def get_shared_bge_model(embedding_id: str):
    """bge-m3 / bge-m3-ko 변형별 전역 단일 인스턴스 (스레드 안전·지연 초기화)."""
    if embedding_id not in BGE_HF_NAME:
        raise ValueError(f"지원하지 않는 BGE 변형: {embedding_id}")
    if embedding_id in _shared_bge_models:
        return _shared_bge_models[embedding_id]
    with _shared_bge_lock:
        if embedding_id in _shared_bge_models:
            return _shared_bge_models[embedding_id]
        hf = BGE_HF_NAME[embedding_id]
        _shared_bge_models[embedding_id] = _load_bge_sentence_transformer(hf)
        return _shared_bge_models[embedding_id]


def get_shared_bge_m3_model():
    """기본 BGE-M3 (BAAI/bge-m3) — 기동 시 사전 로드 등 호환용."""
    return get_shared_bge_model("bge-m3")


class SDGEvaluator:
    """SDG 정합성 평가기"""

    def __init__(self, embedding_model: str, cache: dict = None):
        self.embedding_model = embedding_model
        self.cache = cache or {}
        self.un_sdg_df = None
        self.local_sdg_df = None
        self.skip_preprocessing = False
        self._initialize_embedding_model()

        self.blacklist = [
            "개수", "설치", "사업수", "예산", "캠페인", "교육횟수",
            "건수", "회수", "횟수", "실시", "시행", "추진",
            "운영", "지원", "제공", "배포", "발굴",
            "투입", "집행", "배정", "편성",
            "행사", "축제", "세미나", "워크숍", "설명회",
            "참여자수", "참석자", "등록", "신청"
        ]

    # ── 임베딩 모델 초기화 ──────────────────────────────────────────────────
    def _initialize_embedding_model(self):
        if self.embedding_model in ("openai-small", "openai-large"):
            try:
                from openai import OpenAI
                api_key = os.getenv('OPENAI_API_KEY')
                if api_key:
                    self.openai_client = OpenAI(api_key=api_key)
                    self.openai_model_name = (
                        "text-embedding-3-large" if "large" in self.embedding_model
                        else "text-embedding-3-small"
                    )
                else:
                    raise ValueError("OPENAI_API_KEY not found in environment")
            except Exception as e:
                raise ValueError(f"OpenAI 초기화 실패: {e}")

        elif self.embedding_model in BGE_VARIANT_IDS:
            try:
                self.bge_model = get_shared_bge_model(self.embedding_model)
            except (ImportError, ValueError):
                raise
            except Exception as e:
                raise ValueError(f"BGE-M3 초기화 실패: {e}") from e

        elif self.embedding_model == "e5-large":
            try:
                from sentence_transformers import SentenceTransformer
                import torch
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
                try:
                    self.e5_model = SentenceTransformer(
                        'intfloat/multilingual-e5-large', device=device, trust_remote_code=True)
                except TypeError:
                    self.e5_model = SentenceTransformer(
                        'intfloat/multilingual-e5-large', device=device)
                test = self.e5_model.encode("test", convert_to_numpy=True)
                if test is None or len(test) == 0:
                    raise ValueError("E5-Large 테스트 실패")
            except ImportError as e:
                raise ValueError(f"E5-Large 초기화 실패: {e}")
            except Exception as e:
                raise ValueError(f"E5-Large 초기화 실패: {e}")

        elif self.embedding_model == "qwen3":
            try:
                from sentence_transformers import SentenceTransformer
                import torch
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
                try:
                    self.qwen_model = SentenceTransformer(
                        'Alibaba-NLP/gte-Qwen2-1.5B-instruct', device=device, trust_remote_code=True)
                except TypeError:
                    self.qwen_model = SentenceTransformer(
                        'Alibaba-NLP/gte-Qwen2-1.5B-instruct', device=device)
                test = self.qwen_model.encode("test", convert_to_numpy=True)
                if test is None or len(test) == 0:
                    raise ValueError("Qwen3 테스트 실패")
            except ImportError as e:
                raise ValueError(f"Qwen3 초기화 실패: {e}")
            except Exception as e:
                raise ValueError(f"Qwen3 초기화 실패: {e}")

    # ── 데이터 설정 ────────────────────────────────────────────────────────
    def set_un_sdg(self, df: pd.DataFrame):
        self.un_sdg_df = df

    def set_local_sdg(self, df: pd.DataFrame):
        self.local_sdg_df = df

    def is_ready(self) -> bool:
        return self.un_sdg_df is not None and self.local_sdg_df is not None

    # ── 임베딩 ────────────────────────────────────────────────────────────
    def embed(self, text: str) -> np.ndarray:
        expected_dim = EMBEDDING_DIMENSIONS.get(self.embedding_model, 384)
        if not text or not isinstance(text, str):
            raise ValueError("임베딩 오류: 입력이 문자열이 아니거나 비어 있습니다.")
        if not text.strip():
            raise ValueError("임베딩 오류: 입력 텍스트가 공백뿐입니다.")

        processed = preprocess_text(text, self.skip_preprocessing)
        if not processed or not processed.strip():
            raise ValueError("임베딩 오류: 전처리 후 유효한 텍스트가 없습니다.")

        cache_key = (
            f"{self.embedding_model}:"
            f"{'raw' if self.skip_preprocessing else 'processed'}:{processed}"
        )
        if cache_key in self.cache:
            return self.cache[cache_key]

        if self.embedding_model in ("openai-small", "openai-large"):
            if not hasattr(self, "openai_client"):
                raise RuntimeError("임베딩 오류: OpenAI 클라이언트 미초기화.")
            try:
                resp = self.openai_client.embeddings.create(
                    model=self.openai_model_name, input=processed)
                emb = np.array(resp.data[0].embedding).reshape(1, -1)
                if emb.shape[1] != expected_dim:
                    raise ValueError(f"차원 불일치: 기대 {expected_dim}, 실제 {emb.shape[1]}")
                self.cache[cache_key] = emb
                return emb
            except Exception as e:
                raise RuntimeError(f"임베딩 오류: OpenAI 호출 실패. 원인: {e}") from e

        if self.embedding_model in BGE_VARIANT_IDS:
            if not hasattr(self, "bge_model"):
                raise RuntimeError("임베딩 오류: BGE 모델 미로드.")
            try:
                emb = self.bge_model.encode(
                    processed, normalize_embeddings=True,
                    show_progress_bar=False, convert_to_numpy=True).reshape(1, -1)
                self.cache[cache_key] = emb
                return emb
            except Exception as e:
                raise RuntimeError(f"임베딩 오류: BGE 인코딩 실패. 원인: {e}") from e

        if self.embedding_model == "e5-large":
            if not hasattr(self, "e5_model"):
                raise RuntimeError("임베딩 오류: E5-Large 미로드.")
            try:
                emb = self.e5_model.encode(
                    f"query: {processed}", normalize_embeddings=True,
                    show_progress_bar=False, convert_to_numpy=True).reshape(1, -1)
                self.cache[cache_key] = emb
                return emb
            except Exception as e:
                raise RuntimeError(f"임베딩 오류: E5-Large 인코딩 실패. 원인: {e}") from e

        if self.embedding_model == "qwen3":
            if not hasattr(self, "qwen_model"):
                raise RuntimeError("임베딩 오류: Qwen3 미로드.")
            try:
                emb = self.qwen_model.encode(
                    processed, normalize_embeddings=True,
                    show_progress_bar=False, convert_to_numpy=True).reshape(1, -1)
                self.cache[cache_key] = emb
                return emb
            except Exception as e:
                raise RuntimeError(f"임베딩 오류: Qwen3 인코딩 실패. 원인: {e}") from e

        raise RuntimeError(f"임베딩 오류: 지원하지 않는 모델: {self.embedding_model}")

    # ── 목표번호 추출 헬퍼 ────────────────────────────────────────────────
    def _extract_goal_no(self, row: pd.Series) -> Optional[str]:
        """SDG 목표번호(1-17) 추출. '3', 'SDG3', '3.1.2', 'Goal 3' 등 모두 처리."""
        for col in ('목표번호', 'sdg_goal', 'goal_no', 'goal'):
            val = row.get(col)
            if pd.notna(val) and str(val).strip():
                nums = re.sub(r'[^0-9.]', '', str(val).strip())
                if nums:
                    g = nums.split('.')[0]
                    if g.isdigit() and 1 <= int(g) <= 17:
                        return g
        for col in ('세부목표번호', 'target_no', 'target'):
            val = row.get(col)
            if pd.notna(val) and str(val).strip():
                nums = re.sub(r'[^0-9.]', '', str(val).strip())
                if nums:
                    g = nums.split('.')[0]
                    if g.isdigit() and 1 <= int(g) <= 17:
                        return g
        return None

    def _precompute_goals(self):
        """두 DataFrame에 _goal_no 컬럼 사전 계산 (이미 있으면 스킵)."""
        if self.un_sdg_df is not None and '_goal_no' not in self.un_sdg_df.columns:
            self.un_sdg_df = self.un_sdg_df.copy()
            self.un_sdg_df['_goal_no'] = self.un_sdg_df.apply(self._extract_goal_no, axis=1)
        if self.local_sdg_df is not None and '_goal_no' not in self.local_sdg_df.columns:
            self.local_sdg_df = self.local_sdg_df.copy()
            self.local_sdg_df['_goal_no'] = self.local_sdg_df.apply(self._extract_goal_no, axis=1)

    def _get_candidates_by_goal(
        self, goal: Optional[str], target_df: pd.DataFrame
    ) -> pd.DataFrame:
        """goal과 동일한 목표번호 행만 반환. 후보 없으면 빈 DataFrame."""
        if not goal or '_goal_no' not in target_df.columns:
            return target_df
        if target_df['_goal_no'].isna().all():
            return target_df                           # 데이터에 목표번호 없음 → 필터 불가
        filtered = target_df[target_df['_goal_no'] == goal]
        return filtered                                # 빈 DataFrame도 그대로 반환 (미매칭 처리)

    # ── 유사도 검색 ───────────────────────────────────────────────────────
    # 목표명/세부목표/지표명 3개 레벨을 각각 비교해 가중평균한 유사도를 사용한다.
    # 지표명이 가장 핵심적인 비교 대상이므로 가장 큰 비중을 둔다.
    LEVEL_WEIGHTS = {"goal": 0.15, "target": 0.25, "indicator": 0.6}

    def _level_similarity(self, text_a: Any, text_b: Any) -> Optional[float]:
        """두 레벨 텍스트(목표명/세부목표/지표명 중 하나)의 코사인 유사도. 둘 중 하나라도
        비어 있으면 해당 레벨은 비교 불가로 보고 None을 반환한다(가중치 재분배 대상)."""
        a = str(text_a).strip() if text_a is not None and str(text_a).strip() else ''
        b = str(text_b).strip() if text_b is not None and str(text_b).strip() else ''
        if not a or not b:
            return None
        try:
            return float(cosine_similarity(self.embed(a), self.embed(b))[0][0])
        except (ValueError, RuntimeError):
            return None

    def _weighted_row_similarity(self, row_a: pd.Series, row_b: pd.Series) -> Optional[float]:
        """목표명/세부목표/지표명 3레벨을 각각 비교한 뒤 가중평균으로 종합한 유사도.
        지표명이 비어 있으면(핵심 레벨 부재) 비교 자체가 불가하므로 None."""
        indicator_sim = self._level_similarity(
            row_a.get('지표', row_a.get('indicator', '')),
            row_b.get('지표', row_b.get('indicator', '')),
        )
        if indicator_sim is None:
            return None
        goal_sim = self._level_similarity(
            row_a.get('목표명', row_a.get('goal_name', '')),
            row_b.get('목표명', row_b.get('goal_name', '')),
        )
        target_sim = self._level_similarity(
            row_a.get('세부목표', row_a.get('target_name', '')),
            row_b.get('세부목표', row_b.get('target_name', '')),
        )

        # 목표명/세부목표 텍스트가 없는 데이터셋(레벨 부재)도 지원하기 위해
        # 존재하는 레벨끼리만 가중치를 재정규화해 평균한다.
        parts = [(indicator_sim, self.LEVEL_WEIGHTS["indicator"])]
        if goal_sim is not None:
            parts.append((goal_sim, self.LEVEL_WEIGHTS["goal"]))
        if target_sim is not None:
            parts.append((target_sim, self.LEVEL_WEIGHTS["target"]))

        total_weight = sum(w for _, w in parts)
        return sum(s * w for s, w in parts) / total_weight

    def _find_best_un(
        self, loc_row: Any, un_df: pd.DataFrame
    ) -> Tuple[Optional[object], float, str, str]:
        """UN 후보에서 목표명/세부목표/지표명 가중평균 유사도가 가장 높은 행.
        loc_row: 지자체 지표 1건(Series) 또는 지표명 문자열(레거시 호출 호환).
        Returns (df_idx, similarity, un_text, un_target_no)."""
        if isinstance(loc_row, str):
            loc_row = pd.Series({'지표': loc_row})
        loc_text = str(loc_row.get('지표', loc_row.get('indicator', '')) or '')
        if not loc_text.strip() or len(un_df) == 0:
            return None, 0.0, '', 'N/A'

        best_idx, best_sim, best_text, best_target = None, 0.0, '', 'N/A'
        for df_idx, row in un_df.iterrows():
            un_text = row.get('지표', row.get('indicator', ''))
            if not un_text or not str(un_text).strip():
                continue
            sim = self._weighted_row_similarity(loc_row, row)
            if sim is None:
                continue
            if sim > best_sim:
                best_sim = sim
                best_idx = df_idx
                best_text = str(un_text)
                best_target = str(row.get('세부목표번호', row.get('target_no', 'N/A')))
        return best_idx, best_sim, best_text, best_target

    def _embed_many_processed(self, processed_list: List[str]) -> np.ndarray:
        """전처리된 문자열 목록을 한 번에 임베딩 (BGE 등 배치 지원). 빈 목록이면 (0, dim) 배열."""
        dim = EMBEDDING_DIMENSIONS.get(self.embedding_model, 1024)
        if not processed_list:
            return np.zeros((0, dim))

        if self.embedding_model in BGE_VARIANT_IDS:
            if not hasattr(self, "bge_model"):
                raise RuntimeError("임베딩 오류: BGE 모델 미로드.")
            return np.asarray(
                self.bge_model.encode(
                    processed_list,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                ),
                dtype=np.float64,
            )

        if self.embedding_model in ("openai-small", "openai-large"):
            out = np.zeros((len(processed_list), dim))
            for i, p in enumerate(processed_list):
                out[i] = self.embed(p).flatten()
            return out

        if self.embedding_model == "e5-large":
            prefixed = [f"query: {p}" for p in processed_list]
            if not hasattr(self, "e5_model"):
                raise RuntimeError("임베딩 오류: E5-Large 미로드.")
            return np.asarray(
                self.e5_model.encode(
                    prefixed,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                ),
                dtype=np.float64,
            )

        if self.embedding_model == "qwen3":
            if not hasattr(self, "qwen_model"):
                raise RuntimeError("임베딩 오류: Qwen3 미로드.")
            return np.asarray(
                self.qwen_model.encode(
                    processed_list,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                ),
                dtype=np.float64,
            )

        raise RuntimeError(f"배치 임베딩 미지원 모델: {self.embedding_model}")

    def recommend_un_top_k_for_local_indicator(
        self,
        local_indicator_no: Optional[str],
        local_indicator: str,
        k: int = 3,
        un_df: Optional[pd.DataFrame] = None,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        지자체 지표명(순수 문장)만 임베딩하여 UN 측 지표명과 유사도 비교, 상위 k건 반환.
        지표번호·'(유사도)' 괄호 표기는 임베딩 전 제거.
        Returns: (query_text_used_for_embedding, [ ... ])
        """
        df = un_df if un_df is not None else self.un_sdg_df
        if df is None or len(df) == 0:
            raise ValueError("UN 기준(UN SDG 포털/우측) 지표 데이터가 없습니다.")

        query_text = indicator_plain_for_embedding(
            local_indicator,
            local_indicator_no,
        )
        if not query_text:
            raise ValueError("지표명(임베딩용 정제 후)이 비어 있습니다.")

        texts: List[str] = []
        meta: List[Dict[str, Any]] = []
        for df_idx, row in df.iterrows():
            un_raw = row.get("지표", row.get("indicator", ""))
            if un_raw is None or not str(un_raw).strip():
                continue
            un_display = str(un_raw).strip()
            un_plain = indicator_plain_for_embedding(
                un_display,
                row.get("지표번호"),
            )
            if not un_plain:
                continue
            texts.append(un_plain)
            ind_no = row.get("지표번호", "")
            meta.append(
                {
                    "_df_idx": df_idx,
                    "indicator_no": str(ind_no).strip() if pd.notna(ind_no) else "",
                    "indicator": un_display,
                    "goal_no": row.get("목표번호"),
                    "target_no": row.get("세부목표번호"),
                }
            )

        if not texts:
            raise ValueError("UN 지표 텍스트가 없습니다.")

        q = self.embed(query_text)
        processed = [
            preprocess_text(t, self.skip_preprocessing) for t in texts
        ]
        nonempty_idx = [i for i, p in enumerate(processed) if p and str(p).strip()]
        if not nonempty_idx:
            raise ValueError("UN 지표 전처리 후 유효 텍스트가 없습니다.")

        sub_proc = [processed[i] for i in nonempty_idx]
        sub_meta = [meta[i] for i in nonempty_idx]
        mat = self._embed_many_processed(sub_proc)
        sims = cosine_similarity(q, mat).flatten()
        kk = max(1, min(int(k), len(sims)))
        top_pos = np.argsort(-sims)[:kk]

        out: List[Dict[str, Any]] = []
        for rank, j in enumerate(top_pos, start=1):
            j = int(j)
            m = sub_meta[j]
            gn = m.get("goal_no")
            if gn is not None and pd.notna(gn):
                try:
                    if isinstance(gn, float) and gn == int(gn):
                        gn_out = int(gn)
                    elif isinstance(gn, (np.integer,)):
                        gn_out = int(gn)
                    else:
                        gn_out = int(str(gn).split(".")[0]) if str(gn).strip() else str(gn)
                except (TypeError, ValueError):
                    gn_out = str(gn)
            else:
                gn_out = None
            out.append(
                {
                    "rank": rank,
                    "similarity": round(float(sims[j]), 6),
                    "indicator_no": m["indicator_no"],
                    "indicator": m["indicator"],
                    "goal_no": gn_out,
                    "target_no": None
                    if m.get("target_no") is None or pd.isna(m.get("target_no"))
                    else str(m["target_no"]),
                }
            )
        return query_text, out

    def _find_best_local(
        self, un_row: Any, local_df: pd.DataFrame
    ) -> Tuple[Optional[object], float, str]:
        """지자체 후보에서 목표명/세부목표/지표명 가중평균 유사도가 가장 높은 행.
        un_row: UN 지표 1건(Series) 또는 지표명 문자열(레거시 호출 호환).
        Returns (df_idx, similarity, local_text)."""
        if isinstance(un_row, str):
            un_row = pd.Series({'지표': un_row})
        un_text = str(un_row.get('지표', un_row.get('indicator', '')) or '')
        if not un_text.strip() or len(local_df) == 0:
            return None, 0.0, ''

        best_idx, best_sim, best_text = None, 0.0, ''
        for df_idx, row in local_df.iterrows():
            local_text = row.get('지표', '')
            if not local_text or not str(local_text).strip():
                continue
            sim = self._weighted_row_similarity(un_row, row)
            if sim is None:
                continue
            if sim > best_sim:
                best_sim = sim
                best_idx = df_idx
                best_text = str(local_text)
        return best_idx, best_sim, best_text

    # ── OECD 원칙 평가 ────────────────────────────────────────────────────
    def _score_p1(
        self, local_row: pd.Series, best_target: str, best_score: float
    ) -> Tuple[int, str]:
        """P1 채점 로직 (타겟 매칭 품질)."""
        target_no = local_row.get('세부목표번호')
        goal_no = local_row.get('목표번호')

        if pd.notna(target_no) and str(target_no).strip():
            t = str(target_no).strip()
            b = str(best_target).strip()
            match = (t == b)
            if match and best_score >= 0.85:
                return 20, "정확 매칭(완벽)"
            elif match and best_score >= 0.75:
                return 18, "정확 매칭(양호)"
            elif match and best_score >= 0.65:
                return 15, "정확 매칭(보통)"
            elif best_score >= 0.75:
                return 12, f"매칭 불일치(입력:{t}≠매칭:{b})"
            elif best_score >= 0.65:
                return 8, "매칭 불일치(유사도 낮음)"
            else:
                return 5, "세부목표 부정합"
        elif pd.notna(goal_no) and str(goal_no).strip():
            if best_score >= 0.75:
                return 10, "Goal만 연결(세부목표 필요)"
            elif best_score >= 0.65:
                return 7, "Goal만 연결(유사도 낮음)"
            else:
                return 3, "Goal 연결 약함"
        else:
            return 0, "Target 미명시"

    def eval_principle_1(
        self,
        row: pd.Series,
        un_candidates: pd.DataFrame = None,
        return_idx: bool = False,
    ) -> Tuple:
        """원칙 1: Target 명시적 연결.
        return_idx=False → (score, best_target, sim, msg)
        return_idx=True  → (score, best_target, sim, msg, best_un_df_idx)
        """
        indicator = row.get('지표', '')
        if not indicator or not isinstance(indicator, str) or not str(indicator).strip():
            empty = (0, "N/A", 0.0, "지표 없음")
            return (*empty, None) if return_idx else empty

        cands = un_candidates if un_candidates is not None else self.un_sdg_df
        if cands is None or len(cands) == 0:
            empty = (0, "N/A", 0.0, "UN 후보 없음")
            return (*empty, None) if return_idx else empty

        best_idx, best_sim, _, best_target = self._find_best_un(row, cands)

        if best_target == 'N/A' or best_sim == 0.0:
            empty = (0, "N/A", 0.0, "UN SDG 지표 없음")
            return (*empty, best_idx) if return_idx else empty

        score, msg = self._score_p1(row, best_target, best_sim)
        result = (score, best_target, best_sim, msg)
        return (*result, best_idx) if return_idx else result

    def eval_principle_2(self, indicator: str) -> Tuple[int, str]:
        """원칙 2: Proxy vs 임의지표"""
        indicator_lower = indicator.lower()
        for b in self.blacklist:
            if b in indicator:
                return 0, f"임의지표(활동형: '{b}' 포함)"
        result_hi = ["비율", "률", "proportion", "rate", "percentage", "%",
                     "달성도", "수준", "level", "index", "지수"]
        result_mid = ["점수", "score", "만족도", "satisfaction",
                      "개선율", "증가율", "감소율", "변화율"]
        has_hi = any(k in indicator_lower for k in result_hi)
        has_mid = any(k in indicator_lower for k in result_mid)
        det = len(indicator) >= 15
        spec = len(indicator) >= 8
        if has_hi and det:
            return 20, "Proxy 적합(결과형 지표)"
        elif has_hi and spec:
            return 18, "Proxy 적합(구체성 보완 권장)"
        elif has_mid and det:
            return 15, "Proxy 허용(개선 가능)"
        elif has_hi:
            return 12, "결과형 지표(상세 설명 필요)"
        elif has_mid and spec:
            return 10, "결과형 가능(명확성 부족)"
        elif det:
            return 8, "측정 방법 불명확"
        elif spec:
            return 5, "지표 유형 모호"
        else:
            return 3, "추상적 지표(재설계 필요)"

    def eval_principle_3(self, row: pd.Series) -> Tuple[int, str]:
        """원칙 3: 2030 목표값"""
        if pd.notna(row.get('목표값_2030')):
            return 20, "목표값 명시"
        return 0, "목표값 부재"

    def eval_principle_4(self, group_df: pd.DataFrame) -> Tuple[int, str]:
        """원칙 4: Add-on vs Replace"""
        if '_un_matched' in group_df.columns and group_df['_un_matched'].any():
            return 20, "Add-on 구조"
        return 0, "Replace 구조"

    def eval_principle_5(self, row: pd.Series) -> Tuple[int, str]:
        """원칙 5: 계획·예산 연계"""
        if any(pd.notna(row.get(c)) for c in ('계획코드', '예산코드', 'KPI코드')):
            return 20, "행정 연계"
        return 0, "미연계"

    def calc_psai_lite(self, p1: int, p2: int) -> float:
        """PSAI-lite = (0.6×P1 + 0.4×P2) × 5  (0~100점 만점)
        데이터 구조적 한계(P3~P5 부재)를 고려한 축소형 평가 모델.
        """
        return round((0.6 * p1 + 0.4 * p2) * 5, 1)

    def get_psai_lite_grade(self, score: float) -> Tuple[str, str, str]:
        if score >= 80:
            return "A", "국제 정합 SDG", "success"
        elif score >= 60:
            return "B", "관리 가능한 지역화", "info"
        elif score >= 40:
            return "C", "형식적 SDG", "warning"
        else:
            return "D", "SDG 명칭 사용 부적절", "error"

    def calc_sqi(self, p1, p2, p3, p4, p5) -> float:
        S = 0.30 * p1 + 0.25 * p2 + 0.15 * p3 + 0.15 * p4 + 0.15 * p5
        if p1 < 10 and p2 < 10:
            pen = 0.3
        elif p1 < 10 or p2 < 10:
            pen = 0.6
        else:
            pen = 1.0
        return round(S * pen * 5, 1)

    def get_sqi_grade(self, sqi: float) -> Tuple[str, str, str]:
        if sqi >= 80:
            return "A", "🏆 국제 정합 SDG", "success"
        elif sqi >= 60:
            return "B", "🥈 관리 가능한 지역화", "info"
        elif sqi >= 40:
            return "C", "🥉 형식적 SDG", "warning"
        else:
            return "D", "⚠️ SDG 명칭 사용 부적절", "error"

    # ── 평가 실행 ─────────────────────────────────────────────────────────
    def evaluate(
        self,
        direction: str = "local_to_un",
        goal_filter: bool = True,
        selected_goals: Optional[List[int]] = None,
        candidate_scope: str = "all",
    ) -> pd.DataFrame:
        """
        전체 평가 실행.
        direction      : "local_to_un" (지자체→UN) | "un_to_local" (UN→지자체)
        goal_filter    : True → 같은 SDG 목표번호끼리만 비교 (selected_goals=None 일 때)
                         False → 전체 비교
        selected_goals : [1,3,…] 지정 시 해당 목표의 앵커 지표만 사용.
                         None 이면 goal_filter 동작.
        candidate_scope: selected_goals 지정 시 후보 범위.
                         "goal_filtered" → 앵커와 같은 목표번호의 후보만
                         "all"           → 반대편 전체 데이터셋 (기본)
        결과는 outer join: 매칭되지 않은 쪽도 포함.
        """
        if not self.is_ready():
            raise ValueError("UN SDG 또는 지자체 SDG 데이터가 설정되지 않았습니다")
        if direction == "local_to_un":
            return self._evaluate_local_to_un(goal_filter, selected_goals, candidate_scope)
        elif direction == "un_to_local":
            return self._evaluate_un_to_local(goal_filter, selected_goals, candidate_scope)
        else:
            raise ValueError(f"지원하지 않는 방향: '{direction}'")

    # ── 지자체→UN ─────────────────────────────────────────────────────────
    def _evaluate_local_to_un(
        self,
        goal_filter: bool,
        selected_goals: Optional[List[int]] = None,
        candidate_scope: str = "all",
    ) -> pd.DataFrame:
        """지자체 지표(anchor) → 최적 UN 지표 매칭. 미매칭 UN 지표도 포함(outer join).
        selected_goals 지정 시: 해당 목표번호의 지자체 지표만 앵커로 사용.
        candidate_scope: "goal_filtered" → 같은 목표번호의 UN 지표만 후보
                         "all"           → UN 전체 (기본)
        """
        self._precompute_goals()

        # 앵커 데이터셋 결정
        if selected_goals is not None:
            goal_strs = {str(g) for g in selected_goals}
            anchor_df = self.local_sdg_df[
                self.local_sdg_df['_goal_no'].isin(goal_strs)
            ]
        else:
            anchor_df = self.local_sdg_df
        local_goals = set(anchor_df['_goal_no'].dropna().unique())

        rows = []
        matched_un_indices: set = set()

        for _, loc in anchor_df.iterrows():
            loc_text = str(loc.get('지표', '') or '')
            loc_goal = str(loc.get('_goal_no', '') or '')

            if selected_goals is not None:
                # 선택 모드: candidate_scope에 따라 UN 후보 결정
                if candidate_scope == "goal_filtered":
                    un_cands = self._get_candidates_by_goal(loc_goal, self.un_sdg_df)
                else:
                    un_cands = self.un_sdg_df
            else:
                un_cands = (
                    self._get_candidates_by_goal(loc_goal, self.un_sdg_df)
                    if goal_filter else self.un_sdg_df
                )

            p2, p2_msg = (self.eval_principle_2(loc_text)
                          if loc_text.strip() else (0, "지표 없음"))
            p3, p3_msg = self.eval_principle_3(loc)
            p5, p5_msg = self.eval_principle_5(loc)
            is_un_type = loc.get('지표유형', '') in ('UN', 'Proxy')

            if not loc_text.strip() or len(un_cands) == 0:
                reason = "지표 없음" if not loc_text.strip() else f"SDG{loc_goal} UN 지표 없음"
                rows.append({
                    '지자체_지표': loc_text, '지자체_목표': loc_goal,
                    'UN_세부목표': 'N/A', 'UN_지표': '',
                    '유사도': 0.0, '매칭여부': '미매칭(지자체)',
                    '지표유형': str(loc.get('지표유형', '')),
                    'P1': 0, 'P2': int(p2), 'P3': int(p3), 'P4': 0, 'P5': int(p5),
                    '_un_matched': is_un_type,
                    'P1_진단': reason, 'P2_진단': p2_msg,
                    'P3_진단': p3_msg, 'P5_진단': p5_msg,
                })
                continue

            p1, un_target, sim, p1_msg, un_idx = self.eval_principle_1(
                loc, un_cands, return_idx=True)
            if un_idx is not None:
                matched_un_indices.add(un_idx)

            # UN 지표명 조회
            un_text = ''
            if un_idx is not None and un_idx in self.un_sdg_df.index:
                un_text = str(self.un_sdg_df.loc[un_idx].get('지표', '') or '')

            rows.append({
                '지자체_지표': loc_text, '지자체_목표': loc_goal,
                'UN_세부목표': un_target, 'UN_지표': un_text,
                '유사도': round(sim, 3), '매칭여부': '매칭',
                '지표유형': str(loc.get('지표유형', '')),
                'P1': int(p1), 'P2': int(p2), 'P3': int(p3), 'P4': 0, 'P5': int(p5),
                '_un_matched': is_un_type,
                'P1_진단': p1_msg, 'P2_진단': p2_msg,
                'P3_진단': p3_msg, 'P5_진단': p5_msg,
            })

        result_df = pd.DataFrame(rows)

        # Outer join: 매칭되지 않은 UN 지표 추가
        un_unmatched = []
        for un_idx, un_row in self.un_sdg_df.iterrows():
            if un_idx in matched_un_indices:
                continue
            un_goal = str(un_row.get('_goal_no', '') or '')
            if selected_goals is not None:
                goal_strs = {str(g) for g in selected_goals}
                if candidate_scope == "goal_filtered":
                    # 같은 목표번호끼리 비교한 경우 → 그 목표에 속하는 UN 지표만 포함
                    if un_goal and un_goal not in goal_strs:
                        continue
                else:
                    # 전체 비교한 경우 → 선택된 앵커 목표번호에 속하는 UN 지표만 outer join
                    if un_goal and un_goal not in goal_strs:
                        continue
            elif goal_filter and un_goal and un_goal not in local_goals:
                continue   # 지자체 데이터에 없는 목표 → outer join에서 제외
            un_unmatched.append({
                '지자체_지표': '', '지자체_목표': '',
                'UN_세부목표': str(un_row.get('세부목표번호', un_row.get('target_no', 'N/A'))),
                'UN_지표': str(un_row.get('지표', un_row.get('indicator', ''))),
                '유사도': 0.0, '매칭여부': '미매칭(UN)',
                '지표유형': 'UN',
                'P1': 0, 'P2': 0, 'P3': 0, 'P4': 0, 'P5': 0,
                '_un_matched': False,
                'P1_진단': 'UN 지표 미매칭', 'P2_진단': 'N/A',
                'P3_진단': 'N/A', 'P5_진단': 'N/A',
            })
        if un_unmatched:
            result_df = pd.concat(
                [result_df, pd.DataFrame(un_unmatched)], ignore_index=True)

        return self._finalize_result(result_df)

    # ── UN→지자체 ─────────────────────────────────────────────────────────
    def _evaluate_un_to_local(
        self,
        goal_filter: bool,
        selected_goals: Optional[List[int]] = None,
        candidate_scope: str = "all",
    ) -> pd.DataFrame:
        """UN 지표(anchor) → 최적 지자체 지표 매칭. 미매칭 지자체 지표도 포함(outer join).
        selected_goals 지정 시: 해당 목표번호의 UN 지표만 앵커로 사용.
        candidate_scope: "goal_filtered" → 같은 목표번호의 지자체 지표만 후보
                         "all"           → 지자체 전체 (기본)
        """
        self._precompute_goals()

        # 앵커 데이터셋 결정
        if selected_goals is not None:
            goal_strs = {str(g) for g in selected_goals}
            anchor_df = self.un_sdg_df[
                self.un_sdg_df['_goal_no'].isin(goal_strs)
            ]
        else:
            anchor_df = self.un_sdg_df
        un_goals = set(anchor_df['_goal_no'].dropna().unique())

        rows = []
        matched_local_indices: set = set()

        for _, un_row in anchor_df.iterrows():
            un_text = str(un_row.get('지표', un_row.get('indicator', '')) or '')
            un_target = str(un_row.get('세부목표번호', un_row.get('target_no', 'N/A')) or 'N/A')
            un_goal = str(un_row.get('_goal_no', '') or '')

            if selected_goals is not None:
                # 선택 모드: candidate_scope에 따라 지자체 후보 결정
                if candidate_scope == "goal_filtered":
                    local_cands = self._get_candidates_by_goal(un_goal, self.local_sdg_df)
                else:
                    local_cands = self.local_sdg_df
            else:
                local_cands = (
                    self._get_candidates_by_goal(un_goal, self.local_sdg_df)
                    if goal_filter else self.local_sdg_df
                )

            if not un_text.strip() or len(local_cands) == 0:
                rows.append({
                    'UN_세부목표': un_target, 'UN_지표': un_text,
                    '지자체_지표': '', '지자체_목표': un_goal,
                    '유사도': 0.0, '매칭여부': '미매칭(UN)',
                    '지표유형': '',
                    'P1': 0, 'P2': 0, 'P3': 0, 'P4': 0, 'P5': 0,
                    '_un_matched': False,
                    'P1_진단': 'UN 지표 없음' if not un_text.strip() else f'SDG{un_goal} 지자체 지표 없음',
                    'P2_진단': 'N/A', 'P3_진단': 'N/A', 'P5_진단': 'N/A',
                })
                continue

            loc_idx, sim, loc_text = self._find_best_local(un_row, local_cands)

            if loc_idx is None:
                rows.append({
                    'UN_세부목표': un_target, 'UN_지표': un_text,
                    '지자체_지표': '', '지자체_목표': un_goal,
                    '유사도': 0.0, '매칭여부': '미매칭(UN)',
                    '지표유형': '',
                    'P1': 0, 'P2': 0, 'P3': 0, 'P4': 0, 'P5': 0,
                    '_un_matched': False,
                    'P1_진단': '유사 지자체 지표 없음',
                    'P2_진단': 'N/A', 'P3_진단': 'N/A', 'P5_진단': 'N/A',
                })
                continue

            matched_local_indices.add(loc_idx)
            loc = self.local_sdg_df.loc[loc_idx]
            loc_goal = str(loc.get('_goal_no', '') or '')
            is_un_type = loc.get('지표유형', '') in ('UN', 'Proxy')

            # OECD 점수: 지자체 지표에 대해 계산
            p1_score, p1_msg = self._score_p1(loc, un_target, sim)
            p2, p2_msg = self.eval_principle_2(str(loc_text))
            p3, p3_msg = self.eval_principle_3(loc)
            p5, p5_msg = self.eval_principle_5(loc)

            rows.append({
                'UN_세부목표': un_target, 'UN_지표': un_text,
                '지자체_지표': loc_text, '지자체_목표': loc_goal,
                '유사도': round(sim, 3), '매칭여부': '매칭',
                '지표유형': str(loc.get('지표유형', '')),
                'P1': int(p1_score), 'P2': int(p2), 'P3': int(p3), 'P4': 0, 'P5': int(p5),
                '_un_matched': is_un_type,
                'P1_진단': p1_msg, 'P2_진단': p2_msg,
                'P3_진단': p3_msg, 'P5_진단': p5_msg,
            })

        result_df = pd.DataFrame(rows)

        # Outer join: 매칭되지 않은 지자체 지표 추가
        local_unmatched = []
        for loc_idx, loc in self.local_sdg_df.iterrows():
            if loc_idx in matched_local_indices:
                continue
            loc_goal = str(loc.get('_goal_no', '') or '')
            if selected_goals is not None:
                # 선택 모드: 선택된 목표번호 외의 지자체 지표는 outer join 제외
                goal_strs = {str(g) for g in selected_goals}
                if loc_goal and loc_goal not in goal_strs:
                    continue
            elif goal_filter and loc_goal and loc_goal not in un_goals:
                continue
            loc_text = str(loc.get('지표', '') or '')
            p2, p2_msg = (self.eval_principle_2(loc_text)
                          if loc_text.strip() else (0, "지표 없음"))
            p3, p3_msg = self.eval_principle_3(loc)
            p5, p5_msg = self.eval_principle_5(loc)
            is_un_type = loc.get('지표유형', '') in ('UN', 'Proxy')

            local_unmatched.append({
                'UN_세부목표': 'N/A', 'UN_지표': '',
                '지자체_지표': loc_text, '지자체_목표': loc_goal,
                '유사도': 0.0, '매칭여부': '미매칭(지자체)',
                '지표유형': str(loc.get('지표유형', '')),
                'P1': 0, 'P2': int(p2), 'P3': int(p3), 'P4': 0, 'P5': int(p5),
                '_un_matched': is_un_type,
                'P1_진단': '지자체 지표 미매칭',
                'P2_진단': p2_msg, 'P3_진단': p3_msg, 'P5_진단': p5_msg,
            })
        if local_unmatched:
            result_df = pd.concat(
                [result_df, pd.DataFrame(local_unmatched)], ignore_index=True)

        return self._finalize_result(result_df)

    # ── 결과 마무리 ───────────────────────────────────────────────────────
    def _finalize_result(self, df: pd.DataFrame) -> pd.DataFrame:
        """P4 계산, 진단, 총점, SQI, 등급 추가 후 내부 컬럼 제거."""
        if len(df) == 0:
            return df

        # P4: UN_세부목표 그룹 기준 Add-on vs Replace
        df['P4'] = 0
        df['P4_진단'] = "평가 대기"
        for target_no in df['UN_세부목표'].unique():
            group = df[df['UN_세부목표'] == target_no]
            if pd.notna(target_no) and str(target_no).strip() not in ('N/A', '', 'nan'):
                p4, msg = self.eval_principle_4(group)
            else:
                p4, msg = 0, "매칭 안됨"
            df.loc[group.index, 'P4'] = p4
            df.loc[group.index, 'P4_진단'] = msg
        df['P4'] = df['P4'].astype(int)

        # 진단 통합
        df['진단'] = df.apply(lambda r: ", ".join(filter(None, [
            r.get('P1_진단', ''), r.get('P2_진단', ''), r.get('P3_진단', ''),
            r.get('P4_진단', ''), r.get('P5_진단', ''),
        ])), axis=1)

        # 총점·PSAI-lite·SQI·등급 (매칭 행만 의미 있는 점수)
        df['총점'] = df[['P1', 'P2', 'P3', 'P4', 'P5']].sum(axis=1)

        # PSAI-lite: 현실 데이터 환경에서 적용 가능한 축소형 평가 모델 (P1, P2 중심)
        # PSAI-lite = (0.6×P1 + 0.4×P2) × 5  (최대 100점)
        df['PSAI-lite'] = df.apply(
            lambda r: self.calc_psai_lite(r['P1'], r['P2'])
            if r.get('매칭여부') == '매칭' else 0.0,
            axis=1,
        )
        df['PSAI-lite등급'] = df.apply(
            lambda r: self.get_psai_lite_grade(r['PSAI-lite'])[0]
            if r.get('매칭여부') == '매칭' else 'N/A',
            axis=1,
        )

        # SQI: 전체 원칙(P1~P5) 기반 참고용 종합 지수
        df['SQI'] = df.apply(
            lambda r: self.calc_sqi(r['P1'], r['P2'], r['P3'], r['P4'], r['P5'])
            if r.get('매칭여부') == '매칭' else 0.0,
            axis=1,
        )
        df['등급'] = df.apply(
            lambda r: self.get_sqi_grade(r['SQI'])[0]
            if r.get('매칭여부') == '매칭' else 'N/A',
            axis=1,
        )

        # 내부 컬럼 제거
        df = df.drop(columns=['_un_matched'], errors='ignore')
        return df


def _infer_sdg_goal_from_un_target(target_ref: Any) -> Optional[int]:
    """UN 세부목표 번호 문자열에서 SDG 목표(1~17) 정수 추출."""
    if target_ref is None or (isinstance(target_ref, float) and pd.isna(target_ref)):
        return None
    s = str(target_ref).strip()
    if not s or s.upper() in ("N/A", "NAN"):
        return None
    for part in s.replace(",", ".").split("."):
        if part.isdigit():
            g = int(part)
            if 1 <= g <= 17:
                return g
    m = re.match(r"^(\d+)", s)
    if m:
        g = int(m.group(1))
        if 1 <= g <= 17:
            return g
    return None


def _parse_local_goal_cell(val: Any) -> Optional[int]:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none"):
        return None
    try:
        f = float(s)
        if abs(f - round(f)) < 1e-6:
            iv = int(round(f))
            if 1 <= iv <= 17:
                return iv
    except (ValueError, OverflowError):
        pass
    m = re.match(r"^(\d+)", s)
    if m:
        g = int(m.group(1))
        if 1 <= g <= 17:
            return g
    return None


def compute_marginal_sector_analysis(
    df: pd.DataFrame,
    direction: str = "local_to_un",
    max_items: int = 120,
) -> Dict[str, Any]:
    """
    UN(통계청) 기준 지표셋 대비 지자체 측 '소외부문' 요약.
    - Missing: 매칭 결과에서 UN 지표는 있는데 지자체 매칭이 없는 항목(미매칭 UN)
    - Weak: 매칭되었으나 유사도 대비 OECD P1·P2·PSAI-lite가 낮은 항목
    - Unbalanced: 매칭된 지자체 지표의 SDG 목표(1~17) 분포 편중 여부
    """
    out: Dict[str, Any] = {
        "available": False,
        "direction": direction,
        "overview": {},
        "missing": {"count": 0, "items": [], "description": "", "by_goal": {}},
        "weak": {
            "count": 0,
            "items": [],
            "description": "",
            "thresholds": {},
            "reason_histogram": {},
            "averages": {},
        },
        "unbalanced": {
            "matched_local_total": 0,
            "goal_counts": {},
            "goals_zero_coverage": [],
            "hhi": None,
            "top_goal": None,
            "top_share_pct": None,
            "is_concentrated": False,
            "summary": "",
        },
        "caveats": [],
    }

    if df is None or len(df) == 0 or "매칭여부" not in df.columns:
        out["caveats"].append("평가 결과가 없거나 매칭여부 컬럼이 없어 소외부문 분석을 생략했습니다.")
        return out

    work = df.copy()
    sim = pd.to_numeric(work.get("유사도"), errors="coerce").fillna(0.0) if "유사도" in work.columns else pd.Series(0.0, index=work.index)
    psai = pd.to_numeric(work.get("PSAI-lite"), errors="coerce").fillna(0.0) if "PSAI-lite" in work.columns else pd.Series(0.0, index=work.index)
    p1 = pd.to_numeric(work.get("P1"), errors="coerce").fillna(0) if "P1" in work.columns else pd.Series(0, index=work.index)
    p2 = pd.to_numeric(work.get("P2"), errors="coerce").fillna(0) if "P2" in work.columns else pd.Series(0, index=work.index)

    # ── Missing (UN 기준 미충족) ───────────────────────────────
    miss_mask = work["매칭여부"].astype(str) == "미매칭(UN)"
    miss_df = work.loc[miss_mask]
    miss_list: List[Dict[str, Any]] = []
    for _, r in miss_df.iterrows():
        un_txt = str(r.get("UN_지표") or "").strip()
        tgt = r.get("UN_세부목표")
        g = _infer_sdg_goal_from_un_target(tgt)
        if not un_txt:
            miss_list.append(
                {
                    "un_indicator": "(지표명 비어 있음)",
                    "un_target": str(tgt).strip() if tgt is not None and str(tgt) != "nan" else "",
                    "inferred_goal": g,
                }
            )
            continue
        miss_list.append(
            {
                "un_indicator": un_txt[:500],
                "un_target": str(tgt).strip() if tgt is not None and str(tgt) != "nan" else "",
                "inferred_goal": g,
            }
        )
    out["missing"]["count"] = int(miss_mask.sum())
    out["missing"]["items"] = miss_list[:max_items]
    out["missing"]["description"] = (
        "좌측 UN·통계청 기준 지표 중, 이번 비교에서 지자체 측에 대응되는 매칭이 없거나 "
        "빈 상태로 남은 항목입니다."
    )
    if len(miss_list) > max_items:
        out["missing"]["truncated"] = True
        out["missing"]["truncated_note"] = f"상위 {max_items}건만 표시합니다. 전체는 결과 CSV·엑셀에서 확인하세요."

    miss_goal_ctr: Counter = Counter()
    for it in miss_list:
        g = it.get("inferred_goal")
        key = str(int(g)) if g is not None and isinstance(g, (int, float)) else "기타·미표시"
        miss_goal_ctr[key] += 1
    out["missing"]["by_goal"] = {k: int(v) for k, v in sorted(miss_goal_ctr.items(), key=lambda x: (-x[1], x[0]))}

    # ── Weak (이름·의미 유사하지만 산식·구조 품질이 낮은 매칭) ──
    m_match = work["매칭여부"].astype(str) == "매칭"
    strong_quality = (p1 >= 15) & (p2 >= 15) & (psai >= 60.0)
    # 유사도는 어느 정도 있는데 게이트·PSAI가 낮은 경우를 '약한 매칭'으로 분류
    weak_mask = m_match & (sim >= 0.48) & ~strong_quality & (
        (psai < 55.0) | (p2 < 13) | ((p1 < 13) & (sim >= 0.55))
    )
    weak_df = work.loc[weak_mask]
    weak_thr = {"min_similarity": 0.48, "psai_below": 55, "p2_below": 13, "p1_below_with_sim": [13, 0.55]}
    out["weak"]["thresholds"] = weak_thr
    weak_items: List[Dict[str, Any]] = []
    for idx, r in weak_df.iterrows():
        loc_txt = str(r.get("지자체_지표") or "").strip()
        un_txt = str(r.get("UN_지표") or "").strip()
        si = float(sim.loc[idx]) if idx in sim.index else 0.0
        psk = float(psai.loc[idx]) if idx in psai.index else 0.0
        pi = int(p1.loc[idx]) if idx in p1.index else 0
        pj = int(p2.loc[idx]) if idx in p2.index else 0
        reason_tags: List[str] = []
        if psk < 55.0:
            reason_tags.append("PSAI-lite 낮음(종합 품질)")
        if pj < 13:
            reason_tags.append("P2 취약(활동형·측정 정의)")
        if pi < 13:
            reason_tags.append("P1 취약(UN 세부목표 정합)")
        if si >= 0.72 and psk >= 55.0 and (pj < 15 or pi < 15):
            reason_tags.append("유사도는 양호·원칙 점수만 불균형")
        if not reason_tags:
            reason_tags.append("게이트(PSAI-lite) 근처 저점")
        weak_items.append(
            {
                "local_indicator": loc_txt[:500],
                "un_indicator": un_txt[:500],
                "similarity": round(si, 4),
                "psai_lite": round(psk, 2),
                "p1": pi,
                "p2": pj,
                "reason_tags": reason_tags,
                "hint": (
                    "P2(결과형·Proxy)·P1(Target 연결)·PSAI-lite를 함께 검토하고, "
                    "UN 공식 산식·단위와의 정합 여부를 점검하세요."
                ),
            }
        )
    # 유사도 높은 순으로 정렬해 우선 검토 대상 노출
    weak_items.sort(key=lambda x: (-x["similarity"], x["psai_lite"]))
    out["weak"]["count"] = len(weak_items)
    out["weak"]["items"] = weak_items[:max_items]
    out["weak"]["description"] = (
        "표면적으로 매칭되었으나, OECD P1·P2 또는 PSAI-lite 기준으로 "
        "데이터 정의·산식 대비 신뢰가 낮을 수 있는 쌍입니다."
    )
    if len(weak_items) > max_items:
        out["weak"]["truncated"] = True
        out["weak"]["truncated_note"] = f"상위 {max_items}건만 표시합니다."

    rh: Counter = Counter()
    for it in weak_items:
        for lab in it.get("reason_tags") or []:
            rh[lab] += 1
    out["weak"]["reason_histogram"] = dict(rh.most_common(12))
    if weak_items:
        out["weak"]["averages"] = {
            "similarity": round(sum(x["similarity"] for x in weak_items) / len(weak_items), 4),
            "psai_lite": round(sum(x["psai_lite"] for x in weak_items) / len(weak_items), 2),
            "p1": round(sum(x["p1"] for x in weak_items) / len(weak_items), 2),
            "p2": round(sum(x["p2"] for x in weak_items) / len(weak_items), 2),
        }
    else:
        out["weak"]["averages"] = {}

    n_match = int(m_match.sum())
    n_miss_un = int(miss_mask.sum())
    miss_loc_mask = work["매칭여부"].astype(str) == "미매칭(지자체)"
    n_miss_loc = int(miss_loc_mask.sum())
    strong_mask = m_match & ~weak_mask
    n_strong = int(strong_mask.sum())
    un_scope = max(1, n_miss_un + n_match)
    un_coverage_pct = round(100.0 * n_match / un_scope, 1) if un_scope else 0.0
    out["overview"] = {
        "total_result_rows": int(len(work)),
        "matched_rows": n_match,
        "missing_un_rows": n_miss_un,
        "missing_local_rows": n_miss_loc,
        "weak_rows": len(weak_items),
        "strong_match_rows": n_strong,
        "un_side_pair_scope": un_scope,
        "un_anchor_coverage_pct": un_coverage_pct,
        "explain": (
            f"평가 결과 행 기준 UN·통계청 쪽 앵커와 짝지은 매칭 {n_match}건 중 "
            f"강한 정합 추정 {n_strong}건, 이름은 붙었으나 산식·원칙 취약 추정 "
            f"{len(weak_items)}건입니다. 좌측 기준 중 지자체에 아직 빈 칸으로 남은 "
            f"항목은 {n_miss_un}건입니다.(지자체에만 있는 지표 {n_miss_loc}건은 별도)"
        ),
    }

    # ── Unbalanced (목표 편중) ─────────────────────────────────
    mc = work.loc[m_match]
    goal_counts: Dict[str, int] = {str(i): 0 for i in range(1, 18)}
    if "지자체_목표" in mc.columns:
        for _, r in mc.iterrows():
            g = _parse_local_goal_cell(r.get("지자체_목표"))
            if g is not None:
                goal_counts[str(g)] += 1
    total_g = sum(goal_counts.values())
    out["unbalanced"]["matched_local_total"] = int(total_g)
    out["unbalanced"]["goal_counts"] = {k: int(v) for k, v in goal_counts.items() if v > 0}
    zeros = sorted(int(k) for k, v in goal_counts.items() if v == 0)
    out["unbalanced"]["goals_zero_coverage"] = zeros

    ub_summary_parts: List[str] = []
    if total_g <= 0:
        ub_summary_parts.append(
            "매칭 행에서 지자체 목표번호를 읽을 수 없어 목표별 편중 분석을 생략했습니다."
        )
        out["caveats"].append(
            "Unbalanced 분석은 매칭된 행의 「지자체_목표」가 1~17 숫자로 채워진 경우에만 의미 있습니다."
        )
        out["unbalanced"]["heatmap"] = []
        out["unbalanced"]["uniform_share_pct"] = round(100.0 / 17.0, 2)
    else:
        shares = [(int(g), goal_counts[str(g)] / total_g) for g in range(1, 18)]
        shares.sort(key=lambda x: -x[1])
        top_g, top_s = shares[0]
        hhi = sum((goal_counts[str(g)] / total_g) ** 2 for g in range(1, 18))
        out["unbalanced"]["hhi"] = round(hhi, 4)
        out["unbalanced"]["top_goal"] = top_g
        out["unbalanced"]["top_share_pct"] = round(top_s * 100, 1)
        uniform_hhi = 1.0 / 17.0
        concentrated = (hhi > 0.12) or (top_s >= 0.28)
        top3_share = sum(s for _, s in shares[:3])
        if top3_share > 0.58:
            concentrated = True
        out["unbalanced"]["is_concentrated"] = bool(concentrated)
        out["unbalanced"]["top3_share_pct"] = round(top3_share * 100, 1)
        uniform_pct = 100.0 / 17.0
        out["unbalanced"]["uniform_share_pct"] = round(uniform_pct, 2)
        heat_cells: List[Dict[str, Any]] = []
        max_cnt = max((goal_counts[str(g)] for g in range(1, 18)), default=1)
        for g in range(1, 18):
            c = goal_counts[str(g)]
            share = (c / total_g * 100.0) if total_g else 0.0
            intensity = (c / max_cnt) if max_cnt else 0.0
            heat_cells.append(
                {
                    "goal": g,
                    "count": int(c),
                    "share_pct": round(share, 1),
                    "intensity": round(float(intensity), 4),
                    "above_uniform": bool(share > uniform_pct * 1.35 and c > 0),
                    "below_uniform": bool(0 < share < uniform_pct * 0.45),
                }
            )
        out["unbalanced"]["heatmap"] = heat_cells

        if concentrated:
            ub_summary_parts.append(
                f"지표 수가 특정 목표에 쏠려 있습니다(SDGS {top_g}번 목표 비중 약 "
                f"{out['unbalanced']['top_share_pct']}%, 지니계수 대용 HHI {out['unbalanced']['hhi']}; "
                f"균등 분포일 때 HHI는 약 {uniform_hhi:.3f})."
            )
        else:
            ub_summary_parts.append(
                f"목표 간 분포가 지나치게 한쪽으로만 쏠려 있다고 보기 어렵습니다 "
                f"(최대 목표 SDG {top_g}, 비중 약 {out['unbalanced']['top_share_pct']}%)."
            )
        if len(zeros) > 0:
            ub_summary_parts.append(
                f"이번 매칭 결과에서 지자체 지표가 한 건도 매핑되지 않은 SDG 목표: "
                f"{', '.join(f'{z}' for z in zeros)}."
            )
    out["unbalanced"]["summary"] = " ".join(ub_summary_parts)

    out["available"] = True
    out["caveats"].append(
        "본 분석은 임베딩 매칭 결과와 휴리스틱(P1·P2·유사도)에 기반하며, "
        "정책·실무 판단은 전문가 검토가 필요합니다."
    )
    return out
