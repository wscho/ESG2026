"""소외부문 분석( Missing / Weak / Unbalanced ) 헬퍼 단위 테스트."""

import pandas as pd

from core.sdg_evaluator import compute_marginal_sector_analysis


def test_marginal_missing_and_weak():
    rows = [
        {
            "매칭여부": "미매칭(UN)",
            "UN_지표": "UN only A",
            "UN_세부목표": "3.1",
            "지자체_지표": "",
            "지자체_목표": "",
            "유사도": 0.0,
            "PSAI-lite": 0,
            "P1": 0,
            "P2": 0,
        },
        {
            "매칭여부": "매칭",
            "UN_지표": "Official X",
            "UN_세부목표": "1.1",
            "지자체_지표": "현장 추진건수 및 만족도",
            "지자체_목표": "1",
            "유사도": 0.62,
            "PSAI-lite": 40,
            "P1": 8,
            "P2": 5,
        },
        {
            "매칭여부": "매칭",
            "UN_지표": "Good pair",
            "UN_세부목표": "2.1",
            "지자체_지표": "빈곤층 비율",
            "지자체_목표": "2",
            "유사도": 0.88,
            "PSAI-lite": 82,
            "P1": 18,
            "P2": 18,
        },
    ]
    df = pd.DataFrame(rows)
    out = compute_marginal_sector_analysis(df, direction="local_to_un", max_items=50)
    assert out["available"] is True
    assert out["missing"]["count"] == 1
    assert out["missing"]["items"][0]["inferred_goal"] == 3
    assert out["missing"]["by_goal"].get("3") == 1
    assert out["overview"]["missing_un_rows"] == 1
    assert out["overview"]["strong_match_rows"] == 1
    assert out["weak"]["count"] >= 1
    assert out["weak"]["reason_histogram"]
    assert out["weak"]["items"][0].get("reason_tags")
    assert len(out["unbalanced"]["heatmap"]) == 17
    assert out["unbalanced"]["heatmap"][2]["goal"] == 3
    assert out["unbalanced"]["matched_local_total"] == 2
    assert "1" in out["unbalanced"]["goal_counts"] and "2" in out["unbalanced"]["goal_counts"]


def test_marginal_empty():
    out = compute_marginal_sector_analysis(pd.DataFrame(), direction="local_to_un")
    assert out["available"] is False
