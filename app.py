import streamlit as st
import pandas as pd
import requests
from io import StringIO
import plotly.express as px
import plotly.graph_objects as go

# 페이지 설정
st.set_page_config(
    page_title="K-ESG 진단항목 비교 분석",
    page_icon="📊",
    layout="wide"
)

# 구글 시트 ID
SHEET_ID = "14HMVUImG_HA7S7fB88ilX9mre_JPrWCum1i7R1792Ck"

# 기본 시트 이름 (사용자가 수정 가능)
DEFAULT_SHEET_NAMES = ["K-ESG2021", "K-ESG2024", "공공기관ESG", "공급망"]

@st.cache_data
def load_google_sheet(sheet_id, sheet_name):
    """구글 시트에서 데이터를 로드합니다."""
    try:
        # CSV export URL
        url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv&sheet={sheet_name}"
        response = requests.get(url)
        response.encoding = 'utf-8'
        
        if response.status_code == 200:
            df = pd.read_csv(StringIO(response.text))
            return df
        else:
            st.error(f"시트 '{sheet_name}' 로드 실패: HTTP {response.status_code}")
            return None
    except Exception as e:
        st.error(f"시트 '{sheet_name}' 로드 중 오류 발생: {str(e)}")
        return None

def find_column(df, possible_names):
    """가능한 컬럼명 중에서 실제 존재하는 컬럼을 찾습니다."""
    for name in possible_names:
        for col in df.columns:
            if name in str(col) or str(col) in name:
                return col
    return None

def clean_data(df, sheet_name):
    """데이터를 정리하고 시트 이름을 추가합니다."""
    if df is None or df.empty:
        return None
    
    df_clean = df.copy()
    df_clean['시트명'] = sheet_name
    
    # 컬럼명 찾기 (유연한 매칭)
    column_mapping = {
        '영역': find_column(df, ['영역', 'area', 'Area']),
        '범주': find_column(df, ['범주', 'category', 'Category', '분류']),
        '분류번호': find_column(df, ['분류번호', '번호', 'code', 'Code', 'ID']),
        '진단항목': find_column(df, ['진단항목', '항목명칭', '항목', 'item', 'Item', '진단']),
        '기본/심화 구분': find_column(df, ['기본/심화 구분', '기본심화', '구분', 'level', 'Level', '유형'])
    }
    
    # 찾은 컬럼들로 새 데이터프레임 생성
    result_cols = ['시트명']
    rename_dict = {}
    
    for col_name, actual_col in column_mapping.items():
        if actual_col and actual_col in df.columns:
            result_cols.append(actual_col)
            rename_dict[actual_col] = col_name
    
    if len(result_cols) < 2:  # 시트명 외에 컬럼이 없으면
        return None
    
    df_clean = df_clean[result_cols].copy()
    df_clean = df_clean.rename(columns=rename_dict)
    
    # 빈 행 제거 (분류번호가 있는 행만 유지)
    if '분류번호' in df_clean.columns:
        df_clean = df_clean[df_clean['분류번호'].notna()]
        df_clean = df_clean[df_clean['분류번호'].astype(str).str.strip() != '']
    
    return df_clean

def main():
    st.title("📊 K-ESG 가이드라인 진단항목 비교 분석")
    st.markdown("---")
    
    # 데이터 로드
    st.sidebar.header("데이터 로드")
    
    # 시트 이름 입력 (사용자가 수정 가능)
    st.sidebar.subheader("시트 이름 설정")
    sheet_name_input = st.sidebar.text_area(
        "시트 이름을 입력하세요 (줄바꿈으로 구분)",
        value="\n".join(DEFAULT_SHEET_NAMES),
        help="각 시트 이름을 한 줄에 하나씩 입력하세요"
    )
    
    sheet_names = [name.strip() for name in sheet_name_input.split('\n') if name.strip()]
    
    if not sheet_names:
        st.warning("시트 이름을 입력해주세요.")
        return
    
    with st.spinner("구글 시트에서 데이터를 로드하는 중..."):
        all_data = {}
        for sheet_name in sheet_names:
            df = load_google_sheet(SHEET_ID, sheet_name)
            if df is not None:
                df_clean = clean_data(df, sheet_name)
                if df_clean is not None and not df_clean.empty:
                    all_data[sheet_name] = df_clean
                    st.sidebar.success(f"✅ {sheet_name} 로드 완료 ({len(df_clean)}개 항목)")
                else:
                    st.sidebar.warning(f"⚠️ {sheet_name} 데이터 정리 실패")
            else:
                st.sidebar.error(f"❌ {sheet_name} 로드 실패")
    
    if not all_data:
        st.error("로드된 데이터가 없습니다. 시트 이름을 확인해주세요.")
        st.info("💡 시트 이름이 정확한지 확인하고, 구글 시트가 공개 설정되어 있는지 확인하세요.")
        return
    
    # 데이터 통합
    combined_df = pd.concat(all_data.values(), ignore_index=True)
    
    # 탭 생성
    tab1, tab2, tab3, tab4 = st.tabs([
        "📋 전체 비교", 
        "📊 영역별 비교", 
        "🔍 범주별 비교",
        "📈 통계 분석"
    ])
    
    with tab1:
        st.header("전체 진단항목 비교")
        
        # 필터링 옵션
        col_filter1, col_filter2 = st.columns(2)
        
        with col_filter1:
            # 시트 선택
            selected_sheets = st.multiselect(
                "비교할 시트 선택",
                options=list(all_data.keys()),
                default=list(all_data.keys())
            )
        
        with col_filter2:
            # 영역 선택 (전체 비교 탭에 추가)
            if '영역' in combined_df.columns:
                areas = combined_df['영역'].dropna().unique()
                selected_areas = st.multiselect(
                    "영역 필터링 (선택 안 하면 전체)",
                    options=sorted(areas),
                    default=[]
                )
            else:
                selected_areas = []
        
        if selected_sheets:
            # 선택된 시트 데이터 필터링
            filtered_data = combined_df[combined_df['시트명'].isin(selected_sheets)]
            
            # 영역 필터링 적용
            if selected_areas and '영역' in filtered_data.columns:
                filtered_data = filtered_data[filtered_data['영역'].isin(selected_areas)]
                st.info(f"📌 필터링된 영역: {', '.join(selected_areas)} ({len(filtered_data)}개 항목)")
            else:
                st.info(f"📊 전체 영역 표시 중 ({len(filtered_data)}개 항목)")
            
            if filtered_data.empty:
                st.warning("선택한 조건에 해당하는 데이터가 없습니다.")
                return
            
            # 비교 테이블
            st.subheader("진단항목 비교 테이블")
            
            # 영역과 범주로 그룹화하여 비교
            comparison_cols = ['영역', '범주', '분류번호', '진단항목', '기본/심화 구분', '시트명']
            available_cols = [col for col in comparison_cols if col in filtered_data.columns]
            
            if available_cols:
                display_df = filtered_data[available_cols].copy()
                display_df = display_df.sort_values(['영역', '범주', '분류번호', '시트명'])
                
                # 피벗 테이블 생성 (시트별로 컬럼 분리)
                # 모든 선택된 시트가 컬럼으로 포함되도록 보장
                if '기본/심화 구분' in display_df.columns:
                    pivot_df = display_df.pivot_table(
                        index=['영역', '범주', '분류번호', '진단항목'],
                        columns='시트명',
                        values='기본/심화 구분',
                        aggfunc='first'
                    ).reset_index()
                    
                    # 선택된 모든 시트가 컬럼에 포함되도록 보장
                    for sheet in selected_sheets:
                        if sheet not in pivot_df.columns:
                            pivot_df[sheet] = None
                    
                    # 컬럼 순서 정렬 (인덱스 컬럼 + 선택된 시트 순서)
                    index_cols = ['영역', '범주', '분류번호', '진단항목']
                    sheet_cols = [col for col in selected_sheets if col in pivot_df.columns]
                    pivot_df = pivot_df[index_cols + sheet_cols]
                else:
                    # 기본/심화 구분이 없으면 존재 여부만 표시
                    pivot_df = display_df.pivot_table(
                        index=['영역', '범주', '분류번호', '진단항목'],
                        columns='시트명',
                        values='분류번호',
                        aggfunc='count',
                        fill_value=0
                    ).reset_index()
                    
                    # 선택된 모든 시트가 컬럼에 포함되도록 보장
                    for sheet in selected_sheets:
                        if sheet not in pivot_df.columns:
                            pivot_df[sheet] = 0
                    
                    # 컬럼 순서 정렬
                    index_cols = ['영역', '범주', '분류번호', '진단항목']
                    sheet_cols = [col for col in selected_sheets if col in pivot_df.columns]
                    pivot_df = pivot_df[index_cols + sheet_cols]
                    
                    pivot_df = pivot_df.replace(0, '')
                
                st.dataframe(
                    pivot_df,
                    use_container_width=True,
                    height=400
                )
                
                # 차이점 분석
                st.subheader("차이점 분석")
                col1, col2 = st.columns(2)
                
                with col1:
                    # 각 시트에만 있는 항목
                    st.write("**시트별 고유 항목 수**")
                    for sheet in selected_sheets:
                        sheet_data = filtered_data[filtered_data['시트명'] == sheet]
                        other_sheets = [s for s in selected_sheets if s != sheet]
                        other_data = filtered_data[filtered_data['시트명'].isin(other_sheets)]
                        
                        if '분류번호' in sheet_data.columns and '분류번호' in other_data.columns:
                            unique_items = set(sheet_data['분류번호'].unique()) - set(other_data['분류번호'].unique())
                            st.metric(f"{sheet} 고유 항목", len(unique_items))
                
                with col2:
                    # 공통 항목
                    if len(selected_sheets) >= 2 and '분류번호' in filtered_data.columns:
                        common_items = set(filtered_data[filtered_data['시트명'] == selected_sheets[0]]['분류번호'].unique())
                        for sheet in selected_sheets[1:]:
                            sheet_items = set(filtered_data[filtered_data['시트명'] == sheet]['분류번호'].unique())
                            common_items = common_items & sheet_items
                        st.metric("공통 항목 수", len(common_items))
                
                # CSV 다운로드
                csv = pivot_df.to_csv(index=False, encoding='utf-8-sig')
                st.download_button(
                    label="📥 비교 결과 다운로드 (CSV)",
                    data=csv,
                    file_name="esg_comparison.csv",
                    mime="text/csv"
                )
    
    with tab2:
        st.header("영역별 비교")
        
        if '영역' in combined_df.columns:
            # 영역 선택
            areas = combined_df['영역'].dropna().unique()
            selected_area = st.selectbox("영역 선택", options=sorted(areas))
            
            if selected_area:
                area_data = combined_df[combined_df['영역'] == selected_area]
                
                # 시트별 진단항목 수
                st.subheader(f"{selected_area} 영역 - 시트별 진단항목 수")
                area_counts = area_data.groupby('시트명').size().reset_index(name='진단항목 수')
                
                fig = px.bar(
                    area_counts,
                    x='시트명',
                    y='진단항목 수',
                    title=f"{selected_area} 영역 진단항목 수 비교",
                    color='시트명',
                    text='진단항목 수'
                )
                fig.update_traces(textposition='outside')
                st.plotly_chart(fig, use_container_width=True)
                
                # 범주별 분포
                st.subheader(f"{selected_area} 영역 - 범주별 분포")
                category_counts = area_data.groupby(['범주', '시트명']).size().reset_index(name='진단항목 수')
                
                fig2 = px.bar(
                    category_counts,
                    x='범주',
                    y='진단항목 수',
                    color='시트명',
                    barmode='group',
                    title=f"{selected_area} 영역 범주별 진단항목 수",
                    text='진단항목 수'
                )
                fig2.update_traces(textposition='outside')
                fig2.update_xaxes(tickangle=45)
                st.plotly_chart(fig2, use_container_width=True)
                
                # 상세 테이블
                st.subheader(f"{selected_area} 영역 - 상세 진단항목")
                area_display_cols = ['시트명', '범주', '분류번호', '진단항목', '기본/심화 구분']
                area_display_cols = [col for col in area_display_cols if col in area_data.columns]
                area_display = area_data[area_display_cols].copy()
                area_display = area_display.sort_values(['범주', '분류번호', '시트명'])
                st.dataframe(area_display, use_container_width=True, height=400)
    
    with tab3:
        st.header("범주별 비교")
        
        if '범주' in combined_df.columns:
            # 범주 선택
            categories = combined_df['범주'].dropna().unique()
            selected_category = st.selectbox("범주 선택", options=sorted(categories))
            
            if selected_category:
                category_data = combined_df[combined_df['범주'] == selected_category]
                
                # 시트별 진단항목 수
                st.subheader(f"{selected_category} 범주 - 시트별 진단항목 수")
                cat_counts = category_data.groupby('시트명').size().reset_index(name='진단항목 수')
                
                fig = px.bar(
                    cat_counts,
                    x='시트명',
                    y='진단항목 수',
                    title=f"{selected_category} 범주 진단항목 수 비교",
                    color='시트명',
                    text='진단항목 수'
                )
                fig.update_traces(textposition='outside')
                st.plotly_chart(fig, use_container_width=True)
                
                # 기본/심화 구분 비교
                if '기본/심화 구분' in category_data.columns:
                    st.subheader(f"{selected_category} 범주 - 기본/심화 구분 비교")
                    level_counts = category_data.groupby(['시트명', '기본/심화 구분']).size().reset_index(name='진단항목 수')
                    
                    fig2 = px.bar(
                        level_counts,
                        x='시트명',
                        y='진단항목 수',
                        color='기본/심화 구분',
                        barmode='group',
                        title=f"{selected_category} 범주 기본/심화 구분 비교",
                        text='진단항목 수'
                    )
                    fig2.update_traces(textposition='outside')
                    st.plotly_chart(fig2, use_container_width=True)
                
                # 상세 테이블
                st.subheader(f"{selected_category} 범주 - 상세 진단항목")
                cat_display_cols = ['시트명', '영역', '분류번호', '진단항목', '기본/심화 구분']
                cat_display_cols = [col for col in cat_display_cols if col in category_data.columns]
                cat_display = category_data[cat_display_cols].copy()
                cat_display = cat_display.sort_values(['영역', '분류번호', '시트명'])
                st.dataframe(cat_display, use_container_width=True, height=400)
    
    with tab4:
        st.header("통계 분석")
        
        # 전체 통계
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("총 진단항목 수", len(combined_df))
        
        with col2:
            st.metric("시트 수", len(all_data))
        
        with col3:
            if '영역' in combined_df.columns:
                st.metric("영역 수", combined_df['영역'].nunique())
        
        with col4:
            if '범주' in combined_df.columns:
                st.metric("범주 수", combined_df['범주'].nunique())
        
        # 시트별 통계
        st.subheader("시트별 통계")
        sheet_stats = combined_df.groupby('시트명').agg({
            '분류번호': 'count'
        }).rename(columns={'분류번호': '진단항목 수'})
        
        if '영역' in combined_df.columns:
            sheet_stats['영역 수'] = combined_df.groupby('시트명')['영역'].nunique()
        if '범주' in combined_df.columns:
            sheet_stats['범주 수'] = combined_df.groupby('시트명')['범주'].nunique()
        
        st.dataframe(sheet_stats, use_container_width=True)
        
        # 영역별 분포
        if '영역' in combined_df.columns:
            st.subheader("영역별 진단항목 분포")
            area_dist = combined_df.groupby(['영역', '시트명']).size().reset_index(name='진단항목 수')
            
            fig = px.sunburst(
                area_dist,
                path=['영역', '시트명'],
                values='진단항목 수',
                title="영역별 시트 분포"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # 기본/심화 구분 통계
        if '기본/심화 구분' in combined_df.columns:
            st.subheader("기본/심화 구분 통계")
            level_dist = combined_df.groupby(['시트명', '기본/심화 구분']).size().reset_index(name='진단항목 수')
            
            fig = px.pie(
                level_dist,
                values='진단항목 수',
                names='기본/심화 구분',
                facet_col='시트명',
                title="시트별 기본/심화 구분 분포"
            )
            st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    main()
