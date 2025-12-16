# ============================================
# 광고 어뷰징 탐지 시스템 - Streamlit 대시보드
# app.py
# ============================================

import streamlit as st
import pandas as pd
import numpy as np
import json
import joblib

from detector import prepare_data, calculate_abuse_scores, get_blocklist

# ============================================
# 페이지 설정
# ============================================
st.set_page_config(
    layout="wide",
    page_title="광고 어뷰징 탐지 센서",
    page_icon="🛡️"
)

# 제목 영역
col1, col2 = st.columns([1, 5])
with col1:
    st.markdown("# 🛡️")
with col2:
    st.markdown("""
    <div style="text-align: left; margin-left: 5px;">
        <h1 style="font-size: 2.5rem; font-weight: bold; color: #FFFFFF; margin: 0; padding: 1rem 0;">
            광고 어뷰징 탐지 센서
        </h1>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ============================================
# 기본 설정값
# ============================================
DEFAULT_CONFIG = {
    'burst_attack': {'threshold_clicks': 15, 'score': 15, 'window_min': 5}, 
    'media_concentration': {'threshold_clicks': 20, 'threshold_mda': 2, 'score': 20}, 
    'abnormal_cvr': {'threshold_cvr': 0.90, 'threshold_clicks': 20, 'score': 45}, 
    'short_ctit': {'threshold_sec': 5, 'score': 15}, 
    'suspicious_early_hour': {'start_hour': 2, 'end_hour': 6, 'score': 10}, 
    'consistent_ctit': {'threshold_std': 3.0, 'threshold_clicks': 4, 'score': 40}, 
    'anomaly_model': {'threshold_clicks': 8, 'score': 45},
    'heavy_click_spam': {'threshold_clicks': 50, 'score': 20}, 
    'rapid_click': {'threshold_sec': 1.0, 'score': 10}, 
    'many_devices_per_ip': {'threshold_devices': 6, 'score': 25, 'carrier_ip_threshold': 10000}, 
    'many_ips_per_device': {'threshold_ips': 15, 'score': 25}, 
    'aws_ip': {'score': 25},
    'fraud_long_ctit': {'threshold_sec': 3600, 'score': 35},
    'suspicious_single_conv': {'score': 30},
    'ctit_anomaly_model': {'score': 35},
    'combo_stealth_bot': {'score': 30},
    'combo_focused_fraud': {'score': 35},
    'blocklist_method': 'percentile', 
    'blocklist_percentile': 0.93, 
    'absolute_score_threshold': 100
}

# 규칙명 한글 번역
KOREAN_NAMES = {
    'burst_attack': '단기 클릭 폭주', 
    'media_concentration': '매체 집중', 
    'abnormal_cvr': '비정상적 전환율(CVR)', 
    'short_ctit': '짧은 전환 시간(CTIT)', 
    'suspicious_early_hour': '의심스러운 심야 활동', 
    'consistent_ctit': '일정한 전환 시간(CTIT)', 
    'anomaly_model': '이상 탐지 모델', 
    'heavy_click_spam': '과도한 클릭 (미전환)', 
    'rapid_click': '매우 빠른 클릭', 
    'many_devices_per_ip': '하나의 IP당 다수의 기기', 
    'many_ips_per_device': '하나의 기기당 다수의 IP', 
    'aws_ip': '서버 IP 사용 (AWS)', 
    'fraud_long_ctit': '비정상적으로 긴 CTIT', 
    'suspicious_single_conv': '의심스러운 단일 전환', 
    'ctit_anomaly_model': 'CTIT 패턴 모델', 
    'combo_stealth_bot': '콤보: 은신 봇', 
    'combo_focused_fraud': '콤보: 집중형 사기'
}

# 규칙 설명
RULE_DESCRIPTIONS = {
    'burst_attack': "단시간(예: 5분) 내에 비정상적으로 많은 클릭을 발생시키는 패턴입니다.", 
    'media_concentration': "한 명의 사용자가 소수의 광고 매체에만 집중적으로 참여하는 패턴입니다.", 
    'abnormal_cvr': "전환율(CVR)이 비정상적으로 높은 매체에서 발생하는 클릭을 탐지합니다.", 
    'short_ctit': "광고 클릭부터 전환까지 걸리는 시간(CTIT)이 비정상적으로 짧은 경우입니다.", 
    'suspicious_early_hour': "심야나 새벽 시간대에 의심스러운 활동이 발생하는 패턴입니다.", 
    'consistent_ctit': "CTIT 값이 기계적으로 거의 일정한 패턴을 보입니다. 자동화 봇 가능성이 높습니다.", 
    'anomaly_model': "클릭 간격 패턴을 기반으로 한 머신러닝 모델을 통해 이상 패턴을 탐지합니다.",
    'heavy_click_spam': "전환 없이 광고 클릭만 대량으로 발생시키는 패턴입니다.", 
    'rapid_click': "클릭 간격이 1초 미만으로, 사람의 행동이라고 보기 어려운 빠른 연속 클릭입니다.", 
    'many_devices_per_ip': "하나의 IP 주소에서 너무 많은 기기가 접속하는 경우입니다.", 
    'many_ips_per_device': "하나의 기기에서 너무 많은 IP 주소를 바꿔가며 접속하는 패턴입니다.", 
    'aws_ip': "데이터 센터나 클라우드 서버 IP에서의 접속입니다.",
    'fraud_long_ctit': "CTIT가 1시간을 초과하는 유령 클릭을 탐지합니다.",
    'suspicious_single_conv': "클릭 수가 1개이면서 심야 시간대에 발생하는 의심스러운 전환입니다.",
    'ctit_anomaly_model': "CTIT 패턴을 기반으로 한 머신러닝 모델을 통해 이상 패턴을 탐지합니다.",
    'combo_stealth_bot': "AWS IP 사용과 심야 활동이 결합된 은신 봇 패턴입니다.",
    'combo_focused_fraud': "매체 집중과 다수 IP 사용이 결합된 집중형 사기 패턴입니다."
}

# ============================================
# 모델 로딩 (캐시 사용)
# ============================================
@st.cache_resource
def load_models():
    """ML 모델을 로드합니다."""
    models = {}
    try: 
        models['anomaly_model'] = joblib.load('isolation_forest_model.joblib')
    except FileNotFoundError: 
        models['anomaly_model'] = None
    try: 
        models['ctit_anomaly_model'] = joblib.load('ctit_anomaly_model.joblib')
    except FileNotFoundError: 
        models['ctit_anomaly_model'] = None
    return models

models = load_models()

# ============================================
# 사이드바 UI
# ============================================
st.sidebar.title("⚙️ 탐지 설정")

with st.sidebar.expander("📂 파일 업로드", expanded=True):
    st.info("분석에 필요한 세 개의 파일을 모두 업로드하세요.")
    uploaded_file_rwd = st.file_uploader("1. 광고 참여 로그 (CSV)", type=['csv'])
    uploaded_file_list = st.file_uploader("2. 광고 정보 (CSV)", type=['csv'])
    uploaded_file_ip_cache = st.file_uploader("3. IP 호스트네임 캐시 (JSON)", type=['json'])

# 민감도 설정
sensitivity = st.sidebar.radio("탐지 민감도", ('평균', '엄격', '완화'))

# 세부 점수 조정
with st.sidebar.expander("세부 점수 조정하기 (고급)"):
    config = DEFAULT_CONFIG.copy()
    for rule, params in config.items():
        if isinstance(params, dict) and 'score' in params:
            korean_name = KOREAN_NAMES.get(rule, rule)
            description = RULE_DESCRIPTIONS.get(rule, "설명이 없습니다.")
            config[rule]['score'] = st.slider(
                f"'{korean_name}' 규칙 점수", 
                0, 100, params['score'], 
                key=f"score_{rule}", 
                help=description
            )

# ============================================
# 메인 로직
# ============================================
if all([uploaded_file_rwd, uploaded_file_list, uploaded_file_ip_cache]):
    try:
        st.session_state.df_rwd = pd.read_csv(uploaded_file_rwd)
        st.session_state.df_list = pd.read_csv(uploaded_file_list)
        st.session_state.ip_cache = json.load(uploaded_file_ip_cache)
    except Exception as e:
        st.error(f"❌ 파일을 읽는 중 오류가 발생했습니다: {e}")
        st.stop()

    # STEP 1: 컬럼 매핑
    st.header("STEP 1: 핵심 컬럼 확인하기")
    
    mapping_form = st.form(key="mapping_form")
    cols = mapping_form.columns(3)
    
    file_columns_rwd = ["(선택 안 함)"] + st.session_state.df_rwd.columns.tolist()
    file_columns_list = ["(선택 안 함)"] + st.session_state.df_list.columns.tolist()
    
    with cols[0]: 
        dvc_idx_col = st.selectbox(
            "**디바이스 ID**", file_columns_rwd, 
            index=file_columns_rwd.index('dvc_idx') if 'dvc_idx' in file_columns_rwd else 0
        )
    with cols[1]: 
        user_ip_col = st.selectbox(
            "**IP 주소**", file_columns_rwd, 
            index=file_columns_rwd.index('user_ip') if 'user_ip' in file_columns_rwd else 0
        )
    with cols[2]: 
        ads_idx_col_list = st.selectbox(
            "**광고 ID (연결 키)**", file_columns_list, 
            index=file_columns_list.index('ads_idx') if 'ads_idx' in file_columns_list else 0
        )
    
    submitted = mapping_form.form_submit_button("✅ 확인 완료, 분석 준비하기")
    
    if submitted:
        st.session_state.mapping = {
            'dvc_idx': dvc_idx_col, 
            'user_ip': user_ip_col, 
            'ads_idx_list': ads_idx_col_list
        }
        st.success("핵심 컬럼 확인 완료. 이제 분석을 시작할 수 있습니다.")

# STEP 2: 분석 실행
if 'mapping' in st.session_state:
    st.markdown("---")
    st.header("STEP 2: 어뷰징 분석 실행하기")
    
    if st.button("🚀 어뷰징 분석 시작하기", type="primary"):
        with st.spinner('데이터를 분석중입니다...'):
            # 데이터 준비
            ads_rwd_info = st.session_state.df_rwd.copy()
            ads_list = st.session_state.df_list.copy()
            mapping = st.session_state.mapping
            
            ads_rwd_info.rename(columns={
                mapping['dvc_idx']: 'dvc_idx', 
                mapping['user_ip']: 'user_ip'
            }, inplace=True)
            ads_list.rename(columns={
                mapping['ads_idx_list']: 'ads_idx'
            }, inplace=True)
            
            # 민감도 설정 적용
            if sensitivity == '엄격': 
                config['blocklist_percentile'] = 0.97
            elif sensitivity == '완화': 
                config['blocklist_percentile'] = 0.85
            
            # 분석 실행
            df_original, df_complete, df_incomplete, clicks_per_mda, cvr_per_mda = prepare_data(
                ads_rwd_info, ads_list, st.session_state.ip_cache, config
            )
            
            if df_original.empty: 
                st.error("분석할 데이터가 없습니다.")
                st.stop()
            
            # 점수 계산
            complete_scored = calculate_abuse_scores(
                df_complete, 'conversion', clicks_per_mda, cvr_per_mda, 
                anomaly_model=models['anomaly_model'], 
                ctit_anomaly_model=models['ctit_anomaly_model'], 
                config=config
            )
            incomplete_scored = calculate_abuse_scores(
                df_incomplete, 'click', clicks_per_mda, cvr_per_mda, 
                anomaly_model=models['anomaly_model'], 
                ctit_anomaly_model=models['ctit_anomaly_model'], 
                config=config
            )
            
            all_scored_df = pd.concat([complete_scored, incomplete_scored], ignore_index=True)
            
            # 제재 대상 추출
            final_block_list, device_scores = get_blocklist(all_scored_df, config, "통합")
            threshold = device_scores.quantile(config['blocklist_percentile']) if not device_scores.empty else 0
            
            # 날짜 범위 계산
            min_date = df_original['click_date'].min()
            max_date = df_original['click_date'].max()
            
            # ==========================================
            # 결과 시각화
            # ==========================================
            st.markdown("---")
            
            # 분석 기준 표시
            st.subheader("📋 분석 기준")
            rules_data = []
            for rule, params in config.items():
                if isinstance(params, dict) and 'score' in params:
                    korean_name = KOREAN_NAMES.get(rule, rule)
                    rules_data.append({
                        '기준명': korean_name,
                        '점수': params['score']
                    })
            rules_data.sort(key=lambda x: x['점수'], reverse=True)
            st.dataframe(pd.DataFrame(rules_data), use_container_width=True, height=300)
            
            st.markdown("---")
            
            # 분석 결과 요약
            col_title, col_date = st.columns([0.7, 0.3])
            with col_title:
                st.subheader("📊 분석 결과 요약")
            with col_date:
                st.markdown(f"""
                <div style="text-align: right; padding-top: 10px;">
                    <p style="font-size: 1.1rem; font-weight: 500; margin: 0;">
                        {min_date.strftime('%Y.%m.%d')} ~ {max_date.strftime('%Y.%m.%d')}
                    </p>
                </div>
                """, unsafe_allow_html=True)
            
            # 핵심 지표
            total_devices = df_original['dvc_idx'].nunique()
            abusive_devices_count = len(final_block_list)
            device_abuse_ratio = (abusive_devices_count / total_devices) * 100 if total_devices > 0 else 0
            total_logs = len(df_original)
            abusive_logs = len(df_original[df_original['dvc_idx'].isin(final_block_list)])
            log_abuse_ratio = (abusive_logs / total_logs) * 100 if total_logs > 0 else 0
            
            col1, col2 = st.columns(2)
            with col1: 
                st.metric(
                    "전체 디바이스 중 어뷰징 비율", 
                    f"{device_abuse_ratio:.2f}%",
                    f"{abusive_devices_count:,} / {total_devices:,} 개"
                )
            with col2: 
                st.metric(
                    "전체 로그 중 어뷰징 비율", 
                    f"{log_abuse_ratio:.2f}%",
                    f"{abusive_logs:,} / {total_logs:,} 건"
                )
            
            st.metric("차단 임계 점수", f"{threshold:.2f} 점")
            st.divider()

            # 어뷰징 매체 Top 10
            if final_block_list:
                abusive_df = all_scored_df[all_scored_df['dvc_idx'].isin(final_block_list)].copy()
                
                @st.cache_data
                def convert_df_to_csv(df): 
                    return df.to_csv(index=False).encode('utf-8-sig')

                st.subheader("📊 어뷰징 유저가 가장 많이 이용한 매체 Top 10")
                mda_abuse_counts = abusive_df.groupby('mda_idx')['dvc_idx'].nunique().sort_values(ascending=False).head(10)
                mda_abuse_df = mda_abuse_counts.reset_index()
                mda_abuse_df.columns = ['매체 ID (mda_idx)', '어뷰징 유저 수']
                mda_abuse_df['전체 어뷰징 중 비율 (%)'] = (
                    mda_abuse_df['어뷰징 유저 수'] / abusive_devices_count * 100
                ).map('{:.2f}%'.format)
                
                st.dataframe(mda_abuse_df, use_container_width=True)
                st.download_button(
                    "📈 매체 리포트 다운로드", 
                    convert_df_to_csv(mda_abuse_df), 
                    "abuse_media_report.csv", 
                    "text/csv"
                )
                st.divider()
                
                # 디바이스별 요약 리포트
                st.subheader("📄 어뷰징 요약 리포트 (디바이스별)")
                
                def translate_reasons(row):
                    if pd.isna(row['abuse_reasons']) or row['abuse_reasons'] == '':
                        return '정보 없음'
                    reasons = []
                    reason_parts = row['abuse_reasons'].split(']')
                    for part in reason_parts:
                        if part.strip():
                            reason_name = part.replace('[', '').strip()
                            if reason_name:
                                korean_name = KOREAN_NAMES.get(reason_name.lower(), reason_name)
                                reasons.append(korean_name)
                    return ', '.join(reasons) if reasons else '정보 없음'
                
                summary_df = abusive_df.groupby('dvc_idx').agg({
                    'abuse_score': 'max',
                    'abuse_reasons': 'first'
                }).reset_index()
                summary_df['주요 어뷰징 사유'] = summary_df.apply(translate_reasons, axis=1)
                summary_df = summary_df[['dvc_idx', 'abuse_score', '주요 어뷰징 사유']]
                summary_df.columns = ['디바이스 ID', '어뷰징 점수', '주요 어뷰징 사유']
                summary_df = summary_df.sort_values('어뷰징 점수', ascending=False).reset_index(drop=True)
                
                st.dataframe(summary_df)
                st.download_button(
                    "✅ 요약 리포트 다운로드", 
                    convert_df_to_csv(summary_df), 
                    "abuse_summary_report.csv", 
                    "text/csv", 
                    type="primary"
                )
            else:
                st.info("탐지된 어뷰징 의심 디바이스가 없습니다.")

else:
    st.header("STEP 1: 데이터 파일 업로드하기")
    st.info("⬆️ 사이드바에서 분석에 필요한 3개 파일을 모두 업로드하면 다음 단계가 나타납니다.")
