import streamlit as st
import pandas as pd
import joblib

# 1. Cấu hình trang & Tải mô hình AI
st.set_page_config(page_title="F-5 Visa AI Predictor", page_icon="🇰🇷", layout="wide")

@st.cache_resource
def load_bundle():
    return joblib.load('models/visa_f5_bundle.pkl')

@st.cache_data
def load_html_assets():
    with open('templates/styles.html', 'r', encoding='utf-8') as f:
        styles = f.read()
    with open('templates/templates.html', 'r', encoding='utf-8') as f:
        raw_templates = f.read()

    templates = {}
    parts = raw_templates.split('<!-- TEMPLATE: ')
    for part in parts[1:]:
        name, html = part.split(' -->\n', 1)
        templates[name.strip()] = html.strip()
    return styles, templates

bundle = load_bundle()
model = bundle['model']
scaler = bundle['scaler']
numerical_cols = bundle['numerical_cols']
feature_cols = bundle['feature_cols']

css_styles, html_templates = load_html_assets()
st.markdown(css_styles, unsafe_allow_html=True)

# 2. Quản lý luồng chuyển đổi 3 trang
if 'page' not in st.session_state:
    st.session_state.page = 'login'
if 'user_name' not in st.session_state:
    st.session_state.user_name = ''
if 'result_data' not in st.session_state:
    st.session_state.result_data = None

def render_header(title, subtitle, step):
    html = html_templates['HEADER_STEPPER'].format(
        title=title,
        subtitle=subtitle,
        s1="step-active" if step == 1 else "step-inactive",
        s2="step-active" if step == 2 else "step-inactive",
        s3="step-active" if step == 3 else "step-inactive"
    )
    st.markdown(html, unsafe_allow_html=True)

# ==========================================
# TRANG 1: ĐĂNG NHẬP (LOGIN)
# ==========================================
if st.session_state.page == 'login':
    render_header(
        "F-5 영주자격 승인 가능성 AI 분석 시스템",
        "HỆ THỐNG ĐÁNH GIÁ & DỰ BÁO XÁC SUẤT ĐỊNH CƯ VĨNH VIỄN (VISA F-5) HÀN QUỐC",
        step=1
    )

    _, col_center, _ = st.columns([1, 1.4, 1])
    with col_center:
        st.markdown(html_templates['LOGIN_CARD'], unsafe_allow_html=True)
        username = st.text_input("Họ và tên ứng viên / Tài khoản (신청인 성명):", placeholder="Ví dụ: Nguyen Van A")
        password = st.text_input("Mã xác thực / Mật khẩu (비밀번호):", type="password", placeholder="Nhập mật khẩu để truy cập")

        st.write("")
        if st.button("TIẾP TỤC VÀO HỆ THỐNG THẨM ĐỊNH ➔", use_container_width=True):
            if not username.strip():
                st.warning("⚠️ Vui lòng nhập họ tên hoặc tên đăng nhập trước khi tiếp tục!")
            else:
                st.session_state.user_name = username.strip()
                st.session_state.page = 'form'
                st.rerun()

# ==========================================
# TRANG 2: ĐIỀN THÔNG TIN HỒ SƠ (FORM)
# ==========================================
elif st.session_state.page == 'form':
    render_header(
        "HỒ SƠ THẨM ĐỊNH TIÊU CHUẨN VISA F-5",
        f"Ứng viên: <b>{st.session_state.user_name}</b> | Vui lòng cung cấp dữ liệu định lượng chính xác theo hồ sơ thực tế",
        step=2
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(html_templates['COLUMN_CARD'].format(
            header_class="header-pink",
            title="1. NHÂN THÂN",
            subtitle="인적 사항 (Demographics)"
        ), unsafe_allow_html=True)
        age = st.number_input("Độ tuổi hiện tại (만 나이):", min_value=18, max_value=80, value=30)
        gender = st.selectbox("Giới tính (성별):", ["Male (Nam / 남)", "Female (Nữ / 여)"])
        country = st.selectbox("Quốc tịch (국적):", ["Vietnam", "Philippines", "Uzbekistan", "USA", "Other"])
        married = st.selectbox("Tình trạng hôn nhân (혼인 여부):", [0, 1],
                               format_func=lambda x: "Đã kết hôn (기혼)" if x == 1 else "Độc thân (미혼)")
        edu = st.selectbox("Trình độ học vấn cao nhất (최종 학력):", [1, 2, 3, 4], index=2,
                           format_func=lambda x: {
                               1: "1 - Trung học phổ thông (고졸)",
                               2: "2 - Cao đẳng chuyên nghiệp (전문학사)",
                               3: "3 - Cử nhân Đại học (학사)",
                               4: "4 - Sau Đại học / Thạc sĩ-TS (석·박사)"
                           }[x])

    with c2:
        st.markdown(html_templates['COLUMN_CARD'].format(
            header_class="header-green",
            title="2. CƯ TRÚ & NGÔN NGỮ",
            subtitle="체류 및 한국어 능력"
        ), unsafe_allow_html=True)
        current_visa = st.selectbox("Tư cách lưu trú hiện tại (현재 체류자격):", ["F-2-7", "E-9", "F-4", "Other"])
        stay_years = st.number_input("Thời gian cư trú hợp pháp - Năm (합법 체류기간):", min_value=0.0, max_value=30.0, value=5.0, step=0.5)
        topik = st.selectbox("Chứng chỉ năng lực tiếng Hàn (TOPIK 급수):", [0, 1, 2, 3, 4, 5, 6], index=4)
        kiip = st.selectbox("Chương trình Hội nhập Xã hội (KIIP 단계):", [0, 1, 2, 3, 4, 5], index=5)

    with c3:
        st.markdown(html_templates['COLUMN_CARD'].format(
            header_class="header-purple",
            title="3. NĂNG LỰC TÀI CHÍNH",
            subtitle="소득 및 자산 요건 (KRW)"
        ), unsafe_allow_html=True)
        income_won = st.number_input("Tổng thu nhập chịu thuế / năm (연간 소득금액):", min_value=0, value=45000000, step=1000000)
        expense_won = st.number_input("Chi phí sinh hoạt cố định / năm (연간 지출액):", min_value=0, value=20000000, step=1000000)
        total_assets_won = st.number_input("Tổng giá trị tài sản ròng (총 보유자산):", min_value=0, value=60000000, step=5000000)
        housing = st.selectbox("Điều kiện cư trú / Nhà ở (주거 형태):", ["Wolse (Thuê tháng / 월세)", "Own_House (Sở hữu nhà / 자가)", "Other (Jeonse / 전세·기타)"])

    with c4:
        st.markdown(html_templates['COLUMN_CARD'].format(
            header_class="header-cyan",
            title="4. TUÂN THỦ PHÁP LUẬT",
            subtitle="품행 단정 및 법규 준수"
        ), unsafe_allow_html=True)
        criminal_records = st.number_input("Tiền án / Vi phạm hình sự (범죄 경력):", min_value=0, max_value=10, value=0)
        tax_arrears = st.number_input("Lịch sử nợ đọng thuế (세금 체납 이력):", min_value=0, max_value=10, value=0)
        immigration_violations = st.number_input("Vi phạm Luật Xuất nhập cảnh (출입국관리법 위반):", min_value=0, max_value=10, value=0)
        st.caption("ℹ️ Nhập 0 nếu hồ sơ lý lịch tư pháp và thuế hoàn toàn trong sạch.")

    st.write("")
    col_back, col_next = st.columns([1, 3])
    with col_back:
        if st.button("⬅ QUAY LẠI ĐĂNG NHẬP", use_container_width=True):
            st.session_state.page = 'login'
            st.rerun()
    with col_next:
        if st.button("🚀 PHÂN TÍCH & XEM BÁO CÁO DỰ ĐOÁN AI", use_container_width=True):
            savings_won = income_won - expense_won
            assets_to_income_ratio = total_assets_won / (income_won + 1e-5)
            language_integration_score = topik + (kiip * 2)

            input_dict = {col: 0 for col in feature_cols}
            input_dict.update({
                'age': age, 'married': married, 'edu': edu,
                'topik': topik, 'kiip': kiip, 'stay_years': stay_years,
                'criminal_records': criminal_records, 'tax_arrears': tax_arrears,
                'immigration_violations': immigration_violations,
                'savings_won': savings_won,
                'assets_to_income_ratio': assets_to_income_ratio,
                'language_integration_score': language_integration_score
            })

            if gender.startswith("Male"):
                input_dict['gender_Male'] = 1
            if country in ["Philippines", "USA", "Uzbekistan", "Vietnam"]:
                input_dict[f'country_{country}'] = 1
            if housing.startswith("Own_House"):
                input_dict['housing_Own_House'] = 1
            elif housing.startswith("Wolse"):
                input_dict['housing_Wolse'] = 1
            if current_visa in ["E-9", "F-2-7", "F-4"]:
                input_dict[f'current_visa_{current_visa}'] = 1

            input_df = pd.DataFrame([input_dict])[feature_cols]
            input_df[numerical_cols] = scaler.transform(input_df[numerical_cols])
            proba = model.predict_proba(input_df)[0][1] * 100

            st.session_state.result_data = {
                'proba': proba,
                'savings_won': savings_won,
                'ratio': assets_to_income_ratio,
                'lang_score': language_integration_score,
                'visa': current_visa,
                'stay_years': stay_years,
                'violations': criminal_records + tax_arrears + immigration_violations
            }
            st.session_state.page = 'result'
            st.rerun()

# ==========================================
# TRANG 3: KẾT QUẢ DỰ ĐOÁN (RESULT)
# ==========================================
elif st.session_state.page == 'result':
    res = st.session_state.result_data
    proba = res['proba']

    render_header(
        "BÁO CÁO PHÂN TÍCH XÁC SUẤT VISA F-5",
        f"Kết quả thẩm định định lượng dành cho ứng viên: <b>{st.session_state.user_name}</b>",
        step=3
    )

    if proba >= 70:
        badge_class, status_text = "header-green", "ĐỦ ĐIỀU KIỆN KHẢ QUAN (영주자격 승인 유력)"
        advice = "Hồ sơ đạt độ tương thích cao với các tiêu chuẩn thẩm định định lượng về năng lực tài chính, thời gian cư trú và mức độ hội nhập xã hội."
    elif proba >= 40:
        badge_class, status_text = "header-purple", "CẦN BỔ SUNG TIÊU CHÍ (조건 보완 후 신청 권장)"
        advice = "Hồ sơ đang ở ngưỡng trung bình. Khuyến nghị nâng cao chứng chỉ TOPIK/KIIP hoặc gia tăng tích lũy tài sản ròng trước khi nộp hồ sơ chính thức."
    else:
        badge_class, status_text = "header-pink", "CHƯA ĐẠT NGƯỠNG AN TOÀN (승인 가능성 낮음)"
        advice = "Tỷ lệ chấp thuận dự kiến thấp. Cần rà soát lại lịch sử tuân thủ pháp luật/thuế, đồng thời cải thiện mức thu nhập và thâm niên cư trú."

    _, col_res, _ = st.columns([0.8, 2, 0.8])
    with col_res:
        st.markdown(html_templates['RESULT_MAIN_CARD'].format(
            badge_class=badge_class,
            status_text=status_text,
            proba=proba,
            advice=advice
        ), unsafe_allow_html=True)

        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(html_templates['METRIC_CARD'].format(
                header_class="header-cyan",
                title="TÍCH LŨY RÒNG / NĂM",
                value=f"{res['savings_won']:,.0f} KRW",
                subtext=f"Tỷ lệ Tài sản / Thu nhập: <b>{res['ratio']:.2f}</b>"
            ), unsafe_allow_html=True)

        with m2:
            st.markdown(html_templates['METRIC_CARD'].format(
                header_class="header-green",
                title="CHỈ SỐ HỘI NHẬP NGÔN NGỮ",
                value=f"{res['lang_score']} Điểm",
                subtext="Quy chuẩn: TOPIK + (KIIP × 2)"
            ), unsafe_allow_html=True)

        with m3:
            st.markdown(html_templates['METRIC_CARD'].format(
                header_class="header-purple",
                title="THÂM NIÊN & TƯ CÁCH LƯU TRÚ",
                value=f"{res['stay_years']} Năm ({res['visa']})",
                subtext=f"Tổng số hồ sơ vi phạm: <b>{res['violations']}</b>"
            ), unsafe_allow_html=True)

        st.write("")
        c_btn1, c_btn2 = st.columns(2)
        with c_btn1:
            if st.button("🔄 ĐIỀU CHỈNH THÔNG TIN HỒ SƠ", use_container_width=True):
                st.session_state.page = 'form'
                st.rerun()
        with c_btn2:
            if st.button("🚪 KẾT THÚC & ĐĂNG XUẤT", use_container_width=True):
                st.session_state.page = 'login'
                st.session_state.user_name = ''
                st.rerun()