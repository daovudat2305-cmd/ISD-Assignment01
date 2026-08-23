import pickle
import os
from flask import Flask, render_template_string, request
import numpy as np
import pandas as pd

app = Flask(__name__)

# =========================================================
# BƯỚC 1: TẢI HỆ THỐNG MÔ HÌNH VÀ KHỞI TẠO BIẾN
# =========================================================
MODEL_PATH = r"G:\DATA\best_housing_pipeline.pkl"
CSV_PATH = r"G:\DATA\housing_dataset.csv"

# 1.1 Tải mô hình
with open(MODEL_PATH, "rb") as f:
    app_system = pickle.load(f)

app_model = app_system["model"]
app_scaler = app_system["scaler"]
app_features = app_system["feature_columns"] 

# 1.2 Danh sách 63 tỉnh/thành phố chuẩn (GẮN CỨNG)
PROVINCES_VN = [
    "An Giang", "Bà Rịa - Vũng Tàu", "Bắc Giang", "Bắc Kạn", "Bạc Liêu", "Bắc Ninh", "Bến Tre", 
    "Bình Định", "Bình Dương", "Bình Phước", "Bình Thuận", "Cà Mau", "Cần Thơ", "Cao Bằng", 
    "Đà Nẵng", "Đắk Lắk", "Đắk Nông", "Điện Biên", "Đồng Nai", "Đồng Tháp", "Gia Lai", "Hà Giang", 
    "Hà Nam", "Hà Nội", "Hà Tĩnh", "Hải Dương", "Hải Phòng", "Hậu Giang", "Hòa Bình", "Hưng Yên", 
    "Khánh Hòa", "Kiên Giang", "Kon Tum", "Lai Châu", "Lâm Đồng", "Lạng Sơn", "Lào Cai", "Long An", 
    "Nam Định", "Nghệ An", "Ninh Bình", "Ninh Thuận", "Phú Thọ", "Phú Yên", "Quảng Bình", "Quảng Nam", 
    "Quảng Ngãi", "Quảng Ninh", "Quảng Trị", "Sóc Trăng", "Sơn La", "Tây Ninh", "Thái Bình", 
    "Thái Nguyên", "Thanh Hóa", "Thừa Thiên Huế", "Tiền Giang", "Hồ Chí Minh", "Trà Vinh", 
    "Tuyên Quang", "Vĩnh Long", "Vĩnh Phúc", "Yên Bái"
]

# 1.3 Hàm trích xuất và làm sạch tỉnh thành chuẩn
def extract_standard_province(address):
    if pd.isnull(address): 
        return np.nan
    address_lower = str(address).lower()
    
    if 'hcm' in address_lower or 'hồ chí minh' in address_lower or 'tphcm' in address_lower:
        return 'Hồ Chí Minh'
    if 'hn' in address_lower or 'hà nội' in address_lower:
        return 'Hà Nội'
        
    for province in PROVINCES_VN:
        if province.lower() in address_lower:
            return province
            
    return np.nan

# 1.4 Tải dữ liệu để làm Hệ thống Gợi ý (Recommendation)
df_raw = pd.DataFrame()
try:
    if os.path.exists(CSV_PATH):
        df_raw = pd.read_csv(CSV_PATH)
        if 'Address' in df_raw.columns:
            # Làm sạch dữ liệu CSV bằng cách khớp với danh sách chuẩn
            df_raw['Province'] = df_raw['Address'].apply(extract_standard_province)
except Exception as e:
    print(f"Lỗi đọc CSV: {e}")

# =========================================================
# BƯỚC 2: LOGIC TÌM NHÀ PHÙ HỢP (RECOMMENDATION SYSTEM)
# Cập nhật: Bổ sung tham số Budget (tùy chọn)
# =========================================================
def get_recommended_houses(province, target_area, predicted_price, budget, top_n=3):
    if df_raw.empty: return []
    
    # 1. Lọc nhà cùng tỉnh/thành chuẩn
    df_filtered = df_raw[df_raw['Province'] == province].copy()
    if df_filtered.empty:
        df_filtered = df_raw.copy() 
        
    # 2. Lọc diện tích +- 20% so với yêu cầu
    df_filtered = df_filtered[(df_filtered['Area'] >= target_area * 0.8) & (df_filtered['Area'] <= target_area * 1.2)]
    
    # 3. LỌC THEO NGÂN SÁCH (Tài chính hiện có)
    # Chỉ lọc nếu người dùng có nhập ngân sách (budget khác None)
    if budget is not None:
        df_filtered = df_filtered[df_filtered['Price'] <= budget * 1.05]

    if df_filtered.empty:
        return []
        
    # 4. Sắp xếp theo độ lệch so với giá trị thực (AI dự đoán) để tìm nhà có giá tốt/sát thực tế nhất
    df_filtered['Price_Diff'] = abs(df_filtered['Price'] - predicted_price)
    recs = df_filtered.sort_values(by='Price_Diff').head(top_n)
    
    results = []
    for _, row in recs.iterrows():
        results.append({
            'Address': row.get('Address', 'Đang cập nhật'),
            'Area': row.get('Area', 0),
            'Price': row.get('Price', 0),
            'Bedrooms': row.get('Bedrooms', 0) if pd.notnull(row.get('Bedrooms')) else "N/A",
            'Bathrooms': row.get('Bathrooms', 0) if pd.notnull(row.get('Bathrooms')) else "N/A"
        })
    return results

# =========================================================
# BƯỚC 3: GIAO DIỆN HTML (CHIA 2 CỘT)
# Cập nhật: Thêm ô nhập Ngân sách (không bắt buộc)
# =========================================================
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Định Giá Bất Động Sản & Gợi Ý</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root { --primary: #4338ca; --primary-hover: #3730a3; --bg-gradient: linear-gradient(135deg, #e0e7ff 0%, #ede9fe 100%); --text-dark: #1e293b; --text-muted: #64748b; --border-color: #cbd5e1; }
        body { font-family: 'Inter', sans-serif; background: var(--bg-gradient); display: flex; justify-content: center; align-items: center; min-height: 100vh; margin: 0; padding: 20px; color: var(--text-dark); }
        .card-container { background: rgba(255, 255, 255, 0.95); backdrop-filter: blur(10px); border-radius: 24px; box-shadow: 0 20px 40px rgba(0,0,0,0.08); width: 100%; max-width: 950px; display: flex; flex-direction: row; overflow: hidden; }
        .left-panel { flex: 1; padding: 40px; border-right: 1px solid var(--border-color); }
        .right-panel { flex: 1; padding: 40px; background-color: #f8fafc; display: flex; flex-direction: column; }
        @media (max-width: 768px) { .card-container { flex-direction: column; } .left-panel { border-right: none; border-bottom: 1px solid var(--border-color); } }
        h2 { color: var(--primary); margin-top: 0; margin-bottom: 8px; font-weight: 700; font-size: 24px; }
        h3 { color: var(--text-dark); font-size: 18px; margin-top: 0; margin-bottom: 15px; }
        p.subtitle { color: var(--text-muted); margin-top: 0; margin-bottom: 25px; font-size: 14px; }
        .grid-row { display: flex; gap: 16px; }
        .form-group { margin-bottom: 18px; flex: 1; }
        label { display: block; font-weight: 600; margin-bottom: 8px; color: var(--text-dark); font-size: 13px; }
        input, select { width: 100%; padding: 10px 14px; border: 1.5px solid var(--border-color); border-radius: 8px; box-sizing: border-box; font-size: 14px; background-color: white; transition: all 0.3s ease; }
        input:focus, select:focus { outline: none; border-color: var(--primary); box-shadow: 0 0 0 3px rgba(67, 56, 202, 0.15); }
        button { width: 100%; padding: 14px; background: var(--primary); color: white; border: none; border-radius: 8px; font-size: 16px; font-weight: 600; cursor: pointer; margin-top: 10px; transition: all 0.3s ease; }
        button:hover { background: var(--primary-hover); transform: translateY(-2px); box-shadow: 0 6px 12px rgba(67, 56, 202, 0.3); }
        .result-box { padding: 20px; background: #e0e7ff; border: 2px solid #a5b4fc; border-radius: 12px; text-align: center; margin-bottom: 25px; animation: fadeIn 0.5s ease; }
        .result-box .price { font-size: 24px; color: var(--primary); font-weight: 800; margin-top: 10px; }
        .error { background: #fef2f2; border-color: #fca5a5; color: #991b1b; }
        .recommendation-list { display: flex; flex-direction: column; gap: 12px; overflow-y: auto; max-height: 400px; padding-right: 5px;}
        .rec-item { background: white; border: 1px solid var(--border-color); padding: 15px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.02); transition: transform 0.2s ease; }
        .rec-item:hover { transform: translateY(-2px); border-color: #a5b4fc; }
        .rec-price { font-weight: 700; color: #166534; font-size: 16px; margin-bottom: 5px; }
        .rec-info { font-size: 13px; color: var(--text-muted); margin-bottom: 6px; }
        .rec-address { font-size: 12px; color: var(--text-dark); line-height: 1.4; }
        .empty-msg { text-align: center; color: var(--text-muted); font-size: 14px; font-style: italic; margin-top: 20px;}
        @keyframes fadeIn { from { opacity: 0; transform: translateY(-10px); } to { opacity: 1; transform: translateY(0); } }
    </style>
</head>
<body>
    <div class="card-container">
        <!-- CỘT TRÁI: NHẬP LIỆU -->
        <div class="left-panel">
            <h2>Định Giá Bất Động Sản</h2>
            <p class="subtitle">Nhập thông tin để dự đoán giá nhà bằng AI</p>
            <form method="POST" action="/">
                <div class="grid-row">
                    <div class="form-group">
                        <label>Khu vực (Tỉnh / Thành phố):</label>
                        <select name="Province" required>
                            <option value="" disabled {% if not request.form or not request.form.get('Province') %}selected{% endif %}>-- Khu vực --</option>
                            {% for prov in provinces %}
                                <option value="{{ prov }}" {% if request.form and request.form.get('Province') == prov %}selected{% endif %}>{{ prov }}</option>
                            {% endfor %}
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Ngân sách (Tỷ VNĐ):</label>
                        <input type="number" step="0.1" name="Budget" placeholder="VD: 3.5" value="{{ request.form['Budget'] if request.form else '' }}">
                    </div>
                </div>
                <div class="grid-row">
                    <div class="form-group"><label>Diện tích (m²):</label><input type="number" step="0.1" name="Area" placeholder="VD: 50.5" required value="{{ request.form['Area'] if request.form else '' }}"></div>
                    <div class="form-group"><label>Số tầng:</label><input type="number" name="Floors" min="1" placeholder="VD: 3" required value="{{ request.form['Floors'] if request.form else '' }}"></div>
                </div>
                <div class="grid-row">
                    <div class="form-group"><label>Mặt tiền (m):</label><input type="number" step="0.1" name="Frontage" placeholder="VD: 4.5" required value="{{ request.form['Frontage'] if request.form else '' }}"></div>
                    <div class="form-group"><label>Đường vào (m):</label><input type="number" step="0.1" name="AccessRoad" placeholder="VD: 5.0" required value="{{ request.form['AccessRoad'] if request.form else '' }}"></div>
                </div>
                <div class="grid-row">
                    <div class="form-group"><label>Số phòng ngủ:</label><input type="number" name="Bedrooms" min="0" placeholder="VD: 2" required value="{{ request.form['Bedrooms'] if request.form else '' }}"></div>
                    <div class="form-group"><label>Số phòng tắm:</label><input type="number" name="Bathrooms" min="0" placeholder="VD: 2" required value="{{ request.form['Bathrooms'] if request.form else '' }}"></div>
                </div>
                <button type="submit">Dự Đoán Giá & Tìm Nhà</button>
            </form>
        </div>

        <!-- CỘT PHẢI: KẾT QUẢ VÀ GỢI Ý -->
        <div class="right-panel">
            {% if prediction %}
                <div class="result-box {% if is_error %}error{% endif %}">
                    <div>Kết quả định giá bằng AI:</div>
                    <div class="price">{{ prediction }}</div>
                </div>
                {% if not is_error %}
                    <h3>🏠 Gợi ý nhà phù hợp</h3>
                    <div class="recommendation-list">
                        {% if recommendations %}
                            {% for house in recommendations %}
                            <div class="rec-item">
                                <div class="rec-price">{{ "{:,.2f}".format(house.Price) }} Tỷ VNĐ</div>
                                <div class="rec-info">📏 {{ house.Area }} m² | 🛏️ {{ house.Bedrooms }} PN | 🛁 {{ house.Bathrooms }} WC</div>
                                <div class="rec-address">📍 {{ house.Address }}</div>
                            </div>
                            {% endfor %}
                        {% else %}
                            <div class="empty-msg">Chưa tìm thấy bất động sản tương tự phù hợp.</div>
                        {% endif %}
                    </div>
                {% endif %}
            {% else %}
                <div style="display: flex; flex-direction: column; justify-content: center; align-items: center; height: 100%; color: var(--text-muted); opacity: 0.5;">
                    <svg width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"></path><polyline points="9 22 9 12 15 12 15 22"></polyline></svg>
                    <p style="margin-top: 15px;">Kết quả dự đoán và danh sách nhà gợi ý sẽ hiển thị tại đây.</p>
                </div>
            {% endif %}
        </div>
    </div>
</body>
</html>
"""

# =========================================================
# BƯỚC 4: XỬ LÝ LOGIC FLASK (BACKEND ROUTE)
# =========================================================
@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    is_error = False
    recommendations = []

    if request.method == "POST":
        try:
            # Lấy thông tin đầu vào
            province = request.form["Province"].strip()
            area = float(request.form["Area"])
            frontage = float(request.form["Frontage"])
            access_road = float(request.form["AccessRoad"])
            floors = float(request.form["Floors"])
            bedrooms = float(request.form["Bedrooms"])
            bathrooms = float(request.form["Bathrooms"])

            # Xử lý trường ngân sách không bắt buộc
            budget_input = request.form.get("Budget", "").strip()
            budget = float(budget_input) if budget_input else None 

            # Đảm bảo Budget KHÔNG ĐƯỢC CHÈN vào model dự đoán
            feature_cols = ["Province", "Area", "Frontage", "Access Road", "Floors", "Bedrooms", "Bathrooms"]
            input_df = pd.DataFrame([[province, area, frontage, access_road, floors, bedrooms, bathrooms]], columns=feature_cols)

            # Xử lý One-Hot Encoding và chuẩn hóa như quá trình huấn luyện
            input_encoded = pd.get_dummies(input_df)
            input_aligned = input_encoded.reindex(columns=app_features, fill_value=0)
            input_scaled = app_scaler.transform(input_aligned)
            
            # Mô hình ML dự đoán
            pred_val = app_model.predict(input_scaled)[0]
            prediction = f"{pred_val:,.2f} Tỷ VNĐ"

            # Tìm kiếm nhà (có hoặc không theo ngân sách tùy thuộc vào việc budget có được nhập hay không)
            recommendations = get_recommended_houses(province, area, pred_val, budget)

        except Exception as e:
            is_error = True
            prediction = f"Lỗi: {str(e)}"

    return render_template_string(
        HTML_TEMPLATE, 
        prediction=prediction, 
        is_error=is_error,
        provinces=PROVINCES_VN,
        recommendations=recommendations
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)