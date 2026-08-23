import pickle
from flask import Flask, render_template_string, request
import numpy as np
import pandas as pd

app = Flask(__name__)

# Tải hệ thống lưu trữ (chứa dictionary gồm model, scaler và feature_columns)
# Đảm bảo đường dẫn này trỏ đúng đến file .pkl của bạn
MODEL_PATH = r"G:\DATA\best_diabetes_pipeline.pkl"
with open(MODEL_PATH, "rb") as f:
    pipeline_model = pickle.load(f)

# Giao diện HTML được cập nhật với thiết kế 2 cột
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Dự Đoán Rủi Ro Tiểu Đường</title>
    <style>
        body { 
            font-family: 'Segoe UI', Arial, sans-serif; 
            background-color: #eef2f7; 
            display: flex; 
            justify-content: center; 
            align-items: center; 
            min-height: 100vh; 
            margin: 0; 
            padding: 20px;
        }
        /* Container chính chứa 2 cột */
        .container {
            display: flex;
            flex-wrap: wrap;
            gap: 24px;
            width: 100%;
            max-width: 950px; /* Mở rộng chiều rộng để chứa đủ 2 cột */
        }
        /* Khung hiển thị cho mỗi cột */
        .panel { 
            background: white; 
            padding: 30px; 
            border-radius: 12px; 
            box-shadow: 0 6px 16px rgba(0,0,0,0.08); 
            flex: 1; /* Cho phép 2 bên chia đều không gian */
            min-width: 320px; /* Tránh bị bóp quá nhỏ trên điện thoại */
            display: flex;
            flex-direction: column;
        }
        h2 { 
            text-align: center; 
            color: #2c3e50; 
            margin-top: 0;
            margin-bottom: 20px;
            font-size: 22px;
        }
        .grid-row {
            display: flex;
            gap: 12px;
        }
        .form-group { 
            margin-bottom: 14px; 
            flex: 1;
        }
        label { 
            display: block; 
            font-weight: 600; 
            margin-bottom: 6px; 
            color: #4a5568;
            font-size: 13px;
        }
        input, select { 
            width: 100%; 
            padding: 10px; 
            border: 1px solid #cbd5e1; 
            border-radius: 6px; 
            box-sizing: border-box; 
            font-size: 14px;
        }
        input:focus, select:focus {
            outline: none;
            border-color: #3b82f6;
            box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.2);
        }
        button { 
            width: 100%; 
            padding: 12px; 
            background: #2563eb; 
            color: white; 
            border: none; 
            border-radius: 6px; 
            font-size: 16px; 
            font-weight: bold;
            cursor: pointer; 
            margin-top: auto; /* Đẩy nút xuống dưới cùng của cột */
        }
        button:hover { 
            background: #1d4ed8; 
        }
        /* CSS cho phần kết quả */
        .result { 
            margin-top: 20px; 
            padding: 24px; 
            border-radius: 8px; 
            text-align: center; 
            font-size: 18px; 
            font-weight: bold;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            flex: 1;
        }
        .safe {
            background: #f0fdf4; 
            border: 2px solid #bbf7d0;
            color: #15803d;
        }
        .danger {
            background: #fef2f2;
            border: 2px solid #fecaca;
            color: #b91c1c;
        }
        .placeholder-text {
            color: #64748b;
            text-align: center;
            margin: auto;
            font-size: 15px;
            line-height: 1.6;
        }
    </style>
</head>
<body>
    <div class="container">
        
        <!-- Cột trái: Nhập dữ liệu -->
        <div class="panel">
            <h2>🩺 Nhập Chỉ Số Y Tế</h2>
            <form method="POST" action="/">
                <div class="grid-row">
                    <div class="form-group">
                        <label>Giới tính:</label>
                        <select name="gender">
                            <option value="Female" {% if request.form.get('gender') == 'Female' %}selected{% endif %}>Nữ (Female)</option>
                            <option value="Male" {% if request.form.get('gender') == 'Male' %}selected{% endif %}>Nam (Male)</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Tuổi:</label>
                        <input type="number" step="1" name="age" required value="{{ request.form['age'] if request.form else '45' }}">
                    </div>
                </div>

                <div class="grid-row">
                    <div class="form-group">
                        <label>Tăng huyết áp:</label>
                        <select name="hypertension">
                            <option value="0" {% if request.form.get('hypertension') == '0' %}selected{% endif %}>Không (0)</option>
                            <option value="1" {% if request.form.get('hypertension') == '1' %}selected{% endif %}>Có (1)</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Bệnh tim mạch:</label>
                        <select name="heart_disease">
                            <option value="0" {% if request.form.get('heart_disease') == '0' %}selected{% endif %}>Không (0)</option>
                            <option value="1" {% if request.form.get('heart_disease') == '1' %}selected{% endif %}>Có (1)</option>
                        </select>
                    </div>
                </div>

                <div class="form-group">
                    <label>Lịch sử hút thuốc:</label>
                    <select name="smoking_history">
                        <option value="never" {% if request.form.get('smoking_history') == 'never' %}selected{% endif %}>Chưa từng (never)</option>
                        <option value="No Info" {% if request.form.get('smoking_history') == 'No Info' %}selected{% endif %}>Không có thông tin (No Info)</option>
                        <option value="current" {% if request.form.get('smoking_history') == 'current' %}selected{% endif %}>Đang hút (current)</option>
                        <option value="former" {% if request.form.get('smoking_history') == 'former' %}selected{% endif %}>Từng hút (former)</option>
                    </select>
                </div>

                <div class="grid-row">
                    <div class="form-group">
                        <label>Chỉ số BMI:</label>
                        <input type="number" step="0.01" name="bmi" required value="{{ request.form['bmi'] if request.form else '27.32' }}">
                    </div>
                    <div class="form-group">
                        <label>Chỉ số HbA1c (%):</label>
                        <input type="number" step="0.1" name="HbA1c_level" required value="{{ request.form['HbA1c_level'] if request.form else '5.5' }}">
                    </div>
                </div>

                <div class="form-group">
                    <label>Nồng độ Glucose:</label>
                    <input type="number" step="1" name="blood_glucose_level" required value="{{ request.form['blood_glucose_level'] if request.form else '140' }}">
                </div>

                <button type="submit">Kiểm Tra Nguy Cơ</button>
            </form>
        </div>

        <!-- Cột phải: Hiển thị kết quả -->
        <div class="panel">
            <h2>📊 Kết Quả Dự Đoán</h2>
            
            {% if prediction %}
                <div class="result {% if is_positive %}danger{% else %}safe{% endif %}">
                    <span style="font-size: 32px; margin-bottom: 12px; display: block;">
                        {% if is_positive %}⚠️{% else %}✅{% endif %}
                    </span>
                    {{ prediction }}<br>
                    <span style="font-size: 15px; font-weight: normal; margin-top: 15px; display: block; color: #475569;">
                        Xác suất rủi ro mắc bệnh: <strong style="color: black;">{{ proba }}%</strong>
                    </span>
                </div>
            {% else %}
                <div class="placeholder-text">
                    <p>Vui lòng nhập các chỉ số y tế ở cột bên trái và nhấn nút <strong>"Kiểm Tra Nguy Cơ"</strong> để hệ thống trí tuệ nhân tạo bắt đầu phân tích.</p>
                </div>
            {% endif %}
            
        </div>

    </div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    is_positive = False
    proba = 0.0

    if request.method == "POST":
        try:
            # Lấy dữ liệu từ form giao diện
            gender = request.form["gender"]
            age = float(request.form["age"])
            hypertension = int(request.form["hypertension"])
            heart_disease = int(request.form["heart_disease"])
            raw_smoking = request.form["smoking_history"]
            bmi = float(request.form["bmi"])
            hba1c = float(request.form["HbA1c_level"])
            glucose = float(request.form["blood_glucose_level"])

            # Ánh xạ lịch sử hút thuốc
            smoking_mapping = {
                "never": "never",
                "No Info": "No Info",
                "current": "current",
                "former": "past_smoker",
                "ever": "past_smoker",
                "not current": "past_smoker",
            }
            smoking_history = smoking_mapping.get(raw_smoking, "never")

            # Tạo DataFrame đầu vào
            feature_cols = [
                "gender", "age", "hypertension", "heart_disease",
                "smoking_history", "bmi", "HbA1c_level", "blood_glucose_level"
            ]
            input_df = pd.DataFrame(
                [[gender, age, hypertension, heart_disease, smoking_history, bmi, hba1c, glucose]],
                columns=feature_cols,
            )

            # Chuyển đổi One-Hot Encoding (pd.get_dummies) và đồng bộ cột đặc trưng
            input_encoded = pd.get_dummies(input_df)
            for col in pipeline_model["feature_columns"]:
                if col not in input_encoded.columns:
                    input_encoded[col] = 0
            input_encoded = input_encoded[pipeline_model["feature_columns"]]

            # Chuẩn hóa dữ liệu bằng Scaler đã lưu
            input_scaled = pipeline_model["scaler"].transform(input_encoded)

            # Dự đoán kết quả thông qua mô hình bên trong dictionary
            model = pipeline_model["model"]
            pred_val = int(model.predict(input_scaled)[0])
            proba = round(float(model.predict_proba(input_scaled)[0][1]) * 100, 2)

            if pred_val == 1:
                is_positive = True
                prediction = "CẢNH BÁO: Rủi ro cao mắc bệnh tiểu đường!"
            else:
                is_positive = False
                prediction = "BÌNH THƯỜNG: Không có dấu hiệu tiểu đường."

        except Exception as e:
            is_positive = True
            prediction = f"Lỗi xử lý: {str(e)}"

    return render_template_string(
        HTML_TEMPLATE,
        prediction=prediction,
        is_positive=is_positive,
        proba=proba,
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)