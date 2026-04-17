import streamlit as st
import joblib
import pickle
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt

# 设置页面
st.set_page_config(page_title="心脏移植患者AKI 风险预测系统", layout="wide")

st.title("🏥 心脏移植患者急性肾损伤 (AKI) 预测系统")

@st.cache_resource
def load_resources():
    # 替换为你实际的模型文件名，根据你的训练代码，应该是 lightgbm.pkl
    model_path = "lightgbm.pkl" 
    
    try:
        # 【修改点 1】直接使用 joblib.load 读取，不需要 with open()
        model = joblib.load(model_path)
        explainer = shap.TreeExplainer(model)
        return model, explainer
    except Exception as e:
        st.error(f"模型加载失败，请检查文件是否损坏: {e}")
        st.stop()

model, explainer = load_resources()

# 使用标签页区分“单人预测”和“批量评估”
tab1, tab2 = st.tabs(["👤 单个患者预测", "📂 批量数据评估"])

# --- 2. 标签页 1：单个患者预测 ---
with tab1:
    st.write("请输入患者临床指标以评估 AKI 风险。")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        anchor_age = st.number_input("年龄", min_value=0, max_value=120, value=60)
        diabetes = st.selectbox("糖尿病", options=[0, 1], format_func=lambda x: "是" if x==1 else "否")
        hypertension = st.selectbox("高血压", options=[0, 1], format_func=lambda x: "是" if x==1 else "否")
        ckd = st.selectbox("慢性肾病", options=[0, 1], format_func=lambda x: "是" if x==1 else "否")
    with col2:
        urine_out_24h = st.number_input("24h尿量", value=1500.0)
        vent_mins = st.number_input("通气时长", value=0.0)
        pre_wbc = st.number_input("白细胞计数", value=7.0)
        pre_rbc = st.number_input("红细胞计数", value=4.0)
    with col3:
        pre_hb = st.number_input("血红蛋白", value=120.0)
        pre_hct = st.number_input("红细胞压积", value=40.0)
        pre_rdw = st.number_input("红细胞分布宽度", value=13.0)
        pre_lymphocyte = st.number_input("淋巴细胞", value=1.5)
        pre_plt = st.number_input("血小板计数", value=200.0)
    if st.button("开始单人评估", type="primary"):
        input_df = pd.DataFrame([{
            'anchor_age': anchor_age, 'diabetes': diabetes, 'hypertension': hypertension, 'ckd': ckd,
            'urine_out_24h': urine_out_24h, 'vent_mins': vent_mins, 'pre_wbc': pre_wbc, 'pre_rbc': pre_rbc,
            'pre_hb': pre_hb, 'pre_hct': pre_hct, 'pre_rdw': pre_rdw, 'pre_lymphocyte': pre_lymphocyte,'pre_plt': pre_plt
        }])

        # 预测
        prob = model.predict_proba(input_df)[0][1]
        label = model.predict(input_df)[0]

        # 结果展示
        st.divider()
        c1, c2 = st.columns([1, 2])
        with c1:
            st.subheader("预测结论")
            if label == 1:
                st.error(f"⚠️ 高风险 (概率: {prob:.2%})")
            else:
                st.success(f"✅ 低风险 (概率: {prob:.2%})")
        
        with c2:
            st.subheader("🔍 医生辅助决策建议 (SHAP 贡献图)")
            # 计算 SHAP 值
            shap_values = explainer(input_df)
            
            # 绘制条形图
            fig, ax = plt.subplots(figsize=(8, 4))
            # 这里的 [0] 表示取第一个样本（当前输入的病人）
            shap.plots.bar(shap_values[0], max_display=10, show=False)
            plt.tight_layout()
            st.pyplot(fig)
            st.caption("注：右侧红色表示该指标推高了风险，左侧蓝色表示降低了风险。")

# --- 3. 标签页 2：批量数据评估 ---
with tab2:
    st.header("批量处理患者数据")
    st.info("请上传包含上述 12 个指标的 CSV 文件。列名需与输入框标签一致。")
    
    uploaded_file = st.file_uploader("选择 CSV 文件", type="csv")
    
    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
        
        # 简单检查列是否匹配
        expected_cols = ['anchor_age', 'diabetes', 'hypertension', 'ckd', 'urine_out_24h', 
                         'vent_mins', 'pre_wbc', 'pre_rbc', 'pre_hb', 'pre_hct', 'pre_rdw', 'pre_lymphocyte','pre_plt']
        
        if all(col in data.columns for col in expected_cols):
            st.write("数据预览：", data.head())
            
            if st.button("执行批量预测"):
                # 提取特征进行预测
                features = data[expected_cols]
                preds = model.predict(features)
                probs = model.predict_proba(features)[:, 1]
                
                # 将结果合并回原表
                data['AKI_Risk_Label'] = preds
                data['AKI_Risk_Probability'] = probs
                
                st.success("预测完成！")
                st.dataframe(data.style.background_gradient(subset=['AKI_Risk_Probability'], cmap='Reds'))
                
                # 下载按钮
                csv = data.to_csv(index=False).encode('utf-8')
                st.download_button("下载结果报表", data=csv, file_name="AKI_Results.csv", mime="text/csv")
        else:
            st.error("上传的 CSV 文件列名与模型要求不匹配，请检查。")
