import streamlit as st
import librosa
import numpy as np
from tensorflow.keras.models import load_model

# Load only the DNN model (MFCC + DNN)
dnn_model = load_model("model/gender_voice_model.h5")

# Utility function for MFCC feature extraction
def extract_mfcc(audio_path):
    y, sr = librosa.load(audio_path, sr=None)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfccs = np.mean(mfccs.T, axis=0)
    return mfccs.reshape(1, -1)

# Prediction function
def predict_gender(audio_path):
    features = extract_mfcc(audio_path)
    prediction = dnn_model.predict(features)
    
    pred_class = np.argmax(prediction, axis=1)[0]
    gender = "Female" if pred_class == 0 else "Male"
    confidence = prediction[0][pred_class] * 100
    return gender, confidence

# Streamlit UI
st.subheader("🎙️ Real-Time Voice Gender Recognition (MFCC + DNN)")
st.write("Upload a `.wav` file to detect the speaker's gender.")

uploaded_file = st.file_uploader("Upload WAV File", type=["wav"])

if uploaded_file is not None:
    st.audio(uploaded_file, format='audio/wav')
    
    with open("temp.wav", "wb") as f:
        f.write(uploaded_file.read())

    if st.button("Detect Gender"):
        gender, confidence = predict_gender("temp.wav")
        st.success(f"Predicted Gender: **{gender}** ({confidence:.2f}% confidence)")
