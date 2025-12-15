import streamlit as st
import torch
import torch.nn as nn
import torchaudio.transforms as transforms
import io
import torch.nn.functional as F
import soundfile as sf
import torchaudio


class AudioCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 16 * 32, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


device = 'cuda' if torch.cuda.is_available() else 'cpu'


@st.cache_resource
def load_model():
    labels = torch.load('labels.pth', map_location=device)
    ind_and_class = {ind: lab for ind, lab in enumerate(labels)}

    model = AudioCNN(len(labels))
    model.load_state_dict(torch.load('model_audio.pth', map_location=device))
    model.to(device)
    model.eval()

    return model, ind_and_class


model, ind_and_class = load_model()

transform_data = torchaudio.transforms.MelSpectrogram(
    sample_rate=16000,
    n_mels=64,
    n_fft=1024,
    hop_length=512
)

max_len = 128


def process_audio(waveform, sample_rate):
    if sample_rate != 16000:
        resampler = transforms.Resample(orig_freq=sample_rate, new_freq=16000)
        waveform = resampler(waveform)

    spec = transform_data(waveform)

    if spec.shape[2] > max_len:
        spec = spec[:, :, :max_len]
    elif spec.shape[2] < max_len:
        pad_len = max_len - spec.shape[2]
        spec = F.pad(spec, (0, pad_len))

    return spec


def predict_audio(audio_bytes):
    try:
        audio_data, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype='float32')
        waveform = torch.tensor(audio_data).unsqueeze(0)

        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        spec = process_audio(waveform, sample_rate).unsqueeze(0).to(device)

        with torch.no_grad():
            prediction = model(spec)
            pred_index = torch.argmax(prediction, dim=1).item()
            pred_class = ind_and_class[pred_index]

        return pred_class

    except Exception as e:
        raise Exception(f"Error: {str(e)}")


st.title("Запиши свой голос или загрузи файл")

st.write("Нажми, чтобы записать голос:")

audio_bytes = st.audio_input("")

st.write("Или выбери .wav файл")

uploaded_file = st.file_uploader("", type=['wav'])

if audio_bytes:
    st.audio(audio_bytes, format='audio/wav')
    if st.button("Распознать аудиофайл", key="record_button"):
        result = predict_audio(audio_bytes)
        st.write(f"**Распознанная цифра: {result}**")

if uploaded_file is not None:
    audio_bytes = uploaded_file.read()
    st.audio(audio_bytes, format='audio/wav')
    if st.button("Распознать аудиофайл", key="upload_button"):
        result = predict_audio(audio_bytes)
        st.write(f"**Распознанная цифра: {result}**")