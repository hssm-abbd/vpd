# %%
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# %%
# audio_path = "/home/user/audio/example.wav"
audio_path = r"H:\Voice Pathlogy Detection\Dataset\Saarbrucken_converted\healthy\1\sentences\1-phrase.wav"

# %%
y, sr = librosa.load(audio_path, sr=None)

# %%
plt.figure(figsize=(12, 4))
librosa.display.waveshow(y, sr=sr)
plt.title("Waveform")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.tight_layout()
plt.show()

# %%
mfcc = librosa.feature.mfcc(
    y=y,
    sr=sr,
    n_mfcc=13
)

plt.figure(figsize=(12, 5))
librosa.display.specshow(
    mfcc,
    x_axis="time",
    sr=sr
)
plt.colorbar()
plt.title("MFCC")
plt.xlabel("Time")
plt.ylabel("MFCC Coefficient")
plt.tight_layout()
plt.show()

# %%
mel_spectrogram = librosa.feature.melspectrogram(
    y=y,
    sr=sr,
    n_mels=128
)

# Convert power spectrogram to decibels
mel_db = librosa.power_to_db(
    mel_spectrogram,
    ref=np.max
)

plt.figure(figsize=(12, 5))
librosa.display.specshow(
    mel_db,
    x_axis="time",
    y_axis="mel",
    sr=sr
)
plt.colorbar(format="%+2.0f dB")
plt.title("Mel Spectrogram")
plt.xlabel("Time")
plt.ylabel("Mel Frequency")
plt.tight_layout()
plt.show()
