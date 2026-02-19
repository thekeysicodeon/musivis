import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Audio parameters
SAMPLE_RATE = 44100
CHUNK_SIZE = 1024

# Frequency bins
freqs = np.fft.rfftfreq(CHUNK_SIZE, 1 / SAMPLE_RATE)

# Plot setup
fig, ax = plt.subplots()
bars = ax.bar(freqs, np.zeros(len(freqs)), width=20)

ax.set_xlim(0, 5000)  # Focus on audible lower range
ax.set_ylim(0, 50)
ax.set_title("Real-Time Frequency Spectrum")
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Magnitude")

audio_data = np.zeros(CHUNK_SIZE)

def audio_callback(indata, frames, time, status):
    global audio_data
    audio_data = indata[:, 0]

def update(frame):
    # Apply window to reduce spectral leakage
    windowed = audio_data * np.hanning(len(audio_data))

    # FFT
    fft_result = np.fft.rfft(windowed)
    magnitude = np.abs(fft_result)

    for bar, h in zip(bars, magnitude):
        bar.set_height(h)

    return bars

stream = sd.InputStream(
    channels=1,
    samplerate=SAMPLE_RATE,
    blocksize=CHUNK_SIZE,
    callback=audio_callback
)

with stream:
    ani = FuncAnimation(fig, update, interval=30)
    plt.show()
