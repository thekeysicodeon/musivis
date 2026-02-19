import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from collections import deque

# Audio parameters
SAMPLE_RATE = 44100
CHUNK_SIZE = 1024
# FFT frequencies
freqs = np.fft.rfftfreq(CHUNK_SIZE, 1 / SAMPLE_RATE)
# Beat detection parameters for plotting it
LOW_FREQ_LIMIT = 200
ENERGY_HISTORY = 43
BEAT_THRESHOLD = 1.5

energy_buffer = deque(maxlen=ENERGY_HISTORY)

# Plot setup
fig, ax = plt.subplots()
bars = ax.bar(freqs, np.zeros(len(freqs)), width=20)

ax.set_xlim(0, 5000)
ax.set_ylim(0, 60)
ax.set_title("Real-Time Spectrum with Beat Detection")
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Magnitude")

audio_data = np.zeros(CHUNK_SIZE)
pulse_intensity = 0

def audio_callback(indata, frames, time, status):
    global audio_data
    audio_data = indata[:, 0]

def detect_beat(magnitude):
    global pulse_intensity

    low_freq_energy = np.sum(
        magnitude[freqs < LOW_FREQ_LIMIT] ** 2
    )

    energy_buffer.append(low_freq_energy)

    if len(energy_buffer) == ENERGY_HISTORY:
        avg_energy = np.mean(energy_buffer)

        if low_freq_energy > BEAT_THRESHOLD * avg_energy:
            pulse_intensity = 30

def update(frame):
    global pulse_intensity

    windowed = audio_data * np.hanning(len(audio_data))
    fft_result = np.fft.rfft(windowed)
    magnitude = np.abs(fft_result)

    detect_beat(magnitude)

    for bar, h in zip(bars, magnitude):
        bar.set_height(h)

    if pulse_intensity > 0:
        ax.set_facecolor((1, 0.6, 0.6))
        pulse_intensity -= 2
    else:
        ax.set_facecolor("black")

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
