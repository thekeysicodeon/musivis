import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Audio parameters
SAMPLE_RATE = 44100
CHUNK_SIZE = 1024

# Create figure
fig, ax = plt.subplots()
x = np.arange(CHUNK_SIZE)
line, = ax.plot(x, np.zeros(CHUNK_SIZE))

ax.set_ylim(-1, 1)
ax.set_xlim(0, CHUNK_SIZE)
ax.set_title("Real-Time Audio Waveform")
ax.set_xlabel("Samples")
ax.set_ylabel("Amplitude")

# Audio buffer
audio_data = np.zeros(CHUNK_SIZE)

def audio_callback(indata, frames, time, status):
    global audio_data
    audio_data = indata[:, 0]

# Animation update
def update(frame):
    line.set_ydata(audio_data)
    return line,

# Start audio stream
stream = sd.InputStream(
    channels=1,
    samplerate=SAMPLE_RATE,
    blocksize=CHUNK_SIZE,
    callback=audio_callback
)

with stream:
    ani = FuncAnimation(fig, update, interval=30)
    plt.show()
