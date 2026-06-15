# Real-Time Fourier Synthesizer & Audio Filter

An interactive Python application with a graphical user interface (PyQt6) that filters audio files (`.wav`) in real time using the Fourier Transform (FFT or discrete matrix multiplication). The tool allows you to analyze audio segments, isolate the most dominant frequencies (*Top-X*), and visualize the reconstructed waveforms.

---

## Features

* **Native WAV Header Parsing:** Automatically extracts channels, sample rate, and bit depth directly from the RIFF/WAVE header.
* **Dual Fourier Modes:** Supports both the Fast Fourier Transform (`numpy.fft`) and the classic Discrete Fourier Transform via matrix multiplication for educational or comparison purposes.
* **Frequency Filtering:** Extracts the `X` most powerful frequency components of an audio block and discards the rest.
* **Dual Visualization (PyQtGraph):**
    * *Complete File View:* Displays the reconstructed waveform of the entire selected time segment.
    * *Current Block View (Zoom):* Allows you to scroll precisely through individual audio blocks (includes a red position indicator highlighted in the full view).
* **Multithreading:** Computation and audio playback run in separate `QThread` workers to keep the GUI responsive and prevent freezing.

---

## File Structure

* `fourier.py`: Contains the core digital signal processing (DSP) logic. Handles audio file reading, Fourier Transform computations (`AudioFrequencyFilter`), filtering, and playback controls.
* `main.py`: The main application script. Builds the PyQt6 interface, handles sliders, manages threads (`AnalysisWorker`, `PlaybackWorker`), and updates the real-time plots.

---

## Requirements & Installation

Make sure you have Python installed. You can install the required dependencies via your terminal:

```bash
pip install PyQt6 pyqtgraph numpy sounddevice