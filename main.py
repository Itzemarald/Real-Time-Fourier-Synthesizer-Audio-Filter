import sys
import numpy as np
from PyQt6.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QGroupBox, QLabel, QPushButton, QSpinBox, QSlider, QFileDialog, QHBoxLayout, QGridLayout, QCheckBox
from PyQt6.QtCore import QThread, pyqtSignal, Qt
import pyqtgraph as pg
from fourier import AudioFrequencyFilter 

class AnalysisWorker(QThread):
    update_status = pyqtSignal(str, str)
    finished_task = pyqtSignal()

    def __init__(self, audio_filter, start_time, duration, use_fft):
        super().__init__()
        self.audio_filter = audio_filter
        self.start_time = start_time
        self.duration = duration
        self.use_fft = use_fft
    def run(self):
        try:
            self.update_status.emit("Calculating FFT...", "blue")
            self.audio_filter.analyze(start_time_sec=self.start_time, duration_sec=self.duration, use_fft=self.use_fft)
            self.update_status.emit("Analysis finished!", "green")
        except Exception as e:
            self.update_status.emit(f"Error: {str(e)}", "red")
        finally:
            self.finished_task.emit()


class PlaybackWorker(QThread):
    update_status = pyqtSignal(str, str)
    finished_task = pyqtSignal()

    def __init__(self, audio_filter, top_x):
        super().__init__()
        self.audio_filter = audio_filter
        self.top_x = top_x

    def run(self):
        try:
            self.update_status.emit("Reconstructing audio", "blue")
            filtered_audio = self.audio_filter.filter_and_reconstruct(top_x_frequencies=self.top_x)
            self.update_status.emit("Playing audio...", "green")
            self.audio_filter.play(filtered_audio)
            self.update_status.emit("Ready.", "gray")
        except Exception as e:
            self.update_status.emit(f"Error: {str(e)}", "red")
        finally:
            self.finished_task.emit()

class AudioFilterGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Real-Time Fourier Synthesizer")
        self.resize(750, 750)
        
        self.audio_filter = None
        self.file_path = None

        self.block_sizes = [256, 512, 1024, 2048, 4096]

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        self.layout = QVBoxLayout(central_widget)
        
        self.create_widgets()
        self.region_selector = pg.LinearRegionItem(orientation=pg.LinearRegionItem.Vertical, movable=False, brush=(255, 0, 0, 50))
        self.plot_full.addItem(self.region_selector)

    def create_widgets(self):
        group_file = QGroupBox("1. Audiofile")
        layout_file = QHBoxLayout()
        self.btn_browse = QPushButton("Choose WAV...")
        self.btn_browse.clicked.connect(self.browse_file)
        self.lbl_file = QLabel("No File")
        layout_file.addWidget(self.btn_browse)
        layout_file.addWidget(self.lbl_file, stretch=1)
        group_file.setLayout(layout_file)
        self.layout.addWidget(group_file)

        group_settings = QGroupBox("Global Settings")
        layout_settings = QHBoxLayout()
        
        self.chk_fft = QCheckBox("Use Fast Fourier Transform")
        self.chk_fft.setChecked(True)
        layout_settings.addWidget(self.chk_fft)
        
        group_settings.setLayout(layout_settings)
        self.layout.addWidget(group_settings)

        group_analyze = QGroupBox("2. Base-Parameter")
        layout_analyze = QGridLayout()

        layout_analyze.addWidget(QLabel("Starttime (Seconds):"), 0, 0)
        self.slider_start = QSlider(Qt.Orientation.Horizontal)
        self.slider_start.setRange(0, 300) 
        self.slider_start.setValue(0)
        self.lbl_start_val = QLabel("0 s")
        self.slider_start.valueChanged.connect(self.on_start_changed)
        
        layout_analyze.addWidget(self.slider_start, 0, 1)
        layout_analyze.addWidget(self.lbl_start_val, 0, 2)

        layout_analyze.addWidget(QLabel("Duration (Seconds):"), 1, 0)
        self.slider_duration = QSlider(Qt.Orientation.Horizontal)
        self.slider_duration.setRange(1, 30)
        self.slider_duration.setValue(3)
        self.lbl_duration_val = QLabel("3 s")
        self.slider_duration.valueChanged.connect(self.on_duration_changed)
        
        layout_analyze.addWidget(self.slider_duration, 1, 1)
        layout_analyze.addWidget(self.lbl_duration_val, 1, 2)

        layout_analyze.addWidget(QLabel("Samples (Blocksize):"), 2, 0)
        self.slider_samples = QSlider(Qt.Orientation.Horizontal)
        self.slider_samples.setRange(0, 4) 
        self.slider_samples.setValue(2)    
        self.lbl_samples_val = QLabel("1024")
        self.slider_samples.valueChanged.connect(self.update_sample_label)

        layout_analyze.addWidget(self.slider_samples, 2, 1)
        layout_analyze.addWidget(self.lbl_samples_val, 2, 2)

        self.btn_analyze = QPushButton("Start analysis")
        self.btn_analyze.clicked.connect(self.start_analysis)
        self.btn_analyze.setEnabled(False)
        layout_analyze.addWidget(self.btn_analyze, 3, 0, 1, 3)

        layout_analyze.addWidget(QLabel("Block-Index (Zoom):"), 4, 0)
        self.slider_block_index = QSlider(Qt.Orientation.Horizontal)
        self.slider_block_index.setRange(0, 0)
        self.slider_block_index.setValue(0)
        self.slider_block_index.valueChanged.connect(self.update_block_plot)
        layout_analyze.addWidget(self.slider_block_index, 4, 1, 1, 2)

        group_analyze.setLayout(layout_analyze)
        self.layout.addWidget(group_analyze)

        layout_plots = QHBoxLayout()

        self.plot_full = pg.PlotWidget(title="Complete File")
        self.plot_full.setLabel('bottom', 'Time (s)')
        self.plot_full.setYRange(-32768, 32767)
        self.plot_full.setMouseEnabled(x=True, y=False)

        self.plot_block = pg.PlotWidget(title="Current Block (Preview)")
        self.plot_block.setLabel('bottom', 'Time (ms)')
        self.plot_block.setYRange(-32768, 32767)
        self.plot_block.setMouseEnabled(x=True, y=False)

        layout_plots.addWidget(self.plot_full)
        layout_plots.addWidget(self.plot_block)
        
        self.layout.addLayout(layout_plots)

        group_params = QGroupBox("3. Realtime Filter")
        layout_params = QGridLayout()

        layout_params.addWidget(QLabel("Frequencies (X):"), 0, 0)
        self.slider_top_x = QSlider(Qt.Orientation.Horizontal)
        self.slider_top_x.setRange(1, 512)
        self.slider_top_x.setValue(10)
        self.slider_top_x.setEnabled(False) 
        self.slider_top_x.valueChanged.connect(self.update_filter_plot)

        self.spin_top_x = QSpinBox()
        self.spin_top_x.setRange(1, 512)
        self.spin_top_x.setValue(10)
        self.spin_top_x.setEnabled(False)
        self.spin_top_x.valueChanged.connect(self.slider_top_x.setValue)

        layout_params.addWidget(self.slider_top_x, 0, 1)
        layout_params.addWidget(self.spin_top_x, 0, 2)
        group_params.setLayout(layout_params)
        self.layout.addWidget(group_params)

        group_playback = QGroupBox("4. Playback")
        layout_playback = QHBoxLayout()

        self.btn_play = QPushButton("▶ Play filtered audio")
        self.btn_play.setMinimumHeight(40)
        self.btn_play.setEnabled(False)
        self.btn_play.clicked.connect(self.start_playback)
        
        self.btn_stop = QPushButton("⏹ Stop")
        self.btn_stop.setMinimumHeight(40)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_playback)

        layout_playback.addWidget(self.btn_play)
        layout_playback.addWidget(self.btn_stop)
        group_playback.setLayout(layout_playback)
        self.layout.addWidget(group_playback)

        self.lbl_status = QLabel("Status: Wait for file...")
        self.lbl_status.setStyleSheet("color: gray;")
        self.layout.addWidget(self.lbl_status)

    def update_sample_label(self, index):
        actual_samples = self.block_sizes[index]
        self.lbl_samples_val.setText(str(actual_samples))

        max_freq = actual_samples // 2
        self.slider_top_x.setRange(1, max_freq)
        self.spin_top_x.setRange(1, max_freq)

    def browse_file(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "Choose WAV-File", "", "WAV (*.wav)")
        if file_name:
            self.file_path = file_name
            self.lbl_file.setText(file_name.split("/")[-1])
            self.btn_analyze.setEnabled(True)
            
            temp_filter = AudioFrequencyFilter(self.file_path, block_size=1024)
            self.max_audio_sec = temp_filter.total_duration_sec

            self.slider_start.setRange(0, max(0, self.max_audio_sec - 1))
            self.slider_start.setValue(0)
            
            self.slider_duration.setRange(1, max(1, self.max_audio_sec))
            self.slider_duration.setValue(min(3, self.max_audio_sec))

            self.on_start_changed(0)
    
    def on_start_changed(self, value):
        self.lbl_start_val.setText(f"{value} s")
        
        if hasattr(self, 'max_audio_sec'):
            max_duration = max(1, self.max_audio_sec - value)

            self.slider_duration.setRange(1, max_duration)

            current_duration = self.slider_duration.value()
            self.lbl_duration_val.setText(f"{current_duration} s (Max: {max_duration} s)")

    def on_duration_changed(self, value):
        if hasattr(self, 'max_audio_sec'):
            max_duration = max(1, self.max_audio_sec - self.slider_start.value())
            self.lbl_duration_val.setText(f"{value} s (Max: {max_duration} s)")
        else:
            self.lbl_duration_val.setText(f"{value} s")

    def start_analysis(self):
        self.btn_analyze.setEnabled(False)
        self.slider_start.setEnabled(False)
        self.slider_duration.setEnabled(False)
        self.slider_samples.setEnabled(False)
        self.slider_top_x.setEnabled(False)
        self.spin_top_x.setEnabled(False)
        self.btn_play.setEnabled(False)
        
        start_time = self.slider_start.value()
        duration = self.slider_duration.value()
        block_size = self.block_sizes[self.slider_samples.value()]
        
        self.audio_filter = AudioFrequencyFilter(self.file_path, block_size=block_size)
        
        use_fft = self.chk_fft.isChecked()

        self.worker = AnalysisWorker(self.audio_filter, start_time=start_time, duration=duration, use_fft=use_fft)
        self.worker.update_status.connect(self.set_status)
        self.worker.finished_task.connect(self.on_analysis_finished)
        self.worker.start()

    def on_analysis_finished(self):
        self.btn_analyze.setEnabled(True)
        self.slider_start.setEnabled(True)
        self.slider_duration.setEnabled(True)
        self.slider_samples.setEnabled(True)
        self.slider_top_x.setEnabled(True)
        self.spin_top_x.setEnabled(True)
        self.btn_play.setEnabled(True)
        self.btn_stop.setEnabled(False)

        num_blocks = len(self.audio_filter.cached_spectra)
        self.slider_block_index.setRange(0, num_blocks - 1)

        if not self.plot_block.plotItem.curves:
            self.plot_block.plot(pen='c')
        if not self.plot_full.plotItem.curves:
            self.plot_full.plot(pen='c')

        self.update_filter_plot(self.slider_top_x.value())

    def get_single_block_wave(self, block_index, top_x):
        if not self.audio_filter or not self.audio_filter.cached_spectra:
            return np.array([]), np.array([])

        idx = min(block_index, len(self.audio_filter.cached_spectra) - 1)
        a_k_hat = self.audio_filter.cached_spectra[idx].copy()

        for channel in range(self.audio_filter.channels):
            magnitudes = np.abs(a_k_hat[channel])
            indices = np.argsort(magnitudes)
            a_k_hat[channel, indices[:-2*top_x]] = 0
            
        wave = np.real(np.fft.ifft(a_k_hat, axis=1))
        time_axis = np.arange(self.audio_filter.N) / self.audio_filter.sample_rate
        return time_axis, wave[0]
    
    def update_block_plot(self):
        top_x = self.slider_top_x.value()
        block_idx = self.slider_block_index.value()
        time_block, wave_block = self.get_single_block_wave(block_idx, top_x)
        
        if self.plot_block.plotItem.curves:
            self.plot_block.plotItem.curves[0].setData(time_block * 1000, wave_block)
            block_idx = self.slider_block_index.value()
            start_time = (block_idx * self.audio_filter.N) / self.audio_filter.sample_rate
            end_time = ((block_idx + 1) * self.audio_filter.N) / self.audio_filter.sample_rate

            self.region_selector.setRegion([start_time, end_time])  
    def update_filter_plot(self, value):
        self.spin_top_x.setValue(value)
        
        if self.audio_filter and self.audio_filter.cached_spectra:
            time_full, wave_full = self.audio_filter.get_preview_wave(value)
            if self.plot_full.plotItem.curves:
                self.plot_full.plotItem.curves[0].setData(time_full, wave_full)
            self.update_block_plot()
            QApplication.processEvents()

    def start_playback(self):
        self.btn_play.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.play_worker = PlaybackWorker(self.audio_filter, self.slider_top_x.value())
        self.play_worker.update_status.connect(self.set_status)
        self.play_worker.finished_task.connect(lambda: self.btn_play.setEnabled(True))
        self.play_worker.start()

    def stop_playback(self):
        if self.audio_filter:
            self.audio_filter.stop_playback()
            self.set_status("Playback cancelled.", "orange")

    def on_playback_finished(self):
        self.btn_play.setEnabled(True)
        self.btn_stop.setEnabled(False)

    def set_status(self, text, color):
        self.lbl_status.setText(text)
        self.lbl_status.setStyleSheet(f"color: {color}; font-weight: bold;")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion") 
    window = AudioFilterGUI()
    window.show()
    sys.exit(app.exec())