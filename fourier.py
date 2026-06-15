import os
import sounddevice as sd
import numpy as np

class AudioFrequencyFilter:
    def __init__(self, file_path, block_size=1024):
        self.file_path = file_path
        self.N = block_size
        self._parse_header()
        self._prepare_matrices()

        self.cached_spectra = [] 

    def _parse_header(self):
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"File {self.file_path} not found.")
        with open(self.file_path, 'rb') as file:
            header = file.read(44)
            if header[0:4] != b'RIFF' or header[8:12] != b'WAVE':
                raise ValueError("File is not a WAV.")
            self.channels = int.from_bytes(header[22:24], byteorder='little')
            self.sample_rate = int.from_bytes(header[24:28], byteorder='little')
            self.bits_per_sample = int.from_bytes(header[34:36], byteorder='little')
            self.bytes_per_sample = self.bits_per_sample // 8

            file_size = os.path.getsize(self.file_path)
            data_bytes = file_size - 44
            total_samples = data_bytes / (self.channels * self.bytes_per_sample)
            self.total_duration_sec = int(total_samples / self.sample_rate)

    def _prepare_matrices(self):
        j = np.arange(self.N)
        k = j.reshape((self.N, 1))
        self.M = np.exp(-2j * np.pi * j * k / self.N)
        self.M_inv = np.exp(2j * np.pi * j * k / self.N)

    def analyze(self, start_time_sec=0, duration_sec=3, use_fft=True):
        self.cached_spectra = []
        
        blocks_to_process = int((self.sample_rate * duration_sec) // self.N)
        bytes_to_read_per_block = self.N * self.bytes_per_sample * self.channels

        samples_to_skip = int(start_time_sec * self.sample_rate)
        bytes_to_skip = samples_to_skip * self.bytes_per_sample * self.channels

        with open(self.file_path, 'rb') as file:
            file.seek(44 + bytes_to_skip) 
            
            for _ in range(blocks_to_process):
                raw_audio = file.read(bytes_to_read_per_block)
                if len(raw_audio) < bytes_to_read_per_block:
                    break

                samples = np.frombuffer(raw_audio, dtype=np.int16)
                if self.channels == 2:
                    samples = samples.reshape(-1, 2).T 
                else:
                    samples = samples.reshape(1, -1) 

                if use_fft:
                    a_k_hat = np.fft.fft(samples, axis=1)
                else:
                    a_k_hat = np.dot(self.M, samples.T).T
                self.cached_spectra.append(a_k_hat)

    def _apply_filter(self, a_k_hat, top_x_frequencies):
        filtered_spectrum = np.zeros_like(a_k_hat)
        for channel in range(self.channels):
            magnitudes = np.abs(a_k_hat[channel])
            indices = np.argsort(magnitudes)
            
            num_to_keep = min(2 * top_x_frequencies, self.N)
            keep_indices = indices[-num_to_keep:]
            
            filtered_spectrum[channel, keep_indices] = a_k_hat[channel, keep_indices]
        return filtered_spectrum
    
    def filter_and_reconstruct(self, top_x_frequencies=10):
        if not self.cached_spectra:
            return np.array([])

        processed_blocks = []
        for a_k_hat in self.cached_spectra:
            filtered_a_k_hat = self._apply_filter(a_k_hat, top_x_frequencies)

            a_j = np.real(np.fft.ifft(filtered_a_k_hat, axis=1))
            processed_blocks.append(a_j.T)
            
        final_audio = np.concatenate(processed_blocks, axis=0)
        
        return np.int16(final_audio)

    def get_preview_wave(self, top_x_frequencies=10):
        if not self.cached_spectra:
            return np.array([]), np.array([])
        
        preview_audio = []
        for a_k_hat in self.cached_spectra:
            filtered_a_k_hat = self._apply_filter(a_k_hat, top_x_frequencies)
            a_j = np.real(np.fft.ifft(filtered_a_k_hat, axis=1))
            preview_audio.append(a_j[0])
            
        full_wave = np.concatenate(preview_audio)
        time_axis = np.arange(len(full_wave)) / self.sample_rate
        return time_axis, full_wave
    
    def get_preview_wave_fast(self, block_index=0, top_x_frequencies=10):
        if not self.cached_spectra:
            return np.array([]), np.array([])

        a_k_hat = self.cached_spectra[block_index]
        
        filtered_a_k_hat = self._apply_filter(a_k_hat, top_x_frequencies)
        wave = np.real(np.fft.ifft(filtered_a_k_hat, axis=1))
        time_axis = np.arange(self.N) / self.sample_rate

        return time_axis, wave[0]
    
    def play(self, audio_array):
        if audio_array.size == 0:
            return
        sd.play(audio_array, samplerate=self.sample_rate)
        sd.wait()
    
    def stop_playback(self):
        sd.stop()