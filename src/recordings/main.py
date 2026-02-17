import pandas as pd
from pathlib import Path
import librosa
import numpy as np
import matplotlib.pyplot as plt


@pd.api.extensions.register_series_accessor("recording")
class RecordingAccessor:
    """
    Pandas accessor to jump from a metadata row to a Recording object.
    """

    def __init__(self, pandas_obj):
        self._validate(pandas_obj)
        self._obj = pandas_obj

    @staticmethod
    def _validate(obj):
        # Ensure the row has the necessary column to find the file
        if "path" not in obj.index:
            raise AttributeError("The Series must have a 'path' attribute.")

    def to_object(self, root_path="data/processed"):
        """
        Returns an initialized Recording object.
        """
        return Recording(self._obj, root=root_path)


class Recording:
    """
    Object representing a single audio take with its associated metadata.
    """

    def __init__(self, row, root="data/processed"):
        self.metadata = row
        self.root = Path(root)

        path = Path(row.path)
        self.path = self.root / path
        self._audio = None
        self._sr = None

    @property
    def audio(self):
        """
        Lazy loads the audio data. Returns (y, sr).
        """
        if self._audio is None:
            if self.path.exists():
                self._audio, self._sr = librosa.load(self.path, sr=None)
            else:
                raise FileNotFoundError(f"Audio file not found at {self.path}")
        return self._audio, self._sr

    @property
    def duration(self):
        """Returns duration in seconds."""
        y, sr = self.audio
        return len(y) / sr

    @property
    def player_id(self):
        return self.metadata.player_id

    @property
    def violin(self):
        return self.metadata.violin

    @property
    def excerpt(self):
        return self.metadata.excerpt

    @property
    def phase(self):
        return self.metadata.phase

    @property
    def take(self):
        return self.metadata["take"]

    def plot_waveform(self, figsize=(10, 3)):
        """
        Quick visualization of the take's waveform.
        """
        y, sr = self.audio
        time = np.linspace(0, len(y) / sr, len(y))

        plt.figure(figsize=figsize)
        plt.plot(time, y, color="steelblue", lw=0.5)
        plt.title(
            f"{self.excerpt} - {self.violin} ({self.player_id}, Take {self.take})"
        )
        plt.xlabel("Time (s)")
        plt.ylabel("Amplitude")
        plt.tight_layout()
        plt.show()

    def __repr__(self):
        return f"<Recording: {self.player_id} | {self.violin} | {self.excerpt} (Take {self.take})>"


# --- Usage Example ---
if __name__ == "__main__":
    metadata = pd.read_csv("data/processed/dataset.csv")

    rec = metadata.iloc[0].recording.to_object(root_path="data/processed")

    print(rec)
    y, sr = rec.audio
    print(f"Loaded {rec.duration:.2f}s of audio at {sr}Hz")

    rec.plot_waveform()
