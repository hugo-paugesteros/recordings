# Violin Recordings Dataset

A Dataset of Violin recordings, along with some Python code to manipulate the data.

## Installation
1. Download the data :

2. Install the Python package
`pip install git+https://github.com/hugo-paugesteros/recordings`

## Usage
```python
# Load the metadata (Panda Dataframe)
metadata = pd.read_csv("data/dataset.csv")

# Convert a row to a Recording object
rec = metadata.iloc[0].recording.to_object(root_path="data")
print(rec)

# Access the data and metadata of one recording
y, sr = rec.audio
print(f"Loaded {rec.duration:.2f}s of audio at {sr}Hz")

# Some utilities
rec.plot_waveform()
```