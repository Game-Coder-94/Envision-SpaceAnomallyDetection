# Envision frontend

A local dashboard for browsing ESA Mission 1 telemetry and running the saved
channel-specific LSTM models.

## Run

From `Envision/Main`, use the Python environment that contains PyTorch, Pandas,
NumPy, and scikit-learn:

```powershell
..\..\.venv\Scripts\python.exe frontend\server.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Stop the server with
Ctrl+C.

The server reads `channel_models.pkl`, the `ESA-Mission1/ESA-Mission1` dataset,
and its `channels.csv` and `labels.csv` files. Large channel archives are read
on demand; the browser can page through raw observations, select a chart range,
inspect ground-truth anomaly intervals, and request inference for channels that
have a trained model. The saved model file is a Python pickle and should only be
loaded from a trusted source.
