from __future__ import annotations

import io
import json
import logging
import math
import pickle
import re
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


FRONTEND_DIR = Path(__file__).resolve().parent
MAIN_DIR = FRONTEND_DIR.parent
DATA_DIR = MAIN_DIR.parent / "ESA-Mission1" / "ESA-Mission1"
CHANNEL_DIR = DATA_DIR / "channels"
MODEL_PATH = MAIN_DIR / "channel_models.pkl"
HOST = "127.0.0.1"
PORT = 8000
MAX_CHART_POINTS = 700
PAGE_SIZE = 25

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("envision")


class MultiChannelLSTM(nn.Module):
    def __init__(self, num_features: int, hidden_dim: int = 16) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_dim,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.dropout = nn.Dropout(0.5)
        self.head = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence_output, _ = self.lstm(x)
        pooled = torch.cat(
            [sequence_output[:, -1, :], sequence_output.amax(dim=1)], dim=-1
        )
        return self.head(self.dropout(self.norm(pooled))).squeeze(-1)


# The notebook saved this class from its interactive __main__ module.
setattr(sys.modules["__main__"], "MultiChannelLSTM", MultiChannelLSTM)
with MODEL_PATH.open("rb") as model_file:
    CHANNEL_MODELS: dict[str, dict[str, object]] = pickle.load(model_file)

for channel, bundle in CHANNEL_MODELS.items():
    model = bundle.get("model")
    if not isinstance(model, MultiChannelLSTM):
        raise TypeError(f"Unexpected model type for {channel}: {type(model).__name__}")
    model.to(torch.device("cpu"))

CHANNEL_PATHS = {
    path.stem: path
    for path in CHANNEL_DIR.glob("channel_*.zip")
    if re.fullmatch(r"channel_\d+", path.stem)
}


def natural_channel_key(name: str) -> int:
    match = re.fullmatch(r"channel_(\d+)", name)
    if match is None:
        raise ValueError(f"Invalid channel name: {name}")
    return int(match.group(1))


CHANNEL_NAMES = sorted(CHANNEL_PATHS, key=natural_channel_key)

if not CHANNEL_NAMES:
    raise FileNotFoundError(f"No channel archives found in {CHANNEL_DIR}")

if not (DATA_DIR / "labels.csv").is_file():
    raise FileNotFoundError(f"Dataset label file not found: {DATA_DIR / 'labels.csv'}")

LABELS = pd.read_csv(DATA_DIR / "labels.csv")
LABELS["StartTime"] = pd.to_datetime(LABELS["StartTime"], utc=True, errors="coerce")
LABELS["EndTime"] = pd.to_datetime(LABELS["EndTime"], utc=True, errors="coerce")

catalog_path = DATA_DIR / "channels.csv"
if catalog_path.is_file():
    CATALOG = pd.read_csv(catalog_path).fillna("")
else:
    CATALOG = pd.DataFrame()

_frame_cache: tuple[str, pd.DataFrame] | None = None
_frame_lock = threading.Lock()


def _read_channel_frame(channel: str) -> pd.DataFrame:
    global _frame_cache
    if channel not in CHANNEL_PATHS:
        raise KeyError(f"Unknown channel: {channel}")

    with _frame_lock:
        if _frame_cache is not None and _frame_cache[0] == channel:
            return _frame_cache[1]

        archive_path = CHANNEL_PATHS[channel]
        with zipfile.ZipFile(archive_path) as archive:
            members = [name for name in archive.namelist() if not name.endswith("/")]
            if not members:
                raise ValueError(f"Channel archive is empty: {archive_path.name}")
            data = pd.read_pickle(io.BytesIO(archive.read(members[0])))

        if isinstance(data, pd.Series):
            data = data.to_frame(name=channel)
        if not isinstance(data, pd.DataFrame) or data.empty:
            raise ValueError(f"Channel archive has no dataframe rows: {archive_path.name}")

        if not isinstance(data.index, pd.DatetimeIndex):
            if "datetime" in data.columns:
                data = data.set_index(pd.to_datetime(data.pop("datetime"), utc=True))
            else:
                raise ValueError(f"Channel archive has no datetime index: {archive_path.name}")

        if channel in data.columns:
            series = data[channel]
        else:
            numeric_columns = data.select_dtypes(include=[np.number]).columns
            column = numeric_columns[0] if len(numeric_columns) else data.columns[0]
            series = data[column]

        series = pd.to_numeric(series, errors="coerce")
        series.index = pd.to_datetime(series.index, utc=True)
        frame = series.rename(channel).to_frame().sort_index()
        _frame_cache = (channel, frame)
        return frame


def _catalog_metadata(channel: str) -> dict[str, str]:
    if CATALOG.empty or "Channel" not in CATALOG.columns:
        return {}
    rows = CATALOG.loc[CATALOG["Channel"] == channel]
    if rows.empty:
        return {}
    row = rows.iloc[0]
    return {
        str(key): str(value)
        for key, value in row.to_dict().items()
        if key != "Channel" and value != ""
    }


def _channel_labels(channel: str) -> list[dict[str, str]]:
    rows = LABELS.loc[LABELS["Channel"] == channel]
    return [
        {
            "id": str(row.ID),
            "start": row.StartTime.isoformat() if pd.notna(row.StartTime) else "",
            "end": row.EndTime.isoformat() if pd.notna(row.EndTime) else "",
        }
        for row in rows.itertuples(index=False)
    ]


def _overview() -> dict[str, object]:
    return {
        "channels": len(CHANNEL_NAMES),
        "models": len(CHANNEL_MODELS),
        "labelIntervals": len(LABELS),
        "labeledChannels": int(LABELS["Channel"].nunique()),
        "modelChannels": sorted(CHANNEL_MODELS, key=natural_channel_key),
    }


def _channel_list(search: str = "", trained_only: bool = False) -> list[dict[str, object]]:
    needle = search.casefold().strip()
    channels: list[dict[str, object]] = []
    for name in CHANNEL_NAMES:
        metadata = _catalog_metadata(name)
        searchable = " ".join([name, *metadata.values()]).casefold()
        trained = name in CHANNEL_MODELS
        if needle and needle not in searchable:
            continue
        if trained_only and not trained:
            continue
        channels.append(
            {
                "name": name,
                "trained": trained,
                "labelCount": int((LABELS["Channel"] == name).sum()),
                "metadata": metadata,
            }
        )
    return channels


def _chart_points(frame: pd.DataFrame, time_range: str) -> list[dict[str, object]]:
    series = frame.iloc[:, 0]
    if time_range == "24h":
        series = series.tail(960)
    elif time_range == "7d":
        series = series.tail(6720)
    elif time_range != "all":
        raise ValueError("range must be one of: 24h, 7d, all")

    stride = max(1, math.ceil(len(series) / MAX_CHART_POINTS))
    sampled = series.iloc[::stride]
    if len(series) and (len(sampled) == 0 or sampled.index[-1] != series.index[-1]):
        sampled = pd.concat([sampled, series.iloc[[-1]]])
    return [
        {
            "time": stamp.isoformat(),
            "value": float(value) if pd.notna(value) and np.isfinite(value) else None,
        }
        for stamp, value in sampled.items()
    ]


def _channel_detail(
    channel: str, offset: int = 0, time_range: str = "7d"
) -> dict[str, object]:
    frame = _read_channel_frame(channel)
    total = len(frame)
    page = frame.iloc[offset : offset + PAGE_SIZE, 0]
    rows = [
        {
            "time": stamp.isoformat(),
            "value": float(value) if pd.notna(value) and np.isfinite(value) else None,
        }
        for stamp, value in page.items()
    ]
    return {
        "name": channel,
        "metadata": _catalog_metadata(channel),
        "trained": channel in CHANNEL_MODELS,
        "totalRows": total,
        "offset": offset,
        "pageSize": PAGE_SIZE,
        "chartPoints": _chart_points(frame, time_range),
        "rows": rows,
        "labels": _channel_labels(channel),
    }


def _features_for_prediction(series: pd.Series) -> tuple[np.ndarray, bool]:
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    values = values.ffill(limit=2)
    valid = values.notna()
    run_id = values.isna().cumsum()
    run_length = valid.astype(np.int8).groupby(run_id).cumsum()
    trailing_median = values.rolling(window=16, min_periods=1).median()
    trailing_median = trailing_median.where(run_length >= 16)
    change = values.diff().where(valid & valid.shift(fill_value=False))
    features = pd.DataFrame(
        {
            f"{series.name}_value": values.fillna(0.0),
            f"{series.name}_diff1": change.fillna(0.0),
            f"{series.name}_deviation16": (values - trailing_median).fillna(0.0),
        },
        index=values.index,
        dtype=np.float32,
    )
    timestamps = features.index.asi8
    continuous = len(timestamps) >= 64 and not (
        np.diff(timestamps[-64:]) > pd.Timedelta(seconds=90).value
    ).any()
    return features.to_numpy(), bool(continuous and valid.iloc[-64:].all())


def _predict_latest(channel: str) -> dict[str, object]:
    if channel not in CHANNEL_MODELS:
        raise ValueError(f"No trained model is available for {channel}")

    frame = _read_channel_frame(channel)
    recent = frame.iloc[-96:, 0].resample("90s").last()
    features, valid = _features_for_prediction(recent.rename(channel))
    if not valid or len(features) < 64:
        raise ValueError(f"{channel} does not have 64 consecutive valid samples")

    bundle = CHANNEL_MODELS[channel]
    scaler = bundle["scaler"]
    model = bundle["model"]
    threshold = float(bundle["threshold"])
    scaled = scaler.transform(features[-64:])
    batch = torch.tensor(scaled, dtype=torch.float32).unsqueeze(0)
    model.eval()
    with torch.inference_mode():
        probability = float(torch.sigmoid(model(batch)).item())
    return {
        "channel": channel,
        "probability": probability,
        "threshold": threshold,
        "anomaly": probability > threshold,
        "windowStart": recent.index[-64].isoformat(),
        "windowEnd": recent.index[-1].isoformat(),
    }


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = "EnvisionDashboard/1.0"

    def _send_json(self, payload: object, status: int = 200) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, name: str) -> None:
        paths = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/index.html": ("index.html", "text/html; charset=utf-8"),
            "/styles.css": ("styles.css", "text/css; charset=utf-8"),
            "/app.js": ("app.js", "text/javascript; charset=utf-8"),
        }
        file_name, content_type = paths[self.path]
        body = (FRONTEND_DIR / file_name).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        try:
            if parsed.path == "/api/health":
                self._send_json({"status": "ok"})
            elif parsed.path == "/api/overview":
                self._send_json(_overview())
            elif parsed.path == "/api/channels":
                search = query.get("search", [""])[0]
                trained_only = query.get("trained", ["false"])[0].lower() == "true"
                self._send_json({"channels": _channel_list(search, trained_only)})
            elif parsed.path.startswith("/api/channels/"):
                channel = unquote(parsed.path.rsplit("/", 1)[-1])
                offset = max(0, int(query.get("offset", ["0"])[0]))
                time_range = query.get("range", ["7d"])[0]
                self._send_json(_channel_detail(channel, offset, time_range))
            else:
                self._send_file(parsed.path)
        except KeyError as error:
            self._send_json({"error": str(error)}, status=404)
        except (ValueError, TypeError) as error:
            self._send_json({"error": str(error)}, status=400)
        except (OSError, EOFError, pickle.UnpicklingError, zipfile.BadZipFile) as error:
            logger.exception("Could not read requested dataset/model data")
            self._send_json({"error": f"Could not read requested data: {error}"}, status=500)
        except Exception as error:
            logger.exception("Dashboard request failed")
            self._send_json({"error": f"Dashboard request failed: {error}"}, status=500)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/predict":
            self._send_json({"error": "Not found"}, status=404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size > 4096:
                self._send_json({"error": "Request body is too large"}, status=413)
                return
            body = json.loads(self.rfile.read(size) or b"{}")
            channel = str(body.get("channel", ""))
            if channel not in CHANNEL_PATHS:
                raise ValueError("Select a valid channel before running inference")
            self._send_json(_predict_latest(channel))
        except KeyError as error:
            self._send_json({"error": str(error)}, status=404)
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self._send_json({"error": str(error)}, status=400)
        except Exception as error:
            logger.exception("Inference request failed")
            self._send_json({"error": f"Inference request failed: {error}"}, status=500)

    def log_message(self, format_string: str, *args: object) -> None:
        logger.info("%s - %s", self.address_string(), format_string % args)


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), DashboardHandler)
    logger.info("Envision dashboard available at http://%s:%s", HOST, PORT)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Stopping dashboard")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
