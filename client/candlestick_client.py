"""
Candlestick Pattern Recognition — Python Client SDK

Install:
    pip install requests

Usage:
    from candlestick_client import CandlestickAPI

    api = CandlestickAPI("https://your-api-url.com")

    # Predict from an image file
    result = api.predict_image("chart.png")
    print(result.pattern, result.confidence)

    # Predict from OHLC data
    candles = [
        {"Date": "2023-06-01", "Open": 100, "High": 105, "Low": 98,  "Close": 103},
        {"Date": "2023-06-02", "Open": 103, "High": 108, "Low": 101, "Close": 107},
        # … at least 20 candles
    ]
    result = api.predict_ohlc(candles)
    print(result.pattern, result.confidence)
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import requests


@dataclass
class PredictionResult:
    """Holds the result of a candlestick pattern prediction."""

    pattern: str
    confidence: float
    all_probabilities: Dict[str, float]
    inference_time_ms: float

    @property
    def is_pattern(self) -> bool:
        """True if a real pattern was detected (not 'no_pattern')."""
        return self.pattern != "no_pattern"

    def top_n(self, n: int = 3) -> List[tuple]:
        """Return top-N predictions as (pattern, probability) tuples."""
        sorted_probs = sorted(
            self.all_probabilities.items(), key=lambda x: x[1], reverse=True
        )
        return sorted_probs[:n]


class CandlestickAPIError(Exception):
    """Raised when the API returns an error."""

    def __init__(self, status_code: int, detail: str):
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"API error {status_code}: {detail}")


class CandlestickAPI:
    """
    Client for the Candlestick Pattern Recognition REST API.

    Parameters
    ----------
    base_url : str
        API base URL, e.g. "https://abc123.ap-south-1.awsapprunner.com"
        or "http://localhost:8000"
    timeout : int
        Request timeout in seconds (default: 30).
    api_key : str, optional
        API key for authenticated endpoints (if you add auth later).
    """

    def __init__(
        self,
        base_url: str,
        timeout: int = 30,
        api_key: Optional[str] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()
        if api_key:
            self._session.headers["Authorization"] = f"Bearer {api_key}"

    # ── Public methods ────────────────────────────────────────────────────────

    def health(self) -> dict:
        """Check if the API is healthy and the model is loaded."""
        resp = self._get("/health")
        return resp

    def list_classes(self) -> List[str]:
        """Return the ordered list of pattern class names."""
        resp = self._get("/classes")
        return resp["classes"]

    def predict_image(self, image_path: str) -> PredictionResult:
        """
        Predict the candlestick pattern from a chart image file.

        Parameters
        ----------
        image_path : str
            Path to a PNG or JPEG candlestick chart image.

        Returns
        -------
        PredictionResult
        """
        with open(image_path, "rb") as f:
            files = {"file": (image_path, f, "image/png")}
            resp = self._session.post(
                f"{self.base_url}/predict/image",
                files=files,
                timeout=self.timeout,
            )
        return self._handle_response(resp)

    def predict_image_bytes(self, image_bytes: bytes, filename: str = "chart.png") -> PredictionResult:
        """
        Predict from raw image bytes (useful when image is already in memory).

        Parameters
        ----------
        image_bytes : bytes
            Raw PNG/JPEG bytes.
        filename : str
            Filename hint (used to detect content type).

        Returns
        -------
        PredictionResult
        """
        files = {"file": (filename, image_bytes, "image/png")}
        resp = self._session.post(
            f"{self.base_url}/predict/image",
            files=files,
            timeout=self.timeout,
        )
        return self._handle_response(resp)

    def predict_ohlc(self, candles: List[Dict]) -> PredictionResult:
        """
        Send OHLC candle data and get a pattern prediction.

        The API renders a candlestick chart in-memory and classifies it.

        Parameters
        ----------
        candles : list of dict
            Each dict must have: Date, Open, High, Low, Close.
            Optionally: Volume.
            Must contain at least 20 candles (WINDOW_SIZE).

        Returns
        -------
        PredictionResult

        Example
        -------
        >>> candles = [
        ...     {"Date": "2023-06-01", "Open": 100, "High": 105, "Low": 98, "Close": 103},
        ...     # … 19 more
        ... ]
        >>> result = api.predict_ohlc(candles)
        """
        payload = {"candles": candles}
        resp = self._session.post(
            f"{self.base_url}/predict/ohlc",
            json=payload,
            timeout=self.timeout,
        )
        return self._handle_response(resp)

    def predict_dataframe(self, df) -> PredictionResult:
        """
        Convenience: predict from a pandas DataFrame with OHLC columns.

        Parameters
        ----------
        df : pandas.DataFrame
            Must have Date, Open, High, Low, Close columns.

        Returns
        -------
        PredictionResult
        """
        records = df.to_dict(orient="records")
        # Ensure Date is a string
        for r in records:
            if hasattr(r.get("Date"), "isoformat"):
                r["Date"] = r["Date"].isoformat()
        return self.predict_ohlc(records)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _get(self, path: str) -> dict:
        resp = self._session.get(
            f"{self.base_url}{path}", timeout=self.timeout
        )
        if resp.status_code != 200:
            raise CandlestickAPIError(resp.status_code, resp.text)
        return resp.json()

    def _handle_response(self, resp: requests.Response) -> PredictionResult:
        if resp.status_code != 200:
            detail = resp.text
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                pass
            raise CandlestickAPIError(resp.status_code, detail)

        data = resp.json()
        return PredictionResult(
            pattern=data["pattern"],
            confidence=data["confidence"],
            all_probabilities=data["all_probabilities"],
            inference_time_ms=data["inference_time_ms"],
        )

    def __repr__(self) -> str:
        return f"CandlestickAPI(base_url='{self.base_url}')"
