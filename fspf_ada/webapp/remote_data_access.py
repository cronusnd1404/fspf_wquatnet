"""Remote data access proxy for client mode, querying the Jetson edge service."""

from __future__ import annotations

import requests


class RemoteDataAccess:
    """Queries Jetson edge service APIs, mirroring data_access interface."""

    def __init__(self, jetson_host: str, jetson_port: int = 8000, api_token: str | None = None):
        self.base_url = f"http://{jetson_host}:{jetson_port}"
        self.headers = {}
        if api_token:
            self.headers["Authorization"] = f"Bearer {api_token}"

    def read_events(self, limit: int = 50, decision: str = "all") -> list[dict]:
        """Fetch events from Jetson edge service."""
        try:
            url = f"{self.base_url}/api/events"
            params = {"limit": limit, "decision": decision}
            r = requests.get(url, params=params, headers=self.headers, timeout=3.0)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        return []

    def event_summary(self) -> dict[str, int]:
        """Fetch event summary from Jetson status API."""
        default_summary = {
            "recognized": 0,
            "unknown": 0,
            "too_small": 0,
            "pose_rejected": 0,
        }
        try:
            url = f"{self.base_url}/api/status"
            r = requests.get(url, headers=self.headers, timeout=2.0)
            if r.status_code == 200:
                data = r.json()
                return data.get("event_counts", default_summary)
        except Exception:
            pass
        return default_summary

    def list_persons(self) -> list[dict]:
        """Fetch registered persons list from Jetson."""
        try:
            url = f"{self.base_url}/api/persons"
            r = requests.get(url, headers=self.headers, timeout=3.0)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        return []

    def distance_hist(self) -> dict[str, list[float]]:
        """Fetch distance history from Jetson events."""
        # Query remote events to construct the distance histogram client-side
        result = {"recognized": [], "unknown": []}
        try:
            # Fetch last 500 events to compile a reasonable histogram
            events = self.read_events(limit=500, decision="all")
            for ev in events:
                dec = ev.get("decision")
                dist_str = ev.get("distance")
                if dec in result and dist_str:
                    try:
                        result[dec].append(float(dist_str))
                    except ValueError:
                        pass
        except Exception:
            pass
        return result
