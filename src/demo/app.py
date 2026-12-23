"""Local web demo of the recommender (standard library only, no web framework).

Three tabs:

* **Known user** -- history, BPR-MF list and multi-modal list side by side.
  Products bought later (in the hidden test period) are marked, and so are new
  products, which BPR-MF can never show.
* **New visitor** -- pick a few products, get recommendations with no account.
* **Similar products** -- nearest neighbours in the learned text + image space.

Pictures come from ``processed_data/images`` if they were downloaded, otherwise
from the address stored in the dataset (needs an internet connection).

Usage (from the repo root)::

    python -m src.serving.export        # once
    python -m src.demo.app              # then open http://localhost:8000
"""

from __future__ import annotations

import argparse
import html
import json
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd

from src.data.time_split import DATA_DIR, load_split
from src.evaluation.evaluate import build_eval_set
from src.serving.recommender import Recommender

PAGE = Path(__file__).with_name("index.html")


class DemoData:
    """Everything the demo pages need.

    Args:
        data: Folder with the processed dataset and ``serving/model.npz``.
    """

    def __init__(self, data: Path) -> None:
        """Load the test users, the product table and the exported model."""
        self.ev = build_eval_set(load_split(data), "test")
        self.items = pd.read_parquet(data / "items.parquet").sort_values("item_idx").reset_index(drop=True)
        self.rec = Recommender(data / "serving" / "model.npz")
        # the dataset stores titles with HTML codes such as &ndash;
        self.items["title"] = [html.unescape(html.unescape(str(t))).strip() for t in self.items["title"]]
        self.image_dir = data / "images"
        self.users = [int(u) for u in self.ev.users]

    def card(self, item: int, history: list[int] | None = None, truth: set | None = None) -> dict:
        """Describe one product for the page.

        Args:
            item: Item id.
            history: If given, add the explanation of the recommendation.
            truth: If given, mark whether the user bought it later.

        Returns:
            JSON-serialisable dict.
        """
        row = self.items.iloc[item]
        local = self.image_dir / f"{item}.jpg"
        out = {
            "id": item,
            "title": row["title"],
            "image": f"/image?item={item}" if local.exists() else str(row["image_url"]),
            "new": bool(self.ev.cold_items[item]),
        }
        if history:
            why = self.rec.explain(item, history)
            out["because"] = self.items.iloc[why["because"]]["title"]
            out["gates"] = why["gates"]
        if truth is not None:
            out["hit"] = item in truth
        return out

    def user(self, user: int, k: int) -> dict:
        """Payload of the *Known user* tab."""
        if user not in self.ev.truth:
            raise ValueError(f"user {user} is not in the test users")
        history = [int(i) for i in dict.fromkeys(self.ev.history[user])]
        truth = self.ev.truth[user]
        return {
            "history": [self.card(i) for i in history],
            "bpr": [self.card(i, None, truth) for i in self.rec.bpr_for_user(user, history, k)],
            "multimodal": [self.card(i, history, truth) for i in self.rec.for_user(user, history, k)],
            "n_later": len(truth),
        }

    def visitor(self, liked: list[int], k: int) -> dict:
        """Payload of the *New visitor* tab."""
        self._check(liked)
        return {"items": [self.card(i, liked) for i in self.rec.for_new_visitor(liked, k)]}

    def similar(self, item: int, k: int) -> dict:
        """Payload of the *Similar products* tab."""
        self._check([item])
        return {"query": self.card(item), "items": [self.card(i) for i in self.rec.similar(item, k)]}

    def search(self, text: str, limit: int = 12) -> dict:
        """Products whose title contains every word of ``text``."""
        titles = self.items["title"].str.lower()
        ok = pd.Series(True, index=titles.index)
        for word in text.lower().split():
            ok &= titles.str.contains(word, regex=False)
        return {"items": [self.card(int(i)) for i in titles.index[ok][:limit]]}

    def _check(self, items: list[int]) -> None:
        """Raise ``ValueError`` if an item id does not exist."""
        if not items or any(not 0 <= i < len(self.items) for i in items):
            raise ValueError("unknown product")


class Handler(BaseHTTPRequestHandler):
    """Serve the page and its JSON endpoints."""

    def __init__(self, data: DemoData, *args) -> None:
        """Keep a reference to the data, then handle the request."""
        self.data = data
        super().__init__(*args)

    def _send(self, body: bytes, kind: str, status: int = 200) -> None:
        """Send one complete response."""
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        """Route a GET request."""
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            k = max(1, min(int(q.get("k", 10)), 20))
            if url.path == "/":
                return self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/image":
                return self._send((self.data.image_dir / f"{int(q['item'])}.jpg").read_bytes(), "image/jpeg")
            if url.path == "/api/users":
                out = {"users": self.data.users}
            elif url.path == "/api/user":
                out = self.data.user(int(q["user"]), k)
            elif url.path == "/api/visitor":
                out = self.data.visitor([int(i) for i in q["items"].split(",")], k)
            elif url.path == "/api/similar":
                out = self.data.similar(int(q["item"]), k)
            elif url.path == "/api/search":
                out = self.data.search(q.get("q", ""))
            else:
                return self._send(b"not found", "text/plain", 404)
        except (KeyError, ValueError, FileNotFoundError) as e:
            return self._send(json.dumps({"error": str(e)}).encode(), "application/json", 400)
        self._send(json.dumps(out).encode(), "application/json")

    def log_message(self, *args) -> None:
        """Keep the terminal quiet during a presentation."""


class DemoServer(ThreadingHTTPServer):
    """HTTP server with a longer waiting queue (a page asks for ~40 pictures at once)."""

    request_queue_size = 128


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description="Recommendation demo.")
    p.add_argument("--data", type=Path, default=DATA_DIR)
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    if not (args.data / "serving" / "model.npz").exists():
        p.error("no exported model; run first: python -m src.serving.export")
    # localhost only: the demo is not reachable from the network
    server = DemoServer(("127.0.0.1", args.port), partial(Handler, DemoData(args.data)))
    print(f"Demo ready: http://localhost:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
