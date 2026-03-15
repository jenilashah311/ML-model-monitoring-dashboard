"""
Monitoring worker entrypoint. Starts:
1. HTTP server on port 9090 exposing /metrics for Prometheus
2. APScheduler running Evidently monitoring every 5 minutes
Waits for DB schema to be ready before running the first job (avoids race with init_db).
"""

import os
import sys
import time
import threading
import logging
from http.server import HTTPServer, BaseHTTPRequestHandler

# Project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.db import check_schema_ready
from monitoring.metrics_exporter import get_prometheus_metrics, get_content_type
from monitoring.scheduler import start_scheduler

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PORT = int(os.getenv("METRICS_PORT", "9090"))
WAIT_TIMEOUT_SEC = int(os.getenv("MONITORING_WAIT_TIMEOUT", "120"))


def wait_for_db():
    """Block until DB is reachable and schema exists (init_db has run)."""
    for i in range(WAIT_TIMEOUT_SEC):
        if check_schema_ready():
            logger.info("Database schema ready.")
            return
        if i == 0:
            logger.info("Waiting for database schema (init_db)...")
        time.sleep(1)
    logger.error("Database schema not ready after %s seconds.", WAIT_TIMEOUT_SEC)
    sys.exit(1)


class MetricsHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/metrics" or self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", get_content_type())
            self.end_headers()
            self.wfile.write(get_prometheus_metrics())
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        logger.debug(format, *args)


def run_http_server():
    server = HTTPServer(("0.0.0.0", PORT), MetricsHandler)
    logger.info("Metrics server listening on 0.0.0.0:%s", PORT)
    server.serve_forever()


if __name__ == "__main__":
    wait_for_db()
    # Run HTTP server in background so Prometheus can scrape
    t = threading.Thread(target=run_http_server, daemon=True)
    t.start()
    # Scheduler in main thread (blocking)
    start_scheduler()
