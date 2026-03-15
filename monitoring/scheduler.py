"""
Monitoring job scheduler. Runs Evidently monitoring on an interval,
stores results in PostgreSQL, and updates Prometheus metrics.
Default: every 30 seconds so Grafana shows data quickly. Set MONITORING_INTERVAL_SEC=300 for production.
"""

import os
import sys
import logging
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.interval import IntervalTrigger

# Project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from monitoring.drift_monitor import run_all_monitoring
from monitoring.metrics_exporter import update_metrics

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

INTERVAL_SEC = int(os.getenv("MONITORING_INTERVAL_SEC", "30"))


def job():
    """Single monitoring run: compute drift/quality, persist to DB, update Prometheus."""
    logger.info("Running monitoring job...")
    try:
        metrics_by_model = run_all_monitoring()
        update_metrics(metrics_by_model)
        logger.info("Monitoring job finished. Models: %s", list(metrics_by_model.keys()))
    except Exception as e:
        logger.exception("Monitoring job failed: %s", e)
        # Still update heartbeat so we see the worker ran (and failed)
        from monitoring.metrics_exporter import MONITORING_LAST_RUN
        import time
        MONITORING_LAST_RUN.set(time.time())


def start_scheduler():
    """Start the blocking scheduler (runs forever)."""
    scheduler = BlockingScheduler()
    scheduler.add_job(job, IntervalTrigger(seconds=INTERVAL_SEC), id="drift_monitor")
    job()  # Run once immediately
    logger.info("Scheduler started. Interval: %s seconds.", INTERVAL_SEC)
    scheduler.start()


if __name__ == "__main__":
    start_scheduler()
