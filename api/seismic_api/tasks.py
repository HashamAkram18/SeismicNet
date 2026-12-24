"""Celery tasks for seismic analysis."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from celery import shared_task
from django.conf import settings

from seismic_api.inference import get_engine

logger = logging.getLogger(__name__)


@shared_task(bind=True, max_retries=1)
def run_seismic_analysis(self: Any, job_id: str) -> None:
    """Run seismic inference on a submitted job.

    This task is executed synchronously in local dev (CELERY_TASK_ALWAYS_EAGER=True)
    and asynchronously in production with Redis.

    Args:
        job_id: UUID string of the SeismicJob to process.
    """
    from seismic_api.models import SeismicJob

    logger.info("Task start: job_id=%s", job_id)

    job = SeismicJob.objects.get(job_id=job_id)
    job.status = "processing"
    job.save(update_fields=["status"])

    waveform_path = None
    try:
        # The view leaves the location of the parsed waveform in the result field
        input_data = job.result if isinstance(job.result, dict) else json.loads(job.result or "{}")
        if "waveform_path" not in input_data:
            raise ValueError("No waveform data stored for job")
        waveform_path = Path(input_data["waveform_path"])
        waveform = np.load(waveform_path, allow_pickle=False)

        engine = get_engine(settings.ARTIFACT_DIR)
        t0 = time.perf_counter()
        result = engine.predict(waveform, input_data["sampling_rate"], input_data.get("p_arrival_sample"))
        job.processing_time_ms = int((time.perf_counter() - t0) * 1000)
        job.result = {
            "results": result["results"],
            "warnings": input_data.get("warnings", []) + result["warnings"],
            "model_version": result["model_version"],
            "preprocessing_config_version": result["preprocessing_config_version"],
        }
        job.status = "complete"
        job.completed_at = datetime.now(timezone.utc)
        job.save(update_fields=["status", "completed_at", "processing_time_ms", "result"])
        logger.info("Task complete: job_id=%s, processing_time=%dms", job_id, job.processing_time_ms)

    except Exception as e:
        logger.exception("Task failure: job_id=%s", job_id)
        job.status = "failed"
        job.error_detail = str(e)[:1024]
        job.result = None
        job.completed_at = datetime.now(timezone.utc)
        job.save(update_fields=["status", "error_detail", "result", "completed_at"])

    finally:
        if waveform_path is not None:
            waveform_path.unlink(missing_ok=True)
